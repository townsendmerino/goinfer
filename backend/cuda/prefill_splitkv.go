//go:build cuda

package cuda

import (
	"cmp"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
)

// prefillSplitKVBudget bounds the score scratch of the row-batched exact attention: a launch group takes as many rows as fit
// it (at least one), so the scratch does not grow with the pass's rows.
const prefillSplitKVBudget = 64 << 20

// prefillSplitKVForceForTest, when set (tests only), routes every exact-attention layer of a batched pass to the row-batched
// kernels whatever its span, so a test can hold them to attn_batched below the shared-memory bound.
var prefillSplitKVForceForTest bool

// loadPrefillSplitKV binds prefill_splitkv.cu's three kernels, all or none: a pass routes to them only when every one loaded.
func (r *cudaResident) loadPrefillSplitKV() {
	mod, e := r.compileKV(r.kvPTX8(prefillSplitKVPTX, prefillSplitKVKV16PTX, prefillSplitKVKV8PTX))
	if e != nil {
		return
	}
	ok := true
	load := func(dst *Pipeline, name string) {
		if p, le := r.dev.NewComputePipeline(mod, name); le == nil {
			*dst = p
		} else {
			ok = false
		}
	}
	load(&r.psScores, "splitkv_scores_rows")
	load(&r.psSoftmax, "splitkv_softmax_rows")
	load(&r.psVsum, "splitkv_vsum_rows")
	if !ok {
		r.psScores, r.psSoftmax, r.psVsum = Pipeline{}, Pipeline{}, Pipeline{}
		return
	}
	// The folded kernels are optional: without both, every layer keeps the unfolded ones.
	sf, e1 := r.dev.NewComputePipeline(mod, "splitkv_scores_fold")
	vf, e2 := r.dev.NewComputePipeline(mod, "splitkv_vsum_fold")
	if e1 == nil && e2 == nil {
		r.psFold.scores, r.psFold.vsum = sf, vf
	}
}

// splitKVFold is the query-head-folded form of the row-batched exact attention (splitkv_scores_fold, splitkv_vsum_fold):
// the query heads of a KV head share one read of its keys and values, and each output is the unfolded kernels' bit for bit.
type splitKVFold struct {
	scores, vsum Pipeline // zero when they did not load
	off          bool     // test seam: keep the unfolded kernels
	rowsPerBlock int      // test seam: rows that share a staged key tile (0: splitKVFoldRows)
	launches     int      // launch groups that took the folded kernels, for tests
}

const (
	splitKVFoldRows   = 8        // rows of a launch group that share one staged key tile
	splitKVFoldMaxG   = 16       // SF_MAX_G in prefill_splitkv.cu
	splitKVFoldShared = 48 << 10 // the shared memory a block may ask for without an opt-in
)

// splitKVFoldTile returns the keys one block of splitkv_scores_fold stages for g query heads a KV head at head dim hd, or
// 0 when no tile fits the block's thread and shared-memory limits.
func splitKVFoldTile(g, hd int) int {
	for _, kt := range []int{64, 32, 16, 8} {
		if g*kt <= 1024 && (kt+g)*hd*4 <= splitKVFoldShared {
			return kt
		}
	}
	return 0
}

// foldTile reports the key tile layer Ly's row groups take on the folded kernels, or 0 when the layer keeps the unfolded
// ones: the folded kernels serve a causal layer with no sliding window and no image blocks whose query heads share KV heads.
func (f *splitKVFold) foldTile(Ly *cudaLayer, nH, nBlocks int) int {
	if f.off || f.scores == (Pipeline{}) || f.vsum == (Pipeline{}) || Ly.window > 0 || nBlocks > 0 || Ly.nKV <= 0 || nH%Ly.nKV != 0 || Ly.hd%4 != 0 {
		return 0
	}
	g := nH / Ly.nKV
	if g < 2 || g > splitKVFoldMaxG {
		return 0
	}
	return splitKVFoldTile(g, Ly.hd)
}

func (r *cudaResident) prefillSplitKVReady() bool {
	return r.planning || (r.psScores != (Pipeline{}) && r.psSoftmax != (Pipeline{}) && r.psVsum != (Pipeline{}))
}

// fusedLoadedFor reports whether the fused prefill attention is loaded for head dim hd. While planning (before any module loads)
// it answers as a build whose modules load: under fastAttn, head dims 64 and 128 (attnFusedFor).
func (r *cudaResident) fusedLoadedFor(hd int) bool {
	if r.planning {
		return r.fastAttn && (hd == 64 || hd == 128)
	}
	p, _ := r.attnFusedFor(hd)
	return p != (Pipeline{})
}

// prefillSplitKVServes reports whether an exact-attention layer whose widest row attends maxNWin keys takes the row-batched
// kernels: exactly where attn_batched's shared memory cannot hold the row (splitKVRequired), as decode chooses its split-KV.
func (r *cudaResident) prefillSplitKVServes(maxNWin int) bool {
	return r.prefillSplitKVReady() && (splitKVRequired(maxNWin) || prefillSplitKVForceForTest)
}

// prefillPastBoundExact reports whether a prompt whose last row attends keys keys has a layer that takes the row-batched kernels:
// past attn_batched's shared-memory bound (window-clamped), with no fused attention serving its head dim. prefillCore runs every
// pass of such a prompt on the exact kernels, so it is bit-identical to the per-token path. The tensor-core GEMM beside the row
// kernels missed its fidelity bar there; enabling it past the bound needs a fidelity gate of its own first
// (docs/measurements/kv3-tiled-exact-2026-10-13.md §11). The test hook that forces the route below the bound does not count.
func (r *cudaResident) prefillPastBoundExact(keys int) bool {
	if !r.prefillSplitKVReady() {
		return false
	}
	for l := range r.layers {
		Ly := &r.layers[l]
		maxNWin := keys
		if Ly.window > 0 && int(Ly.window) < maxNWin {
			maxNWin = int(Ly.window)
		}
		if !splitKVRequired(maxNWin) {
			continue
		}
		if !r.fastAttn || !r.fusedLoadedFor(Ly.hd) {
			return true
		}
	}
	return false
}

// prefillSplitKVPlan sizes the score scratch of an ordinary pass of M rows whose last row attends keys keys: stride is the widest
// row over the layers that route to the row-batched kernels (0 when none does), and rows the rows one launch group takes. fused
// says whether the fused attention serves a head dim in this pass, as checkPrefillShmem's argument does.
func (r *cudaResident) prefillSplitKVPlan(M, keys int, fused func(hd int) bool, blocks [][2]int) (stride, rows int) {
	for l := range r.layers {
		Ly := &r.layers[l]
		maxNWin := keys
		if Ly.window > 0 && int(Ly.window) < maxNWin {
			maxNWin = int(Ly.window)
		}
		if len(blocks) > 0 {
			maxNWin = launchgeom.ImgBlocksMaxNWin(maxNWin, int(Ly.window), blocks) // the widest row an image block gives this layer, as attn_img_batched sizes it
		}
		if !r.prefillSplitKVServes(maxNWin) || (fused != nil && fused(Ly.hd)) {
			continue
		}
		stride = max(stride, maxNWin)
	}
	if stride == 0 {
		return 0, 0
	}
	return stride, min(M, max(1, prefillSplitKVBudget/4/(r.nH*stride)))
}

// PrefillSpanScratchBytes (decoder.ResidentPrefillSubsystem, matched structurally) bounds what any pass of rows rows of a prompt
// whose last row attends keys keys allocates beyond PrefillScratchBytes(rows): the row-batched exact attention's scores and
// inverses. It is not the last pass's own figure (prefillSpanScratchPass). A launch group holds as many rows as the split-KV
// budget allows at its span, so an earlier pass at a shorter span can take a little more. The bound is a group of up to rows rows
// at the prompt's span, capped by the budget but never below one row (a group holds at least one, whatever its span costs), with
// the inverses of rows rows.
//
// A prompt whose last pass routes no layer to the row kernels routes none in any pass: a shorter span is further under the bound,
// and the fused attention that serves the last pass serves every pass at or above the fast floor (a pass under it is under the
// bound). prefillSplitKVForceForTest routes every span, so it always takes the bound.
func (r *cudaResident) PrefillSpanScratchBytes(rows, keys int) int64 {
	if r.prefillSpanScratchPass(rows, keys) == 0 && !(prefillSplitKVForceForTest && rows > 0 && keys > 0) {
		return 0
	}
	return scratchBufBytes(max(min(rows*r.nH*keys, prefillSplitKVBudget/4), r.nH*keys)) + scratchBufBytes(rows*r.nH)
}

// prefillSpanScratchPass is what one pass of rows rows whose last row attends keys keys allocates beyond PrefillScratchBytes(rows):
// the row-batched exact attention's scores and inverses, when a layer routes to it. It asks the fused question as the pass will
// for an ordinary last-row prefill at that length, and TestKV3Tiled_spanScratchMatchesThePass holds the sum to the pass.
func (r *cudaResident) prefillSpanScratchPass(rows, keys int) int64 {
	if rows <= 0 || keys <= 0 {
		return 0
	}
	fused := func(hd int) bool {
		if r.dnet != nil || r.eModel || r.deepPlan != nil || !r.fastAttn || rows < attnFusedMinRows || r.prefillPastBoundExact(keys) ||
			keys < fastPrefillFloorFor(r.knobValue("GOINFER_CUDA_FAST_PREFILL_FLOOR")) {
			return false
		}
		return r.fusedLoadedFor(hd)
	}
	stride, R := r.prefillSplitKVPlan(rows, keys, fused, nil)
	if stride == 0 {
		return 0
	}
	return scratchBufBytes(R*r.nH*stride) + scratchBufBytes(R*r.nH)
}

// prefillSplitKVAttn is the exact attention of layer l for the M rows of a pass at startPos, written to cctxB as attn_batched
// writes it: three launches a group of R rows (scores over keys, the softmax at attn_batched's block width, the V fold over
// output dims). scB is [R][nH][stride] floats and invB [R][nH].
func (r *cudaResident) prefillSplitKVAttn(l, startPos, M int, qBb, cctxB, scB, invB Buffer, stride, R int, imgBlk Buffer, nBlocks int) error {
	Ly := &r.layers[l]
	const dTile = 32
	// The image-block table of attn_img_batched's contract ([start,end) int32 pairs), or null with nBlocks 0 for the causal case.
	blocksArg := ArgNull()
	if nBlocks > 0 {
		blocksArg = Arg(imgBlk)
	}
	kt := r.psFold.foldTile(Ly, r.nH, nBlocks)
	rt := cmp.Or(r.psFold.rowsPerBlock, splitKVFoldRows)
	g := r.nH / max(Ly.nKV, 1)
	for row0 := 0; row0 < M; row0 += R {
		n := min(R, M-row0)
		widest := startPos + row0 + n // the last row of the group attends this many keys before its window
		if kt > 0 {
			if e := r.launch(r.psFold.scores, LaunchConfig{GridX: uint32(Ly.nKV), GridY: uint32((widest + kt - 1) / kt), GridZ: uint32((n + rt - 1) / rt),
				BlockX: uint32(g * kt), BlockY: 1, BlockZ: 1, SharedMemBytes: uint32((kt + g) * Ly.hd * 4)},
				r.kvScaled(l, Arg(qBb), Arg(r.kvK(l)), Arg(r.kvT(l)), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
					gpu.ArgValue(int32(startPos)), gpu.ArgValue(int32(row0)), gpu.ArgValue(int32(n)), gpu.ArgValue(int32(rt)), gpu.ArgValue(int32(kt)),
					gpu.ArgValue(r.attnScale), Arg(scB), gpu.ArgValue(int32(stride)))...); e != nil {
				return e
			}
			if e := r.launch(r.psSoftmax, LaunchConfig{GridX: uint32(r.nH), GridY: uint32(n), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 4},
				Arg(scB), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(startPos)), gpu.ArgValue(Ly.window), gpu.ArgValue(int32(row0)),
				gpu.ArgValue(int32(stride)), Arg(invB), r.sinkArg(l), blocksArg, gpu.ArgValue(int32(nBlocks))); e != nil {
				return e
			}
			if e := r.launch(r.psFold.vsum, LaunchConfig{GridX: uint32(Ly.nKV), GridY: uint32((Ly.hd + dTile - 1) / dTile), GridZ: uint32(n), BlockX: dTile, BlockY: 1, BlockZ: 1},
				r.kvScaled(l, Arg(scB), Arg(r.kvV(l)), Arg(r.kvT(l)), Arg(invB), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
					gpu.ArgValue(int32(startPos)), gpu.ArgValue(int32(row0)), gpu.ArgValue(int32(stride)), Arg(cctxB))...); e != nil {
				return e
			}
			r.psLaunches++
			r.psFold.launches++
			continue
		}
		if Ly.window > 0 && int(Ly.window) < widest {
			widest = int(Ly.window)
		}
		if nBlocks > 0 {
			widest = stride // a row inside an image block sees past its own position: launch the plan's widest span, the surplus tiles return at once
		}
		if e := r.launch(r.psScores, LaunchConfig{GridX: uint32(r.nH), GridY: uint32((widest + 127) / 128), GridZ: uint32(n), BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32(Ly.hd * 4)},
			r.kvScaled(l, Arg(qBb), Arg(r.kvK(l)), Arg(r.kvT(l)), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
				gpu.ArgValue(int32(startPos)), gpu.ArgValue(Ly.window), gpu.ArgValue(int32(row0)), gpu.ArgValue(r.attnScale),
				Arg(scB), gpu.ArgValue(int32(stride)), blocksArg, gpu.ArgValue(int32(nBlocks)))...); e != nil {
			return e
		}
		// Block 128: the softmax partition and ladder are attn_batched's only at that width.
		if e := r.launch(r.psSoftmax, LaunchConfig{GridX: uint32(r.nH), GridY: uint32(n), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 4},
			Arg(scB), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(startPos)), gpu.ArgValue(Ly.window), gpu.ArgValue(int32(row0)),
			gpu.ArgValue(int32(stride)), Arg(invB), r.sinkArg(l), blocksArg, gpu.ArgValue(int32(nBlocks))); e != nil {
			return e
		}
		if e := r.launch(r.psVsum, LaunchConfig{GridX: uint32(r.nH), GridY: uint32((Ly.hd + dTile - 1) / dTile), GridZ: uint32(n), BlockX: dTile, BlockY: 1, BlockZ: 1},
			r.kvScaled(l, Arg(scB), Arg(r.kvV(l)), Arg(r.kvT(l)), Arg(invB), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
				gpu.ArgValue(int32(startPos)), gpu.ArgValue(Ly.window), gpu.ArgValue(int32(row0)), gpu.ArgValue(int32(stride)), Arg(cctxB), blocksArg, gpu.ArgValue(int32(nBlocks)))...); e != nil {
			return e
		}
		r.psLaunches++
	}
	return nil
}
