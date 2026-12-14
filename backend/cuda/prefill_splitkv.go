//go:build cuda

package cuda

import (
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
	// The folded kernels are optional: without every one, every layer keeps the unfolded ones.
	load(&r.psScoresFold, "splitkv_scores_fold")
	load(&r.psVsumFold, "splitkv_vsum_fold")
	load(&r.psScoresFold6, "splitkv_scores_fold6")
	load(&r.psVsumFold6, "splitkv_vsum_fold6")
	if !ok {
		r.psScoresFold, r.psVsumFold, r.psScoresFold6, r.psVsumFold6 = Pipeline{}, Pipeline{}, Pipeline{}, Pipeline{}
	}
}

// splitKVFold is the query-head-folded form of the row-batched exact attention (splitkv_scores_fold, splitkv_vsum_fold):
// the query heads of a KV head share one read of its keys and values, and each output is the unfolded kernels' bit for bit.
type splitKVFold struct {
	off          bool              // test seam: keep the unfolded kernels
	boundOnly    bool              // test seam: keep attn_batched below its bound
	shapeForTest *splitKVFoldShape // test seam: the kernel instance to launch in place of the table's
	launches     int               // launch groups that took the folded kernels, for tests
}

// splitKVFoldShape names one instance of the folded kernels: the rows a scores block serves from one read of a key, and
// the rows a value-sum thread owns. prefill_splitkv.cu's entry kernels hold the instances that exist.
type splitKVFoldShape struct{ scRows, vsRows int }

const splitKVFoldDims = 4 // SF_DT in prefill_splitkv.cu: the output dims a value-sum thread owns

const splitKVFoldShared = 48 << 10 // the shared memory a block may ask for without an opt-in

// splitKVFoldShapeFor returns the instance for g query heads a KV head at head dim hd; ok is false when there is none.
// The scores block stages scRows*g*hd floats of q, so a wide head takes fewer rows a block.
func splitKVFoldShapeFor(g, hd int) (sh splitKVFoldShape, ok bool) {
	var scRows []int
	switch g {
	case 8:
		sh, scRows = splitKVFoldShape{vsRows: 1}, []int{4, 2, 1}
	case 6:
		sh, scRows = splitKVFoldShape{vsRows: 1}, []int{4, 2}
	case 4:
		sh, scRows = splitKVFoldShape{vsRows: 2}, []int{4, 2}
	case 2:
		sh, scRows = splitKVFoldShape{vsRows: 4}, []int{8, 4}
	default:
		return sh, false
	}
	for _, rt := range scRows {
		if rt*g*hd*4 <= splitKVFoldShared {
			sh.scRows = rt
			return sh, true
		}
	}
	return sh, false
}

// splitKVFoldServes reports the folded-kernel instance a layer's geometry takes, whether or not the kernels loaded: they
// serve a causal layer with no sliding window whose query heads share KV heads, at a head dim that is a multiple of 4.
func splitKVFoldServes(Ly *cudaLayer, nH int) (splitKVFoldShape, bool) {
	if Ly.window > 0 || Ly.nKV <= 0 || nH%Ly.nKV != 0 || Ly.hd%4 != 0 {
		return splitKVFoldShape{}, false
	}
	return splitKVFoldShapeFor(nH/Ly.nKV, Ly.hd)
}

// foldShape reports the folded-kernel instance layer Ly's row groups take, or ok false when the layer keeps the unfolded
// kernels: the folded ones must have loaded and serve the layer (splitKVFoldServes), the pass must carry no image blocks,
// and the score stride must be a multiple of 4 (their float4 reads).
func (r *cudaResident) foldShape(Ly *cudaLayer, nBlocks, stride int) (splitKVFoldShape, bool) {
	if r.psFold.off || r.psScoresFold == (Pipeline{}) || r.psVsumFold == (Pipeline{}) || nBlocks > 0 || stride%4 != 0 {
		return splitKVFoldShape{}, false
	}
	sh, ok := splitKVFoldServes(Ly, r.nH)
	if ok && r.psFold.shapeForTest != nil {
		return *r.psFold.shapeForTest, true
	}
	return sh, ok
}

// splitKVStride is the score-store stride for a widest row of keys keys: a multiple of 4, so each (row, head) slice starts
// on a float4 boundary, which the folded value sum reads its scores by.
func splitKVStride(keys int) int { return (keys + 3) &^ 3 }

// prefillSplitKVReady reports whether the row-batched exact attention can serve this model: its kernels loaded (while
// planning, a build whose modules load) and the model has no attention softcap. prefill_splitkv.cu has no capped build, so a
// capped layer keeps attn_batched, and a capped pass past attn_batched's bound declines (checkPrefillShmem).
func (r *cudaResident) prefillSplitKVReady() bool {
	return r.attnCap == 0 && (r.planning || (r.psScores != (Pipeline{}) && r.psSoftmax != (Pipeline{}) && r.psVsum != (Pipeline{})))
}

// fusedLoadedFor reports whether the fused prefill attention is loaded for head dim hd. While planning (before any module loads)
// it answers as a build whose modules load: under fastAttn, head dims 64, 96 and 128 (attnFusedFor).
func (r *cudaResident) fusedLoadedFor(hd int) bool {
	if r.planning {
		return r.fastAttn && (hd == 64 || hd == 96 || hd == 128)
	}
	p, _ := r.attnFusedFor(hd)
	return p != (Pipeline{})
}

// prefillSplitKVServes reports whether an exact-attention layer whose widest row attends maxNWin keys takes the row-batched
// kernels: where attn_batched's shared memory cannot hold the row (splitKVRequired), as decode chooses its split-KV, and at
// every span for a layer the folded kernels serve at every depth (foldEveryDepth). Ly is nil for a caller with no layer
// to name, and blocks says the pass carries image blocks; either keeps the bound alone.
func (r *cudaResident) prefillSplitKVServes(Ly *cudaLayer, maxNWin int, blocks bool) bool {
	return r.prefillSplitKVReady() && (splitKVRequired(maxNWin) || prefillSplitKVForceForTest || (Ly != nil && !blocks && r.foldEveryDepth(Ly)))
}

// foldEveryDepth reports whether layer Ly's ordinary passes take the folded kernels below attn_batched's bound as well.
// They write attn_batched's bits and are faster at every span, at the price of the score scratch, which
// PrefillSpanScratchBytes then counts for every prompt and the load margin for every context. A layer whose head dim the
// fused attention may serve (fusedMayServe) keeps the bound, so its passes and their price stay as they are. While
// planning (before any module loads) it answers as a build whose modules load.
func (r *cudaResident) foldEveryDepth(Ly *cudaLayer) bool {
	if !r.prefillSplitKVReady() || r.psFold.boundOnly || r.psFold.off || r.fusedMayServe(Ly.hd) {
		return false
	}
	if r.planning {
		_, ok := splitKVFoldServes(Ly, r.nH)
		return ok
	}
	_, ok := r.foldShape(Ly, 0, 0)
	return ok
}

// fusedMayServe reports whether some ordinary pass of this model can take the fused attention at head dim hd: the lever on
// with no attention cap, a head dim attn_fused.cu emits, and none of the model-wide classes choosePassKernels keeps exact.
// It reads nothing a module load decides, so the plan and the loaded build answer alike.
func (r *cudaResident) fusedMayServe(hd int) bool {
	return r.fastAttn && r.attnCap == 0 && (hd == 64 || hd == 96 || hd == 128) && !r.recurrent() && !r.eModel && !r.g32Exact()
}

// anyFoldEveryDepth reports whether any layer takes the folded kernels at every depth.
func (r *cudaResident) anyFoldEveryDepth() bool {
	for l := range r.layers {
		if r.foldEveryDepth(&r.layers[l]) {
			return true
		}
	}
	return false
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
		if !r.prefillSplitKVServes(Ly, maxNWin, len(blocks) > 0) || (fused != nil && fused(Ly.hd)) {
			continue
		}
		stride = max(stride, maxNWin)
	}
	if stride == 0 {
		return 0, 0
	}
	stride = splitKVStride(stride)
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
// bound). A layer the folded kernels serve at every depth (foldEveryDepth) can take them in a pass the last pass's fused
// question does not describe, and prefillSplitKVForceForTest routes every span, so both always take the bound.
func (r *cudaResident) PrefillSpanScratchBytes(rows, keys int) int64 {
	if r.prefillSpanScratchPass(rows, keys) == 0 && !((prefillSplitKVForceForTest || r.anyFoldEveryDepth()) && rows > 0 && keys > 0) {
		return 0
	}
	stride := splitKVStride(keys)
	return scratchBufBytes(max(min(rows*r.nH*stride, prefillSplitKVBudget/4), r.nH*stride)) + scratchBufBytes(rows*r.nH)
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
	fold, folded := r.foldShape(Ly, nBlocks, stride)
	g := r.nH / max(Ly.nKV, 1)
	for row0 := 0; row0 < M; row0 += R {
		n := min(R, M-row0)
		widest := startPos + row0 + n // the last row of the group attends this many keys before its window
		if folded {
			scCfg := LaunchConfig{GridX: uint32(Ly.nKV), GridY: uint32((widest + 127) / 128), GridZ: uint32((n + fold.scRows - 1) / fold.scRows),
				BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32(fold.scRows * g * Ly.hd * 4)}
			scArgs := r.kvScaled(l, Arg(qBb), Arg(r.kvK(l)), Arg(r.kvT(l)), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
				gpu.ArgValue(int32(startPos)), gpu.ArgValue(int32(row0)), gpu.ArgValue(int32(n)), gpu.ArgValue(int32(fold.scRows)),
				gpu.ArgValue(r.attnScale), Arg(scB), gpu.ArgValue(int32(stride)))
			var scErr error
			if g == 6 {
				scErr = r.launch(r.psScoresFold6, scCfg, scArgs...)
			} else {
				scErr = r.launch(r.psScoresFold, scCfg, scArgs...)
			}
			if scErr != nil {
				return scErr
			}
			if e := r.launch(r.psSoftmax, LaunchConfig{GridX: uint32(r.nH), GridY: uint32(n), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 4},
				Arg(scB), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(startPos)), gpu.ArgValue(Ly.window), gpu.ArgValue(int32(row0)),
				gpu.ArgValue(int32(stride)), Arg(invB), r.sinkArg(l), blocksArg, gpu.ArgValue(int32(nBlocks))); e != nil {
				return e
			}
			vsCfg := LaunchConfig{GridX: uint32(Ly.nKV), GridY: uint32((Ly.hd/splitKVFoldDims + dTile - 1) / dTile), GridZ: uint32((n + fold.vsRows - 1) / fold.vsRows), BlockX: dTile, BlockY: 1, BlockZ: 1}
			vsArgs := r.kvScaled(l, Arg(scB), Arg(r.kvV(l)), Arg(r.kvT(l)), Arg(invB), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
				gpu.ArgValue(int32(startPos)), gpu.ArgValue(int32(row0)), gpu.ArgValue(int32(n)), gpu.ArgValue(int32(fold.vsRows)),
				gpu.ArgValue(int32(stride)), Arg(cctxB))
			var vsErr error
			if g == 6 {
				vsErr = r.launch(r.psVsumFold6, vsCfg, vsArgs...)
			} else {
				vsErr = r.launch(r.psVsumFold, vsCfg, vsArgs...)
			}
			if vsErr != nil {
				return vsErr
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
