//go:build cuda && goinfer_testhooks

package cuda

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TOLERANCE. The bars are scaled by max |V| over the head, not by each row's own |ctx|: with synthetic V of
// quasi-random sign the weighted average can cancel far more deeply than |V|/sqrt(nKeys), and a row whose
// context cancels to a few parts in thousands is ill-conditioned by construction (rounding the INPUTS alone
// rotates it), so no kernel can meet a bar scaled by that row's |ctx|. The derivation that failed, and the
// run that settled it: docs/measurements/prefill-l2l3-phase1-2026-09-05.md; detail docs/code-notes/cuda.md#attnFusedTolerance.
//
//	attnFusedMaxDeltaVsV -- max |delta| relative to max |V| over the head. |V| does not collapse, so this is
//	well-conditioned everywhere, and a real defect (wrong keys, a mismapped fragment, a dropped seam) is wrong
//	by a fraction of |V|.
//
//	attnFusedMinCosine -- applied only to rows conditioned enough to carry a direction (|ctx| >=
//	attnFusedCondFloor * rms|V|). The conditioning of every row and the count of rows excluded are REPORTED,
//	so this cannot silently become a bar that tests nothing.
//
// TestAttnFused_vsF16Reference is the logic gate that does not depend on any of this: it compares the kernel
// against its own inputs' exact arithmetic.
const (
	attnFusedMaxDeltaVsV = 1e-3
	attnFusedMinCosine   = 0.9999
	attnFusedCondFloor   = 0.01
)

// TestAttnFused_vsExact is the L2 correctness gate: every seam attn_batched handles, handled by
// attn_fused, checked against attn_batched itself over synthetic q/k/v.
//
// It launches BOTH KERNELS DIRECTLY rather than going through prefillCore, for two reasons. The
// production selector applies an M floor (small M does not fill a 64-row tile), so a test driven
// through the selector could not reach M ∈ {1, 7} at all — and those are exactly the shapes where
// the tile guards and the all-masked-row path are exercised. And a direct launch pins the KERNEL,
// not the selector's opinion of it; the selector gets its own test.
//
// The seam list is attn_batched's, from its own header: causal per row, per-row sliding window,
// GQA head grouping, and the gpt-oss sinks term. Each appears as a named case below and each is
// varied independently of the others, so a pass attributes to the seam rather than to the mix.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' ./cuda/ -run TestAttnFused_vsExact -v
func TestAttnFused_vsExact(t *testing.T) {
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_CUDA_MODEL")
	if path == "" {
		path = modelPath("qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	mc, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	r, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatal("resident did not engage")
	}
	if r.bAttnFused64 == (Pipeline{}) || r.bAttnFused96 == (Pipeline{}) || r.bAttnFused128 == (Pipeline{}) {
		t.Skip("attn_fused pipelines not loaded (set GOINFER_CUDA_FAST_PREFILL=1)")
	}
	var pipe256X Pipeline
	var pipe256XErr error
	if e := r.do(func() error {
		bmod, err := r.compileKV(r.kvPTX8(attnFusedBMPTX, attnFusedBMKV16PTX, attnFusedBMKV8PTX))
		if err != nil {
			pipe256XErr = err
			return nil
		}
		p, err := r.dev.NewComputePipeline(bmod, "attn_fused_hd256_x")
		if err != nil {
			pipe256XErr = err
			return nil
		}
		pipe256X = p
		return nil
	}); e != nil && pipe256XErr == nil {
		pipe256XErr = e
	}

	type seam struct {
		name         string
		nH, nKV      int
		hd           int
		window       int32
		sinks        bool
		M            int
		startPos     int
		hd256x       bool
		outlierSharp bool
		f16KV        bool
		paged        bool
		reportOnly   bool
	}
	// M ∈ {1, 7, 64, 65, 512} crosses the 64-row tile boundary from both sides; startPos ∈ {0, 5,
	// large} covers the fresh pass and the chunked pass (prefillChunked calls with startPos > 0).
	// hd 256 is attn_fused_hd256 (opt-in, useAttnFused256) on its 32-key tile; hd256x is attn_fused_hd256_x
	// (split-f16 Q and P, 8 warps on the same tile). Their gqa seam is 16 query heads over 2 KV heads (8:1),
	// and startPos 1024 puts their key tiles across a KV block boundary at an odd tile.
	var cases []seam
	addSeams := func(prefix string, hd int, hd256x bool) {
		gq := 8
		if hd == 256 {
			gq = 16
		}
		for _, M := range []int{1, 7, 64, 65, 512} {
			for _, sp := range []int{0, 5, 1024} {
				cases = append(cases,
					seam{name: fmt.Sprintf("%s/M%d/sp%d/mha", prefix, M, sp), nH: 4, nKV: 4, hd: hd, M: M, startPos: sp, hd256x: hd256x},
					seam{name: fmt.Sprintf("%s/M%d/sp%d/gqa", prefix, M, sp), nH: gq, nKV: 2, hd: hd, M: M, startPos: sp, hd256x: hd256x},
					seam{name: fmt.Sprintf("%s/M%d/sp%d/window", prefix, M, sp), nH: 4, nKV: 2, hd: hd, window: 96, M: M, startPos: sp, hd256x: hd256x},
					seam{name: fmt.Sprintf("%s/M%d/sp%d/sinks", prefix, M, sp), nH: 4, nKV: 2, hd: hd, sinks: true, M: M, startPos: sp, hd256x: hd256x},
					seam{name: fmt.Sprintf("%s/M%d/sp%d/window+sinks+gqa", prefix, M, sp), nH: 8, nKV: 2, hd: hd, window: 96, sinks: true, M: M, startPos: sp, hd256x: hd256x},
				)
			}
		}
	}
	for _, hd := range []int{64, 96, 128, 256} {
		addSeams(fmt.Sprintf("hd%d", hd), hd, false)
	}
	addSeams("hd256x", 256, true)

	// Outlier Q/K channels (30-100x the base dims in both 128-dim halves) + sharp attention + non-identity
	// paged KV, for both hd 256 entries. f16kv rounds K/V through f16rne so both paths see identical f16 cache
	// values; f32kv leaves K/V raw f32. Errors are reported rather than held to a tighter bar.
	for _, f16KV := range []bool{true, false} {
		kvTag := "f32kv"
		if f16KV {
			kvTag = "f16kv"
		}
		cases = append(cases,
			seam{
				name:         fmt.Sprintf("hd256/outlier+sharp/%s", kvTag),
				nH:           16,
				nKV:          2,
				hd:           256,
				M:            65,
				startPos:     100,
				outlierSharp: true,
				f16KV:        f16KV,
				paged:        true,
				reportOnly:   true,
			},
			seam{
				name:         fmt.Sprintf("hd256x/outlier+sharp/%s", kvTag),
				nH:           16,
				nKV:          2,
				hd:           256,
				M:            65,
				startPos:     100,
				hd256x:       true,
				outlierSharp: true,
				f16KV:        f16KV,
				paged:        true,
				reportOnly:   true,
			},
		)
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			qDim, kvDim := c.nH*c.hd, c.nKV*c.hd
			nKeys := c.startPos + c.M
			q := make([]float32, c.M*qDim)
			kc := make([]float32, nKeys*kvDim)
			vc := make([]float32, nKeys*kvDim)
			for i := range q {
				q[i] = float32(math.Sin(float64(i)*0.37)) * 0.5
			}
			for i := range kc {
				kc[i] = float32(math.Cos(float64(i) * 0.21))
				vc[i] = float32(math.Sin(float64(i)*0.13)) * 0.7
			}
			scale := float32(0.125)
			if c.outlierSharp {
				scale = float32(1.0 / math.Sqrt(float64(c.hd)))
				// Base scale is 0.5; four channels (two cancelling pairs, one in each 128-dim half) carry
				// 30-100x magnitudes with key-alternating signs so Q rounding shifts relative logits.
				for i := range kc {
					kc[i] *= 0.5
				}
				for m := range c.M {
					for h := range c.nH {
						off := m*qDim + h*c.hd
						mag0 := 40.0 + 10.0*math.Sin(float64(m*17+h*13)*0.29)
						mag1 := 35.0 + 15.0*math.Cos(float64(m*11+h*19)*0.31)
						q[off+3] = float32(mag0)
						q[off+47] = float32(-mag0 + 0.35*math.Cos(float64(m*7+h*5)*0.41))
						q[off+131] = float32(mag1)
						q[off+219] = float32(-mag1 + 0.35*math.Sin(float64(m*13+h*3)*0.37))
						// Sharp attention channels driving high-mass peaks at selected keys.
						q[off+8] = 12.0
						q[off+9] = float32(12.0 * math.Cos(float64(m*3+h)*0.17))
						q[off+136] = 12.0
						q[off+137] = float32(12.0 * math.Sin(float64(m*5+h)*0.19))
					}
				}
				for s := range nKeys {
					for kvh := range c.nKV {
						koff := s*kvDim + kvh*c.hd
						sgn0 := 1.0
						if (s+kvh)%2 != 0 {
							sgn0 = -1.0
						}
						km0 := 36.0 + 8.0*math.Cos(float64(s*5+kvh*7)*0.23)
						kc[koff+3] = float32(sgn0 * km0)
						kc[koff+47] = float32(sgn0 * (km0 + 0.25*math.Sin(float64(s*3+kvh)*0.53)))
						sgn1 := 1.0
						if (s/3+kvh)%2 != 0 {
							sgn1 = -1.0
						}
						km1 := 32.0 + 12.0*math.Sin(float64(s*9+kvh*11)*0.19)
						kc[koff+131] = float32(sgn1 * km1)
						kc[koff+219] = float32(sgn1 * (km1 + 0.25*math.Cos(float64(s*7+kvh)*0.47)))
						// Sharp peaks: an early sink-like key (0), a competing mid-sequence key (73) in another
						// block, and a key (161) in the partial last tile.
						switch s {
						case 0:
							kc[koff+8], kc[koff+136] = 8.0, 8.0
						case 73:
							kc[koff+8], kc[koff+9], kc[koff+136], kc[koff+137] = 7.5, 4.0, 7.5, 4.0
						case 161:
							kc[koff+8], kc[koff+136] = 8.5, 8.0
						}
					}
				}
			}
			if c.f16KV {
				for i, x := range kc {
					kc[i] = f16rne(x)
				}
				for i, x := range vc {
					vc[i] = f16rne(x)
				}
			}
			kcUpload, vcUpload := kc, vc
			var tabIDs []int32
			if c.paged {
				nBlocks := kvBlocksFor(nKeys)
				poolRows := (nBlocks + 1) * 64 // physical block 0 is the zeroed null block
				kcUpload = make([]float32, poolRows*kvDim)
				vcUpload = make([]float32, poolRows*kvDim)
				tabIDs = make([]int32, nBlocks)
				for b := range nBlocks {
					tabIDs[b] = int32(nBlocks - b)
				}
				for s := range nKeys {
					phys := int(tabIDs[s>>6])*64 + (s & 63)
					copy(kcUpload[phys*kvDim:(phys+1)*kvDim], kc[s*kvDim:(s+1)*kvDim])
					copy(vcUpload[phys*kvDim:(phys+1)*kvDim], vc[s*kvDim:(s+1)*kvDim])
				}
			}
			var sinkVals []float32
			if c.sinks {
				sinkVals = make([]float32, c.nH)
				for i := range sinkVals {
					sinkVals[i] = float32(math.Cos(float64(i)*1.7)) * 2
				}
			}

			var exact, fused []float32
			err := r.do(func() error {
				qb, kb, vb := r.tf(len(q)), r.tf(len(kcUpload)), r.tf(len(vcUpload))
				outA, outB := r.tf(c.M*qDim), r.tf(c.M*qDim)
				sinkArg := ArgNull()
				if c.sinks {
					sb := r.tf(len(sinkVals))
					if e := gpu.Upload(sb, sinkVals); e != nil {
						return e
					}
					sinkArg = Arg(sb)
				}
				for b, src := range map[Buffer][]float32{qb: q, kb: kcUpload, vb: vcUpload} {
					if e := gpu.Upload(b, src); e != nil {
						return e
					}
				}
				var kvt Buffer
				if c.paged {
					kvt = r.ti(len(tabIDs))
					if e := gpu.Upload(kvt, tabIDs); e != nil {
						return e
					}
				} else {
					kvt = r.kvIdentityTab(t, nKeys)
				}
				args := func(dst Buffer) []gpu.KernelArg {
					return []gpu.KernelArg{Arg(qb), Arg(kb), Arg(vb), Arg(kvt),
						gpu.ArgValue(int32(c.nH)), gpu.ArgValue(int32(c.nKV)), gpu.ArgValue(int32(c.hd)),
						gpu.ArgValue(int32(c.startPos)), gpu.ArgValue(scale),
						gpu.ArgValue(c.window), gpu.ArgValue(int32(c.M)), Arg(dst), sinkArg}
				}
				// exact: attn_batched, one block per (head, query row)
				maxNWin := nKeys
				if c.window > 0 && int(c.window) < maxNWin {
					maxNWin = int(c.window)
				}
				exCfg := LaunchConfig{GridX: uint32(c.nH), GridY: uint32(c.M), GridZ: 1,
					BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32((maxNWin + 128) * 4)}
				if e := r.launch(r.bAttn, exCfg, args(outA)...); e != nil {
					return fmt.Errorf("attn_batched: %w", e)
				}
				if e := r.stream.Sync(); e != nil {
					return fmt.Errorf("attn_batched sync: %w", e)
				}
				// fused: one block per (head, 64-row query tile)
				pipe, shmem := r.attnFusedFor(c.hd)
				blockX := uint32(attnFusedThreads)
				if c.hd256x {
					if pipe256X == (Pipeline{}) {
						return fmt.Errorf("attn_fused_hd256_x did not load: a missing kernel is not a pass (%v)", pipe256XErr)
					}
					pipe, shmem, blockX = pipe256X, attnFused256Shmem, 256
				} else if c.hd == 256 {
					if r.bAttnFused256 == (Pipeline{}) {
						return fmt.Errorf("attn_fused_hd256 did not load: a missing kernel is not a pass")
					}
					pipe, shmem = r.bAttnFused256, attnFused256Shmem
				}
				fuCfg := LaunchConfig{GridX: uint32(c.nH), GridY: uint32((c.M + attnFusedBM - 1) / attnFusedBM),
					GridZ: 1, BlockX: blockX, BlockY: 1, BlockZ: 1, SharedMemBytes: shmem}
				if e := r.launch(pipe, fuCfg, args(outB)...); e != nil {
					return fmt.Errorf("attn_fused: %w", e)
				}
				if e := r.stream.Sync(); e != nil {
					return fmt.Errorf("attn_fused sync: %w", e)
				}
				exact = make([]float32, c.M*qDim)
				fused = make([]float32, c.M*qDim)
				if e := gpu.Download(outA, exact); e != nil {
					return e
				}
				return gpu.Download(outB, fused)
			})
			if err != nil {
				t.Fatalf("launch: %v", err)
			}

			// Per (row, head), never pooled -- an average would let one badly wrong row hide
			// behind hundreds of correct ones, which is the failure this test exists to catch.
			var vmax float64
			for _, x := range vc {
				if a := math.Abs(float64(x)); a > vmax {
					vmax = a
				}
			}
			var vsq float64
			for _, x := range vc {
				vsq += float64(x) * float64(x)
			}
			vrms := math.Sqrt(vsq / float64(len(vc)))

			worstDelta, worstCos, worstCond := 0.0, 1.0, math.Inf(1)
			var worstAt, worstCosAt string
			skippedCos := 0
			for m := 0; m < c.M; m++ {
				for h := 0; h < c.nH; h++ {
					off := m*qDim + h*c.hd
					var dot, na, nb, maxDiff, ctxSq float64
					for d := 0; d < c.hd; d++ {
						a, b := float64(exact[off+d]), float64(fused[off+d])
						if math.IsNaN(b) || math.IsInf(b, 0) {
							t.Fatalf("%s: non-finite fused output %v at m=%d h=%d d=%d", c.name, b, m, h, d)
						}
						dot += a * b
						na += a * a
						nb += b * b
						ctxSq += a * a
						maxDiff = math.Max(maxDiff, math.Abs(a-b))
					}
					rel := maxDiff / vmax
					if rel > worstDelta {
						worstDelta, worstAt = rel, fmt.Sprintf("m=%d h=%d", m, h)
					}
					cond := math.Sqrt(ctxSq/float64(c.hd)) / vrms
					if cond < worstCond {
						worstCond = cond
					}
					if cond < attnFusedCondFloor {
						skippedCos++
						continue // ill-conditioned by construction; see the header
					}
					if na > 0 && nb > 0 {
						if cos := dot / (math.Sqrt(na) * math.Sqrt(nb)); cos < worstCos {
							worstCos, worstCosAt = cos, fmt.Sprintf("m=%d h=%d", m, h)
						}
					}
				}
			}
			t.Logf("%s: worst delta/|V|=%.3e (%s) worst cosine=%.8f (%s) worst |ctx|/|V|=%.2e "+
				"cos-eligible=%d/%d", c.name, worstDelta, worstAt, worstCos, worstCosAt, worstCond,
				c.M*c.nH-skippedCos, c.M*c.nH)
			if c.reportOnly {
				return
			}
			if worstDelta > attnFusedMaxDeltaVsV {
				t.Errorf("max-delta %.3e of |V| at %s exceeds the bar %.0e",
					worstDelta, worstAt, attnFusedMaxDeltaVsV)
			}
			if worstCos < attnFusedMinCosine {
				t.Errorf("worst well-conditioned per-row cosine %.8f at %s below %.4f",
					worstCos, worstCosAt, attnFusedMinCosine)
			}
		})
	}
}

// TestAttnFused_attendsKeysBeforeStartPos is the seam prefillChunked depends on and the one a
// "minimal" test would most easily drop: with startPos > 0 the rows of THIS pass must attend the
// keys earlier passes wrote, not just the ones in their own chunk. A kernel that reset its key
// origin to the chunk would still pass every same-chunk comparison and would silently truncate
// every prompt longer than one chunk.
//
// The proof does not compare against attn_batched (which could share the same bug). It changes
// ONLY the cache contents BEFORE startPos and requires the output to move.
func TestAttnFused_attendsKeysBeforeStartPos(t *testing.T) {
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_CUDA_MODEL")
	if path == "" {
		path = modelPath("qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	mc, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	r, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatal("resident did not engage")
	}
	if r.bAttnFused128 == (Pipeline{}) {
		t.Skip("attn_fused pipelines not loaded (set GOINFER_CUDA_FAST_PREFILL=1)")
	}

	const (
		nH, nKV, hd = 4, 2, 128
		startPos    = 300
		M           = 64
		scale       = 0.125
	)
	qDim, kvDim := nH*hd, nKV*hd
	nKeys := startPos + M
	q := make([]float32, M*qDim)
	base := make([]float32, nKeys*kvDim)
	vbase := make([]float32, nKeys*kvDim)
	for i := range q {
		q[i] = float32(math.Sin(float64(i)*0.37)) * 0.5
	}
	for i := range base {
		base[i] = float32(math.Cos(float64(i) * 0.21))
		vbase[i] = float32(math.Sin(float64(i)*0.13)) * 0.7
	}
	// The perturbed copy differs ONLY in the prefix [0, startPos).
	pert := slices.Clone(vbase)
	for i := 0; i < startPos*kvDim; i++ {
		pert[i] += 1.5
	}

	run := func(v []float32) []float32 {
		var out []float32
		err := r.do(func() error {
			qb, kb, vb := r.tf(len(q)), r.tf(len(base)), r.tf(len(v))
			ob := r.tf(M * qDim)
			for b, src := range map[Buffer][]float32{qb: q, kb: base, vb: v} {
				if e := gpu.Upload(b, src); e != nil {
					return e
				}
			}
			pipe, shmem := r.attnFusedFor(hd)
			cfg := LaunchConfig{GridX: nH, GridY: (M + attnFusedBM - 1) / attnFusedBM, GridZ: 1,
				BlockX: attnFusedThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: shmem}
			if e := r.launch(pipe, cfg, Arg(qb), Arg(kb), Arg(vb), Arg(r.kvIdentityTab(t, nKeys)),
				gpu.ArgValue(int32(nH)), gpu.ArgValue(int32(nKV)), gpu.ArgValue(int32(hd)),
				gpu.ArgValue(int32(startPos)), gpu.ArgValue(float32(scale)),
				gpu.ArgValue(int32(0)), gpu.ArgValue(int32(M)), Arg(ob), ArgNull()); e != nil {
				return e
			}
			if e := r.stream.Sync(); e != nil {
				return e
			}
			out = make([]float32, M*qDim)
			return gpu.Download(ob, out)
		})
		if err != nil {
			t.Fatalf("launch: %v", err)
		}
		return out
	}

	a, b := run(vbase), run(pert)
	diff := 0
	for i := range a {
		if a[i] != b[i] {
			diff++
		}
	}
	if diff == 0 {
		t.Fatalf("changing V at positions [0, %d) changed NOTHING in the output: the kernel is not "+
			"attending keys before startPos, so every chunked prompt would be silently truncated", startPos)
	}
	t.Logf("prefix-sensitivity: %d/%d output elements moved when V[0:%d) changed ✓", diff, len(a), startPos)
}

// f16rne rounds a float32 through f16 precision with round-to-nearest-EVEN, which is what the
// device's __float2half_rn does. Deliberately NOT cuda/kernels.go's f32tof16: that one is
// round-half-up, on purpose, because it encodes the int4 GROUP SCALES that must stay bit-identical
// with metal/aikit/CPU (audit C-15). Using it here would model the wrong rounding.
func f16rne(x float32) float32 {
	b := math.Float32bits(x)
	sign := b & 0x80000000
	exp := int32((b>>23)&0xFF) - 127
	if exp > 15 {
		return math.Float32frombits(sign | 0x7F800000)
	}
	if exp < -24 {
		return math.Float32frombits(sign)
	}
	shift := uint(13)
	if exp < -14 {
		shift = uint(13 + (-14 - exp))
	}
	m := b & 0x7FFFFF
	if exp < -14 {
		m |= 0x800000
	}
	half := m >> shift
	rem := m & ((1 << shift) - 1)
	mid := uint32(1) << (shift - 1)
	if rem > mid || (rem == mid && half&1 == 1) {
		half++
	}
	if exp < -14 {
		v := float32(half) * float32(math.Pow(2, -24))
		if sign != 0 {
			v = -v
		}
		return v
	}
	out := sign | uint32(exp+127)<<23 | (half << shift)
	if half<<shift >= 0x800000 {
		out = sign | uint32(exp+1+127)<<23
	}
	return math.Float32frombits(out)
}

// TestAttnFused_vsF16Reference is THE logic gate for attn_fused, and the one assertion here that no amount
// of input conditioning can distort.
//
// TestAttnFused_vsExact compares two GPU kernels that use different operand precision, so a disagreement
// there cannot say which one is wrong (the trap the prefill gate describes at the
// model level: a fast path scored against an exact path that is itself a quantisation). This test scores
// attn_fused against EXACT f64 arithmetic on ITS OWN INPUTS, rounded to f16 as the kernel rounds them, so
// any error left is the kernel's logic (a mismapped mma fragment, a dropped seam, the wrong keys, a botched
// online rescale) and operand precision is factored out by construction.
//
// Small shapes on purpose: the reference is O(M · nH · nKeys · hd) in Go. Seam BREADTH is
// TestAttnFused_vsExact's job and DEPTH of correctness is this one's; neither substitutes for the other.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_CUDA_FAST_PREFILL=1 go test -tags 'cuda goinfer_testhooks' ./cuda/ -run TestAttnFused_vsF16Reference -v
func TestAttnFused_vsF16Reference(t *testing.T) {
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_CUDA_MODEL")
	if path == "" {
		path = modelPath("qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	mc, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	r, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatal("resident did not engage")
	}
	if r.bAttnFused64 == (Pipeline{}) || r.bAttnFused96 == (Pipeline{}) || r.bAttnFused128 == (Pipeline{}) {
		t.Skip("attn_fused pipelines not loaded (set GOINFER_CUDA_FAST_PREFILL=1)")
	}

	cases := []struct {
		name        string
		nH, nKV, hd int
		M, startPos int
		window      int32
		sinks       bool
	}{
		{"hd64/mha/1tile", 4, 4, 64, 64, 0, 0, false},
		{"hd64/gqa/multitile", 8, 2, 64, 40, 200, 0, false},
		{"hd128/mha/multitile", 4, 4, 128, 40, 200, 0, false},
		{"hd128/gqa/window", 8, 2, 128, 40, 200, 96, false},
		{"hd128/gqa/sinks", 8, 2, 128, 40, 200, 0, true},
		{"hd64/window+sinks", 4, 2, 64, 70, 150, 96, true},
	}
	const scale = 0.125
	// R5 phase 1 (attn-fused-tile-PREREGISTERED.md): every arm is held to the same logic bar. arm 0 is the shipped 64x64;
	// 1 = 32x64 and 2 = 32x32 (query rows x keys per tile). The reference walks the ARM'S tiles, as it must (see below).
	arms := []struct {
		name   string
		bm, bn int
	}{{"64x64", 64, 64}, {"32x64", 32, 64}, {"32x32", 32, 32}, {"128x64", 128, 64}}
	for ai, arm := range arms {
		bmT, bnT := arm.bm, arm.bn
		for _, c := range cases {
			t.Run(arm.name+"/"+c.name, func(t *testing.T) {
				qDim, kvDim := c.nH*c.hd, c.nKV*c.hd
				nKeys := c.startPos + c.M
				q := make([]float32, c.M*qDim)
				kc := make([]float32, nKeys*kvDim)
				vc := make([]float32, nKeys*kvDim)
				for i := range q {
					q[i] = float32(math.Sin(float64(i)*0.37)) * 0.5
				}
				for i := range kc {
					kc[i] = float32(math.Cos(float64(i) * 0.21))
					vc[i] = float32(math.Sin(float64(i)*0.13)) * 0.7
				}
				var sinkVals []float32
				if c.sinks {
					sinkVals = make([]float32, c.nH)
					for i := range sinkVals {
						sinkVals[i] = float32(math.Cos(float64(i)*1.7)) * 2
					}
				}

				// Reference: exact f64 over f16-rounded operands, ROUNDED AND SEQUENCED THE WAY THE KERNEL DOES IT. A
				// one-pass softmax over the global max equals the online form mathematically but not numerically: the
				// kernel rounds each tile's PROVISIONAL weights exp(s - m_running) to f16 and then rescales the f32
				// accumulator by exp(m_old - m_new), so the rounding happens at a different scale. A global-max reference
				// makes multi-tile cases read like a rescale defect that is really the reference not modelling the
				// algorithm; so this walks the same BN-key tiles in the same order and carries the same running state.
				ref := make([]float64, c.M*qDim)
				for m := 0; m < c.M; m++ {
					nk := c.startPos + m + 1
					win := 0
					if c.window > 0 && nk > int(c.window) {
						win = nk - int(c.window)
					}
					for h := 0; h < c.nH; h++ {
						kvh := h / (c.nH / c.nKV)
						// Block-uniform tile bounds, exactly as the kernel computes them.
						qTile := (m / bmT) * bmT
						lastRow := min(qTile+bmT-1, c.M-1)
						blockMax := c.startPos + lastRow + 1
						blockMinWin := 0
						if c.window > 0 {
							if fk := c.startPos + qTile + 1; fk > int(c.window) {
								blockMinWin = fk - int(c.window)
							}
						}
						mRun := math.Inf(-1)
						lRun := 0.0
						if c.sinks {
							mRun, lRun = float64(sinkVals[h]), 1.0
						}
						acc := make([]float64, c.hd)
						for s0 := blockMinWin; s0 < blockMax; s0 += bnT {
							nkTile := min(blockMax-s0, bnT)
							tileMax := math.Inf(-1)
							sc := make([]float64, nkTile)
							ok := make([]bool, nkTile)
							for j := range nkTile {
								key := s0 + j
								if key < win || key >= nk {
									continue
								}
								var dot float64
								for d := 0; d < c.hd; d++ {
									dot += float64(f16rne(q[m*qDim+h*c.hd+d])) * float64(f16rne(kc[key*kvDim+kvh*c.hd+d]))
								}
								sc[j] = dot * scale
								ok[j] = true
								tileMax = math.Max(tileMax, sc[j])
							}
							mNew := math.Max(mRun, tileMax)
							alpha := math.Exp(mRun - mNew)
							if math.IsInf(mRun, -1) && math.IsInf(mNew, -1) {
								alpha = 1
							}
							live := !math.IsInf(mNew, -1)
							var sum float64
							for j := range nkTile {
								if ok[j] && live {
									sc[j] = math.Exp(sc[j] - mNew)
									sum += sc[j]
								} else {
									sc[j] = 0
								}
							}
							for d := 0; d < c.hd; d++ {
								acc[d] *= alpha
							}
							for j := range nkTile {
								if sc[j] == 0 {
									continue
								}
								pj := float64(f16rne(float32(sc[j])))
								for d := 0; d < c.hd; d++ {
									acc[d] += pj * float64(f16rne(vc[(s0+j)*kvDim+kvh*c.hd+d]))
								}
							}
							lRun = alpha*lRun + sum
							mRun = mNew
						}
						for d := 0; d < c.hd; d++ {
							ref[m*qDim+h*c.hd+d] = acc[d] / lRun
						}
					}
				}

				var fused []float32
				err := r.do(func() error {
					qb, kb, vb := r.tf(len(q)), r.tf(len(kc)), r.tf(len(vc))
					ob := r.tf(c.M * qDim)
					sinkArg := ArgNull()
					if c.sinks {
						sb := r.tf(len(sinkVals))
						if e := gpu.Upload(sb, sinkVals); e != nil {
							return e
						}
						sinkArg = Arg(sb)
					}
					for b, src := range map[Buffer][]float32{qb: q, kb: kc, vb: vc} {
						if e := gpu.Upload(b, src); e != nil {
							return e
						}
					}
					pipe, shmem := r.attnFusedFor(c.hd)
					cfg := LaunchConfig{GridX: uint32(c.nH), GridY: uint32((c.M + attnFusedBM - 1) / attnFusedBM),
						GridZ: 1, BlockX: attnFusedThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: shmem}
					if ai != 0 {
						pipe = tilePipeline(r, ai, c.hd)
						cfg.GridY, cfg.BlockX = uint32((c.M+bmT-1)/bmT), uint32(bmT/16*32)
						cfg.SharedMemBytes = uint32(2 * (bnT*(c.hd+attnFusedKPAD) + c.hd*(bnT+attnFusedKPAD)))
					}
					if e := r.launch(pipe, cfg, Arg(qb), Arg(kb), Arg(vb), Arg(r.kvIdentityTab(t, nKeys)),
						gpu.ArgValue(int32(c.nH)), gpu.ArgValue(int32(c.nKV)), gpu.ArgValue(int32(c.hd)),
						gpu.ArgValue(int32(c.startPos)), gpu.ArgValue(float32(scale)),
						gpu.ArgValue(c.window), gpu.ArgValue(int32(c.M)), Arg(ob), sinkArg); e != nil {
						return e
					}
					if e := r.stream.Sync(); e != nil {
						return e
					}
					fused = make([]float32, c.M*qDim)
					return gpu.Download(ob, fused)
				})
				if err != nil {
					t.Fatalf("launch: %v", err)
				}

				worst, worstAt := 1.0, ""
				for m := 0; m < c.M; m++ {
					for h := 0; h < c.nH; h++ {
						off := m*qDim + h*c.hd
						var dot, na, nb float64
						for d := 0; d < c.hd; d++ {
							x, y := float64(fused[off+d]), ref[off+d]
							dot += x * y
							na += x * x
							nb += y * y
						}
						if na == 0 || nb == 0 {
							continue
						}
						if cos := dot / (math.Sqrt(na) * math.Sqrt(nb)); cos < worst {
							worst, worstAt = cos, fmt.Sprintf("m=%d h=%d", m, h)
						}
					}
				}
				t.Logf("%s: worst per-row cosine vs f16-input f64 reference = %.8f (%s)", c.name, worst, worstAt)
				// The kernel reproduces its own inputs' arithmetic; anything below this is LOGIC.
				if worst < 0.99999 {
					t.Errorf("%s: worst cosine %.8f at %s vs the f16-input reference — this is a kernel "+
						"logic defect, not operand precision, because the reference uses the same f16 "+
						"operands the kernel does", c.name, worst, worstAt)
				}
			})
		}
	}
}

// tilePipeline returns the R5 phase-1 arm's pipeline (1 = 32x64, 2 = 32x32) for a head dim; the zero Pipeline if not loaded.
func tilePipeline(r *cudaResident, arm, hd int) Pipeline {
	switch {
	case arm == 1 && hd == 64:
		return r.bAttnBM32x64hd64
	case arm == 1 && hd == 128:
		return r.bAttnBM32x64hd128
	case arm == 3 && hd == 64:
		return r.bAttnBM128hd64
	case arm == 3 && hd == 128:
		return r.bAttnBM128hd128
	case arm == 2 && hd == 64:
		return r.bAttnBM32x32hd64
	case arm == 2 && hd == 128:
		return r.bAttnBM32x32hd128
	}
	return Pipeline{}
}
