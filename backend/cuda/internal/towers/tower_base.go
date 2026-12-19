//go:build cuda

package towers

import (
	"fmt"
	"runtime"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// The CUDA vision-tower base (// docs/measurements/multimodal-support-2026-10/s4-gate0-cuda-towers.md): aikit's gpu.ViT (f32 GEMMs with bias and
// bias+residual epilogues, LayerNorm, RMSNorm, GELU, scaled attention, a NeoX RoPE) plus the six kernels of
// tower_base.cu, behind one executor goroutine that owns the device (CUDA contexts are thread-affine, as in
// vision_encoder.go) and a launch helper that latches the first error. It is the counterpart of Metal's eg2Ops, not a
// port: CUDA kernels take their scalars as launch arguments, and attention is aikit's own kernel (np <= 12288 by its
// shared-memory row).
//
// Every method except new/close/do must run inside do(), which turns a failed allocation (a panic inside the executor,
// gpu.NewBufferLenOf's contract) into an error, so a tower's factory and Hidden return errors and serve can name the CPU
// fallback.

type towerOps struct {
	dev *Device
	q   Queue
	vit gpu.ViT

	posAdd, clamp, clampCopy, ropeAxial, ropeHalf, mul, scale Pipeline

	gemmWide Pipeline // gemm_f32_wide.cu's: the f32 projections in tiles of gemmWideTile, where gemmWideTakes says so
	sms      int      // the device's multiprocessors, 0 when it does not say
	gemmHalf Pipeline // gemm_f16_tc80.cu's, when loadHalf found a build the device runs: the projections whose weights are f16
	attnHalf Pipeline // the same module's attention at head dim 64, taken once half is set
	rowsHalf Pipeline // the same module's one-row projection over f16 weights, for the Whisper decoder
	half     bool
	halfBuf  []uint16 // putHalf's

	zeroBias Buffer // zeros, as long as the widest bias-free projection: lets gemm run the register-blocked bias kernel at any M

	scratch []Buffer         // per-call buffers, released by releaseScratch
	err     error            // the first launch error of the current call
	prof    *towerProf       // the per-class profile; nil in production (tower_prof.go)
	ownAttn map[int]Pipeline // the tower's own fused attention by head dim (64, 72, 80); a head dim not in it takes aikit's kernel

	reqCh chan func() error
	ackCh chan error
}

// newTowerOps creates the device and loads the kernels on a pinned executor goroutine. maxN is the widest output of any projection run without a bias.
func newTowerOps(maxN int, ptx PTX) (t *towerOps, err error) {
	t = &towerOps{reqCh: make(chan func() error), ackCh: make(chan error)}
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		for j := range t.reqCh {
			t.ackCh <- runJob(j)
		}
	}()
	err = t.do(func() error {
		var e error
		if t.dev, e = gpu.CreateSystemDefaultDevice(); e != nil {
			return e
		}
		t.q = t.dev.NewCommandQueue()
		if t.vit, e = t.dev.NewViT(); e != nil {
			return fmt.Errorf("cuda tower: aikit's ViT kernels: %w", e)
		}
		lib, e := t.dev.CompileLibrary(ptx.TowerBase)
		if e != nil {
			return fmt.Errorf("cuda tower: compile tower_base: %w", e)
		}
		for _, b := range []struct {
			name string
			dst  *Pipeline
		}{{"tower_pos_add", &t.posAdd}, {"tower_clamp", &t.clamp}, {"tower_clamp_copy", &t.clampCopy},
			{"tower_rope_axial", &t.ropeAxial}, {"tower_rope_half", &t.ropeHalf}, {"tower_mul", &t.mul}, {"tower_scale", &t.scale}} {
			if *b.dst, e = t.dev.NewComputePipeline(lib, b.name); e != nil {
				return fmt.Errorf("cuda tower: pipeline %s: %w", b.name, e)
			}
		}
		wide, e := t.dev.CompileLibrary(ptx.GemmF32Wide)
		if e != nil {
			return fmt.Errorf("cuda tower: compile gemm_f32_wide: %w", e)
		}
		if t.gemmWide, e = t.dev.NewComputePipeline(wide, "gemm_f32_wide"); e != nil {
			return fmt.Errorf("cuda tower: pipeline gemm_f32_wide: %w", e)
		}
		t.sms = t.dev.SMCount()
		t.ownAttn = map[int]Pipeline{}
		for _, hd := range []int{64, 72, 80} {
			p, e := t.dev.NewComputePipeline(lib, fmt.Sprintf("tower_attn_hd%d", hd))
			if e != nil {
				return fmt.Errorf("cuda tower: pipeline tower_attn_hd%d: %w", hd, e)
			}
			t.ownAttn[hd] = p
		}
		t.zeroBias = gpu.NewBufferOfOn(t.dev, mem.LineCompanion, make([]float32, max(maxN, 1)))
		return nil
	})
	if err != nil {
		t.close()
		return nil, err
	}
	return t, nil
}

// do runs j on the executor goroutine; a panic inside it (an allocation failure) comes back as an error.
func (t *towerOps) do(j func() error) error {
	if t.reqCh == nil {
		return fmt.Errorf("cuda: tower is closed")
	}
	t.reqCh <- j
	return ackJob(<-t.ackCh)
}

// close releases everything the device holds and stops the executor. Safe to call once.
func (t *towerOps) close() {
	if t.reqCh == nil {
		return
	}
	_ = t.do(func() error {
		if t.dev != nil {
			t.releaseScratch()
			t.dev.ReleaseObjects()
		}
		return nil
	})
	close(t.reqCh)
	t.reqCh = nil
}

// up uploads a float32 slice as a persistent buffer (weights, tables).
func (t *towerOps) up(x []float32) Buffer {
	if len(x) == 0 {
		return Buffer{}
	}
	return gpu.NewBufferOfOn(t.dev, mem.LineCompanion, x)
}

// halfChunk is how many values putHalf converts at a time.
const halfChunk = 1 << 20

// upHalf uploads weights as f16, a persistent buffer.
func (t *towerOps) upHalf(x []float32) Buffer {
	b := gpu.NewBufferLenOfOn[uint16](t.dev, mem.LineCompanion, len(x))
	if err := t.putHalf(b, x); err != nil {
		panic(fmt.Sprintf("cuda tower: f16 weight upload: %v", err))
	}
	return b
}

// putHalf fills dst with x as f16, a chunk at a time through one host buffer, so a load makes no second host copy of the weights.
func (t *towerOps) putHalf(dst Buffer, x []float32) error {
	if t.halfBuf == nil {
		t.halfBuf = make([]uint16, halfChunk)
	}
	for at := 0; at < len(x); at += halfChunk {
		c := x[at:min(at+halfChunk, len(x))]
		linalg.F32ToF16Slice(t.halfBuf[:len(c)], c)
		if err := gpu.Upload(dst.At(at*2), t.halfBuf[:len(c)]); err != nil {
			return err
		}
	}
	return nil
}

// af allocates a float32 scratch buffer of n elements, released by releaseScratch.
func (t *towerOps) af(n int) Buffer {
	b := gpu.NewBufferLenOfOn[float32](t.dev, mem.LineCompanion, max(n, 1))
	t.scratch = append(t.scratch, b)
	return b
}

// ai allocates an int32 scratch buffer.
func (t *towerOps) ai(n int) Buffer {
	b := gpu.NewBufferLenOfOn[int32](t.dev, mem.LineCompanion, max(n, 1))
	t.scratch = append(t.scratch, b)
	return b
}

func (t *towerOps) releaseScratch() {
	for _, b := range t.scratch {
		t.dev.ReleaseBuf(b)
	}
	t.scratch = t.scratch[:0]
}

// launch enqueues one kernel and latches the first error.
func (t *towerOps) launch(p Pipeline, cfg LaunchConfig, args ...KernelArg) {
	if t.err != nil {
		return
	}
	t.err = t.q.Launch(p, cfg, args...)
}

// finish waits for the queue and returns the call's first error, clearing it.
func (t *towerOps) finish() error {
	t.profFlush()
	if t.err == nil {
		t.err = t.q.Sync()
	}
	err := t.err
	t.err = nil
	return err
}

var i32 = gpu.ArgValue[int32]
var f32v = gpu.ArgValue[float32]
var i64 = gpu.ArgValue[int64]

// gemmWideTile is the side of gemm_f32_wide's output tile (GW_T in gemm_f32_wide.cu).
const gemmWideTile = 128

// gemmWideTakes reports whether the wide kernel takes a projection on a device of sms multiprocessors: K a multiple of its step; M and N rounding up to no
// more than they do at the narrow kernels' tile, so a short side computes no more padding than it did; and more tiles than half the multiprocessors. With
// fewer, the idle ones cost more than the shared reads save. An unknown sms (0) takes the narrow kernels.
func gemmWideTakes(M, N, K, sms int) bool {
	tiles := func(n, side int) int { return (n + side - 1) / side }
	const ratio = gemmWideTile / gpu.RegBlock
	tm, tn := tiles(M, gemmWideTile), tiles(N, gemmWideTile)
	return K%gpu.RegK == 0 && tm*ratio == tiles(M, gpu.RegBlock) && tn*ratio == tiles(N, gpu.RegBlock) && sms > 0 && 2*tm*tn > sms
}

// gemmWideTo is out[M,N] = a[M,K] · w[N,K]ᵀ + bias[N], added to out instead with add set, bit for bit the narrow kernels' result. K is a multiple of gpu.RegK.
func (t *towerOps) gemmWideTo(a, w, bias, out Buffer, M, N, K int, add bool) {
	acc := int32(0)
	if add {
		acc = 1
	}
	cfg := LaunchConfig{GridX: uint32((N + gemmWideTile - 1) / gemmWideTile), GridY: uint32((M + gemmWideTile - 1) / gemmWideTile), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
	t.launch(t.gemmWide, cfg, Arg(a), Arg(w), Arg(bias), Arg(out), i32(int32(M)), i32(int32(N)), i32(int32(K)), i32(acc))
}

// gemm is out[M,N] = a[M,K] · w[N,K]ᵀ. With K a multiple of 16 it runs the bias kernel with a zero bias, which takes any M and N at the register-blocked
// speed; otherwise aikit's plan (the register kernel when M and N are multiples of 64, else the tiled one).
func (t *towerOps) gemm(a, w, out Buffer, M, N, K int) {
	t.cls(clsGEMM)
	t.profGEMM(M, N, K)
	if K%16 == 0 && N <= t.zeroBias.Len() {
		if gemmWideTakes(M, N, K, t.sms) {
			t.gemmWideTo(a, w, t.zeroBias, out, M, N, K, false)
			return
		}
		p, cfg := t.vit.GEMMF32BiasPlan(M, N, K)
		t.launch(p, cfg, Arg(a), Arg(w), Arg(t.zeroBias), Arg(out), i32(int32(M)), i32(int32(N)), i32(int32(K)))
		return
	}
	p, cfg := t.vit.GEMMF32Plan(M, N, K)
	t.launch(p, cfg, Arg(a), Arg(w), Arg(out), i32(int32(M)), i32(int32(N)), i32(int32(K)))
}

// gemmBias is out[M,N] = a[M,K] · w[N,K]ᵀ + bias[N]. A K that is not a multiple of 16 (real GLM-OCR's patch embed, K = 1176) takes the tiled GEMM plus add_bias.
func (t *towerOps) gemmBias(a, w, bias, out Buffer, M, N, K int) {
	t.cls(clsGEMM)
	t.profGEMM(M, N, K)
	if gemmWideTakes(M, N, K, t.sms) {
		t.gemmWideTo(a, w, bias, out, M, N, K, false)
		return
	}
	if K%16 == 0 {
		p, cfg := t.vit.GEMMF32BiasPlan(M, N, K)
		t.launch(p, cfg, Arg(a), Arg(w), Arg(bias), Arg(out), i32(int32(M)), i32(int32(N)), i32(int32(K)))
		return
	}
	p, cfg := t.vit.GEMMF32Plan(M, N, K)
	t.launch(p, cfg, Arg(a), Arg(w), Arg(out), i32(int32(M)), i32(int32(N)), i32(int32(K)))
	t.launch(t.vit.AddBias, gpu.Grid1D(M*N, 256), Arg(out), Arg(bias), i32(int32(M)), i32(int32(N)))
}

// gemmBiasAdd is resid[M,N] += a[M,K] · w[N,K]ᵀ + bias[N]. A K that is not a multiple of 16 goes through tmp[M*N] and add_vec.
func (t *towerOps) gemmBiasAdd(a, w, bias, resid, tmp Buffer, M, N, K int) {
	t.cls(clsGEMM)
	t.profGEMM(M, N, K)
	if gemmWideTakes(M, N, K, t.sms) {
		t.gemmWideTo(a, w, bias, resid, M, N, K, true)
		return
	}
	if K%16 == 0 {
		p, cfg := t.vit.GEMMF32BiasAddPlan(M, N, K)
		t.launch(p, cfg, Arg(a), Arg(w), Arg(bias), Arg(resid), i32(int32(M)), i32(int32(N)), i32(int32(K)))
		return
	}
	t.gemmBias(a, w, bias, tmp, M, N, K)
	t.addVec(resid, tmp, M*N)
}

// loadHalf binds the f16 kernels for weights f16 holds exactly and reports whether this device runs them: the compute_80 build, which an older device's JIT
// refuses, else the compute_75 one. The older device takes it only for a checkpoint stored as F16 (stored): another whose values happen to fit, as
// whisper-small's and Voxtral's do, stays f32 there until its transcripts are gated (docs/measurements/is-p53-whisper-f16-cc75-2026-12/).
func (t *towerOps) loadHalf(ptx PTX, stored bool) bool {
	t.half = t.bindHalf(ptx.GemmF16TC80) || stored && t.bindHalf(ptx.GemmF16SM75)
	return t.half
}

func (t *towerOps) bindHalf(mod []byte) bool {
	if len(mod) == 0 {
		return false
	}
	lib, err := t.dev.CompileLibrary(mod)
	if err != nil {
		return false
	}
	if t.gemmHalf, err = t.dev.NewComputePipeline(lib, "gemm_f16f32_tc80"); err != nil {
		return false
	}
	if t.rowsHalf, err = t.dev.NewComputePipeline(lib, "linear_f16_rows"); err != nil {
		return false
	}
	t.attnHalf, err = t.dev.NewComputePipeline(lib, "attn_f16_hd64_tc80")
	return err == nil
}

// gemmHalfTo is out[M,N] = a[M,K] · w[N,K]ᵀ + bias[N] over f16 weights, each activation rounded to f16 and every product accumulated in f32; with add set it
// adds to out instead. A zero bias Buffer is no bias.
func (t *towerOps) gemmHalfTo(a, w, bias, out Buffer, M, N, K int, add bool) {
	t.cls(clsGEMM)
	t.profGEMM(M, N, K)
	b, acc := ArgNull(), int32(0)
	if bias != (Buffer{}) {
		b = Arg(bias)
	}
	if add {
		acc = 1
	}
	cfg := LaunchConfig{GridX: uint32((N + 127) / 128), GridY: uint32((M + 127) / 128), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
	t.launch(t.gemmHalf, cfg, Arg(w), Arg(a), b, i32(int32(N)), i32(int32(K)), i32(int32(M)), Arg(out), i32(acc))
}

// rms is out = rmsnorm(x) * w over rows of dim (in place when out is x), eps as given.
func (t *towerOps) rms(x, w, out Buffer, rows, dim int, eps float32) {
	t.cls(clsNorm)
	t.launch(t.vit.RMSNorm, gpu.RowGrid(rows), Arg(x), Arg(w), Arg(out), i32(int32(rows)), i32(int32(dim)), f32v(eps))
}

// layerNorm is out = layernorm(x) * w + b over rows of dim.
func (t *towerOps) layerNorm(x, w, b, out Buffer, rows, dim int, eps float32) {
	t.cls(clsNorm)
	t.launch(t.vit.LayerNorm, gpu.RowGrid(rows), Arg(x), Arg(w), Arg(b), Arg(out), i32(int32(rows)), i32(int32(dim)), f32v(eps))
}

func (t *towerOps) addVec(x, y Buffer, n int) {
	t.cls(clsElem)
	t.launch(t.vit.AddVec, gpu.Grid1D(n, 256), Arg(x), Arg(y), i32(int32(n)))
}

func (t *towerOps) geluTanh(x Buffer, n int) {
	t.cls(clsElem)
	t.launch(t.vit.GELUTanh, gpu.Grid1D(n, 256), Arg(x), i32(int32(n)))
}

// mul is x *= u, elementwise.
func (t *towerOps) mulVec(x, u Buffer, n int) {
	t.cls(clsElem)
	t.launch(t.mul, gpu.Grid1D(n, 256), Arg(x), Arg(u), i64(int64(n)))
}

// scaleVec is x *= s.
func (t *towerOps) scaleVec(x Buffer, n int, s float32) {
	t.cls(clsElem)
	t.launch(t.scale, gpu.Grid1D(n, 256), Arg(x), i64(int64(n)), f32v(s))
}

// clampInPlace clamps x[:n] to [lo, hi]; clampCopy writes the clamped x into out.
func (t *towerOps) clampInPlace(x Buffer, n int, lo, hi float32) {
	t.cls(clsElem)
	t.launch(t.clamp, gpu.Grid1D(n, 256), Arg(x), i64(int64(n)), f32v(lo), f32v(hi))
}

func (t *towerOps) clampCopyTo(x, out Buffer, n int, lo, hi float32) {
	t.cls(clsElem)
	t.launch(t.clampCopy, gpu.Grid1D(n, 256), Arg(x), Arg(out), i64(int64(n)), f32v(lo), f32v(hi))
}

// posAddTo is x[i, d] += X[pos[i].x, d] + Y[pos[i].y, d] over rows of width H (pos is [rows, 2] int32).
func (t *towerOps) posAddTo(x, X, Y, pos Buffer, rows, H int) {
	t.cls(clsElem)
	n := rows * H
	t.launch(t.posAdd, gpu.Grid1D(n, 256), Arg(x), Arg(X), Arg(Y), Arg(pos), i32(int32(H)), i64(int64(n)))
}

// ropeAxialTo is Gemma 4's axial 2-D RoPE in place over x [T, heads, hd] from cos/sin [T, hd].
func (t *towerOps) ropeAxialTo(x, cs, sn Buffer, T, heads, hd int) {
	t.cls(clsElem)
	n := T * heads * hd / 2
	t.launch(t.ropeAxial, gpu.Grid1D(n, 256), Arg(x), Arg(cs), Arg(sn), i32(int32(heads)), i32(int32(hd)), i64(int64(n)))
}

// ropeHalfTo is the NeoX rotate-half RoPE in place over x [T, heads, hd] from cos/sin [T, hd] (Qwen3.5 and GLM-OCR's tables).
func (t *towerOps) ropeHalfTo(x, cs, sn Buffer, T, heads, hd int) {
	t.cls(clsElem)
	n := T * heads * hd / 2
	t.launch(t.ropeHalf, gpu.Grid1D(n, 256), Arg(x), Arg(cs), Arg(sn), i32(int32(heads)), i32(int32(hd)), i64(int64(n)))
}

// attention is aikit's bidirectional multi-head self-attention over np patches, q/k/v/out all [np, nH*hd] with the heads in place, at the given scale. The
// untiled kernel keeps a score row in shared memory (np*4 bytes, np <= 12288 at 48 KB) and the tiled one (from np 3072, hd <= 128) does not; an image neither can
// take is refused by name, not truncated.
func (t *towerOps) attention(q, k, v, out Buffer, np, nH, hd int, scale float32) error {
	t.cls(clsAttn)
	t.profAttn(np, nH, hd)
	if t.half && hd == 64 && !towerAttnAikit {
		cfg := LaunchConfig{GridX: uint32((np + 63) / 64), GridY: uint32(nH), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1}
		t.launch(t.attnHalf, cfg, Arg(q), Arg(k), Arg(v), Arg(out), i32(int32(np)), i32(int32(nH)), f32v(scale*1.4426950408889634), i32(int32(towerAttnDefect)))
		return nil
	}
	if p, ok := t.ownAttn[hd]; ok && !towerAttnAikit {
		// The tower's own fused float32 kernel (tower_base.cu). No score row in shared memory, so no np ceiling; 64 queries per block, one block per head.
		cfg := LaunchConfig{GridX: uint32((np + 63) / 64), GridY: uint32(nH), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
		t.launch(p, cfg, Arg(q), Arg(k), Arg(v), Arg(out), i32(int32(np)), i32(int32(nH)), f32v(scale*1.4426950408889634), i32(int32(towerAttnDefect)))
		return nil
	}
	p, cfg := t.vit.AttentionPlan(np, nH, hd)
	if p != t.vit.AttentionTiled && np > 12288 {
		// the untiled kernel keeps a score row in shared memory; the query-tiled online-softmax kernel (taken from np 3072 when the head dim allows) does not
		return fmt.Errorf("cuda tower: %d patches exceed the attention kernel's shared-memory row (12288) and the head dim %d has no tiled kernel", np, hd)
	}
	t.launch(p, cfg, Arg(q), Arg(k), Arg(v), Arg(out), i32(int32(np)), i32(int32(nH)), i32(int32(hd)), f32v(scale))
	return nil
}

// towerAttnAikit routes the towers back to aikit's attention kernel (the A/B arm of the whole-tower comparison and the
// fallback's own test); towerAttnDefect plants the fused kernel's defects for its tests (1: no rescale when the running
// max moves; 2: the key mask one past the segment). Both are zero in production.
var (
	towerAttnAikit  bool
	towerAttnDefect int
)
