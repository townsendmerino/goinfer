//go:build cuda

package cuda

import (
	"fmt"
	"slices"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/nativetab"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// Native low-bit GGUF blocks: under decoder.Options.NativeExperts (Inkling 2 MoE experts) or decoder.Options.NativeDense
// (dense attention and MLP projections), CUDA uploads the file's raw blocks and executes native_moe.cu's kernels over f32
// activations with each weight's output scale.

// nativeKernelSet is the native_moe module's pipelines and the lookup-table blob they read.
type nativeKernelSet struct {
	fn    map[linalg.Kind][4]Pipeline // MoE: [_moe, _moe_wacc, _moe_batch, _moe_rows]
	dense map[linalg.Kind][3]Pipeline // dense: [_f32, _f32_resid, _f32_bias]
	tabs  Buffer
}

// planNativeStack plans an expert stack whose members are native GGUF blocks: members per expert in order (gate then up, or the
// down alone), every member one kind over the same columns, each expert's members carrying one output scale. It returns ok false
// when ws[0] is not native, so the caller plans the stack as before.
func planNativeStack(ws []*linalg.WeightMat, nE int) (h hostW, ok bool, err error) {
	kind, _, _, native := ws[0].GGML()
	if !native {
		return hostW{}, false, nil
	}
	if _, has := nativetab.Kernels[kind]; !has {
		return hostW{}, true, fmt.Errorf("cuda: no native kernel for %s experts", kind)
	}
	if nE <= 0 || len(ws)%nE != 0 {
		return hostW{}, true, fmt.Errorf("cuda: a native stack of %d members over %d experts", len(ws), nE)
	}
	per := len(ws) / nE
	h = hostW{kind: string(kind), native: true, K: ws[0].Cols(), srcs: ws, outScale: make([]float32, nE)}
	var expertBytes int
	for i, w := range ws {
		k, raw, s, ok := w.GGML()
		if !ok || k != kind || w.Cols() != h.K {
			return hostW{}, true, fmt.Errorf("cuda: native stack member %d is %s over %d columns, not %s over %d", i, w.Kind(), w.Cols(), kind, h.K)
		}
		e := i / per
		if i%per == 0 {
			h.outScale[e] = s
		} else if s != h.outScale[e] {
			return hostW{}, true, fmt.Errorf("cuda: expert %d's members carry output scales %v and %v", e, h.outScale[e], s)
		}
		if i < per {
			expertBytes += len(raw)
		}
		h.N += w.Rows()
		h.nWpk += len(raw) / 4
	}
	if expertBytes%4 != 0 || h.nWpk*4 != expertBytes*nE {
		return hostW{}, true, fmt.Errorf("cuda: native %s experts of %d bytes do not stack in words", kind, expertBytes)
	}
	return h, true, nil
}

// nativePerExpertWords is one expert's share of a native stack in uint32 words; a native stack has no group scales.
func nativePerExpertWords(h hostW, nE int) int { return h.nWpk / nE }

// upNativeExperts uploads a planned native stack: slot-cached under C' (its slots filled from the mapping), else whole on the
// device. Either way the per-expert output scales are one device table, indexed by expert id.
func (r *cudaResident) upNativeExperts(h hostW) cudaWQ {
	w := cudaWQ{kind: h.kind, native: true, N: h.N, K: h.K, perExpertW: nativePerExpertWords(h, r.nE)}
	w.outScale = r.up32(h.outScale)
	if r.nat == nil {
		r.recordUpload(r.loadNativeKernels())
	}
	per := len(h.srcs) / r.nE
	src := make([]*gpu.MappedHostBuffer, len(h.srcs))
	for i, m := range h.srcs {
		_, raw, _, _ := m.GGML()
		src[i] = gpu.NewPageableHostSource(raw, nil)
	}
	if r.cacheExperts {
		w.giw = &giwStack{w: src, per: per}
		return w // slots are allocated by allocSlots, after the core and KV
	}
	w.W = r.au32(h.nWpk)
	batch := make([]gpu.HostCopy, 0, len(src))
	at := 0
	for _, s := range src {
		batch = append(batch, gpu.HostCopy{Dst: w.W.At(at), Src: s.Bytes()})
		at += len(s.Bytes())
	}
	r.recordUpload(gpu.UploadBatch(batch))
	return w
}

// loadNativeKernels compiles native_moe.ptx, binds MoE and dense entries of every native kind, and uploads the table blob.
func (r *cudaResident) loadNativeKernels() error {
	defer r.onLine(mem.LineScratch)()
	blob, err := nativetab.Blob()
	if err != nil {
		return fmt.Errorf("cuda: native tables: %w", err)
	}
	mod, err := r.dev.CompileLibrary(nativeMoEPTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT native_moe.ptx: %w", err)
	}
	ns := &nativeKernelSet{
		fn:    map[linalg.Kind][4]Pipeline{},
		dense: map[linalg.Kind][3]Pipeline{},
	}
	for kind, k := range nativetab.Kernels {
		var p [4]Pipeline
		for i, suffix := range []string{"_moe", "_moe_wacc", "_moe_batch", "_moe_rows"} {
			if p[i], err = r.dev.NewComputePipeline(mod, "gemv_"+k.Stem+suffix); err != nil {
				return fmt.Errorf("cuda: native kernel gemv_%s%s: %w", k.Stem, suffix, err)
			}
		}
		ns.fn[kind] = p
		var dp [3]Pipeline
		for i, suffix := range []string{"_f32", "_f32_resid", "_f32_bias"} {
			if dp[i], err = r.dev.NewComputePipeline(mod, "gemv_"+k.Stem+suffix); err != nil {
				return fmt.Errorf("cuda: native dense kernel gemv_%s%s: %w", k.Stem, suffix, err)
			}
		}
		ns.dense[kind] = dp
	}
	words := make([]uint32, (len(blob)+3)/4)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), len(words)*4), blob)
	ns.tabs = r.upu32(words)
	r.nat = ns
	return nil
}

// launchNativeDense runs one dense native low-bit GEMV over f32 activation a: dst = outScale·(W·a) [+ bias] or dst += outScale·(W·a).
func (r *cudaResident) launchNativeDense(wt cudaWQ, a Buffer, hasBias bool, bias Buffer, dst Buffer, accum int32) error {
	kind := linalg.Kind(wt.kind)
	k := nativetab.Kernels[kind]
	cfg := LaunchConfig{
		GridX: uint32((wt.N + nativeRowsPerBlock - 1) / nativeRowsPerBlock), GridY: 1, GridZ: 1,
		BlockX: nativeThreads, BlockY: 1, BlockZ: 1,
		SharedMemBytes: uint32(k.SharedBytes),
	}
	if hasBias && accum != 0 {
		if e := r.launch(r.nat.dense[kind][2], cfg, Arg(wt.W), Arg(a), Arg(r.nat.tabs), Arg(r.oO), Arg(bias),
			gpu.ArgValue(int32(wt.K)), gpu.ArgValue(int32(wt.N)), gpu.ArgValue(wt.outScaleScalar)); e != nil {
			return e
		}
		return r.launch(r.fRes, g1cfg(wt.N, 256), Arg(dst), Arg(r.oO), gpu.ArgValue(int32(wt.N)))
	}
	if hasBias {
		return r.launch(r.nat.dense[kind][2], cfg, Arg(wt.W), Arg(a), Arg(r.nat.tabs), Arg(dst), Arg(bias),
			gpu.ArgValue(int32(wt.K)), gpu.ArgValue(int32(wt.N)), gpu.ArgValue(wt.outScaleScalar))
	}
	entry := 0
	if accum != 0 {
		entry = 1
	}
	return r.launch(r.nat.dense[kind][entry], cfg, Arg(wt.W), Arg(a), Arg(r.nat.tabs), Arg(dst),
		gpu.ArgValue(int32(wt.K)), gpu.ArgValue(int32(wt.N)), gpu.ArgValue(wt.outScaleScalar))
}

// emitInputNormF32 produces the f32 activation for a native dense projection: src directly under NormCopy, or normInto(src, nrm) -> xF.
func (r *cudaResident) emitInputNormF32(form program.NormForm, src, nrm Buffer) (Buffer, error) {
	if form == program.NormCopy {
		return src, nil
	}
	if e := r.normInto(src, nrm); e != nil {
		return Buffer{}, e
	}
	return r.xF, nil
}

// doGOrNative dispatches a projection through launchNativeDense on f32 activation aF32 when wt.native, else doG on (aq, aSc).
func (r *cudaResident) doGOrNative(wt cudaWQ, aq, aSc, aF32 Buffer, hasBias bool, bias Buffer, dst Buffer, accum int32) error {
	if wt.native {
		return r.launchNativeDense(wt, aF32, hasBias, bias, dst, accum)
	}
	b := ArgNull()
	if hasBias {
		b = Arg(bias)
	}
	return r.doG(wt, aq, aSc, b, dst, accum)
}

// checkNativeDensePlan verifies that every planned native low-bit dense projection sits in a slot CUDA's decode loop
// dispatches natively (standard attention Q/K/V/O/attnGate and gated-FFN gate/up/down behind bias-free RMSNorm or raw
// input). Any other slot declines cleanly before device allocations start.
func checkNativeDensePlan(hls []hlayer, hlm hostW, r *cudaResident) (bool, error) {
	if hlm.native {
		return false, fmt.Errorf("lm_head is native %q (CUDA native dense serves layer projections only)", hlm.kind)
	}
	has := false
	for l := range hls {
		h := &hls[l]
		for _, unsup := range []struct {
			name string
			w    hostW
		}{
			{"dn_qkv", h.dnQKV}, {"dn_z", h.dnZ}, {"dn_out", h.dnOut}, {"dn_b", h.dnB}, {"dn_a", h.dnA},
			{"mla_qa", h.mlaQA}, {"mla_qb", h.mlaQB}, {"mla_q", h.mlaQ}, {"mla_kva", h.mlaKVA},
			{"ple_gate", h.pleGate}, {"ple_proj", h.pleProj},
			{"shared_gu", h.shGU}, {"shared_down", h.shDown}, {"shared_gate", h.shGate},
		} {
			if unsup.w.native {
				return false, fmt.Errorf("layer %d %s is native %q (CUDA native dense serves standard attention and gated-FFN projections only)", l, unsup.name, unsup.w.kind)
			}
		}
		if h.mamba.in.native || h.mamba.out.native {
			return false, fmt.Errorf("layer %d mamba projection is native (CUDA native dense serves standard attention and gated-FFN projections only)", l)
		}
		if h.sconv.in.native || h.sconv.out.native {
			return false, fmt.Errorf("layer %d short-conv projection is native (CUDA native dense serves standard attention and gated-FFN projections only)", l)
		}
		attnNat := h.q.native || h.k.native || h.v.native || h.o.native || h.attnGate.native
		ffnNat := h.g.native || h.u.native || h.d.native
		if !attnNat && !ffnNat {
			continue
		}
		has = true
		if h.mixer != decoder.MixerAttention {
			return false, fmt.Errorf("layer %d has native dense projections on mixer %v (CUDA native dense serves attention layers only)", l, h.mixer)
		}
		if r.layerNorm {
			return false, fmt.Errorf("layer %d has native dense projections behind LayerNorm (CUDA native dense serves RMSNorm/raw layers only)", l)
		}
		if (h.q.native || h.k.native || h.v.native || h.attnGate.native) && len(h.preNormBias) > 0 {
			return false, fmt.Errorf("layer %d has native attention projections behind a biased input norm", l)
		}
		if ffnNat {
			if h.g4moe {
				return false, fmt.Errorf("layer %d has native dense projections on a Gemma 4 parallel MoE branch", l)
			}
			if h.g.N == 0 {
				return false, fmt.Errorf("layer %d has native FFN projections on a non-gated FFN (CUDA native dense serves gated FFN only)", l)
			}
			if (h.g.native || h.u.native) && len(h.postNormBias) > 0 {
				return false, fmt.Errorf("layer %d has native FFN projections behind a biased input norm", l)
			}
		}
	}
	return has, nil
}

// allocNativeDenseScratch binds glu_f32 and allocates xF/dF f32 activation buffers for native low-bit dense projections
// when floatAct has not already allocated them.
func (r *cudaResident) allocNativeDenseScratch(H, maxI int) error {
	if !r.hasNativeDense || r.floatAct {
		return nil
	}
	fmod, err := r.dev.CompileLibrary(gemvW4F32PTX)
	if err != nil {
		return err
	}
	if r.fGluF32, err = r.dev.NewComputePipeline(fmod, "glu_f32"); err != nil {
		return err
	}
	r.xF, r.dF = r.af(H), r.af(max(maxI, 1))
	return nil
}

// defaultMoECacheSlots returns the default C' expert slot request when --moe-cache-slots is unset.
// Native low-bit stacks request all nE and let allocSlots cap to free VRAM; other stacks keep 8*topK.
func defaultMoECacheSlots(hls []hlayer, topK, nE int) int {
	for i := range hls {
		if hls[i].expGU.native || hls[i].expDown.native {
			return nE
		}
	}
	if d := 8 * topK; d > topK {
		return min(d, nE)
	}
	return topK
}

// launchNativeExperts runs rank j's routed expert of the native stack w on the f32 activation a: dst = scale·(W·a) when wacc
// is false, dst += wgt[j]·scale·(W·a) when it is set. idx locates the expert's bytes (slot ids under C', else expert ids).
func (r *cudaResident) launchNativeExperts(w *cudaWQ, a, dst Buffer, idx Buffer, j int, wacc bool) error {
	k := nativetab.Kernels[linalg.Kind(w.kind)]
	acc := 0
	if wacc {
		acc = 1
	}
	return r.launch(r.nat.fn[linalg.Kind(w.kind)][acc],
		LaunchConfig{GridX: uint32((w.N/r.nE + nativeRowsPerBlock - 1) / nativeRowsPerBlock), GridY: 1, GridZ: 1,
			BlockX: nativeThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32(k.SharedMem(w.K))},
		Arg(w.W), Arg(a), Arg(r.nat.tabs), Arg(w.outScale), Arg(idx), Arg(r.expertBiasIdx()), Arg(r.rWgt),
		gpu.ArgValue(int32(j)), gpu.ArgValue(int32(w.N/r.nE)), gpu.ArgValue(int32(w.N/r.nE)),
		gpu.ArgValue(int32(w.K/k.BlockElems)), Arg(dst))
}

// launchNativeExpertsBatch runs all topK routed experts of the native stack w in one GridY == topK launch:
// expert j reads a + j*aStride and writes dst + j*dstStride, scaled by outScale[eid[j]] (times wgt[j] when useWgt).
func (r *cudaResident) launchNativeExpertsBatch(w *cudaWQ, a, dst, idx Buffer, aStride, dstStride int, useWgt bool, count int, rankPack uint32) error {
	k := nativetab.Kernels[linalg.Kind(w.kind)]
	uw := int32(0)
	if useWgt {
		uw = 1
	}
	return r.launch(r.nat.fn[linalg.Kind(w.kind)][2],
		LaunchConfig{GridX: uint32((w.N/r.nE + nativeRowsPerBlock - 1) / nativeRowsPerBlock), GridY: uint32(count), GridZ: 1,
			BlockX: nativeThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32(k.SharedMem(w.K))},
		Arg(w.W), Arg(a), Arg(r.nat.tabs), Arg(w.outScale), Arg(idx), Arg(r.expertBiasIdx()), Arg(r.rWgt),
		gpu.ArgValue(int32(w.N/r.nE)), gpu.ArgValue(int32(w.N/r.nE)),
		gpu.ArgValue(int32(w.K/k.BlockElems)), gpu.ArgValue(int32(aStride)), gpu.ArgValue(int32(dstStride)),
		gpu.ArgValue(uw), gpu.ArgValue(rankPack), Arg(dst))
}

// launchNativeExpertsRows runs one expert (stored at slotIdx[0], expert id eid for outScale lookup) over nPairs
// rows of f32 activations tiled by nativeMR along GridY.
func (r *cudaResident) launchNativeExpertsRows(w *cudaWQ, a, dst, slotIdx Buffer, eid int, wgt Buffer,
	aStride, dstStride int, useWgt bool, aIdx, dIdx, wIdx KernelArg, nPairs int) error {
	k := nativetab.Kernels[linalg.Kind(w.kind)]
	uw := int32(0)
	if useWgt {
		uw = 1
	}
	nRows := w.N / r.nE
	return r.launch(r.nat.fn[linalg.Kind(w.kind)][3],
		LaunchConfig{
			GridX: uint32((nRows + nativeRowsPerBlock - 1) / nativeRowsPerBlock),
			GridY: uint32((nPairs + nativeMR - 1) / nativeMR),
			GridZ: 1, BlockX: nativeThreads, BlockY: 1, BlockZ: 1,
			SharedMemBytes: uint32((k.SharedBytes + 15) &^ 15),
		},
		Arg(w.W), Arg(a), Arg(r.nat.tabs), Arg(w.outScale), Arg(slotIdx), gpu.ArgValue(int32(eid)), Arg(wgt),
		gpu.ArgValue(int32(nRows)), gpu.ArgValue(int32(nRows)), gpu.ArgValue(int32(w.K/k.BlockElems)),
		gpu.ArgValue(int32(aStride)), gpu.ArgValue(int32(dstStride)), gpu.ArgValue(uw),
		aIdx, dIdx, wIdx, gpu.ArgValue(int32(nPairs)), Arg(dst))
}

// nativeThreads, nativeRowsPerBlock, and nativeMR match native_moe.cu's NATIVE_THREADS, NATIVE_ROWS_PER_BLOCK, and NATIVE_MR.
const nativeThreads, nativeRowsPerBlock, nativeMR = 256, 32, 4

type nativeKernelInfo struct {
	kind        linalg.Kind
	stem        string
	blockElems  int
	sharedBytes int
	sharedMem   func(K int) int
}

// nativeKernelList returns the lookup-table blob and all registered native low-bit kernel specs in kind order.
func nativeKernelList() ([]byte, []nativeKernelInfo, error) {
	blob, err := nativetab.Blob()
	if err != nil {
		return nil, nil, err
	}
	kinds := make([]linalg.Kind, 0, len(nativetab.Kernels))
	for k := range nativetab.Kernels {
		kinds = append(kinds, k)
	}
	slices.Sort(kinds)
	out := make([]nativeKernelInfo, 0, len(kinds))
	for _, kind := range kinds {
		spec := nativetab.Kernels[kind]
		out = append(out, nativeKernelInfo{
			kind:        kind,
			stem:        spec.Stem,
			blockElems:  spec.BlockElems,
			sharedBytes: spec.SharedBytes,
			sharedMem:   spec.SharedMem,
		})
	}
	return blob, out, nil
}
