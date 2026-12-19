//go:build cuda

package cuda

import (
	"fmt"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/nativetab"
)

// Native expert stacks: an Inkling 2 load under decoder.Options.NativeExperts keeps a GGUF's low-bit expert tensors as the file's
// blocks (linalg.WrapGGML, aliasing the mapping). On CUDA the stack's experts are those bytes: the C' slots are filled from the
// mapping, as a .giw stack's are, and native_moe.cu's kernels read them with f32 activations and the per-expert output scale.

// nativeKernelSet is the native_moe module's pipelines and the lookup-table blob they read.
type nativeKernelSet struct {
	fn   map[linalg.Kind][3]Pipeline // [plain, accumulating, batched]
	tabs Buffer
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
	w := cudaWQ{kind: h.kind, native: true, N: h.N, K: h.K, perExpertW: nativePerExpertWords(h, r.nE), hostScale: h.outScale}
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

// loadNativeKernels compiles native_moe.ptx, binds both entries of every native kind and uploads the table blob.
func (r *cudaResident) loadNativeKernels() error {
	defer r.onLine(mem.LineScratch)()
	blob, err := nativetab.Blob()
	if err != nil {
		return fmt.Errorf("cuda: native expert tables: %w", err)
	}
	mod, err := r.dev.CompileLibrary(nativeMoEPTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT native_moe.ptx: %w", err)
	}
	ns := &nativeKernelSet{fn: map[linalg.Kind][3]Pipeline{}}
	for kind, k := range nativetab.Kernels {
		var p [3]Pipeline
		for i, suffix := range []string{"_moe", "_moe_wacc", "_moe_batch"} {
			if p[i], err = r.dev.NewComputePipeline(mod, "gemv_"+k.Stem+suffix); err != nil {
				return fmt.Errorf("cuda: native kernel gemv_%s%s: %w", k.Stem, suffix, err)
			}
		}
		ns.fn[kind] = p
	}
	words := make([]uint32, (len(blob)+3)/4)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), len(words)*4), blob)
	ns.tabs = r.upu32(words)
	r.nat = ns
	return nil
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

// nativeThreads and nativeRowsPerBlock are native_moe.cu's NATIVE_THREADS and NATIVE_ROWS_PER_BLOCK.
const nativeThreads, nativeRowsPerBlock = 256, 32
