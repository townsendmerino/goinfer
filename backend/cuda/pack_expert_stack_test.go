//go:build cuda && goinfer_testhooks

package cuda

import (
	"bytes"
	"errors"
	"math"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/decoder"
)

// B36's gates: under the C' expert cache the routed experts are packed straight into their pinned host copy.
//
//	go test -count=1 -timeout 10m -tags 'cuda goinfer_testhooks' -run '^TestExpertStackPack_' -v ./cuda/

// expertStackWeights is nW int4 weights of rows x k, the members of one expert stack, each with its own values.
func expertStackWeights(nW, rows, k int) []*linalg.WeightMat {
	out := make([]*linalg.WeightMat, nW)
	for i := range out {
		f := make([]float32, rows*k)
		s := uint32(7 + 31*i)
		for j := range f {
			s = s*1664525 + 1013904223
			f[j] = float32(int32(s>>8)%2000-1000) / 900
		}
		w := linalg.QuantizeInt4(f, rows, k, 32)
		out[i] = &w
	}
	return out
}

// hostAlloc is the bytes the Go heap is asked for while fn runs (cumulative, so a buffer freed again still counts).
func hostAlloc(fn func()) uint64 {
	var a, b runtime.MemStats
	runtime.ReadMemStats(&a)
	fn()
	runtime.ReadMemStats(&b)
	return b.TotalAlloc - a.TotalAlloc
}

// stagedPinned is the build B36 replaced: the stack is packed into Go memory, then copied into the pinned buffers. Only the plant runs it.
func stagedPinned(r *cudaResident, ws []*linalg.WeightMat) cudaWQ {
	h, err := packWeightStack(ws...)
	if err != nil {
		panic(err)
	}
	w := cudaWQ{kind: h.kind, N: h.N, K: h.K}
	w.srcW, w.srcS = r.mapBytes(slices.Clone(u32bytes(h.wpk))), r.mapBytes(slices.Clone(u16bytes(h.ws16)))
	return w
}

func expertRig(t *testing.T, nE int) *cudaResident {
	r := streamRig(t)
	r.nE, r.cacheExperts = nE, true
	t.Setenv("GOINFER_MOE_PIN_REGISTER", "0")
	return r
}

// The pinned copy's bytes are packWeightStack's, and the strides cacheWQ derives from the stack are the same.
func TestExpertStackPack_pinnedBytesIdenticalToPackWeightStack(t *testing.T) {
	const nE, rows, k = 8, 48, 256
	ws := expertStackWeights(2*nE, rows, k)
	eager, err := packWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := planWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	if plan.kind != eager.kind || plan.N != eager.N || plan.K != eager.K || plan.nWpk != len(eager.wpk) || plan.nWs16 != len(eager.ws16) || len(plan.wpk) != 0 {
		t.Fatalf("the plan names kind %s N %d K %d buffers %d/%d (packed words held: %d); the packed stack is kind %s N %d K %d buffers %d/%d",
			plan.kind, plan.N, plan.K, plan.nWpk, plan.nWs16, len(plan.wpk), eager.kind, eager.N, eager.K, len(eager.wpk), len(eager.ws16))
	}
	r := expertRig(t, nE)
	want := r.cacheWQ(eager)
	got := r.cacheWQ(plan)
	if r.setupErr != nil {
		t.Fatalf("upload error: %v", r.setupErr)
	}
	if got.perExpertW != want.perExpertW || got.perExpertS != want.perExpertS || got.N != want.N || got.K != want.K {
		t.Errorf("strides %d/%d N %d K %d, want %d/%d N %d K %d", got.perExpertW, got.perExpertS, got.N, got.K, want.perExpertW, want.perExpertS, want.N, want.K)
	}
	if !bytes.Equal(got.srcW.Bytes(), want.srcW.Bytes()) || len(got.srcW.Bytes()) != len(u32bytes(eager.wpk)) {
		t.Errorf("the pinned weight bytes differ from packWeightStack's")
	}
	if !bytes.Equal(got.srcS.Bytes(), want.srcS.Bytes()) || len(got.srcS.Bytes()) != len(u16bytes(eager.ws16)) {
		t.Errorf("the pinned scale bytes differ from packWeightStack's")
	}
	if a, b := packedAllocSlack([]any{[]hostW{plan}}), packedAllocSlack([]any{[]hostW{eager}}); a != b {
		t.Errorf("allocation slack priced from the plan is %d, from the packed stack %d", a, b)
	}
}

// Heap bytes allocated while the stack is built are at most a tenth of the pinned bytes (the eager build's are more than all of them); the plant, the
// staged build, must exceed that bound, so a return to staging turns the gate red.
func TestExpertStackPack_heapAllocatedIsATenthOfPinnedAtMost(t *testing.T) {
	const nE, rows, k = 16, 256, 1024
	ws := expertStackWeights(2*nE, rows, k)
	plan, err := planWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	pinned := uint64(plan.nWpk*4 + plan.nWs16*2)
	bound := pinned / 10
	r := expertRig(t, nE)
	r.cacheWQ(plan) // warm: the first call may start worker goroutines and fault in code
	planned := hostAlloc(func() { r.cacheWQ(plan) })
	staged := hostAlloc(func() { stagedPinned(r, ws) })
	t.Logf("pinned %d bytes: planned build allocated %d heap bytes, staged build %d", pinned, planned, staged)
	if planned > bound {
		t.Errorf("the planned build allocated %d heap bytes, over the bound %d (a tenth of the %d pinned)", planned, bound, pinned)
	}
	if staged <= bound {
		t.Errorf("VOID: the staged build (the plant) allocated %d heap bytes, within the bound %d, so this gate cannot go red", staged, bound)
	}
	if r.setupErr != nil {
		t.Fatalf("upload error: %v", r.setupErr)
	}
}

// A plan declines with packWeightStack's error, before anything is allocated: no host bytes beyond the error's own text.
func TestExpertStackPack_aDeclineAllocatesNothing(t *testing.T) {
	good := expertStackWeights(2, 32, 256)
	badK := linalg.QuantizeInt4(make([]float32, 8*36), 8, 36, 12)
	other := expertStackWeights(1, 32, 128)
	int8w := linalg.QuantizeInt8(make([]float32, 32*256), 32, 256, true)
	cases := map[string][]*linalg.WeightMat{
		"K%32":       {good[0], &badK},
		"ragged K":   {good[0], other[0]},
		"mixed kind": {good[0], &int8w},
		"empty":      nil,
	}
	for name, ws := range cases {
		_, kerr := packWeightStack(ws...)
		var perr error
		a := hostAlloc(func() { _, perr = planWeightStack(ws...) })
		if perr == nil || kerr == nil || perr.Error() != kerr.Error() {
			t.Errorf("%s: planWeightStack %v, packWeightStack %v: they must decline with the same error", name, perr, kerr)
		}
		if a > 4096 {
			t.Errorf("%s: declining allocated %d host bytes", name, a)
		}
	}
	if _, err := planWeightStack(good...); err != nil {
		t.Errorf("VOID: the control stack was declined: %v", err)
	}
}

// The build's abort poll reaches the stack packer, and a planned stack never reaches an upload that is not the cache.
func TestExpertStackPack_abortAndMisuse(t *testing.T) {
	ws := expertStackWeights(4, 32, 256)
	plan, _ := planWeightStack(ws...)
	r := expertRig(t, 2)
	ch := make(chan struct{})
	close(ch)
	r.loadAbort = ch
	r.cacheWQ(plan)
	if !errors.Is(r.setupErr, decoder.ErrLoadAborted) {
		t.Errorf("a closed abort channel recorded %v, want ErrLoadAborted", r.setupErr)
	}
	r2 := expertRig(t, 2)
	r2.cacheExperts = false
	r2.upExperts(plan)
	if r2.setupErr == nil {
		t.Errorf("a planned stack reached the uncached upload without an error")
	}
}

// The fill reads each member from the .giw file (giwReads.readAt), not through the mapping. The weights' own bytes, which
// stand for the mapping, are poisoned after planning while the stand-in file keeps the true bytes, and the pinned copy
// must be the clean stack's.
func TestExpertStackPack_fillReadsTheFileNotTheMapping(t *testing.T) {
	const nE, rows, k = 8, 48, 256
	ws := expertStackWeights(2*nE, rows, k)
	eager, err := packWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := planWeightStack(ws...)
	if err != nil {
		t.Fatal(err)
	}
	r := expertRig(t, nE)
	want := r.cacheWQ(eager)
	addr := func(b []byte) uintptr { return uintptr(unsafe.Pointer(&b[0])) }
	file := map[uintptr][]byte{}
	for _, w := range ws {
		q4, s16, _, ok := w.Int4F16()
		if !ok {
			t.Fatal("expertStackWeights made a weight without int4 bytes")
		}
		for _, b := range [][]byte{q4, u16bytes(s16)} {
			file[addr(b)] = slices.Clone(b)
			for i := range b {
				b[i] = 0x5a
			}
		}
	}
	r.giw.readAt = func(dst, src []byte) bool {
		b, ok := file[addr(src)]
		if !ok || len(b) != len(dst) {
			return false
		}
		copy(dst, b)
		return true
	}
	got := r.cacheWQ(plan)
	if r.setupErr != nil {
		t.Fatalf("upload error: %v", r.setupErr)
	}
	if !bytes.Equal(got.srcW.Bytes(), want.srcW.Bytes()) || !bytes.Equal(got.srcS.Bytes(), want.srcS.Bytes()) {
		t.Errorf("the pinned copy is not the clean stack's: the fill read the poisoned mapping")
	}
	if n, m := r.giw.readBytes.Load(), r.giw.mapped.Load(); n == 0 || m != 0 {
		t.Errorf("read %d bytes from the file and %d members from the mapping; want every member from the file", n, m)
	}
}

// A .giw load through the C' expert cache fills the pinned copy from the .giw file (openGIWReads), every member read that
// way, and decodes bit-identically to the direct .gguf load, which reads its weights as before.
func TestExpertStackPack_giwLoadReadsTheFile(t *testing.T) {
	if dev, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no cuda device: %v", err)
	} else {
		dev.ReleaseObjects()
	}
	const gguf = "../../decoder/testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf"
	giwPath := filepath.Join(t.TempDir(), "inkling2-cuda-int4"+".giw") // a temp bundle of the tiny fixture
	if err := decoder.TranscodeGIW(t.Context(), gguf, giwPath, "int4", false, decoder.GIWTargetForBackend("cuda")); err != nil {
		t.Fatalf("TranscodeGIW: %v", err)
	}
	ids := []int{3, 17, 42, 5, 88, 23, 7, 61}
	run := func(path string, opts decoder.Options) (out [][]float32, read, mapped int64) {
		m, err := decoder.Load(path, opts)
		if err != nil {
			t.Fatalf("Load(%s): %v", filepath.Base(path), err)
		}
		defer m.Close()
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok || !r.cacheExperts {
			t.Fatalf("Load(%s): want a cuda resident with the expert cache, got %s", filepath.Base(path), m.DecodePath())
		}
		for i, id := range ids {
			h := make([]float32, m.Weights().Arch.HiddenDim)
			m.Weights().Embed.Row(id, h)
			lg, err := r.Forward(h, i)
			if err != nil {
				t.Fatalf("Load(%s): Forward pos %d: %v", filepath.Base(path), i, err)
			}
			out = append(out, slices.Clone(lg))
		}
		return out, r.giw.readBytes.Load(), r.giw.mapped.Load()
	}
	opts := decoder.Options{Backend: "cuda", Quant: "int4", DirectLoad: true, MoECacheExperts: true, MoECacheSlots: 2}
	want, read, _ := run(gguf, opts)
	if read != 0 {
		t.Errorf("the direct .gguf load read %d bytes through giwReads; it has no .giw file", read)
	}
	opts.Quant = ""
	got, read, mapped := run(giwPath, opts)
	if read == 0 || mapped != 0 {
		t.Errorf("the .giw load read %d bytes from the file and %d members from the mapping; want every member from the file", read, mapped)
	}
	for i := range want {
		for v := range want[i] {
			if math.Float32bits(got[i][v]) != math.Float32bits(want[i][v]) {
				t.Fatalf("pos %d vocab %d: .giw %g, direct %g", i, v, got[i][v], want[i][v])
			}
		}
	}
}

// TestPlanNativeStack_allTwelveKindsAccepted verifies that all twelve nativetab.Kernels native GGUF kinds
// (Q2_0, MXFP4, NVFP4, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS) are accepted by planNativeStack.
func TestPlanNativeStack_allTwelveKindsAccepted(t *testing.T) {
	wrap := func(kind linalg.Kind) linalg.WeightMat {
		t.Helper()
		rb, ok := linalg.GGMLRowBytes(kind, 256)
		if !ok {
			t.Fatalf("GGMLRowBytes(%s, 256): not ok", kind)
		}
		wm, err := linalg.WrapGGML(kind, make([]byte, 4*rb), 4, 256, 1)
		if err != nil {
			t.Fatalf("WrapGGML(%s): %v", kind, err)
		}
		return wm
	}
	gpuSupported := []linalg.Kind{
		linalg.KindQ2_0, linalg.KindMXFP4, linalg.KindNVFP4, linalg.KindIQ1S, linalg.KindIQ1M,
		linalg.KindIQ2XXS, linalg.KindIQ2XS, linalg.KindIQ2S,
		linalg.KindIQ3XXS, linalg.KindIQ3S, linalg.KindIQ4NL, linalg.KindIQ4XS,
	}
	for _, kind := range gpuSupported {
		wm := wrap(kind)
		h, ok, err := planNativeStack([]*linalg.WeightMat{&wm}, 1)
		if !ok || err != nil || h.kind != string(kind) {
			t.Errorf("planNativeStack(%s) = (kind=%q, ok=%v, err=%v), want (%q, true, nil)", kind, h.kind, ok, err, kind)
		}
	}
}

// TestCheckNativeDensePlan_pure verifies checkNativeDensePlan accepts standard attention + gated-FFN native low-bit
// dense layers and cleanly declines every unsupported slot without opening a CUDA device.
func TestCheckNativeDensePlan_pure(t *testing.T) {
	nat := hostW{kind: "nvfp4", native: true, N: 64, K: 256}
	plain := hostW{kind: "int8", N: 64, K: 256}

	hls := []hlayer{{mixer: decoder.MixerAttention, ffn: true, q: nat, k: plain, v: nat, o: nat, g: nat, u: plain, d: nat}}
	has, err := checkNativeDensePlan(hls, plain, &cudaResident{})
	if err != nil || !has {
		t.Fatalf("standard attention+gated FFN: has=%v err=%v, want true, nil", has, err)
	}
	hlsPlain := []hlayer{{mixer: decoder.MixerAttention, ffn: true, q: plain, k: plain, v: plain, o: plain, g: plain, u: plain, d: plain}}
	if has, err := checkNativeDensePlan(hlsPlain, plain, &cudaResident{}); err != nil || has {
		t.Fatalf("plain model: has=%v err=%v, want false, nil", has, err)
	}
	for _, tc := range []struct {
		name string
		hls  []hlayer
		hlm  hostW
		r    *cudaResident
		want string
	}{
		{"lm_head", hlsPlain, nat, &cudaResident{}, "lm_head"},
		{"layerNorm", hls, plain, &cudaResident{layerNorm: true}, "LayerNorm"},
		{"preNormBias", []hlayer{{mixer: decoder.MixerAttention, ffn: true, q: nat, g: plain, preNormBias: []float32{1}}}, plain, &cudaResident{}, "biased input norm"},
		{"postNormBias", []hlayer{{mixer: decoder.MixerAttention, ffn: true, g: nat, u: plain, d: plain, postNormBias: []float32{1}}}, plain, &cudaResident{}, "biased input norm"},
		{"nonGatedFFN", []hlayer{{mixer: decoder.MixerAttention, ffn: true, u: nat, d: nat}}, plain, &cudaResident{}, "non-gated FFN"},
		{"gemma4MoE", []hlayer{{mixer: decoder.MixerAttention, ffn: true, g4moe: true, g: nat, u: nat, d: nat}}, plain, &cudaResident{}, "Gemma 4"},
		{"deltanet", []hlayer{{mixer: decoder.MixerDeltaNet, dnQKV: nat}}, plain, &cudaResident{}, "dn_qkv"},
		{"mla", []hlayer{{mixer: decoder.MixerMLA, mlaQA: nat}}, plain, &cudaResident{}, "mla_qa"},
		{"ple", []hlayer{{mixer: decoder.MixerAttention, pleGate: nat}}, plain, &cudaResident{}, "ple_gate"},
		{"sharedExpert", []hlayer{{mixer: decoder.MixerAttention, shGU: nat}}, plain, &cudaResident{}, "shared_gu"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := checkNativeDensePlan(tc.hls, tc.hlm, tc.r); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("checkNativeDensePlan(%s) = %v, want error naming %q", tc.name, err, tc.want)
			}
		})
	}
}
