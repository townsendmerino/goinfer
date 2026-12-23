package wbuild

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
)

// nativeKindSpec is one native GGUF kind's ggml type id and block shape, and how to make a block of random codes whose
// scale fields hold ordinary finite values.
type nativeKindSpec struct {
	kind              linalg.Kind
	typ               uint32
	blockElems, bytes int
	scales            func(blk []byte, r *rand.Rand)
}

// f16 scales between 2^-8 and 2^-5, written little-endian at blk[0:2].
func f16Scale(blk []byte, r *rand.Rand) {
	binary.LittleEndian.PutUint16(blk, []uint16{0x1C00, 0x2000, 0x2266, 0x2400, 0x2800}[r.IntN(5)])
}

// iq1mScale packs an f16 super-scale across the high nibbles of blk[49, 51, 53, 55].
func iq1mScale(blk []byte, r *rand.Rand) {
	d := []uint16{0x1C00, 0x2000, 0x2266, 0x2400, 0x2800}[r.IntN(5)]
	blk[49] = (blk[49] & 0x0F) | byte((d&0x000F)<<4)
	blk[51] = (blk[51] & 0x0F) | byte(d&0x00F0)
	blk[53] = (blk[53] & 0x0F) | byte((d>>4)&0x00F0)
	blk[55] = (blk[55] & 0x0F) | byte((d>>8)&0x00F0)
}

var nativeKindSpecs = []nativeKindSpec{
	{linalg.KindQ2_0, 42, 64, 18, f16Scale},
	{linalg.KindMXFP4, 39, 32, 17, func(blk []byte, r *rand.Rand) { blk[0] = byte(118 + r.IntN(12)) }},
	{linalg.KindNVFP4, 40, 64, 36, func(blk []byte, r *rand.Rand) {
		for s := range 4 {
			blk[s] = byte(0x28 + r.IntN(24)) // ue4m3 exponents 5..7: no NaN encoding
		}
	}},
	{linalg.KindIQ1S, 19, 256, 50, f16Scale},
	{linalg.KindIQ1M, 29, 256, 56, iq1mScale},
	{linalg.KindIQ2XXS, 16, 256, 66, f16Scale},
	{linalg.KindIQ2XS, 17, 256, 74, f16Scale},
	{linalg.KindIQ2S, 22, 256, 82, f16Scale},
	{linalg.KindIQ3XXS, 18, 256, 98, f16Scale},
	{linalg.KindIQ3S, 21, 256, 110, f16Scale},
	{linalg.KindIQ4NL, 20, 32, 18, f16Scale},
	{linalg.KindIQ4XS, 23, 256, 136, f16Scale},
}

// randomBlocks is n random blocks of spec's kind.
func (spec nativeKindSpec) randomBlocks(n int, r *rand.Rand) []byte {
	raw := make([]byte, n*spec.bytes)
	for i := range raw {
		raw[i] = byte(r.Uint32())
	}
	for b := range n {
		spec.scales(raw[b*spec.bytes:(b+1)*spec.bytes], r)
	}
	return raw
}

type nativeTestTensor struct {
	name string
	dims []uint64
	typ  uint32
	data []byte
}

// nativeTestGGUF writes a GGUF v3 file holding only ts (no metadata), 32-byte aligned.
func nativeTestGGUF(ts []nativeTestTensor) []byte {
	var hdr, data bytes.Buffer
	w := func(b *bytes.Buffer, v any) { _ = binary.Write(b, binary.LittleEndian, v) }
	str := func(s string) { w(&hdr, uint64(len(s))); hdr.WriteString(s) }
	w(&hdr, uint32(0x46554747))
	w(&hdr, uint32(3))
	w(&hdr, uint64(len(ts)))
	w(&hdr, uint64(0))
	for _, t := range ts {
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
		str(t.name)
		w(&hdr, uint32(len(t.dims)))
		for _, d := range t.dims {
			w(&hdr, d)
		}
		w(&hdr, t.typ)
		w(&hdr, uint64(data.Len()))
		data.Write(t.data)
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	return append(hdr.Bytes(), data.Bytes()...)
}

// TestNativeExperts_wrapsTheFileBlocks: for every native kind, the gate/up split and the stacked down projection of a
// native-experts build hold expert e's rows exactly as the non-native build reads them (embed's dequantization, times the
// expert's weight scale), the scale is consumed once, and the matrices alias the file's bytes.
func TestNativeExperts_wrapsTheFileBlocks(t *testing.T) {
	const in, inter, nExpert = 256, 4, 3
	gu, down := "blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight"
	scale := []float32{0.5, 1.25, 3.0517578e-4}
	for _, spec := range nativeKindSpecs {
		t.Run(string(spec.kind), func(t *testing.T) {
			r := rand.New(rand.NewPCG(7, uint64(spec.typ)))
			rowBlocks := in / spec.blockElems
			sb := make([]byte, 4*nExpert)
			for e, s := range scale {
				binary.LittleEndian.PutUint32(sb[4*e:], math.Float32bits(s))
			}
			raw := nativeTestGGUF([]nativeTestTensor{
				{gu, []uint64{in, 2 * inter, nExpert}, spec.typ, spec.randomBlocks(nExpert*2*inter*rowBlocks, r)},
				{"blk.0.ffn_gate_up_exps.scale", []uint64{nExpert}, 0, sb},
				{down, []uint64{in, inter, nExpert}, spec.typ, spec.randomBlocks(nExpert*inter*rowBlocks, r)},
			})
			g, err := gguf.OpenGGUFBytes(raw)
			if err != nil {
				t.Fatal(err)
			}
			b := &ggufBuild{g: g, native: true, scales: newGGUFScales(g)}
			gate, up, err := b.splitGateUpExperts(gu, inter, in, nExpert)
			if err != nil {
				t.Fatal(err)
			}
			downs, err := b.nativeOr(b.stackedExperts)(down, inter, in, nExpert)
			if err != nil {
				t.Fatal(err)
			}
			if err := b.scales.unconsumed(); err != nil {
				t.Fatalf("scale not consumed: %v", err)
			}

			ref, err := gguf.OpenGGUFBytes(raw) // the non-native build's reader, with its own scale bookkeeping
			if err != nil {
				t.Fatal(err)
			}
			refSc := newGGUFScales(ref)
			_, guInto, err := scaledRowDequantizer(refSc, gu)
			if err != nil {
				t.Fatal(err)
			}
			_, downInto, err := scaledRowDequantizer(refSc, down)
			if err != nil {
				t.Fatal(err)
			}
			want, got := make([]float32, in), make([]float32, in)
			check := func(what string, m *linalg.WeightMat, into func(int, []float32) error, firstRow int) {
				t.Helper()
				if m.Kind() != spec.kind || m.Rows() != inter || m.Cols() != in {
					t.Fatalf("%s: %s %dx%d, want %s %dx%d", what, m.Kind(), m.Rows(), m.Cols(), spec.kind, inter, in)
				}
				for row := range inter {
					if err := into((firstRow+row)*in, want); err != nil {
						t.Fatal(err)
					}
					m.Row(row, got)
					for j := range in {
						if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
							t.Fatalf("%s row %d [%d] = %v, the non-native build reads %v", what, row, j, got[j], want[j])
						}
					}
				}
			}
			for e := range nExpert {
				check("gate", &gate[e], guInto, e*2*inter)
				check("up", &up[e], guInto, e*2*inter+inter)
				check("down", &downs[e], downInto, e*inter)
			}

			// No copy: expert 1's up rows are the file's bytes.
			_, _, all, _, _ := g.LowBitRaw(gu)
			_, held, _, _ := up[1].GGML()
			rb := len(all) / (nExpert * 2 * inter)
			if &held[0] != &all[(1*2*inter+inter)*rb] {
				t.Fatal("up[1] does not alias the file's bytes")
			}
		})
	}
}

// TestNativeExperts_offIsUnchanged: with native off, the same tensors stream through the quantizing path as before.
func TestNativeExperts_offIsUnchanged(t *testing.T) {
	spec := nativeKindSpecs[0]
	r := rand.New(rand.NewPCG(1, 2))
	raw := nativeTestGGUF([]nativeTestTensor{{"x", []uint64{64, 4, 2}, spec.typ, spec.randomBlocks(8, r)}})
	g, err := gguf.OpenGGUFBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	b := &ggufBuild{g: g, scales: newGGUFScales(g)}
	if n, err := b.openNativeExperts("x", 64, 4, 2); n != nil || err != nil {
		t.Fatalf("native off: got %v, %v; want nil, nil", n, err)
	}
	b.native = true
	b.sink = &StreamWriter{}
	if _, err := b.openNativeExperts("x", 64, 4, 2); err == nil || !strings.Contains(err.Error(), ".giw") {
		t.Fatalf("native into a .giw sink: err = %v, want a refusal", err)
	}
}

// TestNativeDense_scalarScale: storedMat keeps a scaled NVFP4 dense projection natively under NativeDense with its
// 1-element F32 .scale companion applied as outScale (consuming the scale once, including across fused splits), matches
// scaledRowDequantizer bit for bit, and prices it at its stored bytes via NativeDensePricer; Q4_K with a .scale is
// still left to the non-native path.
func TestNativeDense_scalarScale(t *testing.T) {
	const in, out = 256, 8
	var nvSpec nativeKindSpec
	for _, s := range nativeKindSpecs {
		if s.kind == linalg.KindNVFP4 {
			nvSpec = s
			break
		}
	}
	r := rand.New(rand.NewPCG(11, 40))
	scaleBytes := func(v float32) []byte {
		b := make([]byte, 4)
		binary.LittleEndian.PutUint32(b, math.Float32bits(v))
		return b
	}
	const qScale, qkvScale = float32(1.75), float32(0.375)
	rowBlocks := in / nvSpec.blockElems
	raw := nativeTestGGUF([]nativeTestTensor{
		{"blk.0.attn_q.weight", []uint64{in, out}, nvSpec.typ, nvSpec.randomBlocks(out*rowBlocks, r)},
		{"blk.0.attn_q.scale", []uint64{1}, 0, scaleBytes(qScale)},
		{"blk.0.attn_qkv.weight", []uint64{in, 2 * out}, nvSpec.typ, nvSpec.randomBlocks(2*out*rowBlocks, r)},
		{"blk.0.attn_qkv.scale", []uint64{1}, 0, scaleBytes(qkvScale)},
		// Q4_K (ggml type 12, 144 bytes per 256-elem block) with a .scale must NOT take the q4kMat fast path.
		{"blk.0.attn_k.weight", []uint64{in, out}, 12, make([]byte, out*144)},
		{"blk.0.attn_k.scale", []uint64{1}, 0, scaleBytes(2.5)},
	})
	g, err := gguf.OpenGGUFBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	alias := &ggufAlias{g: g, allowed: true}
	sc := newGGUFScales(g)
	sm := &storedMats{alias: alias, scales: sc, dense: true}

	wm, _, _, ok, err := sm.storedMat("blk.0.attn_q.weight", out, in, QuantInt8I8, func(r int) int { return r * in })
	if err != nil || !ok {
		t.Fatalf("attn_q storedMat: ok=%v err=%v", ok, err)
	}
	kind, held, gotScale, gok := wm.GGML()
	if !gok || kind != linalg.KindNVFP4 || gotScale != qScale {
		t.Fatalf("attn_q GGML: ok=%v kind=%s scale=%v, want nvfp4 %v", gok, kind, gotScale, qScale)
	}
	_, _, fileRaw, _, _ := g.LowBitRaw("blk.0.attn_q.weight")
	if &held[0] != &fileRaw[0] {
		t.Fatal("attn_q does not alias the file's bytes")
	}

	// Fused split on scaled NVFP4 attn_qkv: two slices share one .scale consumed once.
	qSlice, _, _, ok1, err1 := sm.storedMat("blk.0.attn_qkv.weight", out, in, QuantInt8I8, func(r int) int { return r * in })
	kSlice, _, _, ok2, err2 := sm.storedMat("blk.0.attn_qkv.weight", out, in, QuantInt8I8, func(r int) int { return (out + r) * in })
	if err1 != nil || !ok1 || err2 != nil || !ok2 {
		t.Fatalf("attn_qkv fused storedMat: (%v,%v) (%v,%v)", ok1, err1, ok2, err2)
	}
	if _, _, s1, _ := qSlice.GGML(); s1 != qkvScale {
		t.Errorf("attn_qkv slice 0 scale = %v, want %v", s1, qkvScale)
	}
	if _, _, s2, _ := kSlice.GGML(); s2 != qkvScale {
		t.Errorf("attn_qkv slice 1 scale = %v, want %v", s2, qkvScale)
	}

	// Scaled Q4_K must NOT be kept natively by q4kMat (ok=false).
	if _, _, _, q4ok, q4err := sm.storedMat("blk.0.attn_k.weight", out, in, QuantQ4K, func(r int) int { return r * in }); q4ok || q4err != nil {
		t.Fatalf("scaled Q4_K storedMat: ok=%v err=%v, want false, nil", q4ok, q4err)
	}
	// Mark attn_k.scale as consumed (the fallback path would apply it) and verify all native scales were consumed.
	if err := sc.mark("blk.0.attn_k.scale", "applied"); err != nil {
		t.Fatal(err)
	}
	if err := sc.unconsumed(); err != nil {
		t.Fatalf("unconsumed scales: %v", err)
	}

	// Bit-identity of rows against scaledRowDequantizer.
	ref, err := gguf.OpenGGUFBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	refSc := newGGUFScales(ref)
	_, qInto, err := scaledRowDequantizer(refSc, "blk.0.attn_q.weight")
	if err != nil {
		t.Fatal(err)
	}
	want, got := make([]float32, in), make([]float32, in)
	for row := range out {
		if err := qInto(row*in, want); err != nil {
			t.Fatal(err)
		}
		wm.Row(row, got)
		for j := range in {
			if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
				t.Fatalf("attn_q row %d [%d] = %v, want %v", row, j, got[j], want[j])
			}
		}
	}

	// NativeDensePricer prices scaled NVFP4 at its stored byte count.
	pricer := NativeDensePricer(g, nil)
	if b, pok := pricer("blk.0.attn_q.weight", []int{in, out}); !pok || int(b) != len(fileRaw) {
		t.Errorf("NativeDensePricer(scaled NVFP4) = (%v, %v), want (%d, true)", b, pok, len(fileRaw))
	}
}

// nativeTestGGUFWithArch writes a GGUF v3 file with general.architecture=arch and the given tensors.
func nativeTestGGUFWithArch(arch string, ts []nativeTestTensor) []byte {
	var hdr, data bytes.Buffer
	w := func(b *bytes.Buffer, v any) { _ = binary.Write(b, binary.LittleEndian, v) }
	str := func(s string) { w(&hdr, uint64(len(s))); hdr.WriteString(s) }
	w(&hdr, uint32(0x46554747))
	w(&hdr, uint32(3))
	w(&hdr, uint64(len(ts)))
	w(&hdr, uint64(1)) // 1 KV: general.architecture
	str("general.architecture")
	w(&hdr, uint32(8)) // GGUF string
	str(arch)
	for _, t := range ts {
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
		str(t.name)
		w(&hdr, uint32(len(t.dims)))
		for _, d := range t.dims {
			w(&hdr, d)
		}
		w(&hdr, t.typ)
		w(&hdr, uint64(data.Len()))
		data.Write(t.data)
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	return append(hdr.Bytes(), data.Bytes()...)
}

// TestNativeExpertsFor_cpuOnlyKindsOnGPU verifies default-on NativeExperts resolution for inkling2_loop:
// CPU-only native kinds (IQ1_M, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) stay enabled by default on cpu only and turn
// off by default on cuda, metal, and auto ("") so GPU residency is preserved; explicit opt-in stays enabled.
func TestNativeExpertsFor_cpuOnlyKindsOnGPU(t *testing.T) {
	const in, out, nExp = 256, 4, 2
	specByKind := map[linalg.Kind]nativeKindSpec{}
	for _, s := range nativeKindSpecs {
		specByKind[s.kind] = s
	}
	openBytes := func(raw []byte) func(string) (*gguf.GGUFFile, error) {
		return func(string) (*gguf.GGUFFile, error) { return gguf.OpenGGUFBytes(raw) }
	}
	r := rand.New(rand.NewPCG(41, 7))
	cpuOnlyKinds := []linalg.Kind{
		linalg.KindIQ1M, linalg.KindIQ3XXS, linalg.KindIQ3S, linalg.KindIQ4NL, linalg.KindIQ4XS,
	}
	for _, k := range cpuOnlyKinds {
		t.Run(string(k), func(t *testing.T) {
			s := specByKind[k]
			raw := nativeTestGGUFWithArch("inkling2_loop", []nativeTestTensor{
				{"blk.0.ffn_gate_up_exps.weight", []uint64{in, out, nExp}, s.typ, s.randomBlocks(nExp*out*(in/s.blockElems), r)},
			})
			open := openBytes(raw)
			if !NativeExpertsFor("m.gguf", "cpu", "int4", true, true, open) {
				t.Errorf("%s: default on cpu = false, want true", k)
			}
			for _, be := range []string{"", "cuda", "metal"} {
				if NativeExpertsFor("m.gguf", be, "int4", true, true, open) {
					t.Errorf("%s: default on backend %q = true, want false", k, be)
				}
				if !NativeExpertsFor("m.gguf", be, "int4", true, false, open) {
					t.Errorf("%s: explicit on backend %q = false, want true", k, be)
				}
			}
		})
	}
	// Mixed GPU-supported (IQ2_S) + CPU-only (IQ4_XS) in one inkling2_loop GGUF: default on cpu, off on GPU/auto.
	sIQ2S, sIQ4XS := specByKind[linalg.KindIQ2S], specByKind[linalg.KindIQ4XS]
	mixed := nativeTestGGUFWithArch("inkling2_loop", []nativeTestTensor{
		{"blk.0.ffn_gate_up_exps.weight", []uint64{in, out, nExp}, sIQ2S.typ, sIQ2S.randomBlocks(nExp*out*(in/sIQ2S.blockElems), r)},
		{"blk.1.ffn_down_exps.weight", []uint64{in, out, nExp}, sIQ4XS.typ, sIQ4XS.randomBlocks(nExp*out*(in/sIQ4XS.blockElems), r)},
	})
	if !NativeExpertsFor("m.gguf", "cpu", "int4", true, true, openBytes(mixed)) {
		t.Errorf("mixed: default on cpu = false, want true")
	}
	for _, be := range []string{"", "cuda", "metal"} {
		if NativeExpertsFor("m.gguf", be, "int4", true, true, openBytes(mixed)) {
			t.Errorf("mixed: default on backend %q = true, want false", be)
		}
	}
	// Pure GPU-supported kind (IQ2_S) stays default-on across cpu, cuda, metal, and auto.
	gpuOnly := nativeTestGGUFWithArch("inkling2_loop", []nativeTestTensor{
		{"blk.0.ffn_gate_up_exps.weight", []uint64{in, out, nExp}, sIQ2S.typ, sIQ2S.randomBlocks(nExp*out*(in/sIQ2S.blockElems), r)},
	})
	for _, be := range []string{"", "cpu", "cuda", "metal"} {
		if !NativeExpertsFor("m.gguf", be, "int4", true, true, openBytes(gpuOnly)) {
			t.Errorf("iq2_s: default on backend %q = false, want true", be)
		}
	}
}
