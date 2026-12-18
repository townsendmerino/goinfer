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

var nativeKindSpecs = []nativeKindSpec{
	{linalg.KindQ2_0, 42, 64, 18, f16Scale},
	{linalg.KindMXFP4, 39, 32, 17, func(blk []byte, r *rand.Rand) { blk[0] = byte(118 + r.IntN(12)) }},
	{linalg.KindNVFP4, 40, 64, 36, func(blk []byte, r *rand.Rand) {
		for s := range 4 {
			blk[s] = byte(0x28 + r.IntN(24)) // ue4m3 exponents 5..7: no NaN encoding
		}
	}},
	{linalg.KindIQ1S, 19, 256, 50, f16Scale},
	{linalg.KindIQ2XXS, 16, 256, 66, f16Scale},
	{linalg.KindIQ2XS, 17, 256, 74, f16Scale},
	{linalg.KindIQ2S, 22, 256, 82, f16Scale},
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
