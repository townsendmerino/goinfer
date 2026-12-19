package decoder

import (
	"bytes"
	"encoding/binary"
	"slices"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

// v13's fused groups (kind 6) put the nibbles of q,k,v and of gate,up back to back so a Metal fused GEMV
// buffer can be aliased out of the mapping (S6). These pin what that relies on: the round trip is exact,
// the members really are adjacent and 16-aligned in the loaded blob, a non-Metal target's bytes are
// exactly what v12 wrote, and a group that cannot be fused degrades to plain records.

// wideTinyLlama is the tiny llama fixture at hidden 64 (query/key heads 2/1 of head_dim 4, FFN width 16), with every tensor
// rebuilt at that width. Each projection that reads the hidden state is then 64 wide, a multiple of the int4 group, so a
// synthetic int4 or int8 matrix can replace it at a shape the loader's arch check accepts.
func wideTinyLlama(t *testing.T) *darch.Weights {
	t.Helper()
	raw, _, _, _ := tinyNormRopeGGUF("llama")
	w := loadTinyGGUFWeights(t, raw, "llama")
	const hidden, hd = 64, 4
	w.Cfg.HiddenDim, w.Cfg.HeadDim = hidden, hd
	arch, _, err := resolveArchitecture(&w.Cfg)
	if err != nil {
		t.Fatalf("resolveArchitecture: %v", err)
	}
	w.Arch = arch
	qDim, kvDim, inter, vocab := arch.NumHeads*hd, arch.NumKVHeads*hd, arch.IntermediateDim, arch.VocabSize
	f32 := func(rows, cols, seed int) linalg.WeightMat {
		return linalg.WrapF32(distinct(rows*cols, seed), rows, cols)
	}
	ones := func(n int) []float32 {
		o := make([]float32, n)
		for i := range o {
			o[i] = 1
		}
		return o
	}
	w.Embed, w.LMHead, w.FinalNorm = f32(vocab, hidden, 4), f32(vocab, hidden, 5), ones(hidden)
	for i := range w.Layers {
		w.Layers[i] = darch.LayerWeights{
			QProj: f32(qDim, hidden, 1), KProj: f32(kvDim, hidden, 2), VProj: f32(kvDim, hidden, 3), OProj: f32(hidden, qDim, 6),
			GateProj: f32(inter, hidden, 7), UpProj: f32(inter, hidden, 8), DownProj: f32(hidden, inter, 9),
			PreAttnNorm: ones(hidden), PreMLPNorm: ones(hidden),
		}
	}
	return w
}

func fusedFixture(t *testing.T) *darch.Weights {
	t.Helper()
	w := wideTinyLlama(t)
	l := &w.Layers[0]
	l.QProj = synthInt4(8, 64, 32, 3)
	l.KProj = synthInt4(4, 64, 32, 5)
	l.VProj = synthInt4(4, 64, 32, 7)
	l.GateProj = synthInt4(16, 64, 32, 9)
	l.UpProj = synthInt4(16, 64, 32, 11)
	return w
}

func int4Bytes(t *testing.T, m *linalg.WeightMat) []byte {
	t.Helper()
	q4, _, _, ok := Int4F32(m)
	if !ok {
		t.Fatal("not a canonical int4 matrix")
	}
	return q4
}

func sameMat(t *testing.T, name string, a, b *linalg.WeightMat) {
	t.Helper()
	aq, as, ag, aok := Int4F32(a)
	bq, bs, bg, bok := Int4F32(b)
	if !aok || !bok || ag != bg || !bytes.Equal(aq, bq) || !sameF32(as, bs) || a.Rows() != b.Rows() || a.Cols() != b.Cols() {
		t.Errorf("%s: differs after the round trip", name)
	}
}

func TestGIWFused_roundTripAndAdjacency(t *testing.T) {
	src := fusedFixture(t)
	blob, err := SerializeWeightsForTarget(src, "fused", GIWTargetMetal)
	if err != nil {
		t.Fatal(err)
	}
	if v := binary.LittleEndian.Uint32(blob[len(giwMagic):]); v != giwVersion {
		t.Fatalf("a metal-target blob is version %d, want %d", v, giwVersion)
	}
	if !bytes.Contains(blob, []byte{6, 8, 0, 0, 0, 64, 0, 0, 0, 32, 0, 0, 0}) { // kind 6, rows 8 (Q), cols 64, group 32
		t.Fatal("no kind-6 record in a metal-target blob — the fused path did not engage")
	}
	view, cleanup := writeAndMap(t, blob)
	defer cleanup()
	got, err := LoadSerializedWeights(view)
	if err != nil {
		t.Fatalf("LoadSerializedWeights: %v", err)
	}
	gl, sl := &got.Layers[0], &src.Layers[0]
	for name, p := range map[string][2]*linalg.WeightMat{
		"Q": {&sl.QProj, &gl.QProj}, "K": {&sl.KProj, &gl.KProj}, "V": {&sl.VProj, &gl.VProj},
		"Gate": {&sl.GateProj, &gl.GateProj}, "Up": {&sl.UpProj, &gl.UpProj},
	} {
		sameMat(t, name, p[0], p[1])
	}
	// Adjacent: each member's nibbles end exactly where the next member's begin, in the mapping, and the
	// first starts on a 16-byte boundary — the two facts a fused buffer over the mapping needs.
	for _, grp := range [][]*linalg.WeightMat{{&gl.QProj, &gl.KProj, &gl.VProj}, {&gl.GateProj, &gl.UpProj}} {
		for i, m := range grp {
			q4 := int4Bytes(t, m)
			if !within(unsafe.Pointer(&q4[0]), view) {
				t.Errorf("member %d nibbles were copied to the heap, not aliased into the mapping", i)
			}
			if uintptr(unsafe.Pointer(&q4[0]))%16 != 0 {
				t.Errorf("member %d nibbles are not 16-byte aligned", i)
			}
			if i > 0 {
				prev := int4Bytes(t, grp[i-1])
				if uintptr(unsafe.Pointer(&prev[0]))+uintptr(len(prev)) != uintptr(unsafe.Pointer(&q4[0])) {
					t.Errorf("member %d does not start where member %d ends — the group block is not contiguous", i, i-1)
				}
			}
		}
	}
}

// Nothing about fused groups (the Metal-only kind 6) may leak into a bundle whose reader never asked for them: every
// non-Metal target writes the same bytes as the plain target.
func TestGIWFused_nonMetalTargetIsUnchanged(t *testing.T) {
	src := fusedFixture(t)
	plain, err := SerializeWeightsForTarget(src, "fused", GIWTargetNone)
	if err != nil {
		t.Fatal(err)
	}
	for _, tgt := range []GIWTarget{GIWTargetNone, GIWTargetCUDA, GIWTargetWebGPU} {
		now, err := SerializeWeightsForTarget(src, "fused", tgt)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(now, plain) {
			t.Errorf("target %q: bytes differ from the plain target's (%d vs %d) — a non-Metal bundle carries target-specific content", tgt, len(now), len(plain))
		}
		if v := binary.LittleEndian.Uint32(now[len(giwMagic):]); v != giwVersion {
			t.Errorf("target %q: version %d, want %d", tgt, v, giwVersion)
		}
		if bytes.Contains(now, []byte{6, 8, 0, 0, 0, 64, 0, 0, 0, 32, 0, 0, 0}) {
			t.Errorf("target %q: a kind-6 record in a non-Metal blob", tgt)
		}
	}
}

// A group with a member that cannot fuse (an int8 tensor; an absent V on a K=V layer) is written as
// ordinary records — no kind 6 — and still round-trips.
func TestGIWFused_ineligibleGroupFallsBack(t *testing.T) {
	src := fusedFixture(t)
	src.Layers[0].UpProj = synthInt8(16, 64, 13) // gate int4 + up int8: not fusable
	src.Layers[0].VProj = linalg.WeightMat{}     // absent V
	blob, err := SerializeWeightsForTarget(src, "fallback", GIWTargetMetal)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(blob, []byte{6, 8, 0, 0, 0, 64, 0, 0, 0, 32, 0, 0, 0}) || bytes.Contains(blob, []byte{6, 16, 0, 0, 0, 64, 0, 0, 0, 32, 0, 0, 0}) {
		t.Error("an ineligible group was written as kind 6")
	}
	// Scan mode reads the records without the arch check: a llama layer with no V is not a loadable bundle, but the absent
	// member must still round-trip through the writer's fallback.
	got, err := giwcodec.WalkSerializedWeights(blob, false, nil, nil, true, false, ErrLoadAborted)
	if err != nil {
		t.Fatalf("walkSerializedWeights: %v", err)
	}
	sameMat(t, "Q", &src.Layers[0].QProj, &got.Layers[0].QProj)
	sameMat(t, "Gate", &src.Layers[0].GateProj, &got.Layers[0].GateProj)
	if got.Layers[0].VProj.Rows() != 0 {
		t.Error("an absent V came back present")
	}
}

// The group block is inside the CRC'd payload, and a truncated block is an error, not a panic or a
// short read that decodes as garbage.
func TestGIWFused_blockIsCheckedAndTruncationIsRefused(t *testing.T) {
	src := fusedFixture(t)
	blob, err := SerializeWeightsForTarget(src, "fused-crc", GIWTargetMetal)
	if err != nil {
		t.Fatal(err)
	}
	q := int4Bytes(t, &src.Layers[0].QProj)
	i := bytes.Index(blob, q)
	if i < 0 {
		t.Fatal("could not find the Q nibbles in the blob")
	}
	blob[i] ^= 0xFF
	if _, err := LoadSerializedWeights(blob); err == nil {
		t.Fatal("a corrupted nibble in the group block was not caught by the CRC")
	}
	blob[i] ^= 0xFF
	if _, err := LoadSerializedWeights(blob); err != nil {
		t.Fatalf("restoring the byte did not restore a loadable blob: %v", err)
	}
	for _, cut := range []int{len(blob) - 1, len(blob) - 40, i + len(q)/2, i} {
		if _, err := LoadSerializedWeights(blob[:cut]); err == nil {
			t.Errorf("a blob truncated to %d of %d bytes loaded", cut, len(blob))
		}
	}
}

// The group block's padding is a function of the position after the members' scale arrays, which the
// model-level fixtures (whose shapes the loader validates against the arch) always leave on a 16-byte
// boundary — so a writer or reader that dropped the pad would pass them. Drive the writer and reader
// directly, at every starting alignment and with shapes whose last scale array ends off-boundary.
func TestGIWFused_blockPaddingAtEveryAlignment(t *testing.T) {
	for _, shape := range [][]int{{6, 3, 3}, {5, 3}, {1, 1, 1}, {7, 2}, {3, 5, 9}} { // rows per member; K = 64
		for lead := range 16 { // bytes already in the blob before the group: every alignment
			ms := make([]linalg.WeightMat, len(shape))
			ptrs := make([]*linalg.WeightMat, len(shape))
			for i, rows := range shape {
				ms[i] = synthInt4(rows, 64, 32, float32(i+1))
				ptrs[i] = &ms[i]
			}
			w := &giwWriter{Writer: giwcodec.Writer{Target: GIWTargetMetal}}
			w.Raw(make([]byte, lead))
			w.FusedGroup(ptrs...)
			w.Raw([]byte{0xAB, 0xCD}) // a trailer: the reader must stop exactly at the group's end

			r := &giwReader{Reader: giwcodec.Reader{Data: w.Buf, Off: lead}}
			got := make([]linalg.WeightMat, len(shape))
			gp := make([]*linalg.WeightMat, len(shape))
			for i := range got {
				gp[i] = &got[i]
			}
			r.FusedGroup(gp...)
			if r.Err != nil {
				t.Fatalf("shape %v lead %d: %v", shape, lead, r.Err)
			}
			if r.Off != len(w.Buf)-2 {
				t.Errorf("shape %v lead %d: reader stopped at %d, group ends at %d", shape, lead, r.Off, len(w.Buf)-2)
			}
			for i := range got {
				sameMat(t, "member", &ms[i], &got[i])
				q4 := int4Bytes(t, &got[i])
				at := int(uintptr(unsafe.Pointer(&q4[0])) - uintptr(unsafe.Pointer(&w.Buf[0])))
				if at%16 != 0 {
					t.Errorf("shape %v lead %d member %d: nibbles at blob offset %d, not 16-aligned", shape, lead, i, at)
				}
				if i > 0 {
					prev := int4Bytes(t, &got[i-1])
					if uintptr(unsafe.Pointer(&prev[0]))+uintptr(len(prev)) != uintptr(unsafe.Pointer(&q4[0])) {
						t.Errorf("shape %v lead %d: members %d and %d are not adjacent", shape, lead, i-1, i)
					}
				}
				// The member's binary16 scales are the source's, and the members' scale arrays are one contiguous run
				// starting 16-aligned.
				f16, want := got[i].Int4ScalesF16(), ms[i].Int4ScalesF16()
				if len(f16) != len(want) {
					t.Fatalf("shape %v lead %d member %d: %d scales, want %d", shape, lead, i, len(f16), len(want))
				}
				for j := range want {
					if f16[j] != want[j] {
						t.Fatalf("shape %v lead %d member %d: scale %d = %#x, want %#x", shape, lead, i, j, f16[j], want[j])
					}
				}
				at16 := int(uintptr(unsafe.Pointer(&f16[0])) - uintptr(unsafe.Pointer(&w.Buf[0])))
				if i == 0 && at16%16 != 0 {
					t.Errorf("shape %v lead %d: scale block at blob offset %d, not 16-aligned", shape, lead, at16)
				}
				if i > 0 {
					pf := got[i-1].Int4ScalesF16()
					if uintptr(unsafe.Pointer(&pf[0]))+uintptr(2*len(pf)) != uintptr(unsafe.Pointer(&f16[0])) {
						t.Errorf("shape %v lead %d: scales of members %d and %d are not adjacent", shape, lead, i-1, i)
					}
				}
			}
		}
	}
}

// int8FusedFixture is fusedFixture with every fused group int8, the first W8A8 and the second weight-only.
func int8FusedFixture(t *testing.T) *darch.Weights {
	t.Helper()
	w := wideTinyLlama(t)
	l := &w.Layers[0]
	for i, m := range []*linalg.WeightMat{&l.QProj, &l.KProj, &l.VProj} {
		s := synthInt8(m.Rows(), 64, float32(3+2*i))
		q8, sc, _, _ := s.Int8()
		*m = linalg.WrapInt8(q8, sc, m.Rows(), 64, true)
	}
	l.GateProj, l.UpProj = synthInt8(16, 64, 9), synthInt8(16, 64, 11)
	return w
}

func sameInt8(t *testing.T, name string, a, b *linalg.WeightMat) {
	t.Helper()
	aq, as, aw, aok := a.Int8()
	bq, bs, bw, bok := b.Int8()
	if !aok || !bok || aw != bw || a.Rows() != b.Rows() || a.Cols() != b.Cols() || !slices.Equal(aq, bq) || !sameF32(as, bs) {
		t.Errorf("%s: differs after the round trip", name)
	}
}

// int8 groups get int4 groups' layout (kind 13): an exact round trip, W8A8 flag included, with each group's codes one 16-aligned run in
// the mapping. No other target's bundle changes.
func TestGIWFused_int8RoundTripAndAdjacency(t *testing.T) {
	src := int8FusedFixture(t)
	blob, err := SerializeWeightsForTarget(src, "fused8", GIWTargetMetal)
	if err != nil {
		t.Fatal(err)
	}
	header := []byte{13, 8, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 1} // kind 13, rows 8 (Q), cols 64, group 0, W8A8
	if !bytes.Contains(blob, header) {
		t.Fatal("no kind-13 record in a metal-target blob: the fused path did not engage")
	}
	view, cleanup := writeAndMap(t, blob)
	defer cleanup()
	got, err := LoadSerializedWeights(view)
	if err != nil {
		t.Fatalf("LoadSerializedWeights: %v", err)
	}
	gl, sl := &got.Layers[0], &src.Layers[0]
	for name, p := range map[string][2]*linalg.WeightMat{
		"Q": {&sl.QProj, &gl.QProj}, "K": {&sl.KProj, &gl.KProj}, "V": {&sl.VProj, &gl.VProj},
		"Gate": {&sl.GateProj, &gl.GateProj}, "Up": {&sl.UpProj, &gl.UpProj},
	} {
		sameInt8(t, name, p[0], p[1])
	}
	for _, grp := range [][]*linalg.WeightMat{{&gl.QProj, &gl.KProj, &gl.VProj}, {&gl.GateProj, &gl.UpProj}} {
		var end uintptr
		for i, m := range grp {
			q8, _, _, _ := m.Int8()
			at := unsafe.Pointer(&q8[0])
			if !within(at, view) || uintptr(at)%16 != 0 {
				t.Errorf("member %d's codes are not a 16-aligned alias of the mapping", i)
			}
			if i > 0 && uintptr(at) != end {
				t.Errorf("member %d does not start where member %d ends", i, i-1)
			}
			end = uintptr(at) + uintptr(len(q8))
		}
	}
	plain, err := SerializeWeightsForTarget(src, "fused8", GIWTargetNone)
	if err != nil {
		t.Fatal(err)
	}
	for _, tgt := range []GIWTarget{GIWTargetCUDA, GIWTargetWebGPU} {
		if now, err := SerializeWeightsForTarget(src, "fused8", tgt); err != nil || !bytes.Equal(now, plain) {
			t.Errorf("target %q: bytes differ from the plain target's (err %v)", tgt, err)
		}
	}
	if bytes.Contains(plain, header) {
		t.Error("a kind-13 record in a non-Metal blob")
	}
}

// The int8 group's two blocks are padded by position, at every starting alignment, and a truncated group or one whose members disagree
// on their kind is an error.
func TestGIWFused_int8BlockPaddingAndRefusals(t *testing.T) {
	for _, shape := range [][]int{{6, 3, 3}, {5, 3}, {1, 1, 1}} { // rows per member; K = 48, a multiple of 16 and not of 32
		for lead := range 16 {
			ms, got := make([]linalg.WeightMat, len(shape)), make([]linalg.WeightMat, len(shape))
			var mp, gp []*linalg.WeightMat
			for i, rows := range shape {
				ms[i] = synthInt8(rows, 48, float32(i+1))
				mp, gp = append(mp, &ms[i]), append(gp, &got[i])
			}
			w := &giwWriter{Writer: giwcodec.Writer{Target: GIWTargetMetal}}
			w.Raw(make([]byte, lead))
			w.FusedGroup(mp...)
			if w.Buf[lead] != 13 {
				t.Fatalf("shape %v: written as kind %d, want 13", shape, w.Buf[lead])
			}
			w.Raw([]byte{0xAB, 0xCD})
			r := &giwReader{Reader: giwcodec.Reader{Data: w.Buf, Off: lead}}
			if r.FusedGroup(gp...); r.Err != nil || r.Off != len(w.Buf)-2 {
				t.Fatalf("shape %v lead %d: reader stopped at %d of %d: %v", shape, lead, r.Off, len(w.Buf)-2, r.Err)
			}
			for i := range got {
				sameInt8(t, "member", &ms[i], &got[i])
				q8, _, _, _ := got[i].Int8()
				if at := uintptr(unsafe.Pointer(&q8[0])) - uintptr(unsafe.Pointer(&w.Buf[0])); at%16 != 0 {
					t.Errorf("shape %v lead %d member %d: codes at blob offset %d, not 16-aligned", shape, lead, i, at)
				}
			}
			for cut := lead; cut < len(w.Buf)-2; cut += 7 {
				r := &giwReader{Reader: giwcodec.Reader{Data: w.Buf[:cut], Off: lead}}
				if r.FusedGroup(gp...); r.Err == nil {
					t.Fatalf("shape %v: a group cut to %d of %d bytes read without an error", shape, cut, len(w.Buf)-2)
				}
			}
			mixed := bytes.Clone(w.Buf)
			mixed[lead+14], mixed[lead+14+9] = 6, 32 // the second member's kind and group
			r = &giwReader{Reader: giwcodec.Reader{Data: mixed, Off: lead}}
			if r.FusedGroup(gp...); r.Err == nil {
				t.Fatalf("shape %v: a group mixing kinds 13 and 6 read without an error", shape)
			}
		}
	}
}
