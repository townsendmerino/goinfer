package decoder

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/linalg"
)

// ggufParse splits a GGUF v3 file whose tensors are all F32 into its metadata entries and tensors, so a test can re-encode
// some tensors and write it back with buildGGUFRaw.
func ggufParse(t *testing.T, raw []byte) ([]ggufKV, []ggufRawTensor) {
	t.Helper()
	p := 0
	u32 := func() uint32 { v := binary.LittleEndian.Uint32(raw[p:]); p += 4; return v }
	u64 := func() uint64 { v := binary.LittleEndian.Uint64(raw[p:]); p += 8; return v }
	str := func() string { n := int(u64()); s := string(raw[p : p+n]); p += n; return s }
	size := map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
	var skip func(typ uint32)
	skip = func(typ uint32) {
		switch typ {
		case gtString:
			str()
		case gtArray:
			et, n := u32(), u64()
			for range n {
				skip(et)
			}
		default:
			p += size[typ]
		}
	}
	if u32() != 0x46554747 || u32() != 3 {
		t.Fatal("not a GGUF v3 file")
	}
	nT, nKV := u64(), u64()
	kvs := make([]ggufKV, nKV)
	for i := range kvs {
		kvs[i].key, kvs[i].typ = str(), u32()
		start := p
		skip(kvs[i].typ)
		kvs[i].val = raw[start:p]
		if kvs[i].key == "general.alignment" {
			t.Fatal("ggufParse assumes the default 32-byte alignment")
		}
	}
	ts := make([]ggufRawTensor, nT)
	offs := make([]uint64, nT)
	for i := range ts {
		ts[i].name = str()
		ts[i].dims = make([]uint64, u32())
		for d := range ts[i].dims {
			ts[i].dims[d] = u64()
		}
		ts[i].typ, offs[i] = u32(), u64()
		if ts[i].typ != 0 {
			t.Fatalf("ggufParse reads F32 tensors only; %q is type %d", ts[i].name, ts[i].typ)
		}
	}
	data := (p + 31) &^ 31
	for i := range ts {
		n := 4
		for _, d := range ts[i].dims {
			n *= int(d)
		}
		ts[i].data = raw[data+int(offs[i]) : data+int(offs[i])+n]
	}
	return kvs, ts
}

// nativeTinyKinds is the native kind each physical layer of the rewritten tiny Inkling 2 stores its gate/up experts in: the
// kinds whose block fits its 64-wide rows (the IQ kinds need 256 and are covered in wbuild).
var nativeTinyKinds = []struct {
	kind              linalg.Kind
	typ               uint32
	blockElems, bytes int
}{{linalg.KindQ2_0, 42, 64, 18}, {linalg.KindMXFP4, 39, 32, 17}, {linalg.KindNVFP4, 40, 64, 36}}

// nativeTinyGGUF writes the tiny Inkling 2 with every layer's ffn_gate_up_exps re-encoded as random blocks of a native kind
// (nativeTinyKinds, by layer) and, on even layers, a per-expert weight scale; ffn_down_exps stays F32 (its 16-wide rows fit
// no native block). Returns its path.
func nativeTinyGGUF(t *testing.T) string {
	t.Helper()
	raw, err := os.ReadFile(inkling2TinyDir + "/inkling2-loop-tiny.gguf")
	if err != nil {
		t.Fatal(err)
	}
	kvs, ts := ggufParse(t, raw)
	r := rand.New(rand.NewPCG(3, 9))
	var out []ggufRawTensor
	layer := 0
	for _, tn := range ts {
		if !strings.HasSuffix(tn.name, ".ffn_gate_up_exps.weight") {
			out = append(out, tn)
			continue
		}
		k := nativeTinyKinds[layer%len(nativeTinyKinds)]
		n := 1
		for _, d := range tn.dims {
			n *= int(d)
		}
		blk := make([]byte, n/k.blockElems*k.bytes)
		for i := range blk {
			blk[i] = byte(r.Uint32())
		}
		for b := 0; b < len(blk); b += k.bytes {
			switch k.kind {
			case linalg.KindMXFP4:
				blk[b] = byte(120 + r.IntN(8))
			case linalg.KindNVFP4:
				for s := range 4 {
					blk[b+s] = byte(0x30 + r.IntN(16))
				}
			default:
				binary.LittleEndian.PutUint16(blk[b:], []uint16{0x2400, 0x2800, 0x2C00}[r.IntN(3)])
			}
		}
		out = append(out, ggufRawTensor{tn.name, tn.dims, k.typ, blk})
		if layer%2 == 0 {
			nExp := int(tn.dims[2])
			sb := make([]byte, 4*nExp)
			for e := range nExp {
				binary.LittleEndian.PutUint32(sb[4*e:], math.Float32bits(0.5+0.25*float32(e)))
			}
			out = append(out, ggufRawTensor{strings.TrimSuffix(tn.name, ".weight") + ".scale", []uint64{uint64(nExp)}, 0, sb})
		}
		layer++
	}
	if layer == 0 {
		t.Fatal("no ffn_gate_up_exps tensor in the tiny fixture")
	}
	path := filepath.Join(t.TempDir(), "inkling2-native-tiny.gguf")
	if err := os.WriteFile(path, buildGGUFRaw(kvs, out), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestNativeExperts_tinyInkling2: Options.NativeExperts keeps the rewritten tiny Inkling 2's gate/up experts in their native
// kinds, holding exactly the values the plain f32 load dequantizes and scales, and the CPU decode through them tracks the
// f32 load's logits to rounding (only the dot order differs); at int8 it loads and decodes too. Close releases the mapping.
func TestNativeExperts_tinyInkling2(t *testing.T) {
	path := nativeTinyGGUF(t)
	plain, err := Load(path, Options{Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer plain.Close()
	native, err := Load(path, Options{Quant: "f32", DirectLoad: true, NativeExperts: true, Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	if native.w.GGUF == nil {
		t.Fatal("the native load does not hold the GGUF mapping its experts alias")
	}
	kinds := map[linalg.Kind]int{}
	got, want := make([]float32, plain.w.Arch.HiddenDim), make([]float32, plain.w.Arch.HiddenDim)
	for l := range native.w.Layers {
		for e := range native.w.Layers[l].Experts {
			ne, pe := &native.w.Layers[l].Experts[e], &plain.w.Layers[l].Experts[e]
			for _, pair := range [][2]*linalg.WeightMat{{&ne.Gate, &pe.Gate}, {&ne.Up, &pe.Up}} {
				n, p := pair[0], pair[1]
				if !linalg.IsGGMLKind(n.Kind()) {
					t.Fatalf("layer %d expert %d: gate/up kind %s, want a native kind", l, e, n.Kind())
				}
				kinds[n.Kind()]++
				for row := range n.Rows() {
					n.Row(row, got)
					p.Row(row, want)
					for j := range got {
						if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
							t.Fatalf("layer %d expert %d %s row %d [%d] = %v, the f32 load holds %v", l, e, n.Kind(), row, j, got[j], want[j])
						}
					}
				}
			}
			if ne.Down.Kind() != "f32" {
				t.Fatalf("layer %d expert %d: down is %s; an F32 tensor stays as the load's quant", l, e, ne.Down.Kind())
			}
		}
	}
	if len(kinds) != len(nativeTinyKinds) {
		t.Fatalf("native kinds held: %v, want all of %d", kinds, len(nativeTinyKinds))
	}

	toks := []int{1, 5, 9, 17, 33, 2, 64, 7}
	pc, nc := plain.NewCache(len(toks)), native.NewCache(len(toks))
	for i, tok := range toks {
		pl, _, err := plain.ForwardCapture(tok, pc, nil)
		if err != nil {
			t.Fatal(err)
		}
		nl, _, err := native.ForwardCapture(tok, nc, nil)
		if err != nil {
			t.Fatal(err)
		}
		var dot, pp, nn float64
		pa, na := 0, 0
		for j := range pl {
			dot += float64(pl[j]) * float64(nl[j])
			pp += float64(pl[j]) * float64(pl[j])
			nn += float64(nl[j]) * float64(nl[j])
			if pl[j] > pl[pa] {
				pa = j
			}
			if nl[j] > nl[na] {
				na = j
			}
		}
		if cos := dot / math.Sqrt(pp*nn); cos < 0.99999 || pa != na {
			t.Fatalf("position %d: cosine %.8f, argmax %d vs the f32 load's %d", i, cos, na, pa)
		}
	}

	// The paths the option grid marks n/a for NativeExperts: Inkling 2, the one family whose loader builds native experts,
	// takes no batched prefill, no batched CPU decode and no speculative verify.
	if native.canBatchN(4) || native.cpuBatchModelEligible() == nil || native.specRollbackSafe() {
		t.Fatalf("native Inkling 2: canBatchN %v, batched CPU decode eligible %v, spec rollback safe %v; the option grid's n/a cells for NativeExperts need tests",
			native.canBatchN(4), native.cpuBatchModelEligible() == nil, native.specRollbackSafe())
	}

	native.Close()
	if native.w.GGUF != nil {
		t.Fatal("Close left the native experts' mapping open")
	}

	q8, err := Load(path, Options{Quant: "int8", DirectLoad: true, NativeExperts: true})
	if err != nil {
		t.Fatal(err)
	}
	defer q8.Close()
	logits, _, err := q8.ForwardCapture(toks[0], q8.NewCache(1), nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatal("int8 + native experts: non-finite logit")
		}
	}
}

// TestNativeExperts_refusals: Load refuses NativeExperts off the CPU backend, with q4k, on a .giw or safetensors source,
// and on a file in which it would build no native tensor (it is never inert).
func TestNativeExperts_refusals(t *testing.T) {
	path := nativeTinyGGUF(t)
	for _, c := range []struct {
		name, path string
		opts       Options
		want       string
	}{
		{"cuda", path, Options{Quant: "int8", DirectLoad: true, NativeExperts: true, Backend: "cuda"}, "cpu backend only"},
		{"q4k", path, Options{Quant: "q4k", DirectLoad: true, NativeExperts: true}, "q4k"},
		{"no native tensor", inkling2TinyDir + "/inkling2-loop-tiny.gguf", Options{Quant: "f32", DirectLoad: true, NativeExperts: true}, "no expert tensor"},
		{"giw", filepath.Join(t.TempDir(), "absent.giw"), Options{Quant: "int8", NativeExperts: true}, "needs a .gguf"},
		{"safetensors", "../testdata/phi3-tiny", Options{Quant: "int8", DirectLoad: true, NativeExperts: true}, "needs a .gguf"},
	} {
		m, err := Load(c.path, c.opts)
		if err == nil {
			m.Close()
			t.Fatalf("%s: loaded; want a refusal", c.name)
		}
		if !strings.Contains(err.Error(), c.want) {
			t.Fatalf("%s: err = %v, want it to name %q", c.name, err, c.want)
		}
	}
}
