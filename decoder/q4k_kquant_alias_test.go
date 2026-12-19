package decoder

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// TestQ4KDirectLoad_everyKQuantAliases: a q4k CPU load of a Llama-family .gguf keeps its Q5_K, Q6_K and Q8_0 projections as
// slices of the file's mapping, q and k included, as it does Q4_K ones: no block is copied to the heap. Its logits are those
// of a copying, half-split load bit for bit, and HalfSplitQK gives that load's q and k. A Q4_0 projection loads at int8; q and k
// of that type are in the file's order when another layer's are kept as stored.
func TestQ4KDirectLoad_everyKQuantAliases(t *testing.T) {
	if !linalg.KQuantNative() || !linalg.Q8_0Native() {
		t.Skip("no kernel for these kinds on this CPU: a q4k load widens them to int8")
	}
	every := func(typ string) func(int, string) string { return func(int, string) string { return typ } }
	for _, c := range []struct {
		name   string
		typeOf func(layer int, name string) string
		pairs  bool
	}{
		{"Q5_K", every("Q5_K"), true},
		{"Q6_K", every("Q6_K"), true},
		{"Q8_0", every("Q8_0"), true},
		{"Q4_0", every("Q4_0"), false},
		{"mixed", func(l int, name string) string {
			switch {
			case l == 0 && name == "attn_q", name == "ffn_up":
				return "Q4_0"
			case l == 1 && name == "attn_k", name == "ffn_gate":
				return "Q8_0"
			case name == "attn_v", name == "attn_q":
				return "Q6_K"
			case name == "ffn_down":
				return "Q5_K"
			}
			return "Q4_K"
		}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := filepath.Join(t.TempDir(), "llama.gguf")
			llamaGGUF(t, p, 2, 7, c.typeOf)
			opts := Options{Backend: "cpu", Quant: "q4k", DirectLoad: true}
			m, err := Load(p, opts)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			raw, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			copied, err := LoadGGUFBytes(raw, opts)
			if err != nil {
				t.Fatal(err)
			}
			defer copied.Close()
			if m.w.Arch.QKPairs != c.pairs || copied.w.Arch.QKPairs {
				t.Fatalf("pair order: direct load %v, load from bytes %v; want %v, false", m.w.Arch.QKPairs, copied.w.Arch.QKPairs, c.pairs)
			}

			for l := range m.w.Layers {
				lw := &m.w.Layers[l]
				for name, w := range map[string]*linalg.WeightMat{"attn_q": &lw.QProj, "attn_k": &lw.KProj, "attn_v": &lw.VProj,
					"attn_output": &lw.OProj, "ffn_gate": &lw.GateProj, "ffn_up": &lw.UpProj, "ffn_down": &lw.DownProj} {
					typ := c.typeOf(l, name)
					if typ == "Q4_0" {
						if w.Kind() != "int8" {
							t.Errorf("layer %d %s: a Q4_0 tensor is held as %s", l, name, w.Kind())
						}
						continue
					}
					held, stored := w.Q4K, m.w.GGUF.Q4KRaw
					switch typ {
					case "Q5_K":
						held, stored = w.Q5K, m.w.GGUF.Q5KRaw
					case "Q6_K":
						held, stored = w.Q6K, m.w.GGUF.Q6KRaw
					case "Q8_0":
						held, stored = w.Q8_0, m.w.GGUF.Q8_0Raw
					}
					blocks, ok := held()
					_, file, inFile, err := stored(fmt.Sprintf("blk.%d.%s.weight", l, name))
					if !ok || !inFile || err != nil {
						t.Fatalf("layer %d %s: held as %s, stored as %s (%v)", l, name, w.Kind(), typ, err)
					}
					if len(blocks) != len(file) || unsafe.SliceData(blocks) != unsafe.SliceData(file) {
						t.Errorf("layer %d %s: the %s blocks are a heap copy, not the file's mapping", l, name, typ)
					}
				}
			}

			// At the fixture's own scale the softmax is near one-hot, and a wrong score would not show.
			for _, x := range []*Model{m, copied} {
				x.w.Arch.AttnScale /= 64
				x.prog = buildProgram(x.w.Arch, x.w.HasExperts)
			}
			got, want := qkPairLogits(t, m), qkPairLogits(t, copied)
			for i := range want {
				if !sameBits(got[i], want[i]) {
					t.Errorf("position %d: logits differ from the half-split load's", i)
				}
			}
			d8bCompare(t, m, copied)

			split, err := m.w.HalfSplitQK()
			if err != nil {
				t.Fatal(err)
			}
			for l := range split.Layers {
				a, b := &split.Layers[l], &copied.w.Layers[l]
				if !sameRowsAndKind(&a.QProj, &b.QProj) || !sameRowsAndKind(&a.KProj, &b.KProj) {
					t.Errorf("layer %d: HalfSplitQK's q/k differ from the half-split load's", l)
				}
			}
		})
	}
}

// sameRowsAndKind reports whether a and b are the same kind and give the same rows bit for bit.
func sameRowsAndKind(a, b *linalg.WeightMat) bool {
	if a.Kind() != b.Kind() || a.Rows() != b.Rows() || a.Cols() != b.Cols() {
		return false
	}
	ra, rb := make([]float32, a.Cols()), make([]float32, b.Cols())
	for r := range a.Rows() {
		a.Row(r, ra)
		b.Row(r, rb)
		if !sameBits(ra, rb) {
			return false
		}
	}
	return true
}
