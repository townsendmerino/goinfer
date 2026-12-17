package decoder

import (
	"fmt"
	"os"
	"testing"
	"unsafe"
)

// TestQ4KDirectLoad_aliasesGGUFMapping: a q4k load of a .gguf from its path keeps each projection stored as Q4_K in
// file order as a slice of the file's mapping, not a heap copy, and copies the RoPE-permuted q/k. The model computes
// what a copying load (from bytes) computes, the mapping stays open while the weights live, and Close unmaps it.
func TestQ4KDirectLoad_aliasesGGUFMapping(t *testing.T) {
	p := q4kGGUF(t, t.TempDir(), 2)
	opts := Options{Backend: "cpu", Quant: "q4k", DirectLoad: true}
	m, err := Load(p, opts)
	if err != nil {
		t.Fatal(err)
	}
	g := m.w.GGUF
	if g == nil {
		t.Fatal("Weights.GGUF is nil: no tensor aliases the mapping")
	}
	aliases := func(name string, blocks []byte) bool {
		_, raw, ok, err := g.Q4KRaw(name)
		if err != nil || !ok {
			t.Fatalf("%s: %v %v", name, ok, err)
		}
		return len(blocks) > 0 && unsafe.SliceData(blocks) == unsafe.SliceData(raw)
	}
	for l := range m.w.Layers {
		lw := &m.w.Layers[l]
		for _, c := range []struct {
			name string
			want bool
			raw  func() ([]byte, bool)
		}{
			{"attn_v", true, lw.VProj.Q4K}, {"attn_output", true, lw.OProj.Q4K}, {"ffn_gate", true, lw.GateProj.Q4K},
			{"ffn_up", true, lw.UpProj.Q4K}, {"ffn_down", true, lw.DownProj.Q4K},
			{"attn_q", false, lw.QProj.Q4K}, {"attn_k", false, lw.KProj.Q4K},
		} {
			blocks, ok := c.raw()
			if !ok {
				t.Fatalf("layer %d %s: not a Q4_K matrix", l, c.name)
			}
			if got := aliases(fmt.Sprintf("blk.%d.%s.weight", l, c.name), blocks); got != c.want {
				t.Errorf("layer %d %s: aliases the mapping %v, want %v", l, c.name, got, c.want)
			}
		}
	}

	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	copied, err := LoadGGUFBytes(raw, Options{Backend: "cpu", Quant: "q4k"})
	if err != nil {
		t.Fatal(err)
	}
	defer copied.Close()
	if copied.w.GGUF != nil {
		t.Error("a load from bytes aliased its input")
	}
	d8bCompare(t, m, copied)
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if m.w != nil && m.w.GGUF != nil {
		t.Error("Close left the mapping open")
	}
}
