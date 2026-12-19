package decoder

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

func q8_0Llama(t *testing.T) string {
	t.Helper()
	if !linalg.Q8_0Native() {
		t.Skip("no Q8_0 kernel on this CPU: a q4k load widens Q8_0 to int8")
	}
	p := filepath.Join(t.TempDir(), "llama-q8_0.gguf")
	llamaGGUF(t, p, 2, 11, func(int, string) string { return "Q8_0" })
	old := time.Now().Add(-time.Hour) // a sidecar is fresh only when strictly newer than its source
	if err := os.Chtimes(p, old, old); err != nil {
		t.Fatal(err)
	}
	return p
}

// TestQ4KDirectLoad_q8_0Scope: a direct CPU q4k load keeps Q8_0 projections as stored, with logits closer to an f32 load's than
// int8's are. Another quant, a q4k load through a .giw, and a load that stands in for one hold them at int8.
func TestQ4KDirectLoad_q8_0Scope(t *testing.T) {
	mem1NeedsSidecarPlatform(t)
	sidecarDefaultOn(t)
	p := q8_0Llama(t)
	load := func(o Options) *Model {
		o.Backend = "cpu"
		m, err := Load(p, o)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}
	kept := load(Options{Quant: "q4k", DirectLoad: true})
	widened := load(Options{Quant: "q4k", DirectLoad: true, SidecarFor: "cpu"})
	for _, c := range []struct {
		name string
		m    *Model
		want linalg.Kind
	}{
		{"q4k direct", kept, linalg.KindQ8_0},
		{"q4k, standing in for a .giw", widened, linalg.KindInt8},
		{"int8int8 direct", load(Options{Quant: "int8int8", DirectLoad: true}), linalg.KindInt8},
		{"q4k", load(Options{Quant: "q4k"}), linalg.KindInt8},
	} {
		for l := range c.m.w.Layers {
			if got := c.m.w.Layers[l].DownProj.Kind(); got != c.want {
				t.Errorf("%s: layer %d ffn_down is %s, want %s", c.name, l, got, c.want)
			}
		}
	}
	if got := kept.Quant(); got != "q4k" {
		t.Errorf("a load that kept Q8_0 reports quant %q, want q4k", got)
	}
	ref := d8bLogits(t, load(Options{DirectLoad: true}))
	eK, eW := relL2(d8bLogits(t, kept), ref), relL2(d8bLogits(t, widened), ref)
	t.Logf("logits rel L2 vs f32: kept %.3g, int8 %.3g", eK, eW)
	if !(eK < eW) {
		t.Errorf("the kept Q8_0 logits are not closer to f32 than int8's: %.3g vs %.3g", eK, eW)
	}
}

// TestQ4KDirectLoad_q8_0NotSerialized: no .giw kind holds Q8_0 blocks, so writing a bundle of a load that kept them is refused.
func TestQ4KDirectLoad_q8_0NotSerialized(t *testing.T) {
	m, err := Load(q8_0Llama(t), Options{Backend: "cpu", Quant: "q4k", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, err := SerializeWeights(m.w, "q80"); err == nil || !strings.Contains(err.Error(), "q8_0") {
		t.Errorf("serializing a load holding Q8_0 blocks: err %v, want a refusal naming the kind", err)
	}
}

// TestQ4KDirectLoad_q8_0Price: the fit guard prices a kept Q8_0 projection at its stored bytes, which are what the model counts.
func TestQ4KDirectLoad_q8_0Price(t *testing.T) {
	p := q8_0Llama(t)
	m, err := Load(p, Options{Backend: "cpu", Quant: "q4k", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var held int64
	for l := range m.w.Layers {
		lw := &m.w.Layers[l]
		for _, w := range []*linalg.WeightMat{&lw.QProj, &lw.KProj, &lw.VProj, &lw.OProj, &lw.GateProj, &lw.UpProj, &lw.DownProj} {
			if got, want := wbuild.WMBytes(w), int64(w.Rows()*w.Cols()/32*34); got != want {
				t.Fatalf("a %dx%d Q8_0 matrix counts %d bytes, want %d", w.Rows(), w.Cols(), got, want)
			}
			held += wbuild.WMBytes(w)
		}
	}
	var priced float64
	for _, name := range m.w.GGUF.Names() {
		dims, _ := m.w.GGUF.Dims(name)
		if n, ok := wbuild.Q4KKeptBytes(m.w.GGUF, name, dims, true); ok {
			priced += n
		}
		if _, ok := wbuild.Q4KKeptBytes(m.w.GGUF, name, dims, false); ok {
			t.Errorf("%s is priced as kept by a load that widens Q8_0", name)
		}
	}
	if int64(priced) != held {
		t.Errorf("priced %.0f bytes for the kept projections, the model holds %d", priced, held)
	}
	opts := Options{Backend: "cpu", Quant: "q4k", DirectLoad: true}
	direct := fitCheckFor(p, "q4k", quantQ4K, opts).weightBytes
	opts.SidecarFor = "cpu"
	if other := fitCheckFor(p, "q4k", quantQ4K, opts).weightBytes; direct <= other {
		t.Errorf("a direct load is priced at %d bytes, one that stands in for a .giw at %d: the stored blocks are the larger", direct, other)
	}
}
