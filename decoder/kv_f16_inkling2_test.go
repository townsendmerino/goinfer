package decoder

import (
	"math"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

const inkling2TinyGGUF = inkling2TinyDir + "/inkling2-loop-tiny.gguf"

// TestKVF16_inkling2Delivered: an explicit f16 CPU cache request on Inkling 2 (Options.KVQuant "f16") loads, builds an f16 cache
// that holds half the f32 cache's K/V bytes, and decodes to the logits, bit for bit, of the f32 path with every stored row rounded
// to f16 by hand (gate F1's bar), through Model.forward over every visit of the looped core.
func TestKVF16_inkling2Delivered(t *testing.T) {
	m, err := Load(inkling2TinyGGUF, Options{Quant: "f32", KVQuant: "f16"})
	if err != nil {
		t.Fatalf("Load with KVQuant f16: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	if got := m.CPUKVPrecision(); got != "f16" {
		t.Fatalf("CPUKVPrecision = %q, want f16", got)
	}
	base, err := Load(inkling2TinyGGUF, Options{Quant: "f32"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { base.Close() })
	_, ref := f1Arms(base)
	_, _, _, _, _, _, vocab := m.Dims()
	ids := f1IDs(24, vocab)

	decode := func(mm *Model) ([][]float32, *KVCache) {
		c := mm.NewCache(len(ids))
		var out [][]float32
		for _, id := range ids {
			lg, err := mm.forward(id, c)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, append([]float32(nil), lg...))
		}
		return out, c
	}
	f16, cH := decode(m)
	f32, c32 := decode(base)
	rounded, _ := decode(ref)
	if cH.c.Quant != kvqF16 || c32.c.Quant != kvqF32 {
		t.Fatalf("caches are %d and %d, want f16 and f32", cH.c.Quant, c32.c.Quant)
	}
	bH, b32 := cH.c.RowPadBytesHeld(), c32.c.RowPadBytesHeld()
	t.Logf("K/V bytes held after %d positions: f16 %d, f32 %d", len(ids), bH, b32)
	if bH == 0 || 2*bH != b32 {
		t.Errorf("the f16 cache holds %d K/V bytes, want half the f32 cache's %d", bH, b32)
	}
	if d := f1Diff(f16, rounded); d != 0 {
		t.Errorf("the f16 cache's logits differ from the f16-rounded f32 path in %d values", d)
	}
	// Against the unrounded f32 cache: reported, not gated (gate F1's bar is the hand-rounded reference above).
	agree := 0
	for p := range f16 {
		var mx float64
		for j := range f16[p] {
			mx = max(mx, math.Abs(float64(f16[p][j]-f32[p][j])))
		}
		a, b := argmaxF32(f16[p]), argmaxF32(f32[p])
		if a == b {
			agree++
		}
		t.Logf("position %2d: max |logit f16 - f32| %.3g, argmax %d / %d", p, mx, a, b)
	}
	t.Logf("argmax agrees with the f32 cache at %d of %d positions", agree, len(f16))
}

// TestKVF16_inkling2AutoIsF16: under auto (Options.KVQuant "auto", what serve and goinfer-chat pass with no --kv), Inkling 2's CPU
// cache is f16, and an explicit f32 request (--kv f32) still builds an f32 cache.
func TestKVF16_inkling2AutoIsF16(t *testing.T) {
	for _, c := range []struct {
		kv   string
		want string
		q    cpuengine.KVQuant
	}{{"auto", "f16", kvqF16}, {"f32", "f32", kvqF32}} {
		m, err := Load(inkling2TinyGGUF, Options{Quant: "f32", Backend: "cpu", KVQuant: c.kv})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		if got, why := ResolveKV("cpu", m.w.Arch, m.opts); got != c.want {
			t.Errorf("KVQuant=%s: ResolveKV = %q (%q), want %s", c.kv, got, why, c.want)
		}
		if kc := m.NewCache(8); kc.c.Quant != c.q || m.CPUKVPrecision() != c.want {
			t.Errorf("KVQuant=%s built a %d cache (CPUKVPrecision %q), want %s", c.kv, kc.c.Quant, m.CPUKVPrecision(), c.want)
		}
	}
}
