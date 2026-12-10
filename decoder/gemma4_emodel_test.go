package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

const (
	gemma4EModelDir    = "../testdata/gemma4-emodel-tiny"
	gemma4EModelGolden = "../testdata/gemma4_emodel_tiny_golden.json"
)

// TestGemma4EModel_safetensorsParity is S1.1's gate: a safetensors
// Gemma 4 E-model (Per-Layer Embeddings, cross-layer KV sharing, double-wide FFNs on the shared layers) loads and its
// CPU forward matches the HF oracle at EVERY prompt position, f32: argmax equal and cosine >= 0.99999 at each, then the
// greedy continuation byte-identical. All positions, not just the last, because the KV-shared layers only differ from
// their own-KV counterparts once there is history to attend over, and the sliding window (4) is shorter than the prompt
// (12).
func TestGemma4EModel_safetensorsParity(t *testing.T) {
	raw, err := os.ReadFile(gemma4EModelGolden)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip("no golden — run go generate -run refforward ./decoder/")
	}
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		PromptIDs       []int       `json:"prompt_ids"`
		Argmax          []int       `json:"argmax"`
		Logits          [][]float64 `json:"logits"`
		NNew            int         `json:"n_new"`
		ContinuationIDs []int       `json:"continuation_ids"`
		FFNWidths       []int       `json:"ffn_widths"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(gemma4EModelDir); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no tiny checkpoint (%s) — build it with the gemma4_emodel_tiny pin script (refforward's docs/anchors.md)", gemma4EModelDir)
	}
	requireFixtureIdentity(t, gemma4EModelDir)
	m, err := Load(gemma4EModelDir, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	// The load really carries the E-model parts (a silently-skipped tensor would leave a zero WeightMat).
	g4 := m.w.Arch.Gemma4
	if g4 == nil || g4.HiddenSizePerLayerInput != 32 || g4.SharedKVLayers != 2 {
		t.Fatalf("arch: %+v, want PLE 32 and 2 shared-KV layers", g4)
	}
	if m.w.PerLayerTokenEmbed.Rows() != 256 || m.w.PerLayerModelProj.Rows() != 6*32 || len(m.w.PerLayerProjNorm) != 32 {
		t.Fatalf("model-level PLE not loaded: table %d rows, proj %d rows, norm %d", m.w.PerLayerTokenEmbed.Rows(), m.w.PerLayerModelProj.Rows(), len(m.w.PerLayerProjNorm))
	}
	for i := range m.w.Layers {
		l := &m.w.Layers[i]
		if l.PLEGate.Rows() != 32 || l.PLEProj.Rows() != m.w.Arch.HiddenDim || len(l.PostPLENorm) != m.w.Arch.HiddenDim {
			t.Fatalf("layer %d: PLE branch not loaded", i)
		}
		if w := m.w.Arch.FFNAt(i); w != g.FFNWidths[i] {
			t.Fatalf("layer %d: ffn width %d, want %d", i, w, g.FFNWidths[i])
		}
	}

	cache := m.NewCache(len(g.PromptIDs) + g.NNew)
	worst := 1.0
	for p, id := range g.PromptIDs {
		logits, err := m.forward(id, cache)
		if err != nil {
			t.Fatalf("pos %d: forward: %v", p, err)
		}
		want := g.Logits[p]
		if len(logits) != len(want) {
			t.Fatalf("pos %d: %d logits, want %d", p, len(logits), len(want))
		}
		var dot, na, nb float64
		for i, w := range want {
			a := float64(logits[i])
			dot += a * w
			na += a * a
			nb += w * w
		}
		cos := dot / math.Sqrt(na*nb)
		worst = math.Min(worst, cos)
		if got := sampling.Argmax(logits); got != g.Argmax[p] {
			t.Errorf("pos %d: argmax %d, want %d (cosine %.8f)", p, got, g.Argmax[p], cos)
		}
		if cos < 0.99999 {
			t.Errorf("pos %d: cosine %.8f < 0.99999", p, cos)
		}
	}
	t.Logf("all %d positions: worst cosine %.8f", len(g.PromptIDs), worst)

	// Greedy continuation from the cache the prompt left.
	next := g.Argmax[len(g.Argmax)-1]
	var cont []int
	for range g.NNew {
		cont = append(cont, next)
		logits, err := m.forward(next, cache)
		if err != nil {
			t.Fatal(err)
		}
		next = sampling.Argmax(logits)
	}
	for i := range cont {
		if cont[i] != g.ContinuationIDs[i] {
			t.Fatalf("continuation %v, want %v", cont, g.ContinuationIDs)
		}
	}
}

// TestGemma4EModel_residentEmbedRow is S1.2's check: the row a GPU backend receives for an E-model is
// [h ‖ PLE inputs], EmbedLen() long, where h is the scaled token embedding and the tail matches HF's own
// per-layer inputs (get_per_layer_inputs + project_per_layer_inputs, recorded by the pin script) at every prompt
// position. The oracle is HF, not gemma4PLEInputs, so a helper that drifted from the CPU forward's old inline code
// would show here even though both goinfer paths now share it. The reuse path (a caller-owned buffer)
// must produce the same row.
func TestGemma4EModel_residentEmbedRow(t *testing.T) {
	raw, err := os.ReadFile(gemma4EModelGolden)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip("no golden — run go generate -run refforward ./decoder/")
	}
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		PromptIDs []int       `json:"prompt_ids"`
		PLEInputs [][]float64 `json:"ple_inputs"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.PLEInputs) != len(g.PromptIDs) {
		t.Fatalf("golden has %d ple_inputs rows for %d prompt ids — re-run the pin script", len(g.PLEInputs), len(g.PromptIDs))
	}
	if _, err := os.Stat(gemma4EModelDir); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no tiny checkpoint (%s) — build it with the gemma4_emodel_tiny pin script (refforward's docs/anchors.md)", gemma4EModelDir)
	}
	requireFixtureIdentity(t, gemma4EModelDir)
	m, err := Load(gemma4EModelDir, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	H := m.w.Arch.HiddenDim
	LP := m.w.Arch.NumLayers * m.BackendView().Gemma4PLEDim()
	if LP != 6*32 || m.BackendView().EmbedLen() != H+LP {
		t.Fatalf("EmbedLen %d, PLE %d; want %d + %d", m.BackendView().EmbedLen(), LP, H, 6*32)
	}
	var scratch []float32
	worst := 0.0
	for p, id := range g.PromptIDs {
		row := m.embedResident(id)
		if len(row) != H+LP {
			t.Fatalf("pos %d: row length %d, want %d", p, len(row), H+LP)
		}
		h := make([]float32, H)
		m.w.Embed.Row(id, h)
		for i := range h {
			if want := h[i] * float32(m.w.Arch.EmbedScale); row[i] != want {
				t.Fatalf("pos %d: row[%d] = %v, want the scaled embedding %v", p, i, row[i], want)
			}
		}
		for i, want := range g.PLEInputs[p] {
			worst = math.Max(worst, math.Abs(float64(row[H+i])-want))
		}
		scratch = m.embedResidentInto(id, scratch)
		for i := range row {
			if scratch[i] != row[i] {
				t.Fatalf("pos %d: embedResidentInto with a reused buffer differs at %d", p, i)
			}
		}
	}
	t.Logf("PLE tail vs HF over %d positions: max |diff| %.3g", len(g.PromptIDs), worst)
	if worst > 1e-4 {
		t.Errorf("PLE tail max |diff| %.3g vs HF, want <= 1e-4 (f32)", worst)
	}
}
