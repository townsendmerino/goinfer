package decoder

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// validArch returns an Architecture that PASSES validateResolved, so each sub-test below can break exactly one thing;
// without this they would pass for whichever reason fired first.
//
// It does NOT call finalizeRoPE: the caller does, mirroring resolveArchitecture's real order (adapter → finalizeRoPE →
// validateResolved). That matters: finalizeRoPE returns early on base <= 0 WITHOUT clearing an existing table, so a
// fixture that finalized at a good base and was then mutated keeps its old table and the RoPE guard cannot fire. Harmless
// in production, where finalizeRoPE runs once on a fresh descriptor.
func validArch() *darch.Architecture {
	return &darch.Architecture{
		Name: "probe", Norm: darch.NormRMS, NormEps: 1e-5, AttnScale: 0.25,
		HiddenDim: 64, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 16, VocabSize: 32,
		RoPEGlobalBase: 10000,
	}
}

// finalized is validArch() put through the step resolveArchitecture performs before validating.
func finalized(a *darch.Architecture) *darch.Architecture { a.FinalizeRoPE(); return a }

// M-06: validateResolved checked two fields and waved through three more classes of zero that
// look legal. Each of these loads CLEAN today and fails later — in the forward, or not at all.
func TestValidateResolved_theZerosThatLookLegal(t *testing.T) {
	// The baseline must pass, or every assertion below is vacuous.
	if err := finalized(validArch()).ValidateResolved(); err != nil {
		t.Fatalf("the valid fixture is rejected: %v — every sub-test below would pass for the "+
			"wrong reason", err)
	}

	for name, tc := range map[string]struct {
		mutate func(*darch.Architecture)
		names  string
	}{
		// NaN is the sharp one: `AttnScale <= 0` is FALSE for NaN, so the old guard accepted it.
		// gemma3 with a negative query_pre_attn_scalar produces exactly this.
		"NaN AttnScale": {func(a *darch.Architecture) { a.AttnScale = math.NaN() }, "AttnScale"},
		// +Inf arrives from num_attention_heads: 0 → Pow(0, -0.5).
		"Inf AttnScale":  {func(a *darch.Architecture) { a.AttnScale = math.Inf(1) }, "AttnScale"},
		"zero HiddenDim": {func(a *darch.Architecture) { a.HiddenDim = 0 }, "HiddenDim"},
		"zero NumLayers": {func(a *darch.Architecture) { a.NumLayers = 0 }, "NumLayers"},
		"zero NumHeads":  {func(a *darch.Architecture) { a.NumHeads = 0 }, "NumHeads"},
		"zero HeadDim":   {func(a *darch.Architecture) { a.HeadDim = 0 }, "HeadDim"},
		"zero VocabSize": {func(a *darch.Architecture) { a.VocabSize = 0 }, "VocabSize"},
		// The one that panics rather than misbehaves: `group := nH/nKV` is an integer divide.
		"zero NumKVHeads": {func(a *darch.Architecture) { a.NumKVHeads = 0 }, "NumKVHeads"},
		// Not a zero, but the same divisor: 5 heads over 2 kv-heads has no grouping.
		"NumHeads not a multiple of NumKVHeads": {
			func(a *darch.Architecture) { a.NumHeads, a.NumKVHeads = 5, 2 }, "multiple"},
	} {
		t.Run(name, func(t *testing.T) {
			a := finalized(validArch())
			tc.mutate(a)
			err := a.ValidateResolved()
			if err == nil {
				t.Fatalf("accepted; the guard did not fire")
			}
			if !strings.Contains(err.Error(), tc.names) {
				t.Errorf("error %q does not name %q", err, tc.names)
			}
		})
	}
}

// The RoPE half, which is the quietest of the three: finalizeRoPE treats base <= 0 as "no
// tables" and rope.Apply is a silent no-op on an empty table, so the model generates fluent,
// POSITION-BLIND text. gpt-oss and llama4 read only the flat rope_theta, and transformers
// >=5.10 nests it under rope_parameters — a loud error for llama/mistral/qwen3, silence here.
func TestValidateResolved_positionInformationMustExist(t *testing.T) {
	a := validArch()
	a.RoPEGlobalBase = 0
	a.FinalizeRoPE() // tables stay nil — never populated, as on a real load
	err := a.ValidateResolved()
	if err == nil {
		t.Fatal("accepted an arch with no RoPE table and no learned positions — it would load " +
			"clean and generate position-blind text (M-06)")
	}
	if !strings.Contains(err.Error(), "position") {
		t.Errorf("error %q does not say what is missing", err)
	}

	// THE THREE LEGITIMATE EXEMPTIONS must still pass, or this guard breaks real families.
	// Named explicitly in the guard rather than inferred, so a family that simply FORGOT to
	// read rope_theta cannot pass by resembling one of them.
	t.Run("GPT-2 learned positions", func(t *testing.T) {
		a := validArch()
		a.RoPEGlobalBase, a.LearnedPosEmbed = 0, true
		a.FinalizeRoPE()
		if err := a.ValidateResolved(); err != nil {
			t.Errorf("learned-position arch rejected: %v", err)
		}
	})
	t.Run("Nemotron-H NoPE layers", func(t *testing.T) {
		a := validArch()
		a.RoPEGlobalBase, a.Nemotron = 0, &archparts.NemotronParams{}
		a.FinalizeRoPE()
		if err := a.ValidateResolved(); err != nil {
			t.Errorf("nemotron arch rejected: %v", err)
		}
	})
	t.Run("MLA decoupled rope", func(t *testing.T) {
		a := validArch()
		a.RoPEGlobalBase, a.MLA = 0, &archparts.MLAParams{}
		a.FinalizeRoPE()
		if err := a.ValidateResolved(); err != nil {
			t.Errorf("MLA arch rejected: %v", err)
		}
	})
}

// validGemma4 is validArch with Gemma 4 params: layers [sliding, full], global head_dim 32 with a quarter of it rotated.
func validGemma4() *darch.Architecture {
	a := validArch()
	a.LayerIsGlobal = func(i int) bool { return i%2 == 1 }
	a.Gemma4 = &archparts.Gemma4Params{GlobalHeadDim: 32, GlobalRotaryDim: 8}
	return a
}

// A Gemma 4 shared-KV layer with no source layer reads the KV cache at index -1 on its first token, and a rotary width
// over the global head_dim overruns the inverse-frequency table while the program is built: both are refused here.
func TestValidateResolved_gemma4Bounds(t *testing.T) {
	ok := finalized(validGemma4())
	ok.NumLayers = 4
	ok.Gemma4.SharedKVLayers = 2 // layers 2 and 3 reuse layers 0 and 1
	if err := ok.ValidateResolved(); err != nil {
		t.Fatalf("a valid Gemma 4 descriptor is rejected: %v", err)
	}
	for name, tc := range map[string]struct {
		mutate func(*darch.Architecture)
		names  string
	}{
		"every layer shared":        {func(a *darch.Architecture) { a.Gemma4.SharedKVLayers = 2 }, "num_kv_shared_layers=2"},
		"more shared than layers":   {func(a *darch.Architecture) { a.Gemma4.SharedKVLayers = 5 }, "num_kv_shared_layers=5"},
		"negative shared":           {func(a *darch.Architecture) { a.Gemma4.SharedKVLayers = -1 }, "num_kv_shared_layers=-1"},
		"shared type with no owner": {func(a *darch.Architecture) { a.Gemma4.SharedKVLayers = 1 }, "layer 1"},
		"rotary over head_dim":      {func(a *darch.Architecture) { a.Gemma4.GlobalRotaryDim = 64 }, "global_head_dim=32"},
	} {
		t.Run(name, func(t *testing.T) {
			a := finalized(validGemma4())
			tc.mutate(a)
			err := a.ValidateResolved()
			if err == nil {
				t.Fatal("accepted")
			}
			if !strings.Contains(err.Error(), tc.names) {
				t.Errorf("error %q does not name %q", err, tc.names)
			}
		})
	}
}

// gemma4TinyWithConfig copies testdata/gemma4-moe-kv-tiny into a temp dir with edit applied to its config.json.
func gemma4TinyWithConfig(t *testing.T, edit func(map[string]any)) string {
	t.Helper()
	src := filepath.Join("..", "testdata", "gemma4-moe-kv-tiny")
	if _, err := os.Stat(src); err != nil {
		t.Skipf("no fixture at %s", src)
	}
	dir := t.TempDir()
	for _, f := range []string{"model.safetensors", "generation_config.json"} {
		b, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	b, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c map[string]any
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	edit(c)
	out, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestLoad_gemma4BadConfigRefused drives the two Gemma 4 bounds through Load on a real tiny checkpoint ([sliding, full]):
// each config loaded before and then panicked (on the first token, or while the program was built); now Load refuses it.
func TestLoad_gemma4BadConfigRefused(t *testing.T) {
	for name, tc := range map[string]struct {
		edit func(map[string]any)
		want []string // each must appear in the error, so an unrelated load failure does not pass
	}{
		"shared full layer with no full owner": {func(c map[string]any) { c["num_kv_shared_layers"] = 1 }, []string{"num_kv_shared_layers=1", "layer 1"}},
		"every layer shared":                   {func(c map[string]any) { c["num_kv_shared_layers"] = 2 }, []string{"num_kv_shared_layers=2", "num_hidden_layers=2"}},
		"partial_rotary_factor 2":              {func(c map[string]any) { c["partial_rotary_factor"] = 2.0 }, []string{"global_head_dim", "partial_rotary_factor"}},
	} {
		t.Run(name, func(t *testing.T) {
			dir := gemma4TinyWithConfig(t, tc.edit)
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("Load panicked: %v", r)
				}
			}()
			m, err := Load(dir, Options{DirectLoad: true})
			if err == nil {
				m.Close()
				t.Fatal("Load accepted the config")
			}
			for _, w := range tc.want {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q does not name %q", err, w)
				}
			}
		})
	}
	m, err := Load(gemma4TinyWithConfig(t, func(map[string]any) {}), Options{DirectLoad: true})
	if err != nil {
		t.Fatalf("the unedited fixture must still load: %v", err)
	}
	m.Close()
}
