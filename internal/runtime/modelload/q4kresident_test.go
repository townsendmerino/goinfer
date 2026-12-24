package modelload

import (
	"os"
	"strings"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/families"
	"github.com/townsendmerino/goinfer/internal/testpath"
)

// TestQ4KDecline_perFamily: which families CUDA runs resident at q4k, from the config alone. Each want is what CUDA's
// build answers for the same fixture at per-32 activations (backend/cuda/testdata's sb2_cuda_census), except Nemotron-H's, which
// admission declines at every quant but int4.
func TestQ4KDecline_perFamily(t *testing.T) {
	for _, c := range []struct{ dir, want string }{
		{"llama-tiny", ""}, {"phi3-tiny", ""}, {"ministral3-tiny", ""}, {"smollm3-tiny", ""}, {"granite-dense-tiny", ""},
		{"gemma1-tiny", ""}, {"gemma2-tiny", ""}, {"gemma3-vl-tiny", ""},
		{"mixtral-tiny", "MoE"}, {"qwen3moe-tiny", "MoE"}, {"glm-tiny", "MoE"}, {"deepseek-tiny", "MoE"}, {"flint-tiny", "MoE"},
		{"qwen35-tiny", "MoE"}, {"qwen3next-tiny", "MoE"}, {"gemma4-moe-kv-tiny", "MoE"},
		{"qwen35vl-tiny", "Gated DeltaNet"}, {"olmo_hybrid-tiny", "Gated DeltaNet"},
		{"lfm2-tiny", "short-conv"},
		{"cohere-tiny", "LayerNorm"}, {"cohere2-tiny", "LayerNorm"}, {"olmo3-tiny", "post-norm-only"},
		{"glm-ocr-tiny", "multiples of 32"},
		{"nemotron-tiny", "int4 projections only"},
	} {
		cfg, err := config.Load(os.DirFS(testpath.Testdata(t, c.dir)), "config.json")
		if err != nil {
			t.Fatalf("%s: %v", c.dir, err)
		}
		a, _, err := families.Resolve(cfg)
		if err != nil {
			t.Fatalf("%s: %v", c.dir, err)
		}
		if got := q4kDecline(a, "cuda"); (got == "") != (c.want == "") || !strings.Contains(got, c.want) {
			t.Errorf("%s: decline %q, want one naming %q (\"\": none)", c.dir, got, c.want)
		}
	}
}

// TestCUDAPer32Decline_familiesWithNoFixture: the paths no committed config reaches first.
func TestCUDAPer32Decline_familiesWithNoFixture(t *testing.T) {
	for _, c := range []struct {
		want string
		set  func(*darch.Architecture)
	}{
		{"", func(*darch.Architecture) {}},
		{"Gemma 4", func(a *darch.Architecture) { a.Gemma4 = &archparts.Gemma4Params{} }},
		{"MLA", func(a *darch.Architecture) { a.MLA = &archparts.MLAParams{} }},
		{"Inkling 2", func(a *darch.Architecture) { a.Inkling2, a.MoE = &archparts.Inkling2Params{}, &darch.MoEConfig{} }},
		{"Qwen4-MoE", func(a *darch.Architecture) { a.Qwen4, a.MoE = &archparts.Qwen4Params{}, &darch.MoEConfig{} }},
	} {
		a := &darch.Architecture{HiddenDim: 64, IntermediateDim: 128}
		c.set(a)
		if got := a.CUDAPer32Decline(); (got == "") != (c.want == "") || !strings.Contains(got, c.want) {
			t.Errorf("decline %q, want one naming %q", got, c.want)
		}
	}
}

// An unreadable header declines nothing: the load itself says what is wrong with the file.
func TestQ4KDecline_unreadableHeader(t *testing.T) {
	if why := q4kSourceDecline(t.TempDir()+"/absent.gguf", "cuda"); why != "" {
		t.Errorf("decline %q for a file that does not open", why)
	}
}
