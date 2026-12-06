package families

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// Gemma 3 4B/12B/27B ship rope_scaling {rope_type: linear, factor: 8}, which transformers applies to the global layers'
// RoPE only: the global table divides every frequency by 8 and the sliding table stays plain at the local base.
func TestGemma3_linearRopeScalingIsGlobalOnly(t *testing.T) {
	cfg := validGemma3Config()
	cfg.RopeScaling = json.RawMessage(`{"rope_type":"linear","factor":8.0}`)
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if a.RoPEScaling == nil || a.RoPEScaling.Factor != 8 || a.RoPEScalingLocal != nil {
		t.Fatalf("scaling global %+v local %+v, want linear 8 on global only", a.RoPEScaling, a.RoPEScalingLocal)
	}
	plainGlobal := rope.ComputeInvFreq(a.RoPEGlobalBase, a.HeadDim, nil)
	if len(plainGlobal) == 0 || len(a.RoPEInvFreqGlobal) != len(plainGlobal) || len(a.RoPEInvFreqLocal) == 0 {
		t.Fatalf("inv_freq tables: global %d, local %d entries, want %d each", len(a.RoPEInvFreqGlobal), len(a.RoPEInvFreqLocal), len(plainGlobal))
	}
	for i, f := range a.RoPEInvFreqGlobal {
		if want := plainGlobal[i] / 8; f != want {
			t.Errorf("global inv_freq[%d] = %v, want %v", i, f, want)
		}
	}
	if !slices.Equal(a.RoPEInvFreqLocal, rope.ComputeInvFreq(a.RoPELocalBase, a.HeadDim, nil)) {
		t.Error("the sliding layers' table is scaled")
	}
}

// A Gemma 3 config with no rope_scaling (gemma-3-270m, 1B) resolves to plain RoPE on both tables, as before.
func TestGemma3_noRopeScalingIsPlainRoPE(t *testing.T) {
	a, _, err := Resolve(validGemma3Config())
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if a.RoPEScaling != nil || a.RoPEScalingLocal != nil {
		t.Errorf("scaling %+v / %+v, want none", a.RoPEScaling, a.RoPEScalingLocal)
	}
}
