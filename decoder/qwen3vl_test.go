package decoder

import (
	"testing"
)

// TestQwen3VL_textParity is qwen25vl_test.go's TestQwen25VL_textParity twin for the P8 Phase 0
// text-only bring-up (docs/multimodal.md): loads the tiny Qwen3-VL checkpoint (scripts/
// the qwen3vl_tiny pin script (refforward's docs/anchors.md)) through goinfer's loader + forward and asserts the TEXT-ONLY path matches
// the HF golden — proving qwen3_vlArchitecture (Qwen3's dense attention shape: per-head q/k
// RMSNorm, GQA, no q/k/v bias — NOT Qwen2's shape, which qwen2_5_vlArchitecture aliases) is wired
// correctly for a Qwen3-VL-nested config. No vision tower, no DeepStack, no image path — those are
// explicitly out of scope for this phase (docs/multimodal.md's P8 entry).
func TestQwen3VL_textParity(t *testing.T) {
	textParity{
		golden: "../testdata/qwen3vl_tiny_text_golden.json", ckpt: "../testdata/qwen3vl-tiny", pin: "the qwen3vl_tiny pin script (refforward's docs/anchors.md)",
		label: "qwen3-VL text parity",
		check: func(t *testing.T, m *Model) {
			if m.w.Arch.Name != "qwen3_vl" {
				t.Fatalf("arch.Name = %q, want qwen3_vl", m.w.Arch.Name)
			}
			if !m.w.Arch.MRopeInterleaved {
				t.Error("arch.MRopeInterleaved = false, want true for qwen3_vl")
			}
		},
	}.run(t)
}
