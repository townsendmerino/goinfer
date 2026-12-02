package decoder

import (
	"testing"
)

// TestGlm4Moe_biasParity gates the REAL GLM-4.5-Air flag combination the default
// tiny doesn't: attention_bias=True (q/k/v bias) + use_qk_norm=False. If this is
// cosine 1.0, the bias / no-QK-norm forward is correct and any real-model roughness
// is quantization, not a loader bug. Fixture: the glm_tiny_bias pin script (refforward's docs/anchors.md).
func TestGlm4Moe_biasParity(t *testing.T) {
	textParity{
		golden: "../testdata/glm_tiny_bias_text_golden.json", ckpt: "../testdata/glm-tiny-bias", pin: "the glm_tiny_bias pin script (refforward's docs/anchors.md)",
		label: "glm4_moe bias parity",
		check: func(t *testing.T, m *Model) {
			if !m.w.Arch.QKVBias || m.w.Arch.QKNorm {
				t.Fatalf("arch flags QKVBias=%v QKNorm=%v, want true/false", m.w.Arch.QKVBias, m.w.Arch.QKNorm)
			}
		},
		// tiny-golden: goinfer vs the HF f32 forward of the seeded glm-tiny — exact numeric oracle for
		// the sigmoid-routing + shared-expert + first_k_dense forward (real GLM-4.5-Air is 106B, bf16
		// ~212 GB > 62 GB RAM, so a real-model forward is infeasible on this box).
		row: func(t *testing.T, cos float64) {
			emitParityRow(t, "glm4_moe", "tiny-golden", "HF f32 (glm-tiny seeded fixture)", 100.0, cos, cos)
		},
	}.run(t)
}

// TestGlm4Moe_textParity loads the tiny-random Glm4MoeForCausalLM checkpoint and
// gates the full forward pass — last-logit cosine + greedy continuation — against
// the HF golden. Exercises every GLM seam at once: dense layer 0, sigmoid routing
// with e_score_correction_bias, the ungated shared expert, partial RoPE and QK-norm.
func TestGlm4Moe_textParity(t *testing.T) {
	textParity{
		golden: "../testdata/glm_tiny_text_golden.json", ckpt: "../testdata/glm-tiny", pin: "the glm_tiny pin script (refforward's docs/anchors.md)",
		label: "glm4_moe text parity",
		// tiny-golden: goinfer vs the HF f32 forward of the seeded glm-tiny — exact numeric oracle for
		// the sigmoid-routing + shared-expert + first_k_dense forward (real GLM-4.5-Air is 106B, bf16
		// ~212 GB > 62 GB RAM, so a real-model forward is infeasible on this box).
		row: func(t *testing.T, cos float64) {
			emitParityRow(t, "glm4_moe", "tiny-golden", "HF f32 (glm-tiny seeded fixture)", 100.0, cos, cos)
		},
	}.run(t)
}
