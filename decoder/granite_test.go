package decoder

import (
	"testing"
)

// TestGranite_textParity loads the tiny-random GraniteMoeHybrid checkpoint and gates
// the full hybrid forward — last-logit cosine + greedy continuation — against the HF
// golden. Exercises every Granite seam at once: mamba + attention layers, MoE on
// every layer, and all four non-trivial multipliers. Fixture: the granite_tiny pin script (refforward's docs/anchors.md).
func TestGranite_textParity(t *testing.T) {
	textParity{
		golden: "../testdata/granite_tiny_text_golden.json", ckpt: "../testdata/granite-tiny", pin: "the granite_tiny pin script (refforward's docs/anchors.md)",
		label: "granite text parity",
		// Generate exercises the multi-token batched prefill, which canBatchN MUST exclude for the hybrid (the mamba scan is
		// sequential). Regression guard for that exclusion (the m.forward loop wouldn't catch a batched-prefill bug).
		generate: true,
	}.run(t)
}
