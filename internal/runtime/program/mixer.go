package program

import "fmt"

// Mixer is a layer's sequence mixer, as a resident's layer walk dispatches it. The first five are in the order of
// decoder.ResidentMixer, which they mirror.
type Mixer uint8

const (
	MixerAttention Mixer = iota // softmax attention, of any form (plain, qwen3.5's gated, Gemma 4's)
	MixerDeltaNet               // Gated-DeltaNet
	MixerMamba                  // Mamba-2
	MixerNone                   // no mixer: an FFN-only block (Nemotron-H's MLP and MoE blocks)
	MixerMLA                    // latent-KV attention
	MixerInkling2               // an Inkling 2 layer visit, attention and MoE in one operation
	MixerKDA                    // Kimi Delta Attention, which no resident runs
	MixerShortConv              // LFM2's gated short convolution, which no resident runs
	MixerQwen4                  // Qwen4-MoE 4-stream gated residual layer
)

// MixerOf is a layer's mixer and whether a feed-forward block follows it, read from the layer's operations: the program's form
// of decoder.Model.ResidentLayerOps. A layer whose
// operations hold no mixer is MixerNone; an FFN is an OpFFN or Gemma 4's parallel dense and MoE block.
func MixerOf(ops []Op) (mixer Mixer, ffn bool) {
	mixer = MixerNone
	for i := range ops {
		switch ops[i].Kind {
		case OpAttention, OpGatedAttn, OpGemma4Attn:
			mixer = MixerAttention
		case OpDeltaNet:
			mixer = MixerDeltaNet
		case OpMamba2:
			mixer = MixerMamba
		case OpMLA:
			mixer = MixerMLA
		case OpKDA:
			mixer = MixerKDA
		case OpShortConv:
			mixer = MixerShortConv
		case OpInkling2:
			mixer, ffn = MixerInkling2, true
		case OpQwen4:
			mixer, ffn = MixerQwen4, true
		case OpFFN, OpGemma4MoE:
			ffn = true
		}
	}
	if mixer == MixerNone && shapePlant == ShapePlantFFNOnlyAsAttend {
		mixer = MixerAttention
	}
	return mixer, ffn
}

// Recurrent reports whether the mixer keeps per-sequence recurrent state.
func (x Mixer) Recurrent() bool {
	return x == MixerDeltaNet || x == MixerKDA || x == MixerMamba || x == MixerShortConv || x == MixerQwen4
}

// Resident reports whether MixerOf's legacy resident-mixer set includes x (MixerAttention through MixerInkling2,
// plus MixerQwen4). KDA has no resident backend; short-convolution admission is governed by program.CUDA and program.Metal.
func (x Mixer) Resident() bool { return x <= MixerInkling2 || x == MixerQwen4 }

// String names the mixer, as a decline prints it.
func (x Mixer) String() string {
	switch x {
	case MixerAttention:
		return "attention"
	case MixerDeltaNet:
		return "DeltaNet"
	case MixerMamba:
		return "Mamba-2"
	case MixerNone:
		return "none"
	case MixerMLA:
		return "MLA"
	case MixerKDA:
		return "KDA"
	case MixerShortConv:
		return "short convolution"
	case MixerInkling2:
		return "Inkling 2 visit"
	case MixerQwen4:
		return "qwen4"
	}
	return fmt.Sprintf("mixer(%d)", uint8(x))
}
