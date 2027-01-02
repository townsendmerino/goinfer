package families

import (
	"fmt"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// bitnetArchitecture expresses BitNet b1.58 (model_type bitnet, microsoft/bitnet-b1.58-2B-4T): a Llama block (pre-norm
// RMSNorm, GQA, NeoX RoPE, tied head) with a ReLU²-gated MLP and an RMSNorm on the input of o_proj and of down_proj.
//
// Every projection is ternary with one scale and quantizes its input per token to int8 by absolute maximum. Neither is an
// operation here: the loader resolves them to the W8A8 weight kind, whose matmul is that arithmetic (wbuild, loadBitNetProj).
func bitnetArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if cfg.HiddenAct != "relu2" {
		return nil, nil, fmt.Errorf("decoder(bitnet): hidden_act %q unsupported (have: relu2)", cfg.HiddenAct)
	}
	if cfg.AttentionBias {
		return nil, nil, fmt.Errorf("decoder(bitnet): attention_bias is not supported (a BitNet projection has no bias)")
	}
	a, err := denseWave4Base(cfg, "bitnet", 500000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	a.Act = darch.ActReLU2
	a.SubNorm = true
	a.TiedLMHead = true // finalized from lm_head.weight presence at load
	s := LlamaTensorSchema
	s.AttnSubNorm = "self_attn.attn_sub_norm.weight"
	s.FFNSubNorm = "mlp.ffn_sub_norm.weight"
	return &a, &s, nil
}
