package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// hunyuanDenseTensorSchema is LlamaTensorSchema with Hunyuan-V1-Dense's post-RoPE per-head QK-norm weights.
var hunyuanDenseTensorSchema = func() archparts.TensorSchema {
	s := LlamaTensorSchema
	s.QNorm = "self_attn.query_layernorm.weight"
	s.KNorm = "self_attn.key_layernorm.weight"
	return s
}()

// stablelmArchitecture implements Stability AI StableLM-2 (model_type "stablelm": 1.6B/12B):
// Pre-norm LayerNorm with biases, GQA, optional QKV biases (use_qkv_bias), partial NeoX RoPE
// (default partial_rotary_factor 0.25), and SwiGLU MLP.
func stablelmArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "stablelm", 10000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	eps := cfg.LayerNormEpsilon
	if eps <= 0 {
		eps = 1e-5
	}
	a.Norm = darch.NormLayer
	a.NormEps = eps
	partial := cfg.PartialRotaryFactor
	if partial <= 0 {
		partial = 0.25
	}
	rotDim := int(math.Round(float64(a.HeadDim) * partial))
	if rotDim <= 0 || rotDim > a.HeadDim || rotDim%2 != 0 {
		return nil, nil, fmt.Errorf("decoder(stablelm): invalid rotary_dim %d (head_dim=%d partial_rotary_factor=%v)", rotDim, a.HeadDim, partial)
	}
	a.RotaryDim = rotDim
	a.QKVBias = cfg.AttentionBias
	if a.QKVBias {
		return &a, &qwen2TensorSchema, nil
	}
	return &a, &LlamaTensorSchema, nil
}

// olmoArchitecture implements Ai2 OLMo 1 (model_type "olmo": 1B/7B):
// Parameter-free LayerNorm (unit weight, zero bias synthesized at load), MHA/GQA, NeoX RoPE, and SwiGLU MLP.
func olmoArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "olmo", 10000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	a.Norm = darch.NormLayer
	a.NormEps = 1e-5
	return &a, &LlamaTensorSchema, nil
}

// hunyuanV1DenseArchitecture implements Tencent Hunyuan-V1 dense (model_type "hunyuan_v1_dense": 0.5B/1.8B/4B/7B):
// Pre-norm RMSNorm, GQA, NeoX RoPE on an alpha-rescaled base (applyHunyuanRoPEAlpha), per-head QK-norm applied AFTER RoPE
// (query_layernorm/key_layernorm), and SwiGLU MLP.
func hunyuanV1DenseArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "hunyuan_v1_dense", 10000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	if err := applyHunyuanRoPEAlpha(cfg, &a); err != nil {
		return nil, nil, err
	}
	a.QKNorm = true
	a.QKNormPostRoPE = true
	a.QKVBias = cfg.AttentionBias
	return &a, &hunyuanDenseTensorSchema, nil
}
