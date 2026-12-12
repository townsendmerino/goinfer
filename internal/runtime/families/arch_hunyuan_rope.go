package families

import (
	"cmp"
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// applyHunyuanRoPEAlpha rescales a Hunyuan-V1 architecture's RoPE base the way transformers' HunYuan rotary embedding does:
// a rope object of type "dynamic" with a non-zero alpha (every released hunyuan_v1_dense and hunyuan_v1_moe config) means
// base·alpha^(head_dim/(head_dim-2)), one fixed table for every length inside max_position_embeddings. Any other rope
// object leaves the base as resolved. A GGUF carries the rescaled base in rope.freq_base and no alpha.
func applyHunyuanRoPEAlpha(cfg *Config, a *darch.Architecture) error {
	raw := cfg.RopeParameters
	if len(raw) == 0 {
		raw = cfg.RopeScaling
	}
	var sc struct {
		RopeType string  `json:"rope_type"`
		Type     string  `json:"type"`
		Alpha    float64 `json:"alpha"`
	}
	if err := rope.Reread(a.Name, raw, &sc); err != nil {
		return err
	}
	if cmp.Or(sc.RopeType, sc.Type) != "dynamic" || sc.Alpha == 0 {
		return nil
	}
	if sc.Alpha < 0 || math.IsNaN(sc.Alpha) || math.IsInf(sc.Alpha, 0) || a.HeadDim <= 2 {
		return fmt.Errorf("decoder(%s): rope alpha=%v with head_dim=%d: alpha must be finite and positive and head_dim over 2", a.Name, sc.Alpha, a.HeadDim)
	}
	base := a.RoPEGlobalBase * math.Pow(sc.Alpha, float64(a.HeadDim)/float64(a.HeadDim-2))
	a.RoPEGlobalBase, a.RoPELocalBase = base, base
	return nil
}
