package testassets

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// WriteMuseGlimmerScaled writes into dir a copy of the Muse Glimmer checkpoint at src with every o_proj and down_proj scaled
// by 1/32 and final_logit_softcapping set to 0.2, for a parity test that must see the post norms' epsilon and the softcap.
// Each scaled projection feeds only its sandwich post-norm, which divides the scale back out (at post_norm_eps 1e-8 the
// output is unchanged), but the post-norm's mean square falls to the order of rms_norm_eps, so the wrong epsilon reaches the
// logits; the softcap of 0.2 puts the logits in tanh's curved region. An error wrapping os.ErrNotExist means the source
// weights are absent.
func WriteMuseGlimmerScaled(dir, src string) error {
	const projScale, softcap = 1.0 / 32, 0.2
	raw, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		return err
	}
	if len(raw) < 8 {
		return fmt.Errorf("%s: truncated safetensors", src)
	}
	hlen := binary.LittleEndian.Uint64(raw[:8])
	if hlen > uint64(len(raw)-8) {
		return fmt.Errorf("%s: safetensors header length %d past the file", src, hlen)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+hlen], &hdr); err != nil {
		return fmt.Errorf("%s: parse safetensors header: %w", src, err)
	}
	data := raw[8+hlen:]
	var nO, nDown int
	for name, msg := range hdr {
		var ti struct {
			Dtype   string `json:"dtype"`
			Offsets [2]int `json:"data_offsets"`
		}
		if name == "__metadata__" || json.Unmarshal(msg, &ti) != nil {
			continue
		}
		switch {
		case strings.HasSuffix(name, ".self_attn.o_proj.weight"):
			nO++
		case strings.HasSuffix(name, ".mlp.down_proj.weight"):
			nDown++
		default:
			continue
		}
		if ti.Dtype != "F32" {
			return fmt.Errorf("%s: %s has dtype %s, want F32", src, name, ti.Dtype)
		}
		for off := ti.Offsets[0]; off < ti.Offsets[1]; off += 4 {
			v := math.Float32frombits(binary.LittleEndian.Uint32(data[off:])) * projScale
			binary.LittleEndian.PutUint32(data[off:], math.Float32bits(v))
		}
	}
	if nO == 0 || nO != nDown {
		return fmt.Errorf("%s: scaled %d o_proj and %d down_proj tensors; want one of each per layer", src, nO, nDown)
	}

	cfgRaw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		return err
	}
	var cfg map[string]any
	if err := json.Unmarshal(cfgRaw, &cfg); err != nil {
		return fmt.Errorf("%s: parse config.json: %w", src, err)
	}
	text, ok := cfg["text_config"].(map[string]any)
	if !ok || text["final_logit_softcapping"] == nil {
		return fmt.Errorf("%s: config.json has no text_config.final_logit_softcapping", src)
	}
	text["final_logit_softcapping"] = softcap
	if cfgRaw, err = json.MarshalIndent(cfg, "", "  "); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgRaw, 0o644); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "model.safetensors"), raw, 0o644)
}
