package config

import (
	"testing"
	"testing/fstest"
)

// MuseGlimmerTextConfig rotates every RoPE layer at rope_parameters.rope_theta and defaults it to 10000; the loader
// reads the same value into both RoPE bases.
func TestLoad_museGlimmerRopeTheta(t *testing.T) {
	cases := []struct {
		name, ropeParameters string
		want                 float64
	}{
		{"rope_parameters", `,"rope_parameters":{"rope_theta":12345.0,"rope_type":"default"}`, 12345},
		{"absent", ``, 10000},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			file := `{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","hidden_size":32,` +
				`"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,` +
				`"vocab_size":128,"rms_norm_eps":1e-5` + tc.ropeParameters + `}}`
			c, err := Load(fstest.MapFS{"config.json": {Data: []byte(file)}}, "config.json")
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			if c.RoPEGlobalBase != tc.want || c.RoPELocalBase != tc.want {
				t.Errorf("RoPEGlobalBase=%v RoPELocalBase=%v, want %v", c.RoPEGlobalBase, c.RoPELocalBase, tc.want)
			}
		})
	}
}
