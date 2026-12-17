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

// A text_config that omits MuseGlimmerTextConfig's own keys takes transformers 5.27.1's defaults for them, not zero;
// an explicit null sliding_window or final_logit_softcapping (None in HF) turns that feature off.
func TestLoad_museGlimmerHFDefaults(t *testing.T) {
	const core = `"model_type":"muse_glimmer_text","hidden_size":32,"num_hidden_layers":4,"num_attention_heads":4,` +
		`"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":128,"rms_norm_eps":1e-5`
	load := func(t *testing.T, extra string) *Config {
		t.Helper()
		file := `{"model_type":"muse_glimmer","text_config":{` + core + extra + `}}`
		c, err := Load(fstest.MapFS{"config.json": {Data: []byte(file)}}, "config.json")
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		return c
	}
	t.Run("absent", func(t *testing.T) {
		c := load(t, ``)
		if c.FinalLogitSoftcap != 20 || c.SlidingWindow != 2048 || c.LogitScale != 0.19611613513818404 ||
			c.AttentionMultiplier != 3.87 || c.NormEps != 1e-8 {
			t.Errorf("final_logit_softcapping=%v sliding_window=%d output_multiplier=%v qk_scale_factor=%v post_norm_eps=%v, "+
				"want 20, 2048, 0.19611613513818404, 3.87, 1e-8",
				c.FinalLogitSoftcap, c.SlidingWindow, c.LogitScale, c.AttentionMultiplier, c.NormEps)
		}
	})
	t.Run("explicit", func(t *testing.T) {
		c := load(t, `,"final_logit_softcapping":30.0,"sliding_window":512,"output_multiplier":0.5,"qk_scale_factor":2.0,"post_norm_eps":1e-6`)
		if c.FinalLogitSoftcap != 30 || c.SlidingWindow != 512 || c.LogitScale != 0.5 || c.AttentionMultiplier != 2 || c.NormEps != 1e-6 {
			t.Errorf("got %v %d %v %v %v, want the file's values", c.FinalLogitSoftcap, c.SlidingWindow, c.LogitScale,
				c.AttentionMultiplier, c.NormEps)
		}
	})
	t.Run("null", func(t *testing.T) {
		c := load(t, `,"final_logit_softcapping":null,"sliding_window":null`)
		if c.FinalLogitSoftcap != 0 || c.SlidingWindow != 0 {
			t.Errorf("final_logit_softcapping=%v sliding_window=%d, want both off", c.FinalLogitSoftcap, c.SlidingWindow)
		}
	})
}
