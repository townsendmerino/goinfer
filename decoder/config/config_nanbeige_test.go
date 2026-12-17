package config

import (
	"encoding/json"
	"testing"
	"testing/fstest"
)

// Nanbeige's loop keys read into LoopConfig; Loops follows HF's _get_num_loops (loop_loss_weights, when non-empty, sets the
// count to its length plus one), and the values survive the .giw round trip of the resolved config.
func TestLoad_nanbeigeLoops(t *testing.T) {
	base := `"model_type":"nanbeige","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,` +
		`"intermediate_size":64,"vocab_size":128,"rms_norm_eps":1e-5,"rope_theta":1.2e8`
	for _, tc := range []struct {
		name      string
		extra     string
		wantLoops int
		wantSkip  bool
	}{
		{"absent", ``, 1, false},
		{"num_loops", `,"num_loops":2,"loop_loss_weights":[]`, 2, false},
		{"skip", `,"num_loops":2,"skip_loop_final_norm":true`, 2, true},
		{"loop_loss_weights wins", `,"num_loops":2,"loop_loss_weights":[0.25,0.25,0.5]`, 4, false},
	} {
		c, err := Load(fstest.MapFS{"config.json": {Data: []byte("{" + base + tc.extra + "}")}}, "config.json")
		if err != nil {
			t.Fatalf("%s: Load: %v", tc.name, err)
		}
		if c.Loops() != tc.wantLoops || c.SkipLoopFinalNorm != tc.wantSkip {
			t.Errorf("%s: Loops()=%d SkipLoopFinalNorm=%v, want %d and %v", tc.name, c.Loops(), c.SkipLoopFinalNorm, tc.wantLoops, tc.wantSkip)
		}
		if err := c.ValidateNanbeige(); err != nil {
			t.Errorf("%s: ValidateNanbeige: %v", tc.name, err)
		}
		raw, err := json.Marshal(c)
		if err != nil {
			t.Fatal(err)
		}
		var back Config
		if err := json.Unmarshal(raw, &back); err != nil {
			t.Fatal(err)
		}
		if back.Loops() != tc.wantLoops || back.SkipLoopFinalNorm != tc.wantSkip {
			t.Errorf("%s: after a round trip Loops()=%d SkipLoopFinalNorm=%v", tc.name, back.Loops(), back.SkipLoopFinalNorm)
		}
	}

	bad := &Config{ModelType: "nanbeige", HiddenDim: 32, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, IntermediateDim: 64,
		VocabSize: 128, RMSNormEps: 1e-5, LoopConfig: LoopConfig{NumLoops: 17}}
	if bad.ValidateNanbeige() == nil {
		t.Error("num_loops 17 was accepted")
	}
}
