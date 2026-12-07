package config

import (
	"encoding/json"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"testing/fstest"
)

// TestConfig_giwRoundTrip_nilRawMessage guards the .giw serialize bug where a nil
// json.RawMessage Config field marshals to the literal `null` (4 bytes) and reappears as
// "present" on reload — which made a GGUF-deepseek bundle re-resolve rope from an empty
// rope_parameters and fail "rope_theta must be >0". The optional RawMessage fields carry
// `,omitempty`, so a nil field stays absent across json.Marshal(Cfg) → Unmarshal (the .giw
// round-trip path, decoder.SerializeWeightsTo / decoder.LoadSerializedWeights).
func TestConfig_giwRoundTrip_nilRawMessage(t *testing.T) {
	// A GGUF-deepseek-shaped Config: rope lives in rope_scaling; rope_parameters is nil.
	c := Config{
		ModelType:      "deepseek_v2",
		RoPEGlobalBase: 10000,
		RopeScaling:    json.RawMessage(`{"type":"yarn","factor":40}`),
		// RopeParameters / QuantizationConfig / EOSTokenID intentionally left nil.
	}
	b, err := json.Marshal(c)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var c2 Config
	if err := json.Unmarshal(b, &c2); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	for name, raw := range map[string]json.RawMessage{
		"rope_parameters":     c2.RopeParameters,
		"quantization_config": c2.QuantizationConfig,
		"eos_token_id":        c2.EOSTokenID,
	} {
		if len(raw) != 0 {
			t.Errorf("nil %s round-tripped to %q (len %d) — a len>0 present-check would mis-fire", name, raw, len(raw))
		}
	}
	if len(c2.RopeScaling) == 0 {
		t.Error("set rope_scaling was lost in the round-trip")
	}
}

// TestLoad_topLevelNullKeepsNestedValue: a top-level null does not clear a value the nested text config sets, for both
// nestings (text_config, thinker_config.text_config); a top-level non-null value still wins.
func TestLoad_topLevelNullKeepsNestedValue(t *testing.T) {
	nested := `{"vocab_size":5,"rope_scaling":{"type":"linear","factor":8},"eos_token_id":[1,106],"layer_types":["full_attention"],"norm_topk_prob":false}`
	for name, file := range map[string]string{
		"text_config":    `{"model_type":"x","rope_scaling":null,"eos_token_id":null,"layer_types":null,"norm_topk_prob":null,"vocab_size":7,"text_config":` + nested + `}`,
		"thinker_config": `{"model_type":"x","rope_scaling":null,"eos_token_id":null,"layer_types":null,"norm_topk_prob":null,"vocab_size":7,"thinker_config":{"text_config":` + nested + `}}`,
	} {
		c, err := Load(fstest.MapFS{"config.json": {Data: []byte(file)}}, "config.json")
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if c.VocabSize != 7 {
			t.Errorf("%s: vocab_size %d, want the top-level 7", name, c.VocabSize)
		}
		if string(c.RopeScaling) != `{"type":"linear","factor":8}` || !reflect.DeepEqual(c.EOSIDs(), []int{1, 106}) ||
			!reflect.DeepEqual(c.LayerTypes, []string{"full_attention"}) || c.NormTopKProb == nil || *c.NormTopKProb {
			t.Errorf("%s: nested values lost: rope_scaling=%s eos=%v layer_types=%v norm_topk_prob=%v", name, c.RopeScaling, c.EOSIDs(), c.LayerTypes, c.NormTopKProb)
		}
	}
}

// loadTopLevelAlwaysWins is Load as it was before a top-level null stopped overriding the nested config: the nested
// text config decoded first, then every top-level key over it.
func loadTopLevelAlwaysWins(t *testing.T, fsys fs.FS, name string) *Config {
	t.Helper()
	b, err := fs.ReadFile(fsys, name)
	if err != nil {
		t.Fatal(err)
	}
	b = LenientJSON(b)
	var c Config
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	var nest struct {
		TextConfig json.RawMessage `json:"text_config"`
		Thinker    struct {
			TextConfig json.RawMessage `json:"text_config"`
		} `json:"thinker_config"`
	}
	if json.Unmarshal(b, &nest) == nil && len(nest.TextConfig) == 0 {
		nest.TextConfig = nest.Thinker.TextConfig
	}
	if len(nest.TextConfig) > 0 {
		var tcHeader struct {
			ModelType string `json:"model_type"`
		}
		if json.Unmarshal(nest.TextConfig, &tcHeader) == nil {
			c.TextModelType = tcHeader.ModelType
		}
		if err := json.Unmarshal(nest.TextConfig, &c); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(b, &c); err != nil {
			t.Fatal(err)
		}
	}
	c.Sampling = samplingFromGenerationConfig(fsys, path.Join(path.Dir(name), "generation_config.json"))
	return &c
}

// TestLoad_compositeFixturesUnchanged: every committed config.json with a nested text config resolves to exactly the same
// Config with and without the top-level-null rule, so the rule moves no checkpoint the repository carries.
func TestLoad_compositeFixturesUnchanged(t *testing.T) {
	n := 0
	for _, root := range []string{filepath.Join("..", "..", "testdata"), filepath.Join("..", "selftestdata")} {
		err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || d.Name() != "config.json" {
				return err
			}
			b, err := os.ReadFile(p)
			if err != nil {
				return err
			}
			if !strings.Contains(string(b), `"text_config"`) && !strings.Contains(string(b), `"thinker_config"`) {
				return nil
			}
			fsys := os.DirFS(filepath.Dir(p))
			got, err := Load(fsys, "config.json")
			if err != nil {
				t.Errorf("%s: %v", p, err)
				return nil
			}
			if want := loadTopLevelAlwaysWins(t, fsys, "config.json"); !reflect.DeepEqual(got, want) {
				t.Errorf("%s resolves differently:\n got %+v\nwant %+v", p, *got, *want)
			}
			n++
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if n == 0 {
		t.Fatal("no composite config.json found: the comparison checked nothing")
	}
	t.Logf("%d composite configs compared", n)
}
