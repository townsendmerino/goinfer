package families

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// Resolve refuses a rope object whose type package rope does not resolve and the family's adapter does not read: rope.ParseScaling
// takes "dynamic" as no scaling, so without the refusal a config whose rotary embedding reads more than that (Hunyuan's alpha) loads
// with the wrong base. The refusal is keyed by model_type, so llama refuses the type its internlm3 alias reads.
func TestResolve_refusesUnreadRopeType(t *testing.T) {
	llama := func(scaling, params string) *Config {
		cfg := validLlamaConfig()
		if scaling != "" {
			cfg.RopeScaling = json.RawMessage(scaling)
		}
		if params != "" {
			cfg.RopeParameters = json.RawMessage(params)
		}
		return cfg
	}
	for _, tc := range []struct {
		name     string
		cfg      *Config
		wantType string
	}{
		{"dynamic with alpha in rope_scaling", llama(`{"type":"dynamic","alpha":1000.0,"factor":1.0}`, ""), "dynamic"},
		{"dynamic in rope_parameters", llama("", `{"rope_type":"dynamic","rope_theta":10000.0,"factor":2.0}`), "dynamic"},
		{"rope_type wins over the legacy type", llama(`{"rope_type":"dynamic","type":"linear","factor":2.0}`, ""), "dynamic"},
		{"an inner per-attention-type object", llama("", `{"full_attention":{"rope_type":"default","rope_theta":1e4},"sliding_attention":{"rope_type":"ntk","rope_theta":1e4}}`), "ntk"},
		{"proportional outside Gemma 4", llama("", `{"full_attention":{"rope_type":"proportional","rope_theta":1e6},"sliding_attention":{"rope_type":"default","rope_theta":1e4}}`), "proportional"},
		{"mrope outside Qwen-VL", llama(`{"type":"mrope","mrope_section":[1,1,0]}`, ""), "mrope"},
	} {
		_, _, err := Resolve(tc.cfg)
		if err == nil {
			t.Errorf("%s: Resolve accepted a rope type llama does not read", tc.name)
			continue
		}
		if want := `rope type "` + tc.wantType + `"`; !strings.Contains(err.Error(), want) {
			t.Errorf("%s: error %q does not name %s", tc.name, err, want)
		}
	}
}

// The types package rope resolves, an object with no type, and a type the family's adapter declares it reads all still resolve.
func TestResolve_acceptsReadRopeTypes(t *testing.T) {
	withRope := func(cfg *Config, scaling, params string) *Config {
		if scaling != "" {
			cfg.RopeScaling = json.RawMessage(scaling)
		}
		if params != "" {
			cfg.RopeParameters = json.RawMessage(params)
		}
		return cfg
	}
	internlm3 := validLlamaConfig()
	internlm3.ModelType = "internlm3"
	internlm2 := validLlamaConfig()
	internlm2.ModelType = "internlm2"
	for _, tc := range []struct {
		name string
		cfg  *Config
	}{
		{"no rope object", validLlamaConfig()},
		{"null rope_scaling", withRope(validLlamaConfig(), `null`, "")},
		{"linear", withRope(validLlamaConfig(), `{"rope_type":"linear","factor":2.0}`, "")},
		{"llama3", withRope(validLlamaConfig(), `{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192}`, "")},
		{"yarn, legacy key", withRope(validLlamaConfig(), `{"type":"yarn","factor":4.0,"original_max_position_embeddings":4096}`, "")},
		{"default rope_parameters", withRope(validLlamaConfig(), "", `{"rope_type":"default","rope_theta":10000.0}`)},
		{"internlm3 reads dynamic", withRope(internlm3, `{"rope_type":"dynamic","factor":6.0}`, "")},
		{"internlm2 reads dynamic", withRope(internlm2, `{"type":"dynamic","factor":2.0}`, "")},
		{"hunyuan reads dynamic", withRope(hunyuanTestConfig("hunyuan_v1_dense", 16), `{"type":"dynamic","alpha":1000.0,"factor":1.0}`, "")},
	} {
		if _, _, err := Resolve(tc.cfg); err != nil {
			t.Errorf("%s: Resolve refused it: %v", tc.name, err)
		}
	}
}

// Every family listed as reading a rope type is a registered model_type, and every type it lists is one package rope does not
// resolve itself (a listed type rope resolves would be dead).
func TestRopeTypesReadBy_namesRegisteredFamiliesAndUnresolvedTypes(t *testing.T) {
	for modelType, types := range ropeTypesReadBy {
		if _, ok := Registry[modelType]; !ok {
			t.Errorf("ropeTypesReadBy names %q, which is not a registered model_type", modelType)
		}
		for _, ty := range types {
			if rope.Resolves(ty) {
				t.Errorf("ropeTypesReadBy[%q] lists %q, which package rope resolves itself", modelType, ty)
			}
		}
	}
}
