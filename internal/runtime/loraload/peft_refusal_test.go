package loraload

import (
	"encoding/binary"
	"encoding/json"
	"maps"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// writeAdapter writes a PEFT adapter directory: adapter_config.json and an F32 adapter_model.safetensors.
func writeAdapter(t *testing.T, cfg string, tensors map[string][]int) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(tensors))
	for n := range tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	hdr := map[string]any{}
	var data []byte
	for _, n := range names {
		cnt := 1
		for _, d := range tensors[n] {
			cnt *= d
		}
		start := len(data)
		for i := range cnt {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(float32(i%7)/10))
		}
		hdr[n] = map[string]any{"dtype": "F32", "shape": tensors[n], "data_offsets": []int{start, len(data)}}
	}
	hj, _ := json.Marshal(hdr)
	for len(hj)%8 != 0 {
		hj = append(hj, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(hj)))
	out = append(append(out, hj...), data...)
	if err := os.WriteFile(filepath.Join(dir, "adapter_model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

const qProjKey = "base_model.model.model.layers.0.self_attn.q_proj."

// TestLoad_refusesAdaptersItWouldMergeWrongly: a DoRA adapter, a tensor that is not a lora_A/lora_B pair (an embedding
// adapter's lora_embedding_A/B), and per-module rank_pattern / alpha_pattern overrides are refused, naming what is
// unsupported. Each used to load: the magnitude vector and the embedding part were skipped and every delta took the
// global alpha/r, so the merge was silently wrong.
func TestLoad_refusesAdaptersItWouldMergeWrongly(t *testing.T) {
	pair := map[string][]int{qProjKey + "lora_A.weight": {2, 8}, qProjKey + "lora_B.weight": {8, 2}}
	const e = "base_model.model.model.embed_tokens."
	for _, tc := range []struct {
		name, cfg, want string
		extra           map[string][]int
	}{
		{"dora", `{"r":2,"lora_alpha":4,"use_dora":true}`, "use_dora", map[string][]int{qProjKey + "lora_magnitude_vector": {8}}},
		{"embedding", `{"r":2,"lora_alpha":4}`, "lora_embedding_A", map[string][]int{e + "lora_embedding_A": {2, 16}, e + "lora_embedding_B": {8, 2}}},
		{"rank_pattern", `{"r":2,"lora_alpha":16,"rank_pattern":{"q_proj":4}}`, "rank_pattern", nil},
		{"alpha_pattern", `{"r":2,"lora_alpha":16,"alpha_pattern":{"q_proj":4}}`, "alpha_pattern", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ts := maps.Clone(pair)
			maps.Copy(ts, tc.extra)
			a, err := Load(writeAdapter(t, tc.cfg, ts))
			if err == nil {
				a.Close()
				t.Fatalf("loaded with %d delta(s), want a refusal", len(a.Deltas))
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("the refusal %q does not name %s", err, tc.want)
			}
		})
	}
	// PEFT writes empty patterns and use_dora false by default: such an adapter still loads.
	a, err := Load(writeAdapter(t, `{"r":2,"lora_alpha":4,"use_dora":false,"rank_pattern":{},"alpha_pattern":{}}`, pair))
	if err != nil {
		t.Fatalf("an adapter with PEFT's default empty patterns was refused: %v", err)
	}
	defer a.Close()
	if d := a.Deltas["model.layers.0.self_attn.q_proj.weight"]; d.Scale != 2 {
		t.Errorf("scale %v, want alpha/r = 2", d.Scale)
	}
}
