package decoder

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

const bitnetTiny = "testdata/bitnet-tiny"

// TestBitNetTiny_textParity holds the CPU forward to transformers' BitNetForCausalLM on a random packed checkpoint
// (scripts/pin_bitnet.py tiny): the unpacked ternary codes, the per-token int8 inputs, both sub-norms and the ReLU² gate.
func TestBitNetTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "bitnet", bitnetTiny, "testdata/bitnet_tiny_text_golden.json")
}

// TestBitNetTiny_walkersAgree holds the batched prefill walker and the multi-sequence walker bit-identical to the per-token
// one on BitNet: each applies the sub-norms and the ReLU² gate in its own code.
func TestBitNetTiny_walkersAgree(t *testing.T) {
	m, err := Load(bitnetTiny, Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ids := []int{1, 7, 13, 42, 99, 200, 5, 31}
	e := m.cpuEngine()
	if !e.CanBatchN(len(ids)) {
		t.Fatal("bitnet does not take the batched prefill")
	}
	if err := m.cpuBatchModelEligible(); err != nil {
		t.Fatalf("bitnet does not take the multi-sequence step: %v", err)
	}
	got, err := m.forwardN(t.Context(), ids, m.NewCache(0))
	if err != nil {
		t.Fatal(err)
	}
	tok := m.NewCache(0)
	for p, id := range ids {
		want, err := m.forward(id, tok)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got[p], want) {
			t.Fatalf("batched prefill: position %d differs from the per-token walker", p)
		}
	}

	seqs := [][]int{ids, {3, 8, 21, 77, 140, 6, 250, 12}}
	batch, alone := []*KVCache{m.NewCache(0), m.NewCache(0)}, []*KVCache{m.NewCache(0), m.NewCache(0)}
	for p := range ids {
		logits, err := m.decodeMultiStep([]int{seqs[0][p], seqs[1][p]}, batch)
		if err != nil {
			t.Fatal(err)
		}
		for s := range seqs {
			one, err := m.forward(seqs[s][p], alone[s])
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(logits[s], one) {
				t.Fatalf("multi-sequence step: sequence %d position %d differs from the sequence alone", s, p)
			}
		}
	}
}

// TestBitNet_refusals: a load that would not be the model is an error that says so, never a wrong model.
func TestBitNet_refusals(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join(bitnetTiny, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	weights, err := filepath.Abs(filepath.Join(bitnetTiny, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	edited := func(edit func(cfg, quant map[string]any)) string {
		var cfg map[string]any
		if err := json.Unmarshal(raw, &cfg); err != nil {
			t.Fatal(err)
		}
		edit(cfg, cfg["quantization_config"].(map[string]any))
		dir := t.TempDir()
		out, err := json.Marshal(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "config.json"), out, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(weights, filepath.Join(dir, "model.safetensors")); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	for _, q := range []string{"f32", "int8int8", "int8", "int4", "int4mix", "q4k", "bf16", "f16"} {
		want := "leave the weight quant unset"
		if q == "int4mix" || q == "q4k" {
			want = "GGUF-only" // refused for any safetensors directory, before its config is read
		}
		if m, err := Load(bitnetTiny, Options{Backend: "cpu", Quant: q}); err == nil {
			m.Close()
			t.Errorf("--quant %s loaded; the weights have one precision", q)
		} else if !strings.Contains(err.Error(), want) {
			t.Errorf("--quant %s: %v", q, err)
		}
	}
	for _, tc := range []struct {
		name, want string
		edit       func(cfg, quant map[string]any)
	}{
		{"bitlinear divides by the scale", "linear_class", func(_, q map[string]any) { q["linear_class"] = "bitlinear" }},
		{"online weights are not packed", "quantization_mode", func(_, q map[string]any) { q["quantization_mode"] = "online" }},
		{"an input norm in the linear", "use_rms_norm", func(_, q map[string]any) { q["use_rms_norm"] = true }},
		{"no packed weights declared", "quant_method bitnet", func(c, _ map[string]any) { delete(c, "quantization_config") }},
		{"packed weights under another type", "model_type bitnet only", func(c, _ map[string]any) { c["model_type"], c["hidden_act"] = "llama", "silu" }},
		{"a projection bias", "attention_bias", func(c, _ map[string]any) { c["attention_bias"] = true }},
		{"another activation", "hidden_act", func(c, _ map[string]any) { c["hidden_act"] = "silu" }},
	} {
		if m, err := Load(edited(tc.edit), Options{Backend: "cpu"}); err == nil {
			m.Close()
			t.Errorf("%s: loaded", tc.name)
		} else if !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want it to name %q", tc.name, err, tc.want)
		}
	}
}

// TestBitNet_refusesLoRA: a ternary projection has no float weight, so an adapter that fits every shape is still refused.
func TestBitNet_refusesLoRA(t *testing.T) {
	dir := t.TempDir()
	const r = 2
	// q_proj is [64,64].
	writeSafetensors(t, filepath.Join(dir, "adapter_model.safetensors"), map[string]stTensor{
		"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {[]int{r, 64}, make([]float32, r*64)},
		"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {[]int{64, r}, make([]float32, 64*r)},
	})
	cfg := `{"peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":["q_proj"]}`
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	if m, err := Load(bitnetTiny, Options{Backend: "cpu", LoRA: dir}); err == nil {
		m.Close()
		t.Error("the adapter merged into ternary weights")
	} else if !strings.Contains(err.Error(), "LoRA merge unsupported: a ternary projection") {
		t.Errorf("LoRA: %v", err)
	}
}

// TestBitNet_noGIW: the .giw format has no form for the sub-norms, so the writer refuses the family and a directory load
// never tries to build a sidecar for it.
func TestBitNet_noGIW(t *testing.T) {
	m, err := Load(bitnetTiny, Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if giwcodec.CanSerialize(m.w.Arch) == nil {
		t.Error("CanSerialize accepts bitnet")
	}
	if _, err := SerializeWeights(m.w, "bitnet"); err == nil {
		t.Error("SerializeWeights wrote a bundle without the sub-norms")
	}
	if DirSidecarApplies(bitnetTiny, Options{}) {
		t.Error("DirSidecarApplies sends a bitnet directory to a sidecar build")
	}
	if !DirSidecarApplies("testdata/arcee-tiny", Options{}) {
		t.Error("DirSidecarApplies no longer sends an ordinary directory to its sidecar")
	}
}

// TestBitNet_priceMatchesLoad: the fit guard prices the packed projections at four weights a byte on disk and one byte each
// resident, so its estimate is what the load holds.
func TestBitNet_priceMatchesLoad(t *testing.T) {
	m, err := Load(bitnetTiny, Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	est, got := estimateSafetensorsWeightBytes(bitnetTiny, quantNone), m.ResidentWeightBytes()
	if math.Abs(float64(est-got)) > 0.02*float64(got) {
		t.Errorf("estimate %d bytes, the load holds %d", est, got)
	}
	// 2 layers of q, o [64,64], k, v [32,64], gate, up [96,64] and down [64,96], and the [256,64] embedding.
	if want := int64(2*(2*64*64+2*32*64+3*96*64) + 256*64); estimateSafetensorsParams(bitnetTiny) < want || estimateSafetensorsParams(bitnetTiny) > want+want/20 {
		t.Errorf("parameter count %d, want about %d", estimateSafetensorsParams(bitnetTiny), want)
	}
}

// countingWebGPU is a webgpu backend that counts the matmuls it is handed and computes the float ones on the CPU.
type countingWebGPU struct {
	cpuBackend
	calls *int
}

func (*countingWebGPU) Name() string { return "webgpu" }
func (b *countingWebGPU) MatmulBT(a, bb, dst []float32, M, K, N int) {
	*b.calls++
	b.cpuBackend.MatmulBT(a, bb, dst, M, K, N)
}
func (b *countingWebGPU) MatmulW8A8([]float32, []int8, []float32, []float32, int, int, int) bool {
	*b.calls++
	return false
}

// TestBitNet_webgpuStaysOnTheHost: a WebGPU request declines by name and hands the device no matmul, through the per-token and
// the batched walker. The control family shows the counter sees the staged path.
func TestBitNet_webgpuStaysOnTheHost(t *testing.T) {
	for _, tc := range []struct {
		dir, quant string
		staged     bool
	}{{bitnetTiny, "", false}, {"testdata/arcee-tiny", "int8int8", true}} {
		m, err := Load(tc.dir, Options{Backend: "cpu", Quant: tc.quant, DirectLoad: true})
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		ids := []int{1, 7, 13, 42, 99}
		run := func() [][]float32 {
			rows, err := m.forwardN(t.Context(), ids, m.NewCache(8))
			if err != nil {
				t.Fatal(err)
			}
			last, err := m.forward(3, m.NewCache(8))
			if err != nil {
				t.Fatal(err)
			}
			return append(rows, last)
		}
		want, calls := run(), 0
		m.be = &countingWebGPU{calls: &calls}
		got := run()
		if (calls > 0) != tc.staged {
			t.Errorf("%s: %d matmuls offered to webgpu, want some: %v", tc.dir, calls, tc.staged)
		}
		for i := range want {
			if !tc.staged && !slices.Equal(got[i], want[i]) {
				t.Errorf("%s: row %d differs from the cpu backend's", tc.dir, i)
			}
		}
		_, why := m.residencyGate()
		m.resDecline = why
		if p := m.DecodePath(); strings.HasPrefix(p, "webgpu-staged") != tc.staged {
			t.Errorf("%s: decode path %q, want staged: %v", tc.dir, p, tc.staged)
		}
	}
}
