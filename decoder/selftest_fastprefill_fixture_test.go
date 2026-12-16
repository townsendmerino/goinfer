package decoder

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"
)

// fastPrefillFixtureWeights is llama-fastprefill-tiny's model.safetensors.fixture: a dense Llama (hidden 128, 2 query heads
// of head dim 64 over 1 KV head, FFN 256, 2 layers, vocab 256) with seeded uniform weights of standard deviation 0.02 and
// RMSNorm weights of 1. The values come from integer draws times one constant, so every platform writes the same bytes.
// The file is embedded as .fixture so the censuses, which read committed config.json and .safetensors pairs, do not list it.
func fastPrefillFixtureWeights() []byte {
	const hidden, heads, kvHeads, headDim, inter, layers, vocab = 128, 2, 1, 64, 256, 2, 256
	type tensor struct {
		name  string
		shape []int
		norm  bool
	}
	ts := []tensor{{"model.embed_tokens.weight", []int{vocab, hidden}, false}}
	for i := range layers {
		p := fmt.Sprintf("model.layers.%d.", i)
		ts = append(ts,
			tensor{p + "input_layernorm.weight", []int{hidden}, true},
			tensor{p + "self_attn.q_proj.weight", []int{heads * headDim, hidden}, false},
			tensor{p + "self_attn.k_proj.weight", []int{kvHeads * headDim, hidden}, false},
			tensor{p + "self_attn.v_proj.weight", []int{kvHeads * headDim, hidden}, false},
			tensor{p + "self_attn.o_proj.weight", []int{hidden, heads * headDim}, false},
			tensor{p + "post_attention_layernorm.weight", []int{hidden}, true},
			tensor{p + "mlp.gate_proj.weight", []int{inter, hidden}, false},
			tensor{p + "mlp.up_proj.weight", []int{inter, hidden}, false},
			tensor{p + "mlp.down_proj.weight", []int{hidden, inter}, false},
		)
	}
	ts = append(ts, tensor{"model.norm.weight", []int{hidden}, true}, tensor{"lm_head.weight", []int{vocab, hidden}, false})

	// A uniform on [-a, a] has standard deviation a/sqrt(3); a = 0.02*sqrt(3), in steps of a/2^23.
	scale := float32(0.02 * math.Sqrt(3) / (1 << 23))
	rng := rand.New(rand.NewPCG(20261216, 512))
	type meta struct {
		DType   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	var header bytes.Buffer
	header.WriteString(`{"__metadata__":{"format":"pt"}`)
	var blob []byte
	for _, t := range ts {
		n := 1
		for _, d := range t.shape {
			n *= d
		}
		off := len(blob)
		for range n {
			v := float32(1)
			if !t.norm {
				v = float32(int32(rng.Uint64()>>40)-1<<23) * scale
			}
			blob = binary.LittleEndian.AppendUint32(blob, math.Float32bits(v))
		}
		m, _ := json.Marshal(meta{"F32", t.shape, [2]int{off, len(blob)}})
		fmt.Fprintf(&header, ",%q:%s", t.name, m)
	}
	header.WriteString("}")
	for header.Len()%8 != 0 {
		header.WriteByte(' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(header.Len()))
	return append(append(out, header.Bytes()...), blob...)
}

const fastPrefillFixturePath = "selftestdata/llama-fastprefill-tiny/model.safetensors.fixture"

// The embedded llama-fastprefill-tiny weights are fastPrefillFixtureWeights' bytes (-update rewrites them), and the fixture
// loads on the CPU with its window covering the probe.
func TestSelfTestFastPrefillFixture_matchesItsWriter(t *testing.T) {
	want := fastPrefillFixtureWeights()
	if *updateMatrix {
		if err := os.WriteFile(fastPrefillFixturePath, want, 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("wrote %s (%d bytes)", fastPrefillFixturePath, len(want))
		return
	}
	got, err := selfTestFS.ReadFile(fastPrefillFixturePath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("the embedded fixture (%d bytes) differs from fastPrefillFixtureWeights (%d bytes); run -update", len(got), len(want))
	}
	dir := t.TempDir()
	if err := writeSelfTestFixture(dir, "llama-fastprefill-tiny", nil); err != nil {
		t.Fatal(err)
	}
	m, err := Load(dir, Options{Backend: "cpu", Quant: "int4", noSelfTest: true, DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if s := m.Shape(); s.Vocab != 256 {
		t.Errorf("vocab %d, want 256", s.Vocab)
	}
}
