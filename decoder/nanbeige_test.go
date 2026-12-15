package decoder

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

//go:generate go run github.com/townsendmerino/refforward/cmd/refforward@v0.28.0 decode -ckpt testdata/nanbeige-tiny -inputs testdata/nanbeige_tiny_text_inputs.json -out testdata/nanbeige_tiny_text_golden.json -emit argmax=argmax,last_logits=last_logits,n_new=n_new,continuation_ids=continuation_ids -n-new 6

func TestNanbeigeTiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/nanbeige_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load("testdata/nanbeige-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	if m.w.Arch.Name != "nanbeige" {
		t.Fatalf("arch.Name = %q, want nanbeige", m.w.Arch.Name)
	}
	if m.w.Arch.LoopLayers != 2 || m.w.Arch.NumLayers != 4 {
		t.Fatalf("LoopLayers=%d NumLayers=%d, want 2 and 4", m.w.Arch.LoopLayers, m.w.Arch.NumLayers)
	}

	c := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, c)
		if err != nil {
			t.Fatalf("Forward(%d): %v", id, err)
		}
	}
	gotArgmax := argmaxF32(logits)
	cos := cosine(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - g.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("nanbeige tiny (safetensors): argmax=%d cosine=%.8f maxAbs=%.3e", gotArgmax, cos, maxAbs)
	if gotArgmax != g.Argmax || cos < 0.99999 || maxAbs > 1e-4 {
		t.Fatalf("parity miss: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, g.Argmax, cos, maxAbs)
	}

	// Verify 6-token greedy continuation matches golden exactly.
	next := gotArgmax
	for i, want := range g.ContinuationIDs {
		if next != want {
			t.Fatalf("continuation[%d] = %d, want %d", i, next, want)
		}
		if i+1 < len(g.ContinuationIDs) {
			logits, err = m.forward(next, c)
			if err != nil {
				t.Fatalf("Forward(cont[%d]=%d): %v", i, next, err)
			}
			next = argmaxF32(logits)
		}
	}

	// Verify batched ForwardN matches sequential Forward.
	cBatch := m.NewCache(0)
	rows, err := m.forwardN(context.Background(), g.PromptIDs, cBatch)
	if err != nil {
		t.Fatalf("ForwardN: %v", err)
	}
	bLast := rows[len(rows)-1]
	bArgmax := argmaxF32(bLast)
	bCos := cosine(bLast, g.LastLogits)
	if bArgmax != g.Argmax || bCos < 0.99999 {
		t.Fatalf("ForwardN parity miss: argmax=%d (want %d) cosine=%.8f", bArgmax, g.Argmax, bCos)
	}
}

func TestNanbeigeGGUF_tinyParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/nanbeige_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	ref, err := Load("testdata/nanbeige-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load safetensors ref: %v", err)
	}
	defer ref.Close()

	a := ref.w.Arch
	hidden, inter, physLayers := a.HiddenDim, a.IntermediateDim, a.LoopLayers
	heads, kvH, hd, vocab := a.NumHeads, a.NumKVHeads, a.HeadDim, a.VocabSize

	kvs := []ggufKV{
		kvStr("general.architecture", "nanbeige"),
		kvU32("nanbeige.block_count", uint32(physLayers)),
		kvU32("nanbeige.context_length", 256),
		kvU32("nanbeige.embedding_length", uint32(hidden)),
		kvU32("nanbeige.feed_forward_length", uint32(inter)),
		kvU32("nanbeige.attention.head_count", uint32(heads)),
		kvU32("nanbeige.attention.head_count_kv", uint32(kvH)),
		kvU32("nanbeige.attention.key_length", uint32(hd)),
		kvU32("nanbeige.attention.value_length", uint32(hd)),
		kvF32("nanbeige.rope.freq_base", 120000000),
		kvF32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5),
		kvU32("nanbeige.num_loops", uint32(a.NumLayers/physLayers)),
	}

	u := func(ds ...int) []uint64 {
		out := make([]uint64, len(ds))
		for i, d := range ds {
			out[i] = uint64(d)
		}
		return out
	}

	var ts []ggufDataTensor
	ts = append(ts,
		ggufDataTensor{"token_embd.weight", u(hidden, vocab), wmF32(ref.w.Embed)},
		ggufDataTensor{"output.weight", u(hidden, vocab), wmF32(ref.w.LMHead)},
		ggufDataTensor{"output_norm.weight", u(hidden), ref.w.FinalNorm},
	)
	for i := range physLayers {
		l := &ref.w.Layers[i]
		gp := fmt.Sprintf("blk.%d.", i)
		ts = append(ts,
			ggufDataTensor{gp + "attn_norm.weight", u(hidden), l.PreAttnNorm},
			ggufDataTensor{gp + "ffn_norm.weight", u(hidden), l.PreMLPNorm},
			ggufDataTensor{gp + "attn_q.weight", u(hidden, heads*hd), wmF32(l.QProj)},
			ggufDataTensor{gp + "attn_k.weight", u(hidden, kvH*hd), wmF32(l.KProj)},
			ggufDataTensor{gp + "attn_v.weight", u(hidden, kvH*hd), wmF32(l.VProj)},
			ggufDataTensor{gp + "attn_output.weight", u(heads*hd, hidden), wmF32(l.OProj)},
			ggufDataTensor{gp + "ffn_gate.weight", u(hidden, inter), wmF32(l.GateProj)},
			ggufDataTensor{gp + "ffn_up.weight", u(hidden, inter), wmF32(l.UpProj)},
			ggufDataTensor{gp + "ffn_down.weight", u(inter, hidden), wmF32(l.DownProj)},
		)
	}

	ggufPath := filepath.Join(t.TempDir(), "nanbeige-tiny.gguf")
	if err := os.WriteFile(ggufPath, buildGGUFData(kvs, ts), 0o600); err != nil {
		t.Fatalf("write gguf: %v", err)
	}

	m, err := Load(ggufPath, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load GGUF: %v", err)
	}
	defer m.Close()

	c := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, c)
		if err != nil {
			t.Fatalf("Forward(%d): %v", id, err)
		}
	}
	gotArgmax := argmaxF32(logits)
	cos := cosine(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - g.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("nanbeige tiny (GGUF): argmax=%d cosine=%.8f maxAbs=%.3e", gotArgmax, cos, maxAbs)
	if gotArgmax != g.Argmax || cos < 0.99999 || maxAbs > 1e-4 {
		t.Fatalf("GGUF parity miss: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, g.Argmax, cos, maxAbs)
	}
}
