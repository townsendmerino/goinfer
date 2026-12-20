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

//go:generate go run github.com/townsendmerino/refforward/cmd/refforward@v0.28.1 decode -ckpt testdata/muse-glimmer-tiny -inputs testdata/muse_glimmer_tiny_text_inputs.json -out testdata/muse_glimmer_tiny_text_golden.json -emit argmax=argmax,last_logits=last_logits,n_new=n_new,continuation_ids=continuation_ids -n-new 6

func TestMuseGlimmerTiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/muse_glimmer_tiny_text_golden.json")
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

	m, err := Load("testdata/muse-glimmer-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	if m.w.Arch.Name != "muse_glimmer" {
		t.Fatalf("arch.Name = %q, want muse_glimmer", m.w.Arch.Name)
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
	if gotArgmax != g.Argmax {
		t.Fatalf("argmax = %d, want %d", gotArgmax, g.Argmax)
	}
	cos := cosine(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - g.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("muse_glimmer tiny (safetensors): argmax=%d cosine=%.8f maxAbs=%.3e", gotArgmax, cos, maxAbs)
	if cos < 0.99999 || maxAbs > 1e-6 {
		t.Fatalf("parity miss: cosine=%.8f maxAbs=%.3e", cos, maxAbs)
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
	var bMaxAbs float64
	for i := range bLast {
		bMaxAbs = max(bMaxAbs, math.Abs(float64(bLast[i]-g.LastLogits[i])))
	}
	if bArgmax != g.Argmax || bCos < 0.99999 || bMaxAbs > 1e-6 {
		t.Fatalf("ForwardN parity miss: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", bArgmax, g.Argmax, bCos, bMaxAbs)
	}
}

func TestMuseGlimmerGGUF_tinyParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/muse_glimmer_tiny_text_golden.json")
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

	ref, err := Load("testdata/muse-glimmer-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load safetensors ref: %v", err)
	}
	defer ref.Close()

	a := ref.w.Arch
	hidden, inter, layers := a.HiddenDim, a.IntermediateDim, a.NumLayers
	heads, kvH, hd, vocab := a.NumHeads, a.NumKVHeads, a.HeadDim, a.VocabSize
	const qkScale = float32(3.87)

	kvs := []ggufKV{
		kvStr("general.architecture", "muse-glimmer"),
		kvU32("muse-glimmer.block_count", uint32(layers)),
		kvU32("muse-glimmer.context_length", 256),
		kvU32("muse-glimmer.embedding_length", uint32(hidden)),
		kvU32("muse-glimmer.feed_forward_length", uint32(inter)),
		kvU32("muse-glimmer.attention.head_count", uint32(heads)),
		kvU32("muse-glimmer.attention.head_count_kv", uint32(kvH)),
		kvU32("muse-glimmer.attention.key_length", uint32(hd)),
		kvU32("muse-glimmer.attention.value_length", uint32(hd)),
		kvF32("muse-glimmer.rope.freq_base", 500000),
		kvF32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5),
		kvF32("muse-glimmer.final_logit_softcapping", float32(a.FinalLogitSoftcap)),
		kvF32("muse-glimmer.logit_scale", 0.19611613513818404),
		kvU32("muse-glimmer.attention.sliding_window", 4),
		kvBoolArr("muse-glimmer.attention.sliding_window_pattern", []bool{true, true, true, false}),
	}

	u := func(ds ...int) []uint64 {
		out := make([]uint64, len(ds))
		for i, d := range ds {
			out[i] = uint64(d)
		}
		return out
	}

	qNormVals := make([]float32, hd)
	kNormVals := make([]float32, hd)
	for j := range hd {
		qNormVals[j] = qkScale
		kNormVals[j] = 1
	}

	var ts []ggufDataTensor
	ts = append(ts,
		ggufDataTensor{"token_embd.weight", u(hidden, vocab), wmF32(ref.w.Embed)},
		ggufDataTensor{"output.weight", u(hidden, vocab), wmF32(ref.w.LMHead)},
		ggufDataTensor{"output_norm.weight", u(hidden), ref.w.FinalNorm},
	)
	for i := range layers {
		l := &ref.w.Layers[i]
		gp := fmt.Sprintf("blk.%d.", i)
		ts = append(ts,
			ggufDataTensor{gp + "attn_norm.weight", u(hidden), l.PreAttnNorm},
			ggufDataTensor{gp + "post_attention_norm.weight", u(hidden), l.PostAttnNorm},
			ggufDataTensor{gp + "ffn_norm.weight", u(hidden), l.PreMLPNorm},
			ggufDataTensor{gp + "post_ffw_norm.weight", u(hidden), l.PostMLPNorm},
			ggufDataTensor{gp + "attn_q.weight", u(hidden, heads*hd), llamaCppPermute(wmF32(l.QProj), heads*hd, hidden, heads)},
			ggufDataTensor{gp + "attn_k.weight", u(hidden, kvH*hd), llamaCppPermute(wmF32(l.KProj), kvH*hd, hidden, kvH)},
			ggufDataTensor{gp + "attn_v.weight", u(hidden, kvH*hd), wmF32(l.VProj)},
			ggufDataTensor{gp + "attn_output.weight", u(heads*hd, hidden), wmF32(l.OProj)},
			ggufDataTensor{gp + "attn_gate.weight", u(hidden, heads*hd), wmF32(l.GProj)},
			ggufDataTensor{gp + "attn_q_norm.weight", u(hd), qNormVals},
			ggufDataTensor{gp + "attn_k_norm.weight", u(hd), kNormVals},
			ggufDataTensor{gp + "ffn_gate.weight", u(hidden, inter), wmF32(l.GateProj)},
			ggufDataTensor{gp + "ffn_up.weight", u(hidden, inter), wmF32(l.UpProj)},
			ggufDataTensor{gp + "ffn_down.weight", u(inter, hidden), wmF32(l.DownProj)},
		)
	}

	ggufPath := filepath.Join(t.TempDir(), "muse-glimmer-tiny.gguf")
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
	t.Logf("muse_glimmer tiny (GGUF): argmax=%d cosine=%.8f maxAbs=%.3e", gotArgmax, cos, maxAbs)
	if gotArgmax != g.Argmax || cos < 0.99999 || maxAbs > 1e-6 {
		t.Fatalf("GGUF parity miss: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, g.Argmax, cos, maxAbs)
	}
}
