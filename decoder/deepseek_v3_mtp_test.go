package decoder

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/mtp"
)

type deepSeekV3MTPTestTarget struct {
	m     *Model
	cache *KVCache
	cc    *cpuengine.Cache
}

func (t *deepSeekV3MTPTestTarget) ForwardToken(id int) ([]float32, []float32, error) {
	logits, hids, err := t.m.ForwardCapture(id, t.cache, []int{t.m.w.Arch.NumLayers - 1})
	if err != nil {
		return nil, nil, err
	}
	h := hids[0]
	t.m.finalNorm(h)
	return logits, h, nil
}

func (t *deepSeekV3MTPTestTarget) EmbedRow(id int, dst []float32) { t.m.w.Embed.Row(id, dst) }
func (t *deepSeekV3MTPTestTarget) LMHead(normed []float32) []float32 {
	eng := t.m.cpuEngine()
	return eng.LMHeadNInto(normed, 1, t.cc.HeadLogits(t.m.w.Arch.VocabSize))
}
func (t *deepSeekV3MTPTestTarget) Snapshot() any    { return t.cc.Pos() }
func (t *deepSeekV3MTPTestTarget) Restore(snap any) { t.cc.TruncateTo(snap.(int)) }

func writeTinyDeepSeekV3MTPSafetensors(t *testing.T, dir string, m *Model) {
	t.Helper()
	a := m.w.Arch
	p := a.MLA
	h := a.HiddenDim
	nH := a.NumHeads
	qkHead := p.QKNopeHeadDim + p.QKRopeHeadDim
	latDim := p.KVLoRARank + p.QKRopeHeadDim
	kvUpDim := nH * (p.QKNopeHeadDim + p.VHeadDim)

	type entry struct {
		name  string
		shape []int
		data  []float32
	}
	var entries []entry
	seed := 1
	add := func(name string, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(((i*19+seed*13)%29)-14) * 0.02
		}
		seed++
		entries = append(entries, entry{name: name, shape: shape, data: data})
	}

	lp := fmt.Sprintf("model.layers.%d.", a.NumLayers)
	add(lp+"enorm.weight", h)
	add(lp+"hnorm.weight", h)
	add(lp+"eh_proj.weight", h, 2*h)
	add(lp+"input_layernorm.weight", h)
	if p.QLoRARank > 0 {
		add(lp+"self_attn.q_a_proj.weight", p.QLoRARank, h)
		add(lp+"self_attn.q_a_layernorm.weight", p.QLoRARank)
		add(lp+"self_attn.q_b_proj.weight", nH*qkHead, p.QLoRARank)
	} else {
		add(lp+"self_attn.q_proj.weight", nH*qkHead, h)
	}
	add(lp+"self_attn.kv_a_proj_with_mqa.weight", latDim, h)
	add(lp+"self_attn.kv_a_layernorm.weight", p.KVLoRARank)
	add(lp+"self_attn.kv_b_proj.weight", kvUpDim, p.KVLoRARank)
	add(lp+"self_attn.o_proj.weight", h, nH*p.VHeadDim)
	add(lp+"post_attention_layernorm.weight", h)

	moe := a.MoE
	add(lp+"mlp.gate.weight", moe.NumExperts, h)
	add(lp+"mlp.gate.e_score_correction_bias", moe.NumExperts)
	for e := range moe.NumExperts {
		ep := fmt.Sprintf("%smlp.experts.%d.", lp, e)
		add(ep+"gate_proj.weight", moe.IntermediateDim, h)
		add(ep+"up_proj.weight", moe.IntermediateDim, h)
		add(ep+"down_proj.weight", h, moe.IntermediateDim)
	}
	if moe.SharedIntermediateDim > 0 {
		sp := lp + "mlp.shared_experts."
		add(sp+"gate_proj.weight", moe.SharedIntermediateDim, h)
		add(sp+"up_proj.weight", moe.SharedIntermediateDim, h)
		add(sp+"down_proj.weight", h, moe.SharedIntermediateDim)
	}
	add(lp+"shared_head.norm.weight", h)

	header := make(map[string]any, len(entries))
	offset := 0
	for _, e := range entries {
		nbytes := len(e.data) * 4
		header[e.name] = map[string]any{
			"dtype":        "F32",
			"shape":        e.shape,
			"data_offsets": [2]int{offset, offset + nbytes},
		}
		offset += nbytes
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	buf := make([]byte, 8+len(hdrBytes)+offset)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:8+len(hdrBytes)], hdrBytes)
	pos := 8 + len(hdrBytes)
	for _, e := range entries {
		for _, v := range e.data {
			binary.LittleEndian.PutUint32(buf[pos:pos+4], math.Float32bits(v))
			pos += 4
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatalf("write mtp safetensors: %v", err)
	}
}

// TestDeepSeekV3MTP_bitIdenticalToGreedyGenerate verifies that DeepSeek-V3 built-in MTP
// speculative decoding (with lossless MLA latent cache rollback) produces the exact same
// greedy token sequence as plain Generate across K=1, K=2, and K=4.
func TestDeepSeekV3MTP_bitIdenticalToGreedyGenerate(t *testing.T) {
	m, err := Load("../testdata/deepseek-tiny", Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	mtpDir := t.TempDir()
	writeTinyDeepSeekV3MTPSafetensors(t, mtpDir, m)
	w, err := mtp.LoadDeepSeekV3Safetensors(mtpDir, m.w.Arch)
	if err != nil {
		t.Fatalf("LoadDeepSeekV3Safetensors: %v", err)
	}
	defer w.Close()

	ctx := context.Background()
	prompt := []int{2, 7, 13, 19, 29, 5}
	const maxTok = 12
	sp := SamplingParams{Temperature: 0}

	baseCh, baseGen := m.Generate(ctx, prompt, maxTok, sp)
	var want []int
	for tok := range baseCh {
		want = append(want, tok)
	}
	if err := baseGen.Err(); err != nil {
		t.Fatalf("plain Generate err: %v", err)
	}
	if len(want) == 0 {
		t.Fatal("plain Generate emitted 0 tokens")
	}

	for _, K := range []int{1, 2, 4} {
		cache := m.NewCache(len(prompt) + maxTok + K + 8)
		tgt := &deepSeekV3MTPTestTarget{m: m, cache: cache, cc: m.cpuCache(cache)}
		var got []int
		stats, err := mtp.RunDeepSeekV3SpecLoop(ctx, tgt, w, prompt, maxTok, K,
			func(tok int) bool { return m.isStop(tok, sp) },
			func(tok int) bool { got = append(got, tok); return true },
		)
		if err != nil {
			t.Fatalf("RunDeepSeekV3SpecLoop(K=%d): %v", K, err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("RunDeepSeekV3SpecLoop(K=%d) mismatch:\n got  %v\n want %v", K, got, want)
		}
		if stats.Rounds == 0 || stats.Drafted == 0 {
			t.Fatalf("RunDeepSeekV3SpecLoop(K=%d): expected non-zero stats, got %+v", K, stats)
		}
	}
}
