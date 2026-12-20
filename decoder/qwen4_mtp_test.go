package decoder

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

type qwen4MTPTestTarget struct {
	m     *Model
	cache *KVCache
	cc    *cpuengine.Cache
}

func (t *qwen4MTPTestTarget) ForwardToken(id int) ([]float32, []float32, error) {
	logits, err := t.m.forward(id, t.cache)
	if err != nil {
		return nil, nil, err
	}
	return logits, t.cc.Qwen4[0].LastHyper(), nil
}

func (t *qwen4MTPTestTarget) EmbedRow(id int, dst []float32) { t.m.w.Embed.Row(id, dst) }
func (t *qwen4MTPTestTarget) LMHead(mixed []float32) []float32 {
	eng := t.m.cpuEngine()
	return eng.LMHeadNInto(mixed, 1, t.cc.HeadLogits(t.m.w.Arch.VocabSize))
}
func (t *qwen4MTPTestTarget) Snapshot() *qwen4.StateSnapshot    { return t.cc.Qwen4[0].Snapshot() }
func (t *qwen4MTPTestTarget) Restore(snap *qwen4.StateSnapshot) { t.cc.Qwen4[0].Restore(snap) }

func writeTinyMTPSafetensors(t *testing.T, dir string, m *Model) {
	t.Helper()
	a := m.w.Arch
	q4 := a.Qwen4
	hd := a.HiddenDim
	hcDim := q4.HCCount * hd
	shd := a.HeadDim
	kvDim := a.NumKVHeads * shd
	expInter := a.MoE.IntermediateDim
	sharedInter := a.MoE.SharedIntermediateDim
	nE := a.MoE.NumExperts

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

	add("mtp.pre_fc_norm_embedding.weight", hd)
	add("mtp.pre_fc_norm_hidden.weight", hcDim)
	add("mtp.fc_embedding.weight", hd, hd)
	add("mtp.fc_hidden.weight", hd, hd)
	add("mtp.hyper_connection_mixer.hc_norm.weight", hcDim)
	add("mtp.hyper_connection_mixer.input_mix_weight_down.weight", q4.HCLowrank, hcDim)
	add("mtp.hyper_connection_mixer.input_mix_weight_up.weight", hcDim, q4.HCLowrank)

	const lp = "mtp.layers.0."
	for _, hc := range []string{"attn_hyper_connection.", "mlp_hyper_connection."} {
		add(lp+hc+"hc_norm.weight", hcDim)
		add(lp+hc+"input_mix_weight_down.weight", q4.HCLowrank, hcDim)
		add(lp+hc+"input_mix_weight_up.weight", hcDim, q4.HCLowrank)
		add(lp+hc+"block_inject_weight.weight", q4.HCCount, hcDim)
	}
	add(lp+"self_attn.q_proj.weight", a.NumHeads*shd*2, hd)
	add(lp+"self_attn.k_proj.weight", kvDim, hd)
	add(lp+"self_attn.v_proj.weight", kvDim, hd)
	add(lp+"self_attn.o_proj.weight", hd, a.NumHeads*shd)
	add(lp+"self_attn.q_norm.weight", shd)
	add(lp+"self_attn.k_norm.weight", shd)
	add(lp+"self_attn.indexer.index_qk_proj.weight", (q4.IndexerNHeads+q4.IndexerKVHeads)*q4.IndexerHeadDim, hd)
	add(lp+"self_attn.indexer.q_layernorm.weight", q4.IndexerHeadDim)
	add(lp+"self_attn.indexer.k_layernorm.weight", q4.IndexerHeadDim)
	add(lp+"mlp.gate.weight", nE, hd)
	add(lp+"mlp.experts.gate_up_proj", nE, 2*expInter, hd)
	add(lp+"mlp.experts.down_proj", nE, hd, expInter)
	if sharedInter > 0 {
		add(lp+"mlp.shared_expert.gate_proj.weight", sharedInter, hd)
		add(lp+"mlp.shared_expert.up_proj.weight", sharedInter, hd)
		add(lp+"mlp.shared_expert.down_proj.weight", hd, sharedInter)
		add(lp+"mlp.shared_expert_gate.weight", 1, hd)
	}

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

// TestQwen4MTP_bitIdenticalToGreedyGenerate verifies that Qwen4-MoE MTP speculative decoding
// (with lossless GDN/PLE/QSA state rollback) produces the exact same greedy token sequence as
// plain Generate across K=1 and K=3.
func TestQwen4MTP_bitIdenticalToGreedyGenerate(t *testing.T) {
	m, err := Load("testdata/qwen4-moe-tiny", Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	mtpDir := t.TempDir()
	writeTinyMTPSafetensors(t, mtpDir, m)
	h := wbuildHooks(nil)
	mtp, err := wbuild.LoadQwen4MTPSafetensors(mtpDir, m.w.Arch, quantNone, false, false, &h)
	if err != nil {
		t.Fatalf("LoadQwen4MTPSafetensors: %v", err)
	}

	ctx := context.Background()
	prompt := []int{1, 5, 11, 19, 23, 7}
	const maxTok = 10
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

	for _, K := range []int{1, 3} {
		cache := m.NewCache(len(prompt) + maxTok + K + 8)
		tgt := &qwen4MTPTestTarget{m: m, cache: cache, cc: m.cpuCache(cache)}
		var got []int
		stats, err := qwen4.RunSpecLoop(ctx, tgt, m.w.Arch, mtp, prompt, maxTok, K,
			func(tok int) bool { return m.isStop(tok, sp) },
			func(tok int) bool { got = append(got, tok); return true },
		)
		if err != nil {
			t.Fatalf("RunSpecLoop(K=%d): %v", K, err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("RunSpecLoop(K=%d) mismatch:\n got  %v\n want %v", K, got, want)
		}
		if stats.Rounds == 0 || stats.Drafted == 0 {
			t.Fatalf("RunSpecLoop(K=%d): expected non-zero stats, got %+v", K, stats)
		}
	}
}
