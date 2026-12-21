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
	"github.com/townsendmerino/goinfer/internal/runtime/mtp"
)

type qwen35MTPSnap struct {
	pos int
	rec *cpuengine.RecurrentCheckpoint
}

type qwen35MTPTestTarget struct {
	m        *Model
	cache    *KVCache
	cc       *cpuengine.Cache
	postNorm bool
}

func (t *qwen35MTPTestTarget) ForwardToken(id int) ([]float32, []float32, error) {
	logits, hids, err := t.m.ForwardCapture(id, t.cache, []int{t.m.w.Arch.NumLayers - 1})
	if err != nil {
		return nil, nil, err
	}
	h := hids[0]
	if t.postNorm {
		t.m.finalNorm(h)
	}
	return logits, h, nil
}

func (t *qwen35MTPTestTarget) EmbedRow(id int, dst []float32) { t.m.w.Embed.Row(id, dst) }
func (t *qwen35MTPTestTarget) LMHead(normed []float32) []float32 {
	eng := t.m.cpuEngine()
	return eng.LMHeadNInto(normed, 1, t.cc.HeadLogits(t.m.w.Arch.VocabSize))
}

func (t *qwen35MTPTestTarget) Snapshot() any {
	return qwen35MTPSnap{pos: t.cc.Pos(), rec: t.cc.SaveRecurrent()}
}

func (t *qwen35MTPTestTarget) Restore(snap any) {
	s := snap.(qwen35MTPSnap)
	t.cc.TruncateTo(s.pos)
	if s.rec != nil {
		_ = t.cc.RestoreRecurrent(s.rec)
	}
}

func writeTinyQwen35MTPSafetensors(t *testing.T, dir string, m *Model) {
	t.Helper()
	a := m.w.Arch
	h := a.HiddenDim
	hd := a.HeadDim
	nH, nKV := a.NumHeads, a.NumKVHeads
	inter := a.IntermediateDim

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
			data[i] = float32(((i*17+seed*11)%29)-14) * 0.02
		}
		seed++
		entries = append(entries, entry{name: name, shape: shape, data: data})
	}

	add("mtp.pre_fc_norm_embedding.weight", h)
	add("mtp.pre_fc_norm_hidden.weight", h)
	add("mtp.fc.weight", h, 2*h)
	const lp = "mtp.layers.0."
	add(lp+"input_layernorm.weight", h)
	add(lp+"self_attn.q_proj.weight", 2*nH*hd, h)
	add(lp+"self_attn.k_proj.weight", nKV*hd, h)
	add(lp+"self_attn.v_proj.weight", nKV*hd, h)
	add(lp+"self_attn.o_proj.weight", h, nH*hd)
	add(lp+"self_attn.q_norm.weight", hd)
	add(lp+"self_attn.k_norm.weight", hd)
	add(lp+"post_attention_layernorm.weight", h)
	add(lp+"mlp.gate_proj.weight", inter, h)
	add(lp+"mlp.up_proj.weight", inter, h)
	add(lp+"mlp.down_proj.weight", h, inter)
	add("mtp.norm.weight", h)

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

// TestQwen35MTP_bitIdenticalToGreedyGenerate verifies that Qwen3.5 built-in MTP speculative
// decoding (with lossless GDN + full-attention KV rollback) produces the exact same greedy
// token sequence as plain Generate across K=1, K=2, and K=4.
func TestQwen35MTP_bitIdenticalToGreedyGenerate(t *testing.T) {
	m, err := Load("testdata/qwen3_5-tiny", Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	mtpDir := t.TempDir()
	writeTinyQwen35MTPSafetensors(t, mtpDir, m)
	w, err := mtp.LoadQwen35Safetensors(mtpDir, m.w.Arch)
	if err != nil {
		t.Fatalf("LoadQwen35Safetensors: %v", err)
	}
	defer w.Close()

	ctx := context.Background()
	prompt := []int{1, 5, 11, 19, 23, 7}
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
		tgt := &qwen35MTPTestTarget{m: m, cache: cache, cc: m.cpuCache(cache), postNorm: true}
		var got []int
		stats, err := mtp.RunSpecLoop(ctx, tgt, w, prompt, maxTok, K,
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
