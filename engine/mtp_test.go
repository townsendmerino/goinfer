package engine

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mtp"
)

func writeTinyQwen35MTPForEngine(t *testing.T, dir string, m *decoder.Model) {
	t.Helper()
	a := m.Weights().Arch
	h, hd, nH, nKV, inter := a.HiddenDim, a.HeadDim, a.NumHeads, a.NumKVHeads, a.IntermediateDim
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
		header[e.name] = map[string]any{"dtype": "F32", "shape": e.shape, "data_offsets": [2]int{offset, offset + nbytes}}
		offset += nbytes
	}
	hdrBytes, _ := json.Marshal(header)
	buf := make([]byte, 8+len(hdrBytes)+offset)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	pos := 8 + len(hdrBytes)
	for _, e := range entries {
		for _, v := range e.data {
			binary.LittleEndian.PutUint32(buf[pos:pos+4], math.Float32bits(v))
			pos += 4
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestLocalMTP_bitIdenticalToPlainGreedy(t *testing.T) {
	m, err := decoder.Load("../decoder/testdata/qwen3_5-tiny", decoder.Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	mtpDir := t.TempDir()
	writeTinyQwen35MTPForEngine(t, mtpDir, m)
	head, err := mtp.Open(mtpDir, m.Weights().Arch)
	if err != nil {
		t.Fatalf("mtp.Open: %v", err)
	}
	defer head.Close()
	if head.Kind() != "qwen3_5" {
		t.Fatalf("Kind = %q, want qwen3_5", head.Kind())
	}

	req := Request{
		PromptIDs: []int{1, 5, 11, 19, 23, 7},
		MaxTokens: 10,
		Sampling:  decoder.SamplingParams{Temperature: 0},
	}
	drain := func(st *Stream) ([]int, *Report) {
		defer st.Close()
		var out []int
		for tok := range st.Tokens() {
			out = append(out, tok)
		}
		return out, st.Report()
	}

	want, wantRep := drain(Local{Model: m, Pool: freshPool{m}}.Start(context.Background(), req))
	if wantRep != nil && wantRep.Err != nil {
		t.Fatalf("plain err: %v", wantRep.Err)
	}
	got, gotRep := drain(Local{Model: m, Pool: freshPool{m}, MTP: head, MTPDraftK: 2}.Start(context.Background(), req))
	if gotRep == nil || gotRep.Err != nil {
		t.Fatalf("MTP err: %+v", gotRep)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("MTP tokens %v != plain %v", got, want)
	}
	if gotRep.SpecDrafted == 0 {
		t.Fatalf("expected SpecDrafted > 0, got %+v", gotRep)
	}
}
