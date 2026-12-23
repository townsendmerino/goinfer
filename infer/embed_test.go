package infer

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
)

func unit(v []float32) []float32 {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	out := slices.Clone(v)
	for i := range out {
		out[i] = float32(float64(out[i]) / math.Sqrt(sum))
	}
	return out
}

func near(a, b []float32) bool {
	return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Abs(float64(x-y)) < 1e-5 })
}

// TestEmbed_decoder checks each vector against the decoder's own last hidden state, scaled to unit length.
func TestEmbed_decoder(t *testing.T) {
	m := openTiny(t, chatMLTemplate)
	inputs := []string{"one thing", "another"}
	got, err := m.Embed(t.Context(), inputs...)
	if err != nil || len(got) != len(inputs) {
		t.Fatalf("%d vectors, %v", len(got), err)
	}
	for i, text := range inputs {
		ids, err := m.Tokenizer().Encode(text, false)
		if err != nil {
			t.Fatal(err)
		}
		h, err := m.Decoder().HiddenLast(ids)
		if err != nil {
			t.Fatal(err)
		}
		if !near(got[i], unit(h)) {
			t.Errorf("input %d: the vector is not the unit last hidden state", i)
		}
	}
	if _, err := m.Embed(t.Context(), "x", ""); err == nil {
		t.Error("an empty input gave a vector")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := m.Embed(ctx, "x"); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled Embed = %v, want context.Canceled", err)
	}
	if got, err := m.Embed(t.Context()); err != nil || len(got) != 0 {
		t.Errorf("Embed of nothing = %v, %v", got, err)
	}
	qgot, err := m.EmbedQuery(t.Context(), "one thing")
	if err != nil {
		t.Fatalf("EmbedQuery: %v", err)
	}
	if near(qgot, got[0]) {
		t.Error("decoder EmbedQuery matched document Embed; want Qwen3 query-instruction prefix applied")
	}
}

// tinyEncoderDir is the random-weight EmbeddingGemma 2 fixture with tinyDir's tokenizer, its <s> and </s> renamed.
func tinyEncoderDir(t *testing.T) string {
	t.Helper()
	dir := tinyDir(t, "")
	for _, f := range []string{"config.json", "model.safetensors"} {
		b, err := os.ReadFile(filepath.Join("../testdata/embeddinggemma2-tiny", f))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeJSON(t, filepath.Join(dir, "config_sentence_transformers.json"), map[string]any{"prompts": map[string]string{"document": "doc ", "query": "qry "}})
	p := filepath.Join(dir, "tokenizer.json")
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var tok map[string]any
	if err := json.Unmarshal(b, &tok); err != nil {
		t.Fatal(err)
	}
	names := map[string]string{"<s>": "<bos>", "</s>": "<eos>"}
	vocab := tok["model"].(map[string]any)["vocab"].(map[string]any)
	for old, name := range names {
		vocab[name] = vocab[old]
		delete(vocab, old)
	}
	for _, a := range tok["added_tokens"].([]any) {
		a := a.(map[string]any)
		if name, ok := names[a["content"].(string)]; ok {
			a["content"] = name
		}
	}
	writeJSON(t, p, tok)
	return dir
}

// TestOpen_embeddingEncoder opens an encoder checkpoint: Embed gives the encoder's vectors, and every other method
// refuses instead of reaching a decoder that is not there.
func TestOpen_embeddingEncoder(t *testing.T) {
	dir := tinyEncoderDir(t)
	m, err := Open(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if m.Decoder() != nil || m.Tokenizer() != nil || m.Template() != nil {
		t.Error("an encoder hands out generation parts")
	}
	enc, err := embeddinggemma2.LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	want, err := enc.Encode("some text", false)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Embed(t.Context(), "other", "some text")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || !near(got[1], unit(want)) || near(got[0], got[1]) {
		t.Error("Embed's vectors are not the encoder's")
	}
	wantQ, err := enc.Encode("some text", true)
	if err != nil {
		t.Fatal(err)
	}
	gotQ, err := m.EmbedQuery(t.Context(), "some text")
	if err != nil {
		t.Fatal(err)
	}
	if !near(gotQ, unit(wantQ)) || near(gotQ, got[1]) {
		t.Error("EmbedQuery's vector is not the encoder's query vector")
	}

	calls := map[string]func() error{
		"Chat": func() error { _, err := m.Chat(t.Context(), "", User("x"), Options{}); return err },
		"StreamChat": func() (last error) {
			for _, err := range m.StreamChat(t.Context(), "", User("x"), Options{}) {
				last = err
			}
			return last
		},
		"GenerateStruct": func() error {
			_, err := GenerateStruct[verdict](t.Context(), m, "", User("x"), Options{})
			return err
		},
		"Session": func() error { _, err := m.NewSession("").Chat(t.Context(), "x", Options{}); return err },
		"Rerank":  func() error { _, err := m.Rerank(t.Context(), "q", []string{"d"}); return err },
	}
	for name, call := range calls {
		if err := call(); !errors.Is(err, ErrEmbeddingOnly) {
			t.Errorf("%s = %v, want ErrEmbeddingOnly", name, err)
		}
	}
	for range 2 {
		if err := m.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	}
	if _, err := m.Embed(t.Context(), "x"); !errors.Is(err, decoder.ErrClosed) {
		t.Errorf("Embed after Close = %v, want decoder.ErrClosed", err)
	}
}
