package towerload

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
	"github.com/townsendmerino/goinfer/engine"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestMedia_spans: the spans the generators receive are the prompt's, field for field (the hash is the image's
// prefix-reuse key); a one-media prompt's ImgPos and ImgLen become its one span; the kind follows the prompt's family.
func TestMedia_spans(t *testing.T) {
	vi := towers.VisionInput{Spans: []towers.ImageSpan{{Pos: 2, Len: 3, Hash: 7}, {Pos: 11, Len: 4, Hash: 1 << 40}}, Grids: [][3]int{{1, 2, 2}, {1, 4, 4}}}
	md := Media(vi, nil)
	if len(md.Spans) != 2 || md.Kind != engine.MediaImage {
		t.Fatalf("Media gave %d spans, kind %v; want 2, MediaImage", len(md.Spans), md.Kind)
	}
	for i, s := range vi.Spans {
		if got := md.Spans[i]; got.Pos != s.Pos || got.Len != s.Len || got.Hash != s.Hash {
			t.Errorf("span %d = %+v, want %+v", i, got, s)
		}
	}
	one := Media(towers.VisionInput{ImgPos: 5, ImgLen: 9, ImgHash: 3, Grid: [3]int{1, 6, 6}, ASR: true}, nil)
	if len(one.Spans) != 1 || one.Spans[0].Pos != 5 || one.Spans[0].Len != 9 || one.Spans[0].Hash != 3 || one.Kind != engine.MediaAudio {
		t.Errorf("one-media prompt: %+v, kind %v; want one span {5 9 3}, MediaAudio", one.Spans, one.Kind)
	}
	q := &towers.Qwen3Vision{QwenGrid: towers.QwenGrid{Merge: 2, ImgTok: 42}}
	qm := Media(towers.VisionInput{ImgPos: 1, ImgLen: 4, Grid: [3]int{1, 4, 4}, Qwen: true, DeepSets: 3}, q)
	if qm.Kind != engine.MediaQwen || qm.Merge != 2 || qm.ImageToken != 42 || qm.DeepSets != 3 || len(qm.Grids) != 1 || qm.Grids[0] != [3]int{1, 4, 4} {
		t.Errorf("Qwen prompt: %+v; want MediaQwen, merge 2, image token 42, 3 DeepStack sets, the prompt's grid", qm)
	}
	for kind, vi := range map[engine.MediaKind]towers.VisionInput{engine.MediaGemma4: {Gemma4: true}, engine.MediaImageCausal: {Causal: true}} {
		if got := Media(vi, nil).Kind; got != kind {
			t.Errorf("%+v: kind %v, want %v", vi, got, kind)
		}
	}
}

// TestModalities: a checkpoint's inputs read from its config alone; a directory with no loadable tower takes neither.
func TestModalities(t *testing.T) {
	dir := func(config string) string {
		d := t.TempDir()
		if err := os.WriteFile(filepath.Join(d, "config.json"), []byte(config), 0o644); err != nil {
			t.Fatal(err)
		}
		return d
	}
	for name, c := range map[string]struct {
		dir          string
		image, audio bool
	}{
		"Qwen2.5-VL":             {dir(`{"model_type":"qwen2_5_vl"}`), true, false},
		"Gemma 4 with audio":     {dir(`{"model_type":"gemma4","audio_config":{"hidden_size":8}}`), true, true},
		"Gemma 4, no audio":      {dir(`{"model_type":"gemma4","audio_config":null}`), true, false},
		"Qwen3-ASR":              {dir(`{"model_type":"qwen3_asr"}`), false, true},
		"Voxtral":                {dir(`{"model_type":"voxtral"}`), false, true},
		"text only":              {dir(`{"model_type":"llama"}`), false, false},
		"no such directory":      {filepath.Join(t.TempDir(), "absent"), false, false},
		"Qwen3.5, no vision":     {dir(`{"model_type":"qwen3_5"}`), false, false},
		"Pixtral (Mistral 3)":    {dir(`{"model_type":"mistral3"}`), true, false},
		"LFM2-VL":                {dir(`{"model_type":"lfm2_vl"}`), true, false},
		"Muse Glimmer vision":    {dir(`{"model_type":"muse_glimmer","vision_config":{"hidden_size":64}}`), true, false},
		"Muse Glimmer text-only": {dir(`{"model_type":"muse_glimmer"}`), false, false},
		"Llama 4 vision":         {dir(`{"model_type":"llama4","vision_config":{"hidden_size":64}}`), true, false},
		"Llama 4 text-only":      {dir(`{"model_type":"llama4"}`), false, false},
	} {
		if img, aud := Modalities(c.dir); img != c.image || aud != c.audio {
			t.Errorf("%s: image %v, audio %v; want %v, %v", name, img, aud, c.image, c.audio)
		}
	}
}

// TestGemma4AudioDevice_takesTheBackendsTower: Gemma 4's audio blocks go to the serving backend's audio accelerator when the
// binary registers one for it, CUDA as well as Metal, and stay on the CPU for a backend with none or no backend at all.
func TestGemma4AudioDevice_takesTheBackendsTower(t *testing.T) {
	embeddinggemma2.RegisterAudioAccelerator("cuda", neverBuilt)
	for _, c := range []struct{ backend, want string }{{"cuda", "cuda"}, {"webgpu", ""}, {"", ""}} {
		if got, where := gemma4AudioDevice(c.backend); got != c.want || (got == "") != (where == "CPU") {
			t.Errorf("backend %q: device %q (%s), want %q", c.backend, got, where, c.want)
		}
	}
}

// neverBuilt is a registration that is never built. It is generic so the factory's encoder type is inferred, keeping this
// leaf's tests off internal/audio (internal/layout's serveapp-towerload-leaf rule).
func neverBuilt[E any](*E) (embeddinggemma2.AudioAccelerator, error) {
	return nil, fmt.Errorf("a test registration; never built")
}

type fakeTarget struct {
	tk    *tokenizer.Tokenizer
	audio towers.AudioTower
}

func (f *fakeTarget) TowerName() string                    { return "m" }
func (f *fakeTarget) TowerTokenizer() *tokenizer.Tokenizer { return f.tk }
func (f *fakeTarget) TowerModel() *decoder.Model           { return nil }
func (f *fakeTarget) SetVision(towers.VisionTower)         {}
func (f *fakeTarget) SetAudio(a towers.AudioTower)         { f.audio = a }

// TestLoadQwenASR_carriesTheTowerBackend: a Qwen3-ASR checkpoint attaches an audio tower that carries the tower backend, the one
// its encoder's layers are placed on at the first clip.
func TestLoadQwenASR_carriesTheTowerBackend(t *testing.T) {
	tk, err := tokenizer.LoadJSONBytes([]byte(`{"model":{"type":"BPE","vocab":{"<unk>":0,"<bos>":1,"<eos>":2,"a":3},"merges":[]},"added_tokens":[{"id":4,"content":"<|audio_pad|>","special":true}]}`))
	if err != nil {
		t.Fatal(err)
	}
	tg := &fakeTarget{tk: tk}
	if err := loadQwenASR([]Target{tg}, "unused", "cuda"); err != nil {
		t.Fatal(err)
	}
	q, ok := tg.audio.(*towers.QwenASRAudio)
	if !ok || q.Backend != "cuda" {
		t.Fatalf("attached %#v, want a Qwen3-ASR tower on backend cuda", tg.audio)
	}
}
