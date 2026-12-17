package chatapp

import (
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeConfigDir writes a checkpoint directory holding only config.json (and, when pre is set, preprocessor_config.json):
// planMedia reads config files and never weights.
func writeConfigDir(t *testing.T, config, pre string) string {
	t.Helper()
	return writeGlmDir(t, config, pre)
}

// --audio is a real flag on chat's own FlagSet, takes a path and defaults to off; --image's usage names more than GLM-OCR.
func TestFlags_audioParses(t *testing.T) {
	fs := flag.NewFlagSet("chat", flag.ContinueOnError)
	cf := registerFlags(fs)
	f := fs.Lookup("audio")
	if f == nil {
		t.Fatal("--audio is not registered")
	}
	if f.DefValue != "" || !strings.Contains(f.Usage, "WAV") || !strings.Contains(f.Usage, "Qwen3-ASR") {
		t.Errorf("--audio default %q, usage %q", f.DefValue, f.Usage)
	}
	if u := fs.Lookup("image").Usage; strings.Contains(u, "GLM-OCR only") || !strings.Contains(u, "Qwen3-VL") {
		t.Errorf("--image usage still reads as GLM-OCR only: %q", u)
	}
	if err := fs.Parse([]string{"--model", "/m/gemma-4-E2B", "--audio", "clip.wav"}); err != nil {
		t.Fatal(err)
	}
	if *cf.audio != "clip.wav" || *cf.model != "/m/gemma-4-E2B" {
		t.Errorf("parsed audio=%q model=%q", *cf.audio, *cf.model)
	}
}

// planMedia sends each family class down its path before any model loads: GLM-OCR to its own OCR path, every other
// vision family to the shared image path, the audio-in families to the audio path, and refuses a model without the
// tower, naming the flag and what it takes.
func TestPlanMedia_familyClasses(t *testing.T) {
	glm := writeConfigDir(t, glmTestConf, glmTestPre)
	qwen25 := writeConfigDir(t, `{"model_type":"qwen2_5_vl","vision_config":{"depth":2}}`, "")
	gemma4Audio := writeConfigDir(t, `{"model_type":"gemma4","vision_config":{},"audio_config":{"hidden_size":8}}`, "")
	gemma4 := writeConfigDir(t, `{"model_type":"gemma4","vision_config":{}}`, "")
	asr := writeConfigDir(t, `{"model_type":"qwen3_asr"}`, "")
	voxtral := writeConfigDir(t, `{"model_type":"voxtral","audio_config":{}}`, "")
	text := writeConfigDir(t, `{"model_type":"llama"}`, "")
	file := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(file, []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, model, image, audio, batch string
		want                             mediaKind
		wantErr                          string
	}{
		{"no media", text, "", "", "", mediaNone, ""},
		{"GLM-OCR image", glm, "a.png", "", "", mediaGlmOcr, ""},
		{"Qwen2.5-VL image", qwen25, "a.png", "", "", mediaImage, ""},
		{"Gemma 4 image", gemma4, "a.png", "", "", mediaImage, ""},
		{"Gemma 4 E-model audio", gemma4Audio, "", "a.wav", "", mediaAudio, ""},
		{"Qwen3-ASR audio", asr, "", "a.wav", "", mediaAudio, ""},
		{"Voxtral audio", voxtral, "", "a.wav", "", mediaAudio, ""},
		{"Gemma 4 without an audio tower", gemma4, "", "a.wav", "", 0, "--audio"},
		{"Qwen3-ASR image", asr, "a.png", "", "", 0, "no vision tower"},
		{"GLM-OCR audio", glm, "", "a.wav", "", 0, "no audio tower"},
		{"text-only image", text, "a.png", "", "", 0, "no vision tower"},
		{"text-only audio", text, "", "a.wav", "", 0, "no audio tower"},
		{"a model file", file, "a.png", "", "", 0, "checkpoint directory"},
		{"image without --model", "", "a.png", "", "", 0, "--model"},
		{"audio with --batch", asr, "", "a.wav", "b.jsonl", 0, "--batch"},
		{"image and audio", gemma4Audio, "a.png", "a.wav", "", 0, "--image and --audio"},
	} {
		got, err := planMedia(tc.model, tc.image, tc.audio, tc.batch)
		switch {
		case tc.wantErr == "" && (err != nil || got != tc.want):
			t.Errorf("%s: kind %v, err %v; want kind %v", tc.name, got, err, tc.want)
		case tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)):
			t.Errorf("%s: error %v, want one naming %q", tc.name, err, tc.wantErr)
		}
	}
}
