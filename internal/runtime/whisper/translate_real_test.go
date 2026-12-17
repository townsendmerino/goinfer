//go:build realckpt

package whisper

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/multimodal"
)

// TestWhisperSmall_translate: whisper-small's greedy short-form decoding of a French clip with task "translate" is
// transformers' token for token (its prompt carries <|translate|>, and the language detected is French), and differs from
// the clip's transcription. The golden is scripts/pin_whisper_translate.py's.
//
//	[GOINFER_WHISPER_DIR=<checkpoint>] go test -tags realckpt ./internal/runtime/whisper/ -run TestWhisperSmall_translate -v
func TestWhisperSmall_translate(t *testing.T) {
	dir := os.Getenv("GOINFER_WHISPER_DIR")
	if dir == "" {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, "models", "whisper-small")
	}
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("no whisper-small checkpoint: %v", err)
	}
	const clip = "../../../testdata/speech/mls-french-1649-1902-000115"
	raw, err := os.ReadFile(clip + ".wav")
	if err != nil {
		t.Fatal(err)
	}
	samples, err := multimodal.DecodeWAVAnyRate(raw)
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(clip + ".whisper-small.json")
	if err != nil {
		t.Fatal(err)
	}
	type run struct {
		Sequence []int
		Text     string
	}
	var ref struct{ Translate, Transcribe run }
	if err := json.Unmarshal(b, &ref); err != nil {
		t.Fatal(err)
	}
	tr, err := LoadTranscriber(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	texts := map[string]string{}
	for task, want := range map[string]run{"translate": ref.Translate, "transcribe": ref.Transcribe} {
		text, res, err := tr.Transcribe(samples, "", task)
		if err != nil {
			t.Fatal(err)
		}
		if res.Language != "<|fr|>" {
			t.Errorf("%s: detected %s, want <|fr|>", task, res.Language)
		}
		if res.Prompt[2] != tr.Gen.TaskToID[task] {
			t.Errorf("%s: prompt %v does not carry the task token %d", task, res.Prompt, tr.Gen.TaskToID[task])
		}
		got := res.IDs // transformers' sequence is the generated ids without the prompt or the stop token
		if len(got) > 0 && got[len(got)-1] == tr.Gen.EOS {
			got = got[:len(got)-1]
		}
		if !slices.Equal(got, want.Sequence) {
			t.Errorf("%s: goinfer %v\n transformers %v", task, got, want.Sequence)
		}
		if text != want.Text {
			t.Errorf("%s: goinfer %q, transformers %q", task, text, want.Text)
		}
		texts[task] = text
		t.Logf("%s: %q", task, text)
	}
	if texts["translate"] == texts["transcribe"] {
		t.Errorf("the translation is the transcription: %q", texts["translate"])
	}
}
