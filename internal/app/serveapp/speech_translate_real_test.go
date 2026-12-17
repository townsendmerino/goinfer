//go:build realckpt

package serveapp

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// TestTranslations_realFrenchClip: through both routes on whisper-small, a French clip's translation is English and not its
// transcription, verbose_json naming the task each ran.
//
//	go test -tags realckpt ./internal/app/serveapp/ -run TestTranslations_realFrenchClip -v
func TestTranslations_realFrenchClip(t *testing.T) {
	dir := whisperSmallDir(t)
	sm, err := loadSpeech(modelSpec{name: "w", path: dir}, config{visionDevice: "cpu", load: loadflags.Flags{Backend: "cpu"}})
	if err != nil {
		t.Fatal(err)
	}
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{}, speech: map[string]*speechModel{"w": sm}}}
	wav, err := os.ReadFile("../../../testdata/speech/mls-french-1649-1902-000115.wav")
	if err != nil {
		t.Fatal(err)
	}
	form := map[string]string{"response_format": "verbose_json", "temperature": "0"}
	var tl, tc struct{ Task, Language, Text string }
	if rec := postTranslation(t, s, form, wav); rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &tl) != nil {
		t.Fatalf("translation: %d %q", rec.Code, rec.Body.String())
	}
	if rec := post(t, s, form, nil, wav); rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &tc) != nil {
		t.Fatalf("transcription: %d %q", rec.Code, rec.Body.String())
	}
	t.Logf("translation %+v\ntranscription %+v", tl, tc)
	if tl.Task != "translate" || tc.Task != "transcribe" || tl.Language != "french" || tc.Language != "french" {
		t.Errorf("tasks and languages: %+v %+v", tl, tc)
	}
	if tl.Text == "" || tl.Text == tc.Text {
		t.Errorf("the translation %q is empty or the transcription %q", tl.Text, tc.Text)
	}
	if !strings.Contains(strings.ToLower(tc.Text), "moine") || strings.Contains(strings.ToLower(tl.Text), "moine") {
		t.Errorf("the transcription should be French (moine) and the translation not: %q / %q", tc.Text, tl.Text)
	}
}
