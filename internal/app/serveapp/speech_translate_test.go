package serveapp

import (
	"bytes"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// postTranslation posts a multipart form to POST /v1/audio/translations' handler.
func postTranslation(t *testing.T, s *server, fields map[string]string, wav []byte) *httptest.ResponseRecorder {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	for k, v := range fields {
		mw.WriteField(k, v)
	}
	if wav != nil {
		fw, _ := mw.CreateFormFile("file", "a.wav")
		fw.Write(wav)
	}
	mw.Close()
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/translations", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	rec := httptest.NewRecorder()
	s.handleTranslations(rec, req)
	return rec
}

// The translations route reaches the engine with Task "translate", no language and OpenAI's policy, and answers every format the
// transcriptions route does, verbose_json saying "task": "translate".
func TestTranslations_taskReachesEngine(t *testing.T) {
	s, st := speechServer(t)
	wav := wavBytes(16000, 16000)
	rec := postTranslation(t, s, map[string]string{"model": "whisper-small"}, wav)
	var j map[string]string
	if err := json.Unmarshal(rec.Body.Bytes(), &j); rec.Code != 200 || err != nil || len(j) != 1 || j["text"] != "Hello world --> again" {
		t.Fatalf("json: %d %q (%v)", rec.Code, rec.Body.String(), err)
	}
	if st.got.Task != "translate" || st.got.Language != "" || len(st.got.Temperatures) != 6 || !st.got.ConditionOnPrev || !st.got.SkipSilence {
		t.Errorf("options reaching the engine: %+v", st.got)
	}
	rec = postTranslation(t, s, map[string]string{"response_format": "verbose_json", "temperature": "0.4", "prompt": "hi"}, wav)
	var v struct{ Task, Text string }
	if err := json.Unmarshal(rec.Body.Bytes(), &v); err != nil || v.Task != "translate" || v.Text != "Hello world --> again" {
		t.Errorf("verbose_json: %q (%v)", rec.Body.String(), err)
	}
	if st.got.Task != "translate" || len(st.got.Temperatures) != 1 || st.got.Temperatures[0] != 0.4 || string(rune(st.got.Prompt[0])) != "h" {
		t.Errorf("options with temperature and prompt: %+v", st.got)
	}
	for _, f := range []string{"text", "srt", "vtt"} {
		if rec := postTranslation(t, s, map[string]string{"response_format": f}, wav); rec.Code != 200 || !strings.Contains(rec.Body.String(), "Hello world") {
			t.Errorf("%s: %d %q", f, rec.Code, rec.Body.String())
		}
	}
	// the transcriptions route still asks for transcribe
	post(t, s, map[string]string{}, nil, wav)
	if st.got.Task != "transcribe" {
		t.Errorf("transcriptions after a translation: task %q", st.got.Task)
	}
}

// OpenAI's translations route has no language, stream or timestamp_granularities; a checkpoint without the translate task
// (an English-only Whisper) is refused by name.
func TestTranslations_refusals(t *testing.T) {
	s, st := speechServer(t)
	wav := wavBytes(16000, 16000)
	for name, c := range map[string]struct {
		fields map[string]string
		code   int
		msg    string
	}{
		"language":    {map[string]string{"language": "fr"}, 400, "language"},
		"stream":      {map[string]string{"stream": "true"}, 400, "stream"},
		"granularity": {map[string]string{"timestamp_granularities[]": "segment"}, 400, "timestamp_granularities"},
		"no model":    {map[string]string{"model": "nope"}, 404, "not found"},
	} {
		if rec := postTranslation(t, s, c.fields, wav); rec.Code != c.code || !strings.Contains(rec.Body.String(), c.msg) {
			t.Errorf("%s: %d %q, want %d containing %q", name, rec.Code, rec.Body.String(), c.code, c.msg)
		}
	}
	st.noTranslate = true
	if rec := postTranslation(t, s, map[string]string{}, wav); rec.Code != 400 || !strings.Contains(rec.Body.String(), "cannot translate") {
		t.Errorf("English-only checkpoint: %d %q", rec.Code, rec.Body.String())
	}
}
