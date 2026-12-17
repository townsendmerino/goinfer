package serveapp

import (
	"encoding/base64"
	"net/http"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

// TestResponses_inputAudioReachesAudioPath: a /v1/responses input_audio part, in either documented shape, reaches the
// media path chat's input_audio takes. On a model with no audio tower the route refuses it with chat's own 400; it is
// never dropped into a text-only turn the model answers.
func TestResponses_inputAudioReachesAudioPath(t *testing.T) {
	srv := postCheckServer(t, chat.Gemma4(), "ok")
	b64 := base64.StdEncoding.EncodeToString(wavBytes(1600, 16000))
	text := map[string]any{"type": "input_text", "text": "Transcribe this audio."}
	chatBody := map[string]any{"model": "m", "messages": []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": "Transcribe this audio."},
		map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": b64, "format": "wav"}},
	}}}}
	chatCode, chatErr := postRaw(t, srv.URL+"/v1/chat/completions", chatBody)
	if chatCode != http.StatusBadRequest || !strings.Contains(chatErr, "no audio tower") {
		t.Fatalf("chat control: %d %s; want the no-audio-tower 400", chatCode, chatErr)
	}
	for name, part := range map[string]map[string]any{
		"nested": {"type": "input_audio", "input_audio": map[string]any{"data": b64, "format": "wav"}},
		"flat":   {"type": "input_audio", "audio_url": "data:audio/wav;base64," + b64, "format": map[string]any{"type": "audio/wav"}},
	} {
		body := map[string]any{"model": "m", "input": []any{map[string]any{"role": "user", "content": []any{text, part}}}}
		code, resp := postRaw(t, srv.URL+"/v1/responses", body)
		if code != chatCode || !strings.Contains(resp, "no audio tower") {
			t.Errorf("%s: /v1/responses %d %s; want chat's %d no-audio-tower refusal", name, code, resp, chatCode)
		}
	}
}
