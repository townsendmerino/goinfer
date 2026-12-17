//go:build realckpt

package serveapp

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestServe_responsesAudioMatchesChat: a real audio model, served on the CPU, transcribes the LibriSpeech clip
// (testdata/speech/README.md) through /v1/responses to the same greedy text as through /v1/chat/completions, from both
// documented Responses part shapes, and the text holds the clip's rarest word. A missing checkpoint skips its subtest.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./internal/app/serveapp/ -run TestServe_responsesAudioMatchesChat -v -timeout 30m
func TestServe_responsesAudioMatchesChat(t *testing.T) {
	testgate.RequireHeavy(t)
	wav, err := os.ReadFile("../../../testdata/speech/librispeech-1272-128104-0000.wav")
	if err != nil {
		t.Fatal(err)
	}
	b64 := base64.StdEncoding.EncodeToString(wav)
	const prompt, maxTok = "Transcribe this audio.", 40
	home, _ := os.UserHomeDir()
	for _, name := range []string{"qwen3-asr-0.6b", "gemma-4-E2B-unq"} {
		t.Run(name, func(t *testing.T) {
			ckpt := filepath.Join(home, "models", name)
			if _, err := os.Stat(filepath.Join(ckpt, "config.json")); err != nil {
				t.Skipf("asset missing: %s", ckpt)
			}
			srv, err := newServer(config{models: modelFlag{{name: "a", path: ckpt}}, load: loadflags.Flags{Backend: "cpu"}, kvSessions: 2})
			if err != nil {
				t.Fatalf("newServer: %v", err)
			}
			if lm := srv.models["a"]; lm == nil || !lm.audioCapable() {
				t.Fatal("the served model has no audio path")
			}
			mux := http.NewServeMux()
			mux.HandleFunc("POST /v1/chat/completions", srv.handleChat)
			mux.HandleFunc("POST /v1/responses", srv.handleResponses)
			ts := httptest.NewServer(mux)
			defer ts.Close()

			code, body := postRaw(t, ts.URL+"/v1/chat/completions", map[string]any{
				"model": "a", "temperature": 0, "max_tokens": maxTok,
				"messages": []any{map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "text", "text": prompt},
					map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": b64, "format": "wav"}},
				}}},
			})
			var cr struct {
				Choices []struct {
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				} `json:"choices"`
			}
			if code != http.StatusOK || json.Unmarshal([]byte(body), &cr) != nil || len(cr.Choices) != 1 {
				t.Fatalf("chat: %d %s", code, body)
			}
			want := cr.Choices[0].Message.Content
			t.Logf("chat: %q", want)
			if !strings.Contains(strings.ToUpper(want), "QUILTER") {
				t.Errorf("chat's transcript %q does not hold QUILTER", want)
			}
			for shape, part := range map[string]map[string]any{
				"nested": {"type": "input_audio", "input_audio": map[string]any{"data": b64, "format": "wav"}},
				"flat":   {"type": "input_audio", "audio_url": "data:audio/wav;base64," + b64, "format": map[string]any{"type": "audio/wav"}},
			} {
				code, body := postRaw(t, ts.URL+"/v1/responses", map[string]any{
					"model": "a", "temperature": 0, "max_output_tokens": maxTok,
					"input": []any{map[string]any{"role": "user", "content": []any{
						map[string]any{"type": "input_text", "text": prompt}, part,
					}}},
				})
				var rr struct {
					Output []struct {
						Type    string `json:"type"`
						Content []struct {
							Text string `json:"text"`
						} `json:"content"`
					} `json:"output"`
				}
				if code != http.StatusOK || json.Unmarshal([]byte(body), &rr) != nil {
					t.Fatalf("%s: responses %d %s", shape, code, body)
				}
				got := ""
				for _, it := range rr.Output {
					if it.Type == "message" {
						for _, c := range it.Content {
							got += c.Text
						}
					}
				}
				t.Logf("responses (%s): %q", shape, got)
				if got != want {
					t.Errorf("%s: /v1/responses %q, /v1/chat/completions %q", shape, got, want)
				}
			}
		})
	}
}
