package servecheck

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

// TestRun_zeroModelsReportsSkippedNotFullyPassed pins V-17: against a server with zero models loaded,
// Chat/Structured/Stop/CountTokens never run (Run's own else-if branch appends a single Skip row instead), so the
// summary line must not read "all N checks passed" as if that were full coverage when only the models-list row and a
// skip happened. A SKIP IS NOT A PASS, as for Go test output (CLAUDE.md).
func TestRun_zeroModelsReportsSkippedNotFullyPassed(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"object":"list","data":[]}`))
	}))
	defer srv.Close()

	out := captureStdout(t, func() {
		code := Run([]string{srv.URL}, "goinfer")
		if code != 0 {
			t.Errorf("Run returned %d, want 0 — a skip is not a failure", code)
		}
	})

	if strings.Contains(out, "all 2 checks passed") {
		t.Errorf("summary reads as full coverage despite a skipped row:\n%s", out)
	}
	if !strings.Contains(out, "skipped") {
		t.Errorf("summary does not mention the skip at all:\n%s", out)
	}
	// The one row that actually ran (models list) must still be credited.
	if !strings.Contains(out, "1 of 2 checks passed") {
		t.Errorf("summary does not name the real ran/total split:\n%s", out)
	}
}

func TestRun_filtersDefaultModelToGenerativeAndSkipsEmbedOnly(t *testing.T) {
	// Mixed embed + generative server where embed sorts first alphabetically ("coderankembed" < "qwen2.5-7b").
	var targeted []string
	mixed := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"coderankembed"},{"id":"qwen2.5-7b","context_window":32768,"decode_path":"cuda-resident (int4)","kv_share":"none: one KV slot"}]}`))
			return
		}
		var body struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		targeted = append(targeted, body.Model)
		if body.Model != "qwen2.5-7b" {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"error":{"message":"model is not generative"}}`))
			return
		}
		if strings.HasSuffix(r.URL.Path, "/count_tokens") {
			_, _ = w.Write([]byte(`{"input_tokens":14}`))
			return
		}
		if body.Stream {
			sseFrames(w, delta("Hello."), `{"usage":{"completion_tokens":1}}`, "[DONE]")
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"1, 2, 3, 4, "},"finish_reason":"stop"}],"usage":{"prompt_tokens":14,"completion_tokens":4}}`))
	}))
	defer mixed.Close()

	c := &Client{BaseURL: mixed.URL}
	res, ids := c.Models(context.Background())
	if !res.OK || len(ids) != 1 || ids[0] != "qwen2.5-7b" {
		t.Fatalf("Client.Models on mixed server = (%+v, %v), want generative id [qwen2.5-7b]", res, ids)
	}
	if !strings.Contains(res.Detail, "cuda-resident (int4)") {
		t.Errorf("Client.Models detail = %q, want generative decode_path", res.Detail)
	}

	// Embed-only server: generative target is "", skipping generative rows cleanly with exit 0.
	embedOnly := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Errorf("embed-only server received unexpected generative call to %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"coderankembed"}]}`))
	}))
	defer embedOnly.Close()

	out := captureStdout(t, func() {
		if code := Run([]string{embedOnly.URL}, "goinfer-serve"); code != 0 {
			t.Errorf("Run on embed-only server returned %d, want 0", code)
		}
	})
	if !strings.Contains(out, "1 of 2 checks passed (1 skipped") {
		t.Errorf("embed-only output did not skip generative rows cleanly:\n%s", out)
	}
}

func TestRun_interspersedFlagsHelpAndNoInternalShorthand(t *testing.T) {
	for _, helpFlag := range []string{"-h", "--help"} {
		errOut := captureStderr(t, func() {
			if code := Run([]string{helpFlag}, "goinfer-serve"); code != 0 {
				t.Errorf("Run(%s) returned %d, want 0", helpFlag, code)
			}
		})
		if strings.Contains(errOut, "dsh") {
			t.Errorf("usage still contains internal shorthand 'dsh':\n%s", errOut)
		}
	}

	var gotAuth, gotModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"first","context_window":4096},{"id":"picked","context_window":4096}]}`))
			return
		}
		var body struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if gotModel == "" && body.Model != "" {
			gotModel = body.Model
		}
		sseFrames(w, delta("hi"), `{"usage":{"completion_tokens":1}}`, "[DONE]")
	}))
	defer srv.Close()

	_ = captureStdout(t, func() {
		_ = Run([]string{srv.URL, "-api-key", "secret-token", "-model", "picked", "-long-prompt", "0", "-agent-budget", "1ns"}, "goinfer-serve")
	})
	if gotAuth != "Bearer secret-token" || gotModel != "picked" {
		t.Errorf("flags after URL were not parsed: gotAuth=%q gotModel=%q", gotAuth, gotModel)
	}

	truncClient := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"3"}}]}`))
	})
	if d := truncClient.Structured(context.Background(), "m").Detail; strings.Contains(d, "M-27") {
		t.Errorf("Structured failure detail still contains internal tracker id M-27: %q", d)
	}
	livelock := turnTwoServer(t, map[string]any{"content": nil, "tool_calls": []any{goodCall()}})
	if d := livelock.Tools(context.Background(), "m").Detail; strings.Contains(d, "M-18") {
		t.Errorf("Tools failure detail still contains internal tracker id M-18: %q", d)
	}
}

func captureStderr(t *testing.T, fn func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	orig := os.Stderr
	os.Stderr = w
	fn()
	w.Close()
	os.Stderr = orig
	out, _ := io.ReadAll(r)
	return string(out)
}

// captureStdout redirects os.Stdout for the duration of fn and returns what was written.
func captureStdout(t *testing.T, fn func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	orig := os.Stdout
	os.Stdout = w
	fn()
	w.Close()
	os.Stdout = orig
	out, _ := io.ReadAll(r)
	return string(out)
}
