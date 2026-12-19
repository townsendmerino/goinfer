package serveapp

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// stderrOf runs fn with os.Stderr redirected and returns what it wrote.
func stderrOf(t *testing.T, fn func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stderr
	os.Stderr = w
	out := make(chan string)
	go func() {
		b, _ := io.ReadAll(r)
		out <- string(b)
	}()
	func() {
		defer func() { os.Stderr = old; w.Close() }()
		fn()
	}()
	return <-out
}

// TestSpecLine_saysWhatRequestsDo holds serve's startup features line to what a request then does. Each model is loaded by newServer
// with -spec ngram and answers one greedy request over HTTP, whose request-log line carries spec= only when it speculated.
func TestSpecLine_saysWhatRequestsDo(t *testing.T) {
	for _, tc := range []struct {
		fixture, spec string
		speculates    bool
		want          string // in the features line; "" = no mention of speculation
	}{
		{"llama-tiny", "ngram", true, "speculative: n-gram"},
		{"llama-tiny", "", false, ""},
		{"cohere2-tiny", "ngram", false, "speculative: n-gram asked for, not used (a sliding attention window cannot be rolled back)"},
		{"lfm2-tiny", "ngram", false, "speculative: n-gram asked for, not used (recurrent state cannot be rolled back)"},
		{"cohere2-tiny", "", false, ""},
	} {
		t.Run(tc.fixture+" spec="+tc.spec, func(t *testing.T) {
			var srv *server
			var err error
			banner := stderrOf(t, func() {
				srv, err = newServer(config{models: modelFlag{{name: "tiny", path: tinyChatCheckpointOf(t, tc.fixture)}}, kvSessions: 1,
					spec: tc.spec, load: loadflags.Flags{Backend: "cpu", Quant: "int8int8"}})
			})
			if err != nil {
				t.Fatal(err)
			}
			var log bytes.Buffer
			ts := httptest.NewServer(srv.traceRequests(&log, srv.handleCompletions))
			defer ts.Close()
			resp, err := http.Post(ts.URL+"/v1/completions", "application/json",
				strings.NewReader(`{"model":"tiny","prompt":"abcdabcdabcdabcdabcd","max_tokens":24,"temperature":0}`))
			if err != nil {
				t.Fatal(err)
			}
			body, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status %d: %s", resp.StatusCode, body)
			}
			if got := strings.Contains(log.String(), " spec="); got != tc.speculates {
				t.Errorf("the request speculated=%v, want %v: %q", got, tc.speculates, log.String())
			}

			var features string
			for line := range strings.Lines(banner) {
				if l := strings.TrimSpace(line); strings.HasPrefix(l, "features:") {
					features = l
				}
			}
			if features == "" {
				t.Fatalf("no features line in %q", banner)
			}
			_, got, _ := strings.Cut(features, "structured output")
			if got = strings.TrimPrefix(got, " · "); got != tc.want {
				t.Errorf("features line ends %q, want %q", got, tc.want)
			}
		})
	}
}

// TestSpecLine_blockDrafterTakesOver: a model serving both -spec ngram and -drafter drafts with the block drafter only, and says so.
func TestSpecLine_blockDrafterTakesOver(t *testing.T) {
	_, lm := tinyServed(t)
	lm.blockSpec = &fakeDrafter{}
	lm.decideSpec(true)
	got := bannerLine(modelBanner(lm, config{}), "features:")
	if !strings.Contains(got, "speculative: n-gram asked for, not used (the block drafter drafts instead)") ||
		!strings.Contains(got, "speculative: block drafter") {
		t.Errorf("features line with both drafters: %q", got)
	}
}
