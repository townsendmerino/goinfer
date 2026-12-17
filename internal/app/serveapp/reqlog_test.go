package serveapp

import (
	"bytes"
	"encoding/json"
	"flag"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// R25 gate: with the flag on, a request through the real chat handler writes one line naming the route, the model, the status,
// the prompt and completion tokens the response itself reported, and a first-token time. The tiny committed fixture runs it with no asset.
func TestRequestLog_oneLinePerGenerationRequest(t *testing.T) {
	p := tinyChatCheckpoint(t) // built from committed files with a tokenizer and a chat template; testdata/tiny-qwen2-moe was never committed, so this used to skip in CI
	srv, err := newServer(config{models: modelFlag{{name: "tiny", path: p}}, load: loadflags.Flags{Backend: "cpu", Quant: "int8int8"}})
	if err != nil {
		t.Fatalf("newServer on the tiny fixture: %v", err)
	}
	var logbuf bytes.Buffer
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", logRequests(&logbuf, srv.handleChat))
	ts := httptest.NewServer(mux)
	defer ts.Close()

	post := func(body string) (*http.Response, []byte) {
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp, b
	}
	lines := func() []string { return strings.Split(strings.TrimRight(logbuf.String(), "\n"), "\n") }
	re := regexp.MustCompile(`^request: POST /v1/chat/completions model=(\S+) status=(\d+) prompt_tokens=(\S+) completion_tokens=(\S+) ttft=(\S+) total=(\d+)ms reused=(\S+) slot=(\S+) div=(\S+) canon=([01-]) ids=(\S+) ids_fallback=(\S+) kv=(f32|f16|i8|n/a) id=\S+$`)

	// 1. A normal request: the line's counts are the response's own usage.
	resp, body := post(`{"model":"tiny","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"Hi"}]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %s", resp.StatusCode, body)
	}
	var out struct {
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	_ = json.Unmarshal(body, &out)
	ls := lines()
	if len(ls) != 1 {
		t.Fatalf("one request wrote %d log lines: %q", len(ls), logbuf.String())
	}
	m := re.FindStringSubmatch(ls[0])
	if m == nil {
		t.Fatalf("the line does not have the documented shape: %q", ls[0])
	}
	if m[11] != "-" || m[12] != "-" || m[7] != "0" || m[10] == "-" {
		t.Errorf("reuse and carried-id fields %q: a first chat request reuses 0, reports canon, and carries no ids (a Responses-only field)", ls[0])
	}
	if m[1] != "tiny" || m[2] != "200" {
		t.Errorf("model/status = %s/%s: %q", m[1], m[2], ls[0])
	}
	if m[3] != strconv.Itoa(out.Usage.PromptTokens) || m[4] != strconv.Itoa(out.Usage.CompletionTokens) {
		t.Errorf("tokens %s/%s, the response said %d/%d: %q", m[3], m[4], out.Usage.PromptTokens, out.Usage.CompletionTokens, ls[0])
	}
	if out.Usage.PromptTokens == 0 || out.Usage.CompletionTokens == 0 {
		t.Fatalf("the response reported no tokens — the comparison above proves nothing: %s", body)
	}
	if !strings.HasSuffix(m[5], "ms") {
		t.Errorf("no first-token time for a request that generated: %q", ls[0])
	}

	// 2. Streaming: the status recorder must still let the handler flush, and the line still comes once, at the end.
	logbuf.Reset()
	resp, body = post(`{"model":"tiny","max_tokens":3,"temperature":0,"stream":true,"messages":[{"role":"user","content":"Hi"}]}`)
	if resp.StatusCode != 200 || !strings.Contains(string(body), "data: ") {
		t.Fatalf("stream broke under the log wrapper: %d %q", resp.StatusCode, body)
	}
	if ls = lines(); len(ls) != 1 || re.FindStringSubmatch(ls[0]) == nil || strings.Contains(ls[0], "prompt_tokens=-") {
		t.Errorf("streamed request line: %q", logbuf.String())
	}

	// 3. A request that fails before generating: its status, and "-" for what does not exist.
	logbuf.Reset()
	resp, _ = post(`{"model":"tiny","messages":`)
	if resp.StatusCode != 400 {
		t.Fatalf("a malformed body answered %d, want 400", resp.StatusCode)
	}
	ls = lines()
	if len(ls) != 1 || !strings.Contains(ls[0], "model=- status=400 prompt_tokens=- completion_tokens=- ttft=-") {
		t.Errorf("failed request line: %q", logbuf.String())
	}

	// 4. Off (nil writer) is the handler itself: it sees no trace in its context, its writer is not wrapped, and nothing is logged.
	logbuf.Reset()
	probed := false
	var rw http.ResponseWriter
	probe := func(w http.ResponseWriter, r *http.Request) {
		probed, rw = true, w
		if traceFrom(r.Context()) != nil {
			t.Error("the flag off still put a trace in the request context")
		}
	}
	rec := httptest.NewRecorder()
	logRequests(nil, probe)(rec, httptest.NewRequest("POST", "/v1/chat/completions", nil))
	if !probed || rw != http.ResponseWriter(rec) {
		t.Errorf("the flag off wrapped the response writer (%T) or never ran the handler", rw)
	}
	if logbuf.Len() != 0 {
		t.Errorf("wrote %q", logbuf.String())
	}
}

// The wiring half: the binary's route table, built from the config the flags parse to, logs each generation route through the
// request log, outermost, so a request the auth gate turns away is logged with its status; without -log-requests it logs nothing.
func TestRequestLog_wiredIntoTheGenerationRoutes(t *testing.T) {
	srv, err := newServer(config{})
	if err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{"-log-requests"}, nil} {
		fs := flag.NewFlagSet("serve", flag.ContinueOnError)
		sf := registerFlags(fs)
		if err := fs.Parse(args); err != nil {
			t.Fatal(err)
		}
		on := len(args) > 0
		var log bytes.Buffer
		mux, _ := srv.routes(sf.cfg, "a key this request does not send", &log)
		for _, route := range []string{"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages", "/v1/audio/transcriptions", "/v1/audio/translations"} {
			log.Reset()
			rec := httptest.NewRecorder()
			mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, route, strings.NewReader(`{}`)))
			if rec.Code != http.StatusUnauthorized {
				t.Fatalf("%s: status %d, want 401: this request was to stop at the auth gate", route, rec.Code)
			}
			line := log.String()
			switch {
			case !on && line != "":
				t.Errorf("without -log-requests, %s logged %q", route, line)
			case on && (!strings.HasPrefix(line, "request: POST "+route+" ") || !strings.Contains(line, "status=401")):
				t.Errorf("with -log-requests, %s logged %q, want one line for it with status=401", route, line)
			}
		}
		log.Reset()
		mux.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/health", nil))
		if log.Len() != 0 {
			t.Errorf("/health is not a generation route, and it logged %q", log.String())
		}
	}
}

// TestRequestLog_speculationFields holds -log-requests' speculation fields: a generation that speculated adds spec=<drafted>/<accepted>
// (summed over the request's generations) and a lazy tool-union turn that armed adds lazy=armed; a request that did neither keeps the
// line without them.
func TestRequestLog_speculationFields(t *testing.T) {
	lm := &loadedModel{modelIdentity: modelIdentity{name: "m"}}
	tr := &reqTrace{start: time.Now()}
	tr.generated(lm, genRequest{}, &genReport{SpecDrafted: 11, SpecAccepted: 9, LazyArmed: true}, nil)
	tr.generated(lm, genRequest{}, &genReport{SpecDrafted: 4, SpecAccepted: 1}, nil)
	line := tr.line("/v1/chat/completions", 200, time.Now())
	if !strings.Contains(line, " spec=15/10") || !strings.Contains(line, " lazy=armed") {
		t.Fatalf("line %q: want spec=15/10 and lazy=armed", line)
	}
	plain := &reqTrace{start: time.Now()}
	plain.generated(lm, genRequest{}, &genReport{}, nil)
	if l := plain.line("/v1/chat/completions", 200, time.Now()); strings.Contains(l, "spec=") || strings.Contains(l, "lazy=") {
		t.Fatalf("a request that did not speculate carries the fields: %q", l)
	}
}
