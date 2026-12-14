package serveapp

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

func TestTraceT1_RequestIDValidationAndLog(t *testing.T) {
	p := tinyChatCheckpoint(t)
	srv, err := newServer(config{models: modelFlag{{name: "tiny", path: p}}, load: loadflags.Flags{Backend: "cpu", Quant: "int8int8"}})
	if err != nil {
		t.Fatalf("newServer: %v", err)
	}
	var logbuf bytes.Buffer
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/messages", srv.traceRequests(&logbuf, srv.handleMessages))
	mux.HandleFunc("POST /v1/chat/completions", srv.traceRequests(nil, srv.handleChat))
	ts := httptest.NewServer(mux)
	defer ts.Close()

	send := func(path, rid, body string) (*http.Response, []byte) {
		t.Helper()
		req, err := http.NewRequest("POST", ts.URL+path, strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		if rid != "" {
			req.Header.Set("X-Request-Id", rid)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp, b
	}

	const msgBody = `{"model":"tiny","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":"Hi"}]}`

	// 1. Valid X-Request-Id is echoed on the response and logged as rid=... alongside the minted id=msg_....
	maxValid := strings.Repeat("aB0._-", 10) + "1234" // 64 bytes
	for _, rid := range []string{"s", "sess-1.turn_2", maxValid} {
		logbuf.Reset()
		resp, body := send("/v1/messages", rid, msgBody)
		if resp.StatusCode != 200 {
			t.Fatalf("rid=%q: status %d: %s", rid, resp.StatusCode, body)
		}
		if got := resp.Header.Get("X-Request-Id"); got != rid {
			t.Errorf("rid=%q: echoed header %q, want %q", rid, got, rid)
		}
		var out struct {
			ID string `json:"id"`
		}
		if err := json.Unmarshal(body, &out); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		line := strings.TrimSpace(logbuf.String())
		if !strings.Contains(line, " id="+out.ID) {
			t.Errorf("rid=%q: log line missing minted id=%s: %q", rid, out.ID, line)
		}
		if !strings.Contains(line, " rid="+rid) {
			t.Errorf("rid=%q: log line missing rid=%s: %q", rid, rid, line)
		}
	}

	// 2. Valid X-Request-Id is still echoed when -log-requests is off.
	resp, body := send("/v1/chat/completions", "quiet-req.1", `{"model":"tiny","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":"Hi"}]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("quiet route status %d: %s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("X-Request-Id"); got != "quiet-req.1" {
		t.Errorf("quiet route echoed header %q, want quiet-req.1", got)
	}

	// 3. Hostile or oversized X-Request-Id values are ignored (never rejected, never echoed, never logged).
	hostile := []string{
		"bad value",
		"bad\tvalue",
		"a/b",
		"a=b",
		"a;b",
		strings.Repeat("x", 65),
	}
	for _, bad := range hostile {
		logbuf.Reset()
		resp, body := send("/v1/messages", bad, msgBody)
		if resp.StatusCode != 200 {
			t.Fatalf("hostile %q: status %d, want 200: %s", bad, resp.StatusCode, body)
		}
		if got := resp.Header.Get("X-Request-Id"); got != "" {
			t.Errorf("hostile %q: echoed header %q, want empty", bad, got)
		}
		line := strings.TrimSpace(logbuf.String())
		if strings.Contains(line, " rid=") || strings.Contains(line, bad) {
			t.Errorf("hostile %q leaked into log line: %q", bad, line)
		}
	}

	// Direct unit check for CRLF/NUL injection bytes that net/http's own client rejects on the wire.
	for _, ctl := range []string{"", "ok\nfake: line", "ok\rfake", "ok\x00fake", "ok\x1b[31m"} {
		if got := parseRequestID(ctl); got != "" {
			t.Errorf("parseRequestID(%q) = %q, want empty", ctl, got)
		}
	}
}

func TestTraceT1_MessagesKVBlockAndDivergence(t *testing.T) {
	p := tinyChatCheckpoint(t)
	srv, err := newServer(config{models: modelFlag{{name: "tiny", path: p}}, kvSessions: 1, load: loadflags.Flags{Backend: "cpu", Quant: "int8int8"}})
	if err != nil {
		t.Fatalf("newServer: %v", err)
	}
	var logbuf bytes.Buffer
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/messages", srv.traceRequests(&logbuf, srv.handleMessages))
	ts := httptest.NewServer(mux)
	defer ts.Close()

	type kvWire struct {
		Reused    int    `json:"reused"`
		Slot      int    `json:"slot"`
		Match     int    `json:"match"`
		Precision string `json:"precision"`
	}

	postJSON := func(body string) kvWire {
		t.Helper()
		resp, err := http.Post(ts.URL+"/v1/messages", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != 200 {
			t.Fatalf("status %d: %s", resp.StatusCode, b)
		}
		var out struct {
			KV *kvWire `json:"kv"`
		}
		if err := json.Unmarshal(b, &out); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if out.KV == nil {
			t.Fatalf("missing kv block in non-streamed /v1/messages response: %s", b)
		}
		return *out.KV
	}

	postStream := func(body string) kvWire {
		t.Helper()
		resp, err := http.Post(ts.URL+"/v1/messages", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			b, _ := io.ReadAll(resp.Body)
			t.Fatalf("stream status %d: %s", resp.StatusCode, b)
		}
		sc := bufio.NewScanner(resp.Body)
		var got *kvWire
		for sc.Scan() {
			line := sc.Text()
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			var ev struct {
				Type string  `json:"type"`
				KV   *kvWire `json:"kv"`
			}
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
				continue
			}
			if ev.Type == "message_delta" {
				got = ev.KV
			}
		}
		if got == nil {
			t.Fatal("missing kv block in streamed /v1/messages message_delta")
		}
		return *got
	}

	// Turn 1 (cold, non-streamed): slot=0, reused=0, non-empty precision.
	kv1 := postJSON(`{"model":"tiny","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"alpha beta gamma delta"}]}`)
	if kv1.Reused != 0 || kv1.Slot != 0 || kv1.Precision == "" {
		t.Fatalf("turn 1 cold kv = %+v, want reused=0 slot=0 precision!=empty", kv1)
	}

	// Turn 2 (diverged prompt, non-streamed): slot > 0 and match < slot.
	logbuf.Reset()
	kv2 := postJSON(`{"model":"tiny","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"alpha beta DIFFERENT tail"}]}`)
	if kv2.Slot == 0 {
		t.Fatalf("turn 2 kv.slot = 0, want > 0 from turn 1's cached prefix: %+v", kv2)
	}
	if kv2.Match >= kv2.Slot {
		t.Fatalf("turn 2 diverged prompt: kv.match=%d >= kv.slot=%d, want match < slot (%+v)", kv2.Match, kv2.Slot, kv2)
	}
	if kv2.Precision == "" {
		t.Errorf("turn 2 kv.precision empty: %+v", kv2)
	}
	// Log line agrees with the response's kv block.
	line := strings.TrimSpace(logbuf.String())
	if !strings.Contains(line, " div=") || strings.Contains(line, " div=-") {
		t.Errorf("turn 2 log line did not record divergence: %q", line)
	}

	// Turn 3 (streamed, same prompt as turn 2): message_delta carries kv with reuse > 0.
	kv3 := postStream(`{"model":"tiny","max_tokens":4,"temperature":0,"stream":true,"messages":[{"role":"user","content":"alpha beta DIFFERENT tail"}]}`)
	if kv3.Reused == 0 || kv3.Slot == 0 || kv3.Precision == "" {
		t.Fatalf("turn 3 streamed kv = %+v, want reused>0 slot>0 precision!=empty", kv3)
	}
}
