package serveapp

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/guard/swapguard"
)

// A swap-guard trip through the production routes: /health and /admin/status say halted with the guard's own reason, the
// chat route's 503 gives the same reason, and all three go back once the guard recovers.
func TestServe_swapGuardTripIsReportedWithItsReason(t *testing.T) {
	t.Setenv("GOINFER_SWAP_GUARD", "")
	oldPoll, oldResume := swapguard.PollInterval, swapguard.ResumeAfter
	swapguard.PollInterval, swapguard.ResumeAfter = 5*time.Millisecond, 20*time.Millisecond
	t.Cleanup(func() { swapguard.PollInterval, swapguard.ResumeAfter = oldPoll, oldResume })

	cl, _, closer := wireServer(t)
	defer closer.Close()
	srv := closer.(*handlerCloser).srv
	srv.cfg.allowAdmin = true // an in-process handler takes no -allow-admin; requireAdmin reads the field per request

	var critical atomic.Bool
	srv.armPressureGuard(func() (swapguard.PressureSample, bool) {
		s := swapguard.PressureSample{Level: swapguard.PressureNormal, SwapIOKnown: true, SwapKnown: true}
		if critical.Load() {
			s.Level = swapguard.PressureCritical
		}
		return s, true
	})
	defer srv.swapWatch.Stop()

	get := func(path string) map[string]any {
		t.Helper()
		resp, err := cl.Get("http://goinfer" + path)
		if err != nil {
			t.Fatalf("GET %s: %v", path, err)
		}
		defer resp.Body.Close()
		var m map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&m); err != nil || resp.StatusCode != http.StatusOK {
			t.Fatalf("GET %s: %d %v", path, resp.StatusCode, err)
		}
		return m
	}
	chat := func() (int, string) {
		t.Helper()
		resp, err := cl.Post("http://goinfer/v1/chat/completions", "application/json", strings.NewReader(
			`{"model":"tiny","max_tokens":1,"temperature":0,"logit_bias":{"66":100},"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			t.Fatalf("chat: %v", err)
		}
		defer resp.Body.Close()
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("chat: %v", err)
		}
		return resp.StatusCode, string(raw)
	}

	critical.Store(true)
	waitUntil(t, 10*time.Second, func() bool { return get("/health")["swap_guard_tripped"] == true })
	const why = "kernel memory pressure critical"
	for _, path := range []string{"/health", "/admin/status"} {
		m := get(path)
		reason, _ := m["halt_reason"].(string)
		if m["halted"] != true || m["swap_guard_tripped"] != true || !strings.Contains(reason, why) || m["halt_at"] == nil {
			t.Errorf("tripped: GET %s says halted=%v swap_guard_tripped=%v halt_reason=%v halt_at=%v, want true, true, a reason with %q, a time",
				path, m["halted"], m["swap_guard_tripped"], m["halt_reason"], m["halt_at"], why)
		}
	}
	if got := get("/admin/status")["halt_trigger"]; got != "swap guard" {
		t.Errorf("tripped: /admin/status halt_trigger is %v, want swap guard", got)
	}
	code, body := chat()
	if code != http.StatusServiceUnavailable || !strings.Contains(body, `"halted"`) ||
		!strings.Contains(body, "swap guard tripped: "+why) || strings.Contains(body, "swap grew") {
		t.Errorf("tripped: the chat route answered %d %s, want a 503 naming %q", code, body, why)
	}

	critical.Store(false)
	waitUntil(t, 10*time.Second, func() bool { return get("/health")["swap_guard_tripped"] == false })
	if h := get("/health"); h["status"] != "ok" || h["halted"] != false || h["halt_reason"] != nil || h["halt_at"] != nil {
		t.Errorf("recovered: /health says status=%v halted=%v halt_reason=%v halt_at=%v", h["status"], h["halted"], h["halt_reason"], h["halt_at"])
	}
	if code, body := chat(); code != http.StatusOK {
		t.Errorf("recovered: the chat route answered %d %s", code, body)
	}
}
