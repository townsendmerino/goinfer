package netguard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestBrowserGuard_errorNamesCORSOriginsAndAnthropicEnvelope(t *testing.T) {
	inner := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	h := ServeHandler(inner, "127.0.0.1:8080", "", "")

	// OpenAI route: 403 names -cors-origins.
	r1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	r1.Host = "127.0.0.1:8080"
	r1.Header.Set("Origin", "http://localhost:5173")
	w1 := httptest.NewRecorder()
	h.ServeHTTP(w1, r1)
	if w1.Code != http.StatusForbidden {
		t.Fatalf("status = %d, want 403", w1.Code)
	}
	if !strings.Contains(w1.Body.String(), "-cors-origins") {
		t.Errorf("403 body %q does not name -cors-origins", w1.Body.String())
	}

	// Anthropic route: 403 uses Anthropic error envelope.
	r2 := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	r2.Host = "127.0.0.1:8080"
	r2.Header.Set("Origin", "http://localhost:5173")
	w2 := httptest.NewRecorder()
	h.ServeHTTP(w2, r2)
	if w2.Code != http.StatusForbidden {
		t.Fatalf("status = %d, want 403", w2.Code)
	}
	var env struct {
		Type  string `json:"type"`
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(w2.Body.Bytes(), &env); err != nil {
		t.Fatalf("unmarshal 403 body %q: %v", w2.Body.String(), err)
	}
	if env.Type != "error" || env.Error.Type != "permission_error" || !strings.Contains(env.Error.Message, "-cors-origins") {
		t.Errorf("Anthropic 403 envelope = %+v, want type=error, error.type=permission_error naming -cors-origins", env)
	}
}

func TestAnthropicMiddlewareErrorEnvelopes(t *testing.T) {
	ok := func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) }

	checkAnthropic := func(name string, w *httptest.ResponseRecorder, wantCode int, wantType string) {
		t.Helper()
		if w.Code != wantCode {
			t.Fatalf("%s: status = %d, want %d (%s)", name, w.Code, wantCode, w.Body.String())
		}
		var env struct {
			Type  string `json:"type"`
			Error struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &env); err != nil {
			t.Fatalf("%s: unmarshal %q: %v", name, w.Body.String(), err)
		}
		if env.Type != "error" || env.Error.Type != wantType || env.Error.Message == "" {
			t.Errorf("%s: envelope = %+v, want type=error error.type=%q", name, env, wantType)
		}
	}

	// 401 RequireAuth on /v1/messages and /v1/messages/count_tokens.
	for _, path := range []string{"/v1/messages", "/v1/messages/count_tokens", "/v1/messages/batches"} {
		w := httptest.NewRecorder()
		RequireAuth("secret", ok)(w, httptest.NewRequest(http.MethodPost, path, nil))
		checkAnthropic("401 "+path, w, http.StatusUnauthorized, "authentication_error")
	}

	// 413 MaxBytes on /v1/messages.
	w413 := httptest.NewRecorder()
	r413 := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader("12345"))
	MaxBytes(4, ok)(w413, r413)
	checkAnthropic("413 /v1/messages", w413, http.StatusRequestEntityTooLarge, "request_too_large")

	// 421 HostGuard on /v1/messages.
	w421 := httptest.NewRecorder()
	r421 := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	r421.Host = "evil.example:8080"
	HostGuard(http.HandlerFunc(ok), "127.0.0.1:8080", nil).ServeHTTP(w421, r421)
	checkAnthropic("421 /v1/messages", w421, http.StatusMisdirectedRequest, "invalid_request_error")

	// 503 LimitInflight on /v1/messages.
	sem := make(chan struct{}, 1)
	sem <- struct{}{}
	w503 := httptest.NewRecorder()
	LimitInflight(sem, ok)(w503, httptest.NewRequest(http.MethodPost, "/v1/messages", nil))
	checkAnthropic("503 /v1/messages", w503, http.StatusServiceUnavailable, "overloaded_error")
}

func TestParseCORSOriginsAndPreflight(t *testing.T) {
	// Wildcard requires an API key.
	if _, err := ParseCORSOrigins("*", false); err == nil {
		t.Error("ParseCORSOrigins(\"*\", false) succeeded, want error requiring -api-key")
	}
	if c, err := ParseCORSOrigins("*", true); err != nil || !c.Allows("http://localhost:5173") || c.Allows("null") {
		t.Errorf("ParseCORSOrigins(\"*\", true) = (%v, %v)", c, err)
	}
	for _, bad := range []string{"null", "ftp://localhost:5173", "http://localhost:5173/api", "http://user@localhost:5173"} {
		if _, err := ParseCORSOrigins(bad, true); err == nil {
			t.Errorf("ParseCORSOrigins(%q) succeeded, want validation error", bad)
		}
	}

	called := 0
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		called++
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		called++
		w.WriteHeader(http.StatusOK)
	})
	sameOrigin := SameOriginGuard(nil)
	mux.HandleFunc("POST /web/models/pull", sameOrigin(func(w http.ResponseWriter, r *http.Request) {
		called++
		w.WriteHeader(http.StatusOK)
	}))

	h := ServeHandler(mux, "127.0.0.1:8080", "", "", "http://localhost:5173, http://localhost:3000/")

	// 1. OPTIONS preflight from allowed origin gets 204 + CORS headers without hitting ServeMux.
	pre := httptest.NewRequest(http.MethodOptions, "/v1/chat/completions", nil)
	pre.Host = "127.0.0.1:8080"
	pre.Header.Set("Origin", "http://localhost:5173")
	pre.Header.Set("Access-Control-Request-Method", "POST")
	wPre := httptest.NewRecorder()
	h.ServeHTTP(wPre, pre)
	if wPre.Code != http.StatusNoContent || called != 0 {
		t.Fatalf("preflight: status=%d called=%d, want 204 and 0", wPre.Code, called)
	}
	if got := wPre.Header().Get("Access-Control-Allow-Origin"); got != "http://localhost:5173" {
		t.Errorf("Access-Control-Allow-Origin = %q, want http://localhost:5173", got)
	}
	if got := wPre.Header().Get("Vary"); !strings.Contains(got, "Origin") {
		t.Errorf("Vary = %q, want Origin", got)
	}
	for _, wantHdr := range []string{"Authorization", "x-api-key", "anthropic-version", "X-Goinfer-KV-Read-Only", "X-Goinfer-KV-No-Evict"} {
		if !strings.Contains(wPre.Header().Get("Access-Control-Allow-Headers"), wantHdr) {
			t.Errorf("Access-Control-Allow-Headers %q missing %q", wPre.Header().Get("Access-Control-Allow-Headers"), wantHdr)
		}
	}
	if wPre.Header().Get("Access-Control-Expose-Headers") == "" {
		t.Error("Access-Control-Expose-Headers is empty")
	}

	// 2. Actual POST from allowed origin passes BrowserGuard on key-free loopback and carries CORS headers.
	post := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	post.Host = "127.0.0.1:8080"
	post.Header.Set("Origin", "http://localhost:3000")
	post.Header.Set("Sec-Fetch-Site", "cross-site")
	wPost := httptest.NewRecorder()
	h.ServeHTTP(wPost, post)
	if wPost.Code != http.StatusOK || wPost.Header().Get("Access-Control-Allow-Origin") != "http://localhost:3000" {
		t.Errorf("allowed POST: status=%d ACAO=%q", wPost.Code, wPost.Header().Get("Access-Control-Allow-Origin"))
	}

	// 3. Disallowed origin still gets 403 and no Access-Control-Allow-Origin header.
	evil := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	evil.Host = "127.0.0.1:8080"
	evil.Header.Set("Origin", "https://evil.example")
	wEvil := httptest.NewRecorder()
	h.ServeHTTP(wEvil, evil)
	if wEvil.Code != http.StatusForbidden || wEvil.Header().Get("Access-Control-Allow-Origin") != "" {
		t.Errorf("disallowed POST: status=%d ACAO=%q", wEvil.Code, wEvil.Header().Get("Access-Control-Allow-Origin"))
	}

	// 4. /health attaches CORS headers for allowed origins.
	hlth := httptest.NewRequest(http.MethodGet, "/health", nil)
	hlth.Host = "127.0.0.1:8080"
	hlth.Header.Set("Origin", "http://localhost:5173")
	wHlth := httptest.NewRecorder()
	h.ServeHTTP(wHlth, hlth)
	if wHlth.Code != http.StatusOK || wHlth.Header().Get("Access-Control-Allow-Origin") != "http://localhost:5173" {
		t.Errorf("/health CORS: status=%d ACAO=%q", wHlth.Code, wHlth.Header().Get("Access-Control-Allow-Origin"))
	}

	// 5. /web/* NEVER gets CORS headers and remains strictly SameOriginGuard-only even for allowed -cors-origins.
	webPre := httptest.NewRequest(http.MethodOptions, "/web/models/pull", nil)
	webPre.Host = "127.0.0.1:8080"
	webPre.Header.Set("Origin", "http://localhost:5173")
	wWebPre := httptest.NewRecorder()
	h.ServeHTTP(wWebPre, webPre)
	if wWebPre.Header().Get("Access-Control-Allow-Origin") != "" || wWebPre.Code == http.StatusNoContent {
		t.Errorf("/web/models/pull OPTIONS got CORS preflight: status=%d ACAO=%q", wWebPre.Code, wWebPre.Header().Get("Access-Control-Allow-Origin"))
	}
	webPost := httptest.NewRequest(http.MethodPost, "/web/models/pull", nil)
	webPost.Host = "127.0.0.1:8080"
	webPost.Header.Set("Origin", "http://localhost:5173")
	wWebPost := httptest.NewRecorder()
	h.ServeHTTP(wWebPost, webPost)
	if wWebPost.Code != http.StatusForbidden || wWebPost.Header().Get("Access-Control-Allow-Origin") != "" {
		t.Errorf("/web/models/pull cross-origin POST: status=%d ACAO=%q, want 403 and empty ACAO", wWebPost.Code, wWebPost.Header().Get("Access-Control-Allow-Origin"))
	}
}
