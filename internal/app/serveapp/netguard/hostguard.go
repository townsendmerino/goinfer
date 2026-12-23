package netguard

import (
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"net/url"
	"strings"
)

// AddrIsLoopback reports whether addr binds exclusively to the loopback interface.
func AddrIsLoopback(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		host = addr
	}
	if host == "" {
		return false
	}
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// HostGuard refuses requests whose Host header is outside localhost, 127.0.0.1,
// ::1, bindAddr's host, and extra, preventing DNS-rebinding attacks against a
// loopback listener.
func HostGuard(next http.Handler, bindAddr string, extra []string) http.Handler {
	allowed := map[string]bool{"localhost": true, "127.0.0.1": true, "::1": true}
	if h, _, err := net.SplitHostPort(bindAddr); err == nil && h != "" {
		allowed[NormalizeHost(h)] = true
	}
	maps.Copy(allowed, HostSet(extra))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Host != "" && !allowed[NormalizeHost(r.Host)] {
			WriteRouteErr(w, r, http.StatusMisdirectedRequest, "unrecognised Host header; this server is bound to the loopback and answers only localhost, 127.0.0.1 and [::1] (add a name with -allowed-hosts)")
			return
		}
		next.ServeHTTP(w, r)
	})
}

// CORS header values applied to allowed cross-origin requests on /v1/* and /health.
const (
	CORSAllowMethods  = "GET, POST, DELETE, OPTIONS"
	CORSAllowHeaders  = "Content-Type, Authorization, x-api-key, anthropic-version, X-Request-Id, X-Goinfer-KV-Read-Only, X-Goinfer-KV-No-Evict"
	CORSExposeHeaders = "X-Request-Id, Retry-After, X-Goinfer-Images-Omitted, X-Goinfer-Tools-Dropped, X-Goinfer-Embedding-Task, X-Goinfer-KV-Declined"
)

// CORSOrigins holds the parsed -cors-origins allow-list. A nil *CORSOrigins disables cross-origin browser access.
type CORSOrigins struct {
	wildcard bool
	origins  map[string]bool
}

// ParseCORSOrigins parses a comma-separated -cors-origins value. "*" requires hasAuthKey so an unauthenticated
// loopback server never opens cross-origin access to arbitrary web pages.
func ParseCORSOrigins(raw string, hasAuthKey bool) (*CORSOrigins, error) {
	if strings.TrimSpace(raw) == "" {
		return nil, nil
	}
	c := &CORSOrigins{origins: map[string]bool{}}
	count := 0
	for part := range strings.SplitSeq(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		count++
		if part == "*" {
			if !hasAuthKey {
				return nil, errors.New("-cors-origins \"*\" requires -api-key (or $GOINFER_API_KEY); list explicit origins such as http://localhost:5173 on an unauthenticated server")
			}
			c.wildcard = true
			continue
		}
		canon, ok := canonicalOrigin(part, true)
		if !ok {
			return nil, fmt.Errorf("invalid -cors-origins entry %q: want http(s)://host[:port] (for example http://localhost:5173), or * with -api-key", part)
		}
		c.origins[canon] = true
	}
	if count == 0 {
		return nil, nil
	}
	return c, nil
}

// Allows reports whether origin is a valid http(s) browser Origin permitted by c.
func (c *CORSOrigins) Allows(origin string) bool {
	if c == nil || origin == "" {
		return false
	}
	canon, ok := canonicalOrigin(origin, false)
	if !ok {
		return false
	}
	return c.wildcard || c.origins[canon]
}

func canonicalOrigin(raw string, allowTrailingSlash bool) (string, bool) {
	if raw == "" || strings.EqualFold(raw, "null") {
		return "", false
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return "", false
	}
	if u.Path != "" && (!allowTrailingSlash || u.Path != "/") {
		return "", false
	}
	scheme := strings.ToLower(u.Scheme)
	var def string
	switch scheme {
	case "http":
		def = "80"
	case "https":
		def = "443"
	default:
		return "", false
	}
	hostPort := CanonicalHostPort(u.Host, def)
	if hostPort == "" {
		return "", false
	}
	return scheme + "://" + hostPort, true
}

func isCORSPath(path string) bool {
	return path == "/health" || path == "/v1" || strings.HasPrefix(path, "/v1/")
}

// CORSHandler handles OPTIONS preflights (204 No Content) and attaches CORS response headers for allowed origins on
// /v1/* and /health. Non-API routes such as /web/* receive no CORS headers and remain same-origin only.
func CORSHandler(next http.Handler, cors *CORSOrigins) http.Handler {
	if cors == nil {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if isCORSPath(r.URL.Path) {
			w.Header().Add("Vary", "Origin")
			if origin := r.Header.Get("Origin"); cors.Allows(origin) {
				h := w.Header()
				h.Set("Access-Control-Allow-Origin", origin)
				h.Set("Access-Control-Allow-Methods", CORSAllowMethods)
				h.Set("Access-Control-Allow-Headers", CORSAllowHeaders)
				h.Set("Access-Control-Expose-Headers", CORSExposeHeaders)
				if r.Method == http.MethodOptions {
					w.WriteHeader(http.StatusNoContent)
					return
				}
			}
		}
		next.ServeHTTP(w, r)
	})
}

// ServeHandler wraps mux in HostGuard, optional CORSHandler, and (when authKey is empty) BrowserGuard when addr binds
// to loopback, and wraps mux in optional CORSHandler otherwise.
func ServeHandler(mux http.Handler, addr, authKey, allowedHosts string, corsOrigins ...string) http.Handler {
	var cors *CORSOrigins
	if len(corsOrigins) > 0 && corsOrigins[0] != "" {
		cors, _ = ParseCORSOrigins(corsOrigins[0], authKey != "")
	}
	if !AddrIsLoopback(addr) {
		return CORSHandler(mux, cors)
	}
	hosts := SplitHosts(allowedHosts)
	return HostGuard(CORSHandler(browserGuardWithCORS(mux, authKey, hosts, cors), cors), addr, hosts)
}

// BrowserGuard refuses cross-origin mutating requests under /v1/ on a key-free
// loopback server with 403 Forbidden unless allowed by cors.
func BrowserGuard(next http.Handler, authKey string, proxied []string) http.Handler {
	return browserGuardWithCORS(next, authKey, proxied, nil)
}

func browserGuardWithCORS(next http.Handler, authKey string, proxied []string, cors *CORSOrigins) http.Handler {
	if authKey != "" {
		return next
	}
	names := HostSet(proxied)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete:
			if strings.HasPrefix(r.URL.Path, "/v1/") && CrossOriginBrowser(r, names) {
				if cors != nil && cors.Allows(r.Header.Get("Origin")) {
					break
				}
				WriteRouteErr(w, r, http.StatusForbidden, "cross-origin browser request refused: allow this browser origin with -cors-origins <origin> (for example -cors-origins http://localhost:5173)")
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}

// SameOriginGuard wraps web-UI handlers so cross-origin browser requests are
// refused with 403 Forbidden unless Origin matches Host or proxied.
func SameOriginGuard(proxied []string) func(http.HandlerFunc) http.HandlerFunc {
	names := HostSet(proxied)
	return func(h http.HandlerFunc) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			if CrossOriginBrowser(r, names) {
				WriteErr(w, http.StatusForbidden, "cross-origin request refused")
				return
			}
			h(w, r)
		}
	}
}

// CrossOriginBrowser reports whether r carries browser headers indicating a cross-origin request.
func CrossOriginBrowser(r *http.Request, proxied map[string]bool) bool {
	if strings.EqualFold(r.Header.Get("Sec-Fetch-Site"), "cross-site") {
		return true
	}
	o := r.Header.Get("Origin")
	if o == "" {
		return false
	}
	u, err := url.Parse(o)
	if err != nil || o == "null" || u.Host == "" {
		return true
	}
	if proxied[NormalizeHost(u.Host)] {
		return false
	}
	def := "80"
	if u.Scheme == "https" {
		def = "443"
	}
	return CanonicalHostPort(u.Host, def) != CanonicalHostPort(r.Host, def)
}

// HostSet normalizes hosts into a lookup set, dropping empty entries.
func HostSet(hosts []string) map[string]bool {
	set := make(map[string]bool, len(hosts))
	for _, h := range hosts {
		if h = NormalizeHost(h); h != "" {
			set[h] = true
		}
	}
	return set
}

// CanonicalHostPort lowers host[:port], strips IPv6 brackets and trailing dots,
// and elides defaultPort.
func CanonicalHostPort(hp, defaultPort string) string {
	host, port := hp, ""
	if h, p, err := net.SplitHostPort(hp); err == nil {
		host, port = h, p
	}
	host = strings.ToLower(strings.TrimSuffix(strings.TrimSuffix(strings.TrimPrefix(host, "["), "]"), "."))
	if port == "" || port == defaultPort {
		return host
	}
	return net.JoinHostPort(host, port)
}

// NormalizeHost reduces a Host header or -allowed-hosts entry to a bare lower-case host.
func NormalizeHost(h string) string {
	h = strings.TrimSpace(h)
	if host, port, err := net.SplitHostPort(h); err == nil && isDigits(port) {
		h = host
	}
	h = strings.TrimSuffix(strings.TrimPrefix(h, "["), "]")
	return strings.ToLower(strings.TrimSuffix(h, "."))
}

// SplitHosts splits a comma-separated -allowed-hosts string.
func SplitHosts(s string) []string {
	var out []string
	for h := range strings.SplitSeq(s, ",") {
		if h = strings.TrimSpace(h); h != "" {
			out = append(out, h)
		}
	}
	return out
}

func isDigits(s string) bool {
	for _, c := range s {
		if c < '0' || c > '9' {
			return false
		}
	}
	return s != ""
}
