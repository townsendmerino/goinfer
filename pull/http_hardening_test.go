package pull

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func mustReq(t *testing.T, raw string) *http.Request {
	t.Helper()
	r, err := http.NewRequest(http.MethodGet, raw, nil)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// TestRedirectPolicy_refusesDowngradeAndInternalTargets drives redirectPolicy directly: a public origin cannot be
// redirected to plain HTTP or to a loopback, private, link-local or unspecified address, while loopback-to-loopback
// (an httptest server, a local mirror) and public-to-public redirects still follow.
func TestRedirectPolicy_refusesDowngradeAndInternalTargets(t *testing.T) {
	const public = "https://203.0.113.10/o/r/resolve/main/m.gguf"
	cases := []struct {
		name, from, to string
		refuse         bool
	}{
		{"https to http", public, "http://203.0.113.11/m.gguf", true},
		{"https to http on loopback origin", "https://127.0.0.1:8443/x", "http://127.0.0.1:8080/x", true},
		{"public to loopback v4", public, "https://127.0.0.1/x", true},
		{"public to loopback v6", public, "https://[::1]/x", true},
		{"public to v4-mapped loopback", public, "https://[::ffff:127.0.0.1]/x", true},
		{"public to 10/8", public, "https://10.0.0.1/x", true},
		{"public to 172.16/12", public, "https://172.16.5.4/x", true},
		{"public to 192.168/16", public, "https://192.168.1.1/x", true},
		{"public to ULA", public, "https://[fd00::1]/x", true},
		{"public to metadata link-local", public, "https://169.254.169.254/latest", true},
		{"public to v6 link-local", public, "https://[fe80::1]/x", true},
		{"public to link-local multicast", public, "https://224.0.0.251/x", true},
		{"public to unspecified", public, "https://0.0.0.0/x", true},
		{"public to localhost name", public, "https://localhost/x", true},
		{"public to CGNAT 100.64/10", public, "https://100.100.1.1/x", true},
		{"public to this-network 0/8", public, "https://0.1.2.3/x", true},
		{"public to benchmarking 198.18/15", public, "https://198.19.0.1/x", true},
		{"public to global multicast", public, "https://239.1.2.3/x", true},
		{"public to v6 multicast", public, "https://[ff0e::1]/x", true},
		{"public to broadcast", public, "https://255.255.255.255/x", true},
		{"public to unresolvable name", public, "https://nonexistent.invalid/x", true},
		{"unresolvable origin to loopback", "https://nonexistent.invalid/a", "https://127.0.0.1/x", true},
		{"public to public", public, "https://203.0.113.11/m.gguf", false},
		{"loopback to loopback", "http://127.0.0.1:8080/a", "http://127.0.0.1:8081/b", false},
		{"private to private", "https://10.0.0.1/a", "https://10.0.0.2/b", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := redirectPolicy(nil)(mustReq(t, c.to), []*http.Request{mustReq(t, c.from)})
			if c.refuse && err == nil {
				t.Fatalf("redirect %s -> %s was allowed", c.from, c.to)
			}
			if !c.refuse && err != nil {
				t.Fatalf("redirect %s -> %s refused: %v", c.from, c.to, err)
			}
		})
	}
	// The hop checked is the one immediately before the target: a public hop anywhere in the chain cannot hand off to
	// an internal address.
	via := []*http.Request{mustReq(t, "http://127.0.0.1/a"), mustReq(t, "http://203.0.113.10/b")}
	if err := redirectPolicy(nil)(mustReq(t, "http://127.0.0.1/c"), via); err == nil {
		t.Fatal("loopback -> public -> loopback was allowed")
	}
	var ten []*http.Request
	for range 10 {
		ten = append(ten, mustReq(t, public))
	}
	if err := redirectPolicy(nil)(mustReq(t, public), ten); err == nil {
		t.Fatal("an 11th redirect was followed")
	}
}

// TestRedirectPolicy_proxy: behind a proxy, a target name this host cannot resolve is left to the proxy, while a
// literal internal address is still refused, and a source that does not resolve still has its target judged.
func TestRedirectPolicy_proxy(t *testing.T) {
	proxyURL, _ := url.Parse("http://proxy.example:3128")
	viaProxy := redirectPolicy(func(*http.Request) (*url.URL, error) { return proxyURL, nil })
	noProxy := redirectPolicy(func(*http.Request) (*url.URL, error) { return nil, nil })
	from := []*http.Request{mustReq(t, "https://huggingface.invalid/o/r/resolve/main/m.gguf")}
	if err := viaProxy(mustReq(t, "https://cdn.invalid/m.gguf"), from); err != nil {
		t.Fatalf("an unresolvable target behind a proxy was refused: %v", err)
	}
	if err := viaProxy(mustReq(t, "https://169.254.169.254/latest"), from); err == nil {
		t.Fatal("an unresolvable source behind a proxy redirected to a link-local address")
	}
	if err := viaProxy(mustReq(t, "https://10.0.0.1/x"), from); err == nil {
		t.Fatal("an unresolvable source behind a proxy redirected to a private address")
	}
	if err := noProxy(mustReq(t, "https://cdn.invalid/m.gguf"), from); err == nil {
		t.Fatal("an unresolvable target with no proxy was followed")
	}
}

// TestDownload_redirectDowngradeRefused proves the production client carries the redirect policy: a TLS origin that
// redirects to a plain-HTTP host fails the download before the plain host is contacted.
func TestDownload_redirectDowngradeRefused(t *testing.T) {
	var plainHits atomic.Int32
	plain := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		plainHits.Add(1)
		_, _ = w.Write([]byte("payload"))
	}))
	defer plain.Close()
	tlsSrv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, plain.URL+r.URL.Path, http.StatusFound)
	}))
	defer tlsSrv.Close()
	orig := hfCDN
	hfCDN = tlsSrv.URL
	t.Cleanup(func() { hfCDN = orig })

	c := newHTTPClient()
	c.Transport.(*http.Transport).TLSClientConfig = tlsSrv.Client().Transport.(*http.Transport).TLSClientConfig.Clone()
	ctx := WithHTTPClient(context.Background(), c)
	dir := t.TempDir()
	if _, err := Download(ctx, "o/r", File{Path: "m.gguf", Size: 7}, dir, nil); err == nil {
		t.Fatal("an https -> http redirect was followed")
	}
	if n := plainHits.Load(); n != 0 {
		t.Fatalf("the plain-HTTP target was contacted %d time(s)", n)
	}
	if _, err := os.Stat(filepath.Join(dir, "m.gguf")); err == nil {
		t.Fatal("a file was published from a downgraded redirect")
	}
}

// TestDownload_redirectDNSRebindRefusedAtDial verifies that a redirect target whose name resolves to a public IP during
// CheckRedirect and then flips to an internal IP when dialed (or returns a mixed public+internal answer) is refused
// before any socket reaches the internal host, while dialing verified public IPs by literal address and permitting an
// explicit loopback HTTP proxy.
func TestDownload_redirectDNSRebindRefusedAtDial(t *testing.T) {
	var victimHits atomic.Int32
	victim := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		victimHits.Add(1)
		_, _ = w.Write([]byte("payload"))
	}))
	defer victim.Close()
	victimURL, err := url.Parse(victim.URL)
	if err != nil {
		t.Fatal(err)
	}
	_, victimPort, err := net.SplitHostPort(victimURL.Host)
	if err != nil {
		t.Fatal(err)
	}

	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		target := r.URL.Query().Get("to")
		if target == "" {
			target = "http://cdn.rebind.invalid:" + victimPort + "/m.gguf"
		}
		http.Redirect(w, r, target, http.StatusFound)
	}))
	defer hub.Close()
	hubURL, err := url.Parse(hub.URL)
	if err != nil {
		t.Fatal(err)
	}

	publicHub := netip.MustParseAddr("203.0.113.10")
	publicCDN := netip.MustParseAddr("203.0.113.11")
	loopback := netip.MustParseAddr("127.0.0.1")

	orig := hfCDN
	hfCDN = "http://hub.public.invalid:80"
	t.Cleanup(func() { hfCDN = orig })

	for _, tc := range []struct {
		name     string
		dialIPs  []netip.Addr
		wantFail bool
	}{
		{"flip_to_loopback", []netip.Addr{loopback}, true},
		{"flip_to_cgnat", []netip.Addr{netip.MustParseAddr("100.100.1.1")}, true},
		{"mixed_public_and_loopback", []netip.Addr{publicCDN, loopback}, true},
		{"consistent_public", []netip.Addr{publicCDN}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var cdnLookups atomic.Int32
			lookup := func(_ context.Context, host string) ([]netip.Addr, error) {
				switch host {
				case "hub.public.invalid":
					return []netip.Addr{publicHub}, nil
				case "cdn.rebind.invalid":
					if cdnLookups.Add(1) == 1 {
						return []netip.Addr{publicCDN}, nil
					}
					return tc.dialIPs, nil
				default:
					return nil, &net.DNSError{Err: "no such host", Name: host, IsNotFound: true}
				}
			}
			var dialedAddrs []string
			rawDial := func(ctx context.Context, network, addr string) (net.Conn, error) {
				dialedAddrs = append(dialedAddrs, addr)
				host, _, splitErr := net.SplitHostPort(addr)
				if splitErr != nil {
					return nil, splitErr
				}
				if _, parseErr := netip.ParseAddr(host); parseErr != nil {
					t.Errorf("rawDial received unverified hostname %q instead of a literal IP", addr)
				}
				if host == publicHub.String() {
					return (&net.Dialer{}).DialContext(ctx, network, hubURL.Host)
				}
				return (&net.Dialer{}).DialContext(ctx, network, victimURL.Host)
			}
			victimHits.Store(0)
			c := newHTTPClientFor(lookup, rawDial)
			ctx := WithHTTPClient(context.Background(), c)
			dir := t.TempDir()
			_, dlErr := Download(ctx, "o/r", File{Path: "m.gguf", Size: 7}, dir, nil)
			if tc.wantFail {
				if dlErr == nil {
					t.Fatalf("Download succeeded against %v; dialed %v", tc.dialIPs, dialedAddrs)
				}
				if n := victimHits.Load(); n != 0 {
					t.Fatalf("internal server received %d hit(s) on %s", n, tc.name)
				}
				if _, statErr := os.Stat(filepath.Join(dir, "m.gguf")); statErr == nil {
					t.Fatal("a file was published from a rebound internal address")
				}
				return
			}
			if dlErr != nil {
				t.Fatalf("consistent public download failed: %v", dlErr)
			}
			if n := victimHits.Load(); n != 1 {
				t.Fatalf("public CDN server got %d hit(s), want 1", n)
			}
		})
	}

	// An explicit loopback HTTP proxy still receives proxied requests even when the origin URL is public.
	var proxyHits atomic.Int32
	proxySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		proxyHits.Add(1)
		_, _ = w.Write([]byte("proxied"))
	}))
	defer proxySrv.Close()
	proxyURL, err := url.Parse(proxySrv.URL)
	if err != nil {
		t.Fatal(err)
	}
	c := newHTTPClientFor(func(_ context.Context, host string) ([]netip.Addr, error) {
		return nil, &net.DNSError{Err: "unresolvable locally", Name: host, IsNotFound: true}
	}, (&net.Dialer{}).DialContext)
	c.Transport.(*http.Transport).Proxy = http.ProxyURL(proxyURL)
	dir := t.TempDir()
	if _, err := Download(WithHTTPClient(context.Background(), c), "o/r", File{Path: "m.gguf", Size: 7}, dir, nil); err != nil {
		t.Fatalf("download via explicit loopback proxy failed: %v", err)
	}
	if n := proxyHits.Load(); n != 1 {
		t.Fatalf("loopback proxy got %d hit(s), want 1", n)
	}
}

func TestSafeRepoPath(t *testing.T) {
	for _, c := range []struct {
		p  string
		ok bool
	}{
		{"model.gguf", true},
		{"Q8_0/model-00001-of-00002.gguf", true},
		{"vision/model.safetensors", true},
		{"", false},
		{"..", false},
		{"../x.gguf", false},
		{"a/../b.gguf", false},
		{"a/..", false},
		{"./x.gguf", false},
		{"a//b.gguf", false},
		{"/etc/passwd", false},
		{"a\\..\\b.gguf", false},
		{"a\x00b.gguf", false},
		{"x.gguf\x00", false},
	} {
		if got := safeRepoPath(c.p); got != c.ok {
			t.Errorf("safeRepoPath(%q) = %v, want %v", c.p, got, c.ok)
		}
	}
}

// TestList_refusesUnsafePathFromServer: a listing naming a traversal path is an error, not a file offered to Download.
func TestList_refusesUnsafePathFromServer(t *testing.T) {
	withMockHF(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`[{"type":"file","path":"ok.gguf","size":1},{"type":"file","path":"../../evil.gguf","size":1}]`))
	})
	files, err := List(context.Background(), "o/r")
	if err == nil {
		t.Fatalf("List accepted an unsafe path: %+v", files)
	}
	if !strings.Contains(err.Error(), "evil.gguf") {
		t.Errorf("error does not name the path: %v", err)
	}
}

// TestDownload_refusesUnsafePath: Download makes no request for a path that could escape the resolve URL or dir.
func TestDownload_refusesUnsafePath(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		_, _ = w.Write([]byte("x"))
	}))
	defer srv.Close()
	orig := hfCDN
	hfCDN = srv.URL
	t.Cleanup(func() { hfCDN = orig })
	for _, p := range []string{"../x.gguf", "a/../../x.gguf", "/abs.gguf", "a\\b.gguf", "a\x00.gguf", ""} {
		if _, err := Download(context.Background(), "o/r", File{Path: p, Size: 1}, t.TempDir(), nil); err == nil {
			t.Errorf("Download(%q) succeeded", p)
		}
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("Download made %d request(s) for unsafe paths", n)
	}
}

// TestMetadata_oversizedBodyRefused: a metadata response over maxPullMetaBytes is an error for every JSON decode
// site, not a decode of whatever prefix happened to parse.
func TestMetadata_oversizedBodyRefused(t *testing.T) {
	pad := strings.Repeat("x", maxPullMetaBytes+1)
	cases := []struct {
		name string
		body string
		call func() error
	}{
		{"CheckAccess", `{"gated":false,"private":false,"pad":"` + pad + `"}`, func() error {
			return CheckAccess(context.Background(), "o/r")
		}},
		{"List", `[{"type":"directory","path":"` + pad + `"}]`, func() error {
			_, err := List(context.Background(), "o/r")
			return err
		}},
		{"listTree", `[{"type":"directory","path":"` + pad + `"}]`, func() error {
			_, err := listTree(context.Background(), "o/r")
			return err
		}},
		{"Search", `[{"id":"` + pad + `","private":true}]`, func() error {
			_, err := Search(context.Background(), "q", "gguf", 0)
			return err
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			withMockHF(t, func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte(c.body)) })
			err := c.call()
			if err == nil {
				t.Fatalf("%s accepted a %d-byte metadata body", c.name, len(c.body))
			}
			if !strings.Contains(err.Error(), "larger than") {
				t.Fatalf("%s failed for another reason: %v", c.name, err)
			}
		})
	}
}

// TestDownload_overshootRefused: a body longer than the declared size fails and publishes nothing, even with no digest
// to catch it.
func TestDownload_overshootRefused(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(strings.Repeat("a", 200)))
	}))
	defer srv.Close()
	orig := hfCDN
	hfCDN = srv.URL
	t.Cleanup(func() { hfCDN = orig })
	dir := t.TempDir()
	_, err := Download(context.Background(), "o/r", File{Path: "m.gguf", Size: 100}, dir, nil)
	if err == nil {
		t.Fatal("a 200-byte body for a 100-byte file was accepted")
	}
	if !strings.Contains(err.Error(), "more than") {
		t.Fatalf("failed for another reason: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "m.gguf")); err == nil {
		t.Fatal("an oversized body was published at the final path")
	}
	if st, err := os.Stat(filepath.Join(dir, "m.gguf.part")); err == nil && st.Size() > 100 {
		t.Fatalf("a %d-byte .part was kept for a 100-byte file", st.Size())
	}
}

// TestDownload_shortBodyRefusedAndKept: a body that ends cleanly short of the declared size, with no digest to catch
// it, is an error, publishes nothing at the final path, and keeps the .part so a re-run resumes it.
func TestDownload_shortBodyRefusedAndKept(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(strings.Repeat("a", 50)))
	}))
	defer srv.Close()
	orig := hfCDN
	hfCDN = srv.URL
	t.Cleanup(func() { hfCDN = orig })
	dir := t.TempDir()
	_, err := Download(context.Background(), "o/r", File{Path: "m.gguf", Size: 100}, dir, nil)
	if err == nil {
		t.Fatal("a 50-byte body for a 100-byte file was accepted")
	}
	if !strings.Contains(err.Error(), "ended at") {
		t.Fatalf("failed for another reason: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "m.gguf")); err == nil {
		t.Fatal("a short body was published at the final path")
	}
	st, err := os.Stat(filepath.Join(dir, "m.gguf.part"))
	if err != nil || st.Size() != 50 {
		t.Fatalf("the 50-byte .part was not kept for resume: %v %v", st, err)
	}
}

// hopTransport answers each host from a table: a redirect target, or a 200. It records the Authorization header each
// request carried, by URL, without touching the network.
type hopTransport struct {
	next map[string]string // host -> the URL it redirects to; a host not here answers 200
	auth map[string]string // URL -> the Authorization it carried
}

func (h *hopTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	h.auth[req.URL.String()] = req.Header.Get("Authorization")
	resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader("payload")), Request: req}
	if to, ok := h.next[req.URL.Host]; ok {
		resp.StatusCode = http.StatusFound
		resp.Header.Set("Location", to)
	}
	return resp, nil
}

// TestPull_hfTokenSentOnlyToHubAndStrippedOnRedirect: a token reaches https://huggingface.co and nothing else. A
// redirect to the download CDN, even a subdomain net/http would forward the header to, goes without it; so does plain
// HTTP, another port, or a request with no token in its context.
func TestPull_hfTokenSentOnlyToHubAndStrippedOnRedirect(t *testing.T) {
	const tok = "hf_secret"
	rt := &hopTransport{
		next: map[string]string{
			"huggingface.co":         "https://cdn-lfs.huggingface.co/blob",
			"cdn-lfs.huggingface.co": "https://cas-bridge.xethub.hf.co/x",
		},
		auth: map[string]string{},
	}
	proxy, _ := url.Parse("http://proxy.example:3128") // the hosts are judged by the proxy, not resolved here
	c := &http.Client{Transport: rt, CheckRedirect: redirectPolicy(func(*http.Request) (*url.URL, error) { return proxy, nil })}
	ctx := WithHFToken(WithHTTPClient(context.Background(), c), " "+tok+"\n")
	for _, u := range []string{"https://huggingface.co/o/r/resolve/main/m.gguf", "http://huggingface.co/api/models/o/r", "https://huggingface.co:8443/api/models/o/r", "https://evil.example/huggingface.co"} {
		resp, err := get(ctx, u)
		if err != nil {
			t.Fatalf("%s: %v", u, err)
		}
		resp.Body.Close()
	}
	want := map[string]string{
		"https://huggingface.co/o/r/resolve/main/m.gguf": "Bearer " + tok,
		"https://cdn-lfs.huggingface.co/blob":            "",
		"https://cas-bridge.xethub.hf.co/x":              "",
		"http://huggingface.co/api/models/o/r":           "",
		"https://huggingface.co:8443/api/models/o/r":     "",
		"https://evil.example/huggingface.co":            "",
	}
	for u, w := range want {
		got, ok := rt.auth[u]
		if !ok {
			t.Errorf("%s: never requested", u)
		} else if got != w {
			t.Errorf("%s: Authorization %q, want %q", u, got, w)
		}
	}
	// A redirect that keeps the hostname but changes the port: net/http's own rule may forward the header there.
	rt.next["huggingface.co"] = "https://huggingface.co:8443/blob"
	clear(rt.auth)
	resp, err := get(ctx, "https://huggingface.co/o/r/resolve/main/x.gguf")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if a := rt.auth["https://huggingface.co:8443/blob"]; a != "" {
		t.Errorf("a redirect to another port carried %q", a)
	}
	// The policy itself removes a header the client copied onto the next hop.
	hop := mustReq(t, "https://cdn-lfs.huggingface.co/blob").WithContext(ctx)
	hop.Header.Set("Authorization", "Bearer "+tok)
	if err := redirectPolicy(func(*http.Request) (*url.URL, error) { return proxy, nil })(hop, []*http.Request{mustReq(t, "https://huggingface.co/o/r/resolve/main/m.gguf")}); err != nil {
		t.Fatal(err)
	}
	if a := hop.Header.Get("Authorization"); a != "" {
		t.Errorf("redirectPolicy left %q on a CDN hop", a)
	}
	rt.next["huggingface.co"] = "https://cdn-lfs.huggingface.co/blob"
	clear(rt.auth)
	resp, err = get(WithHTTPClient(context.Background(), c), "https://huggingface.co/o/r/resolve/main/m.gguf")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	for u, a := range rt.auth {
		if a != "" {
			t.Errorf("no token in the context, yet %s carried %q", u, a)
		}
	}
}

// TestHFToken_order: the flag wins, then the flag's file, then HF_TOKEN, HUGGING_FACE_HUB_TOKEN and the login token
// file; an unreadable --hf-token-file is an error and a missing default file is none.
func TestHFToken_order(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "tok")
	if err := os.WriteFile(file, []byte("from-file\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	home := filepath.Join(dir, "hfhome")
	if err := os.MkdirAll(home, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(home, "token"), []byte("from-login\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HF_TOKEN_PATH", "")
	t.Setenv("HF_HOME", home)
	t.Setenv("HF_TOKEN", "from-env")
	t.Setenv("HUGGING_FACE_HUB_TOKEN", "from-hub-env")
	for _, c := range []struct{ flag, file, unset, want string }{
		{"from-flag", file, "", "from-flag"},
		{"", file, "", "from-file"},
		{"", "", "", "from-env"},
		{"", "", "HF_TOKEN", "from-hub-env"},
		{"", "", "HUGGING_FACE_HUB_TOKEN", "from-login"},
	} {
		if c.unset != "" {
			t.Setenv(c.unset, "")
		}
		if got, err := HFToken(c.flag, c.file); err != nil || got != c.want {
			t.Errorf("HFToken(%q, %q): %q, %v; want %q", c.flag, c.file, got, err, c.want)
		}
	}
	t.Setenv("HF_HOME", filepath.Join(dir, "nowhere"))
	if got, err := HFToken("", ""); got != "" || err != nil {
		t.Errorf("no token anywhere: %q, %v", got, err)
	}
	if _, err := HFToken("", filepath.Join(dir, "missing")); err == nil {
		t.Error("an unreadable --hf-token-file was not an error")
	}
}
