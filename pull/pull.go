// Package pull fetches a GGUF or safetensors checkpoint from HuggingFace onto local disk, resumably
// and digest-verified.
//
// Most callers want Resolve, which turns a model spec into a local path and downloads it if needed:
//
//	path, err := pull.Resolve(ctx, "hf:Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m", nil)
//
// EXPERIMENTAL (docs/api-tiers.md): supported and used by every goinfer front end, but it may change
// in any release. It is exported because a library caller embedding goinfer needs the same first step
// the CLIs and the web UI take.
//
// The package gets bytes onto disk and stops. It deliberately does NOT load, convert, quantize, or
// embed: goinfer already loads a .gguf or .giw (--model), transcodes a bare .gguf to a sidecar .giw
// cache on first use, and converts one offline (cmd/prequant), each with a tested owner that a second
// copy here would drift from.
//
// No new module dependency: net/http, crypto/sha256 and encoding/json only, which keeps the cgo-free
// single-static-binary property the rest of the project is built around.
package pull

import (
	"cmp"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/diskfree"
)

// hfAPI and hfCDN are split because they are different services with different failure
// modes: the API answers metadata (and is what reports `gated`), the resolve host streams
// bytes through a redirect to a CDN.
// vars, not consts, solely so tests can point them at an httptest server. Nothing in the
// shipped paths reassigns them.
var (
	hfAPI = "https://huggingface.co/api/models"
	hfCDN = "https://huggingface.co"
)

// userAgent identifies goinfer to HF. Anonymous requests are rate-limited by IP; naming the
// client is the courteous minimum and makes our traffic attributable.
const userAgent = "goinfer-pull/1 (+https://github.com/townsendmerino/goinfer)"

// Ref is a parsed model reference: a HuggingFace repo plus either an exact filename or a
// quant selector to resolve against the repo's listing.
//
// The explicit form is the real interface. There is deliberately no name→repo table here
// beyond what the caller supplies: an opaque tag would hide which repo and which file the
// bytes came from, and this project's whole citation/provenance discipline runs the other
// way — "here is exactly what was pulled" is the property worth keeping.
type Ref struct {
	Repo  string // "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF"
	File  string // exact filename, when given after the colon
	Quant string // quant selector ("q4_k_m"), when the colon part is not a filename
	// Pin is a sha256 this ref REQUIRES, set only for curated demo: refs. It is checked
	// against what the API reports before anything downloads. That is the point of pinning:
	// `resolve/main` is a moving reference, so an upstream re-upload would otherwise change
	// the bytes under a name goinfer vouches for, and the API-declared digest would happily
	// verify the NEW file. Empty for user-supplied refs, which pin nothing by construction.
	Pin string
	// Bytes is the file size this build pins for a curated demo: ref, alongside Pin. Together they let
	// Resolve verify a cache hit OFFLINE, without a List call to ask HuggingFace how big the file is. 0 for
	// a user-supplied ref, which pins nothing by construction (same reasoning as Pin).
	Bytes int64
	// Checkpoint is set by the selector ":safetensors": the repo's safetensors checkpoint, fetched as a set
	// (PlanCheckpoint, DownloadCheckpoint) into a directory decoder.Load opens.
	Checkpoint bool
}

//go:embed curated.json
var curatedJSON []byte

// curated is the parsed curated.json, loaded once.
var curated = struct {
	once  sync.Once
	tiers map[string]CuratedTier
}{}

// CuratedTier is one vetted model: an exact repo + filename plus the digest and size this
// build pins for it.
type CuratedTier struct {
	Repo   string `json:"repo"`
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
	// Tools is what `serve check`'s tools rows, and any agent run, recorded for this checkpoint, as Checkpoint.Tools
	// is. A tier that shares its file with a registry entry leaves it empty and is described by that entry
	// (TestCurated_toolsLineForEveryTier).
	Tools string `json:"tools,omitempty"`
}

// RegistryTwin is the registry entry that names the same repo and file as the tier, if one does.
func (t CuratedTier) RegistryTwin() (Checkpoint, bool) {
	for _, c := range RecommendedAll() {
		if c.Repo == t.Repo && c.File == t.File {
			return c, true
		}
	}
	return Checkpoint{}, false
}

// Curated returns the vetted demo tiers keyed by short name ("0.5b").
func Curated() map[string]CuratedTier {
	curated.once.Do(func() {
		var doc struct {
			Tiers map[string]CuratedTier `json:"tiers"`
		}
		if err := json.Unmarshal(curatedJSON, &doc); err != nil {
			panic("pull: curated.json is malformed: " + err.Error()) // build-time asset; a parse failure is a bug, not input
		}
		curated.tiers = doc.Tiers
	})
	return curated.tiers
}

// CuratedNames returns the tier names, sorted, for help text and error messages.
func CuratedNames() []string {
	return slices.Sorted(maps.Keys(Curated()))
}

// ParseRef accepts "owner/repo", "owner/repo:file.gguf", "owner/repo:quant" or "owner/repo:safetensors" (the repo's
// safetensors checkpoint, Ref.Checkpoint).
func ParseRef(s string) (Ref, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return Ref{}, fmt.Errorf("empty model reference")
	}
	repo, sel, hasSel := strings.Cut(s, ":")
	// demo:<tier> — the only non-explicit form, and deliberately the only one. It resolves to
	// a concrete repo + filename + pinned digest from curated.json, so it is shorthand for an
	// exact reference rather than an opaque tag: what it pulled is still nameable afterwards.
	if repo == "demo" {
		t, ok := Curated()[sel]
		if !ok {
			return Ref{}, fmt.Errorf("unknown demo model %q; have: %s", sel, strings.Join(CuratedNames(), ", "))
		}
		return Ref{Repo: t.Repo, File: t.File, Pin: t.SHA256, Bytes: t.Bytes}, nil
	}
	if !validRepo(repo) {
		return Ref{}, fmt.Errorf("%q: want owner/repo[:quant|:file.gguf|:safetensors] (e.g. Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m)", s)
	}
	r := Ref{Repo: repo}
	if hasSel {
		if sel == "" {
			return Ref{}, fmt.Errorf("%q: empty selector after ':'", s)
		}
		if strings.HasSuffix(strings.ToLower(sel), ".gguf") {
			r.File = sel
		} else if strings.EqualFold(sel, CheckpointSelector) {
			r.Checkpoint = true
		} else {
			r.Quant = sel
		}
	}
	return r, nil
}

// repoSegment is HuggingFace's owner/name charset. Validating against an ALLOW-list rather than
// blocking bad characters is deliberate: the repo string is interpolated into a URL path AND joined
// into a filesystem path, so anything that slips through is wrong in two places at once. "../.."
// satisfies a naive "exactly one slash, no leading or trailing slash" check and would then escape the
// cache directory under filepath.Join. Reachable remotely once the repo name can come from an HTTP
// request.
var repoSegment = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

// validRepo reports whether repo is exactly "owner/name" with both segments in the safe
// charset and neither being a relative-path element.
func validRepo(repo string) bool {
	owner, name, ok := strings.Cut(repo, "/")
	if !ok || strings.Contains(name, "/") {
		return false
	}
	for _, seg := range [2]string{owner, name} {
		if seg == "." || seg == ".." || !repoSegment.MatchString(seg) {
			return false
		}
	}
	return true
}

// File is one downloadable file in a repo.
type File struct {
	Path   string
	Size   int64
	SHA256 string // HF's LFS oid, which IS the file's sha256; empty for small non-LFS files
}

// repoInfo is the subset of the models API we read.
type repoInfo struct {
	Gated any  `json:"gated"` // false, or a string like "manual"/"auto" — NOT a bool in general
	Priv  bool `json:"private"`
}

// treeEntry is the subset of the tree API we read.
type treeEntry struct {
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	LFS  *struct {
		OID string `json:"oid"`
	} `json:"lfs"`
}

// multiPart matches llama.cpp's split-GGUF naming ("…-00001-of-00003.gguf").
var multiPart = regexp.MustCompile(`-\d{5}-of-\d{5}\.gguf$`)

func get(ctx context.Context, url string) (*http.Response, error) {
	return getRange(ctx, url, 0)
}

// getRange issues the GET, asking to resume from `from` when it is non-zero.
func getRange(ctx context.Context, rawURL string, from int64) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, err
	}
	c := clientFrom(ctx)
	var proxy func(*http.Request) (*url.URL, error)
	if tr, ok := c.Transport.(*http.Transport); ok {
		proxy = tr.Proxy
	}
	if !reqUsesProxy(proxy, req) && !literalInternalHost(req.URL.Hostname()) {
		req = req.WithContext(withPublicDial(ctx, true))
	}
	req.Header.Set("User-Agent", userAgent)
	setAuth(req)
	if from > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", from))
	}
	return c.Do(req)
}

// maxPullMetaBytes caps a metadata response (repo info, tree listing, search results) read into memory; decodeMeta
// refuses a larger body rather than decoding a prefix of it.
const maxPullMetaBytes = 16 << 20

// maxRedirects is how many redirects one request follows, matching net/http's own default.
const maxRedirects = 10

// decodeMeta reads at most maxPullMetaBytes of r and decodes it into v, failing on a body over the cap.
func decodeMeta(r io.Reader, v any) error {
	b, err := io.ReadAll(io.LimitReader(r, maxPullMetaBytes+1))
	if err != nil {
		return err
	}
	if len(b) > maxPullMetaBytes {
		return fmt.Errorf("response is larger than %s", humanBytes(maxPullMetaBytes))
	}
	return json.Unmarshal(b, v)
}

// clientKey carries an *http.Client in a request context. Every exported entry point already takes a context, so this
// is how a test substitutes the client (a TLS root, a transport) without a package-level hook or a signature change.
type clientKey struct{}

// WithHTTPClient returns ctx carrying c, which get and getRange use in place of defaultHTTPClient.
func WithHTTPClient(ctx context.Context, c *http.Client) context.Context {
	return context.WithValue(ctx, clientKey{}, c)
}

func clientFrom(ctx context.Context) *http.Client {
	if c, ok := ctx.Value(clientKey{}).(*http.Client); ok && c != nil {
		return c
	}
	return defaultHTTPClient
}

// defaultHTTPClient is the client every pull request uses unless the context carries another. It is never reassigned.
var defaultHTTPClient = newHTTPClient()

type ipLookup func(ctx context.Context, host string) ([]netip.Addr, error)

type dialFunc func(ctx context.Context, network, addr string) (net.Conn, error)

type publicDialKey struct{}

func withPublicDial(ctx context.Context, publicOnly bool) context.Context {
	return context.WithValue(ctx, publicDialKey{}, publicOnly)
}

func isPublicDialOnly(ctx context.Context) bool {
	v, _ := ctx.Value(publicDialKey{}).(bool)
	return v
}

func reqUsesProxy(proxy func(*http.Request) (*url.URL, error), req *http.Request) bool {
	if proxy == nil {
		return false
	}
	u, err := proxy(req)
	return err == nil && u != nil
}

func literalInternalHost(host string) bool {
	a, err := netip.ParseAddr(host)
	return err == nil && addrIsInternal(a)
}

func defaultLookupNetIP(ctx context.Context, host string) ([]netip.Addr, error) {
	return net.DefaultResolver.LookupNetIP(ctx, "ip", host)
}

// newHTTPClient builds pull's client: the default transport's proxy and pooling settings with bounded dial, TLS
// handshake and response-header waits, public-unicast dial enforcement, and redirectPolicy. It sets no overall
// Timeout, because a body is a multi-GB transfer that the caller's context bounds.
func newHTTPClient() *http.Client {
	d := &net.Dialer{Timeout: 30 * time.Second, KeepAlive: 30 * time.Second}
	return newHTTPClientFor(defaultLookupNetIP, d.DialContext)
}

func newHTTPClientFor(lookup ipLookup, rawDial dialFunc) *http.Client {
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		if !isPublicDialOnly(ctx) {
			return rawDial(ctx, network, addr)
		}
		host, port, err := net.SplitHostPort(addr)
		if err != nil {
			return nil, err
		}
		var addrs []netip.Addr
		if ip, err := netip.ParseAddr(host); err == nil {
			addrs = []netip.Addr{ip}
		} else {
			addrs, err = lookup(ctx, host)
			if err != nil || len(addrs) == 0 {
				return nil, fmt.Errorf("dial %s: the host does not resolve", addr)
			}
		}
		if slices.ContainsFunc(addrs, addrIsInternal) {
			return nil, fmt.Errorf("refusing dial to internal address %s", addr)
		}
		var firstErr error
		for _, ip := range addrs {
			conn, err := rawDial(ctx, network, net.JoinHostPort(ip.Unmap().String(), port))
			if err == nil {
				return conn, nil
			}
			if firstErr == nil {
				firstErr = err
			}
		}
		return nil, firstErr
	}
	tr.TLSHandshakeTimeout = 15 * time.Second
	tr.ResponseHeaderTimeout = 30 * time.Second
	return &http.Client{Transport: tr, CheckRedirect: redirectPolicyWith(tr.Proxy, lookup)}
}

// redirectPolicy returns the client's CheckRedirect for a transport whose proxy function is proxy (nil: no proxy).
// It follows at most maxRedirects, refuses an https -> http downgrade, and refuses a redirect from a public host to
// an internal address (addrIsInternal), so a compromised or spoofed upstream cannot steer a pull at the local
// network. The hop judged is the one immediately before req, so a public hop anywhere in the chain is caught; an
// internal origin (an httptest server, a local mirror) may still redirect internally.
//
// When no proxy routes req, redirectPolicy marks req's context so the transport's dialer resolves the target once,
// refuses any internal address at connect time, and dials the verified IP literal directly. A source that does not
// resolve is judged public, so a DNS failure never waives the check. A target name that does not resolve is refused,
// unless proxy routes req through a proxy: then the proxy, not this host, resolves and dials it, and only a literal
// address or a locally internal name is refused.
func redirectPolicy(proxy func(*http.Request) (*url.URL, error)) func(*http.Request, []*http.Request) error {
	return redirectPolicyWith(proxy, defaultLookupNetIP)
}

func redirectPolicyWith(proxy func(*http.Request) (*url.URL, error), lookup ipLookup) func(*http.Request, []*http.Request) error {
	return func(req *http.Request, via []*http.Request) error {
		if len(via) >= maxRedirects {
			return fmt.Errorf("stopped after %d redirects", maxRedirects)
		}
		if len(via) == 0 {
			return nil
		}
		setAuth(req) // the token goes to the hub only, never to the CDN a download redirects to
		prev := via[len(via)-1].URL
		if strings.EqualFold(prev.Scheme, "https") && !strings.EqualFold(req.URL.Scheme, "https") {
			return fmt.Errorf("refusing redirect from %s to %s: HTTPS downgrade", prev.Host, req.URL.Redacted())
		}
		ctx := req.Context()
		if internal, _ := hostIsInternalWith(ctx, lookup, prev.Hostname()); internal {
			return nil
		}
		proxied := reqUsesProxy(proxy, req)
		*req = *req.WithContext(withPublicDial(ctx, !proxied))
		internal, resolved := hostIsInternalWith(req.Context(), lookup, req.URL.Hostname())
		if internal {
			return fmt.Errorf("refusing redirect from %s to internal address %s", prev.Host, req.URL.Host)
		}
		if !resolved {
			if proxied {
				return nil
			}
			return fmt.Errorf("refusing redirect from %s to %s: the host does not resolve", prev.Host, req.URL.Host)
		}
		return nil
	}
}

// hostIsInternalWith reports whether host (a literal IP or a name) is, or resolves to any, internal address
// (addrIsInternal). resolved is false for a name that does not resolve, and internal is then false too: the caller
// decides what an unknown host means.
func hostIsInternalWith(ctx context.Context, lookup ipLookup, host string) (internal, resolved bool) {
	if a, err := netip.ParseAddr(host); err == nil {
		return addrIsInternal(a), true
	}
	addrs, err := lookup(ctx, host)
	if err != nil || len(addrs) == 0 {
		return false, false
	}
	return slices.ContainsFunc(addrs, addrIsInternal), true
}

// nonGlobalV4 lists IPv4 ranges that netip reports as global unicast but that no public download host uses: "this
// network" (0/8), shared address space (100.64/10, CGNAT and Tailscale) and benchmarking (198.18/15).
var nonGlobalV4 = []netip.Prefix{
	netip.MustParsePrefix("0.0.0.0/8"),
	netip.MustParsePrefix("100.64.0.0/10"),
	netip.MustParsePrefix("198.18.0.0/15"),
}

// addrIsInternal reports whether a is anything but a public unicast address: loopback, private, link-local, any
// multicast, unspecified, broadcast, or one of nonGlobalV4.
func addrIsInternal(a netip.Addr) bool {
	a = a.Unmap()
	if !a.IsGlobalUnicast() || a.IsPrivate() {
		return true
	}
	return slices.ContainsFunc(nonGlobalV4, func(p netip.Prefix) bool { return p.Contains(a) })
}

// CheckAccess reports whether the repo is reachable, anonymously or with ctx's token (WithHFToken), naming the reason
// when it is not. With a token, a gated or private repo is not refused here: whether the token was granted access
// shows on the first download.
// Call it BEFORE any download so a gated repo fails in a second with an actionable message instead of
// after a multi-GB 401.
//
// Gating is far less of a wall for GGUF than it looks: upstream originals are frequently gated, but
// the community GGUF re-uploads this package targets usually are not, so the usual fix is to point at a
// GGUF repo.
func CheckAccess(ctx context.Context, repo string) error {
	resp, err := get(ctx, hfAPI+"/"+repo)
	if err != nil {
		return fmt.Errorf("reaching HuggingFace: %w", err)
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusOK:
	case http.StatusNotFound:
		return fmt.Errorf("repo %q not found (check the owner/name, and that it is a GGUF repo)", repo)
	case http.StatusUnauthorized, http.StatusForbidden:
		if hfToken(ctx) != "" {
			return fmt.Errorf("repo %q refused the HuggingFace token (%s): check the token has read access, and accept the repo's licence on huggingface.co", repo, resp.Status)
		}
		return fmt.Errorf("repo %q needs authentication: pass --hf-token or --hf-token-file (or set HF_TOKEN, or run huggingface-cli login),\n"+
			"  or pick a community GGUF re-upload (those are usually ungated)", repo)
	default:
		return fmt.Errorf("repo %q: HuggingFace returned %s", repo, resp.Status)
	}
	var info repoInfo
	if err := decodeMeta(resp.Body, &info); err != nil {
		return fmt.Errorf("parsing repo metadata: %w", err)
	}
	// gated is `false` when open and a STRING ("manual"/"auto") when not, so it cannot be
	// decoded as a bool — doing so fails on exactly the repos this check exists to catch.
	if g, ok := info.Gated.(string); ok && g != "" && hfToken(ctx) == "" {
		return fmt.Errorf("repo %q is gated (%s): accept its licence on huggingface.co, then pull with --hf-token or --hf-token-file\n"+
			"  (or HF_TOKEN). A community GGUF re-upload of the same model is usually ungated and works without one", repo, g)
	}
	if info.Priv && hfToken(ctx) == "" {
		return fmt.Errorf("repo %q is private", repo)
	}
	return nil
}

// List returns the repo's .gguf files, largest-name-sorted for stable output.
func List(ctx context.Context, repo string) ([]File, error) {
	// Recursive: a repo that splits its big quants usually files each set in its own folder ("Q8_0/…-00001-of-00002.gguf"),
	// and a top-level listing never showed them at all.
	resp, err := get(ctx, hfAPI+"/"+repo+"/tree/main?recursive=true")
	if err != nil {
		return nil, fmt.Errorf("listing %s: %w", repo, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("listing %s: HuggingFace returned %s", repo, resp.Status)
	}
	var entries []treeEntry
	if err := decodeMeta(resp.Body, &entries); err != nil {
		return nil, fmt.Errorf("parsing file list: %w", err)
	}
	var out []File
	for _, e := range entries {
		if e.Type != "file" || !strings.HasSuffix(strings.ToLower(e.Path), ".gguf") {
			continue
		}
		if !safeRepoPath(e.Path) {
			return nil, fmt.Errorf("listing %s: unsafe path %q in the file list", repo, e.Path)
		}
		f := File{Path: e.Path, Size: e.Size}
		if e.LFS != nil {
			f.SHA256 = e.LFS.OID
		}
		out = append(out, f)
	}
	slices.SortFunc(out, func(a, b File) int { return cmp.Compare(a.Path, b.Path) })
	return out, nil
}

// searchKinds maps a caller's requested KIND of pull target to the HF `filter=` query parameter
// that narrows search results to it, and is the one place that needs to change to widen search to
// a new kind: "gguf" (one file, Select) and "safetensors" (a whole checkpoint, PlanCheckpoint). A
// caller asking for anything else gets an explicit error rather than a filter this package cannot
// really honour.
var searchKinds = map[string]string{
	"gguf":        "gguf",
	"safetensors": "safetensors", // a transformers checkpoint, fetched as a set (checkpoint.go)
}

// SearchResult is one repo suggestion — enough for a caller to show a name and let a person pick
// it, nothing more: no per-repo follow-up request, no gating check (that already exists at
// CheckAccess, which runs before anything downloads regardless of how the repo was found).
type SearchResult struct {
	Repo      string `json:"repo"`
	Downloads int    `json:"downloads"`
	Likes     int    `json:"likes"`
}

// searchHit is the subset of HF's models-search response we read.
type searchHit struct {
	ID        string `json:"id"`
	Downloads int    `json:"downloads"`
	Likes     int    `json:"likes"`
	Private   bool   `json:"private"`
}

// Search finds repos whose id or tags match q, narrowed to kind (searchKinds). Returns at most
// limit results (HF's own default applies if limit is not positive), in HuggingFace's own
// relevance/trending order — it does not re-sort by name or downloads.
//
// Matching is not fuzzy: it is a substring match against the repo id and its tags, so "quen" does not
// find "Qwen" (a typo is completed, not corrected). Good for "I know roughly the name", not for spelling
// correction.
func Search(ctx context.Context, q, kind string, limit int) ([]SearchResult, error) {
	filter, ok := searchKinds[kind]
	if !ok {
		return nil, fmt.Errorf("search: unknown kind %q (known: gguf, safetensors)", kind)
	}
	if q == "" {
		return nil, nil
	}
	v := url.Values{"search": {q}, "filter": {filter}}
	if limit > 0 {
		v.Set("limit", strconv.Itoa(limit))
	}
	resp, err := get(ctx, hfAPI+"?"+v.Encode())
	if err != nil {
		return nil, fmt.Errorf("searching %q: %w", q, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("searching %q: HuggingFace returned %s", q, resp.Status)
	}
	var hits []searchHit
	if err := decodeMeta(resp.Body, &hits); err != nil {
		return nil, fmt.Errorf("parsing search results: %w", err)
	}
	out := make([]SearchResult, 0, len(hits))
	for _, h := range hits {
		if h.Private || h.ID == "" {
			continue // a private hit is not pullable anonymously; skip rather than offer a dead end
		}
		out = append(out, SearchResult{Repo: h.ID, Downloads: h.Downloads, Likes: h.Likes})
	}
	return out, nil
}

// selectFile resolves a Ref against a repo listing, before the split question: the file the ref names, and whether it
// is a shard of a split GGUF (for a split quant, its first shard).
//
// Quant matching is on the FULL suffix "-<quant>.gguf", case-insensitively, and never on a
// substring. That is not fussiness: real repos ship both Q2_K.gguf and Q2_K_L.gguf, so a
// substring match on "q2_k" is ambiguous and would silently hand back whichever sorted first.
// Case-insensitivity is likewise required by the ecosystem, not a nicety — Qwen publishes
// "…-q4_k_m.gguf" and bartowski publishes "…-Q4_K_M.gguf".
func selectFile(files []File, ref Ref) (f File, shard bool, err error) {
	if len(files) == 0 {
		return File{}, false, fmt.Errorf("repo %s has no .gguf files", ref.Repo)
	}
	var cands []File
	switch {
	case ref.File != "":
		for _, f := range files {
			if strings.EqualFold(f.Path, ref.File) {
				// An exact shard name selects its whole set, the same as the quant does: one piece of a
				// split checkpoint loads nothing (a cancelled one once left a multi-GB .part behind).
				if multiPart.MatchString(f.Path) {
					return f, true, nil
				}
				f, err := pinFile(f, ref)
				if err != nil {
					return File{}, false, err
				}
				return f, false, nil
			}
		}
		return File{}, false, fmt.Errorf("file %q not found in %s.\n%s", ref.File, ref.Repo, render(files))
	case ref.Quant != "":
		suffix := "-" + strings.ToLower(ref.Quant)
		for _, f := range files {
			if strings.HasSuffix(quantMatchKey(f.Path), suffix) {
				cands = append(cands, f)
			}
		}
	default:
		return File{}, false, fmt.Errorf("%s: pick a quant or a file, e.g. %s:q4_k_m\n%s", ref.Repo, ref.Repo, render(files))
	}
	switch len(cands) {
	case 0:
		return File{}, false, fmt.Errorf("no file matching quant %q in %s.\n%s", ref.Quant, ref.Repo, render(files))
	case 1:
		f := cands[0]
		return f, multiPart.MatchString(f.Path), nil
	default:
		if group, ok := oneSplit(cands); ok {
			return group[0], true, nil
		}
		return File{}, false, fmt.Errorf("quant %q is ambiguous in %s — name the file exactly.\n%s", ref.Quant, ref.Repo, render(cands))
	}
}

// Select picks the ONE file a ref names. A split quant is not one file, so Select refuses it with the shard list and the
// nearest single-file quant; SelectSet, which Resolve and both pull front ends use, fetches the whole set instead.
func Select(files []File, ref Ref) (File, error) {
	f, shard, err := selectFile(files, ref)
	if err != nil {
		return File{}, err
	}
	if shard {
		return File{}, shardedError(f, files, ref)
	}
	return f, nil
}

// SelectSet picks what a ref names as the files to fetch: one file, or for a split quant every shard
// of its set in shard order, whichever shard or quant named it. The set must be complete in the
// listing: a split whose shards do not run 1..N is refused rather than fetched short.
func SelectSet(files []File, ref Ref) ([]File, error) {
	f, shard, err := selectFile(files, ref)
	if err != nil {
		return nil, err
	}
	if !shard {
		return []File{f}, nil
	}
	group := shardGroup(f, files)
	for i, g := range group {
		m := shardSuffix.FindStringSubmatch(strings.ToLower(g.Path))
		if m == nil || m[2] != fmt.Sprintf("%05d", i+1) || m[3] != fmt.Sprintf("%05d", len(group)) {
			return nil, fmt.Errorf("split GGUF %s in %s is incomplete: the repo lists %d shard(s) of it, not 1..N", f.Path, ref.Repo, len(group))
		}
	}
	return group, nil
}

// freeDiskBytes is indirected so a test can name a disk's free space instead of needing one.
var freeDiskBytes = diskfree.Free

// bytesLeft is what fetching f into dir still needs on disk: nothing for a file already at its final path, the tail for a.
// part, and nothing for a .part at or past f's size, which Download rewrites from its first byte, releasing what it holds.
// It reads sizes only; Download still verifies a file's digest, and refetches a corrupt one.
func bytesLeft(f File, dir string) int64 {
	final := filepath.Join(dir, filepath.Base(f.Path))
	if st, err := os.Stat(final); err == nil && st.Size() == f.Size {
		return 0
	}
	if st, err := os.Stat(final + ".part"); err == nil {
		return max(f.Size-st.Size(), 0)
	}
	return f.Size
}

// checkDiskSpace refuses a fetch that needs more than dir's filesystem has free, before a byte moves: a pull that fills
// the disk partway fails hours in, and takes whatever else was writing there with it. dir need not exist yet: the reading
// is of its nearest existing ancestor, so a refusal changes nothing on disk. An unreadable reading proceeds.
func checkDiskSpace(repo string, need int64, dir string) error {
	probed := nearestDir(dir)
	if free, ok := freeDiskBytes(probed); ok && free < need {
		return fmt.Errorf("%s needs %s more on disk, and %s has %s free: free some space, or pull with -o <dir> on another disk (anything already fetched is kept)",
			repo, humanBytes(need), probed, humanBytes(free))
	}
	return nil
}

// nearestDir is dir, or its nearest ancestor that exists as a directory.
func nearestDir(dir string) string {
	for {
		if st, err := os.Stat(dir); err == nil && st.IsDir() {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return dir
		}
		dir = parent
	}
}

// NeedBytes is what fetching set into dir still needs on disk: DownloadSet refuses when dir's filesystem has less free.
func NeedBytes(set []File, dir string) int64 {
	var n int64
	for _, f := range set {
		n += bytesLeft(f, dir)
	}
	return n
}

// FreeBytes is the free space of the filesystem dir will be on (its nearest existing ancestor's), and whether it could be
// read.
func FreeBytes(dir string) (int64, bool) { return freeDiskBytes(nearestDir(dir)) }

// SetBytes is the total size of a set of files.
func SetBytes(set []File) int64 {
	var n int64
	for _, f := range set {
		n += f.Size
	}
	return n
}

// DownloadSet fetches every file of a set into dir through Download (each resumable and digest-checked) and returns the
// first file's path: for a split GGUF, the first shard, the name the model loads by. Progress is over the whole set. An
// interrupted set keeps its verified shards and resumes on the next run; until every shard is there, the loader refuses
// the model and names the missing shard (decoder.GGUFShards).
func DownloadSet(ctx context.Context, repo string, set []File, dir string, progress func(done, total int64)) (string, error) {
	if len(set) == 0 {
		return "", fmt.Errorf("%s: nothing to download", repo)
	}
	if err := checkDiskSpace(repo, NeedBytes(set, dir), dir); err != nil {
		return "", err
	}
	total := SetBytes(set)
	var done int64
	var first string
	for i, f := range set {
		base := done
		path, err := Download(ctx, repo, f, dir, func(d, _ int64) {
			if progress != nil {
				progress(base+d, total)
			}
		})
		if err != nil {
			if len(set) == 1 {
				return "", err
			}
			return "", fmt.Errorf("%s shard %d of %d: %w (re-run to resume; the shards already verified are kept)", repo, i+1, len(set), err)
		}
		if i == 0 {
			first = path
		}
		done += f.Size
	}
	return first, nil
}

// Listed is one row of a repo's GGUF listing: a single file, or a split set shown as its first shard with the set's
// total size and its shard count.
type Listed struct {
	File
	Shards int // 0 for a single file
}

// Collapse folds each split set in files into one Listed row (first shard's path, the set's total size), keeping single
// files as they are, in the listing's order.
func Collapse(files []File) []Listed {
	var out []Listed
	seen := map[string]bool{}
	for _, f := range files {
		if !multiPart.MatchString(f.Path) {
			out = append(out, Listed{File: f})
			continue
		}
		group := shardGroup(f, files)
		if seen[group[0].Path] {
			continue
		}
		seen[group[0].Path] = true
		out = append(out, Listed{Path: group[0].Path, Size: SetBytes(group), SHA256: group[0].SHA256, Shards: len(group)})
	}
	return out
}

// quantMatchKey is the part of a filename a quant selector is matched against: the extension gone,
// and, for a split file, the "-NNNNN-of-NNNNN" shard suffix gone too, so
// "model-Q4_K_M-00001-of-00003.gguf" matches ":q4_k_m" the same as a single-file "model-Q4_K_M.gguf".
// Without this a split checkpoint's own quant selector matches zero candidates (the name ends in a
// shard number, not a quant), and the multiPart guard in selectFile, which exists to name a split file
// instead of fetching one shard, is unreachable.
func quantMatchKey(path string) string {
	key := strings.ToLower(path)
	if multiPart.MatchString(key) {
		return multiPart.ReplaceAllString(key, "")
	}
	return strings.TrimSuffix(key, ".gguf")
}

// shardSuffix captures a split GGUF's shard index and total, and everything before it.
var shardSuffix = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})\.gguf$`)

// oneSplit reports whether cands are exactly the shards of a single split checkpoint (same
// name and shard count for every one), the case worth a dedicated error over "ambiguous".
func oneSplit(cands []File) ([]File, bool) {
	prefix, total := "", ""
	for i, f := range cands {
		m := shardSuffix.FindStringSubmatch(strings.ToLower(f.Path))
		if m == nil {
			return nil, false
		}
		if i == 0 {
			prefix, total = m[1], m[3]
		} else if m[1] != prefix || m[3] != total {
			return nil, false
		}
	}
	return cands, true
}

// shardGroup returns every shard of f's split (same name and shard count), sorted by path —
// f itself may be the only candidate Select saw if the caller asked by exact quant, but the
// error should still name every file the user needs to fetch.
func shardGroup(f File, files []File) []File {
	m := shardSuffix.FindStringSubmatch(strings.ToLower(f.Path))
	if m == nil {
		return []File{f}
	}
	prefix, total := m[1], m[3]
	var group []File
	for _, g := range files {
		gm := shardSuffix.FindStringSubmatch(strings.ToLower(g.Path))
		if gm != nil && gm[1] == prefix && gm[3] == total {
			group = append(group, g)
		}
	}
	slices.SortFunc(group, func(a, b File) int { return cmp.Compare(a.Path, b.Path) })
	return group
}

// singleFileQuant extracts the quant token from a non-split filename ("model-Q4_K_M.gguf" →
// "q4_k_m"), the same convention Select's own suffix match relies on.
func singleFileQuant(path string) (string, bool) {
	if multiPart.MatchString(path) {
		return "", false
	}
	base := strings.TrimSuffix(strings.ToLower(path), ".gguf")
	i := strings.LastIndex(base, "-")
	if i < 0 {
		return "", false
	}
	return base[i+1:], true
}

// nearestSingleFileQuant finds a non-split alternative to a quant that only exists split, so
// the refusal offers a file that can actually be pulled today rather than only naming what
// cannot. "Nearest" is the single-file quant sharing the longest prefix with the one asked
// for (q4_k_m vs q4_k_s share "q4_k_"), which is meaningful because goinfer's own quant names
// are structured coarse-to-fine (bits, then scheme, then block size) — a shared prefix is a
// shared family, not a coincidence of spelling. Ties broken alphabetically for determinism.
func nearestSingleFileQuant(files []File, want string) (File, bool) {
	want = strings.ToLower(want)
	var best File
	bestScore := -1
	for _, f := range files {
		q, ok := singleFileQuant(f.Path)
		if !ok {
			continue
		}
		score := commonPrefixLen(q, want)
		if score > bestScore || (score == bestScore && f.Path < best.Path) {
			best, bestScore = f, score
		}
	}
	return best, bestScore >= 0
}

func commonPrefixLen(a, b string) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

// shardedError is Select's refusal for a quant that exists only as a split checkpoint: it
// names every shard (so the user knows the true size and file count before scripting a
// workaround) and, when one exists, a single-file quant that would work today.
func shardedError(f File, files []File, ref Ref) error {
	var b strings.Builder
	fmt.Fprintf(&b, "%s is one shard of a split GGUF, not one file; pull fetches the whole set (SelectSet).\n", f.Path)
	b.WriteString("shards:\n")
	for _, g := range shardGroup(f, files) {
		fmt.Fprintf(&b, "  %-52s %s\n", g.Path, humanBytes(g.Size))
	}
	if alt, ok := nearestSingleFileQuant(files, ref.Quant); ok {
		fmt.Fprintf(&b, "nearest single-file quant: %s (%s)\n", alt.Path, humanBytes(alt.Size))
	}
	return fmt.Errorf("%s", b.String())
}

// pinFile refuses a file whose upstream digest no longer matches what this build pinned, and otherwise returns f with
// the pin as its digest, so Download verifies the bytes against the pin even when the listing declares no sha256.
// Fails BEFORE the download, not after: the pin exists precisely because `resolve/main` can
// move, and verifying only against the API-declared digest would cheerfully confirm the new
// file's own hash and report success.
func pinFile(f File, ref Ref) (File, error) {
	if ref.Pin == "" || f.SHA256 == ref.Pin {
		return f, nil
	}
	if f.SHA256 == "" {
		f.SHA256 = ref.Pin
		return f, nil
	}
	return File{}, fmt.Errorf("%s in %s no longer matches the digest goinfer pinned for it:\n  pinned   %s\n  upstream %s\nthe file was re-uploaded; pull it explicitly by name if you still want it", f.Path, ref.Repo, ref.Pin, f.SHA256)
}

func render(files []File) string {
	var b strings.Builder
	b.WriteString("available:\n")
	for _, f := range files {
		b.WriteString(fmt.Sprintf("  %-52s %s\n", f.Path, humanBytes(f.Size)))
	}
	return b.String()
}

// CacheRoot is the directory every pulled model lands under: <user cache>/goinfer/models. The serve
// web UI confines its load route to it, so CacheDir must stay a subdirectory of this.
func CacheRoot() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "goinfer", "models"), nil
}

// CacheHelp is the sentence --help prints about where `pull` puts models and what moves it.
// It names the directory this process would actually use, because
// "the user cache dir" is a different place on each OS; the variable is named for Linux, where
// XDG_CACHE_HOME is what os.UserCacheDir reads.
func CacheHelp() string {
	root, err := CacheRoot()
	if err != nil {
		return "Pulled models are cached under <user cache dir>/goinfer/models, but this system reports no user cache dir (" + err.Error() + "): set HOME or XDG_CACHE_HOME. `pull -o <dir>` writes elsewhere."
	}
	return "Pulled models are cached under " + root + " (the OS user cache dir + goinfer/models; XDG_CACHE_HOME moves it on Linux, ~/Library/Caches on macOS, %LocalAppData% on Windows). `pull -o <dir>` writes elsewhere."
}

// CacheDir is where pulled models land: <user cache>/goinfer/models/<owner>/<repo>.
func CacheDir(repo string) (string, error) {
	root, err := CacheRoot()
	if err != nil {
		return "", err
	}
	return filepath.Join(root, filepath.FromSlash(repo)), nil
}

// Head returns up to the first n bytes of f in repo (fewer when f is shorter), so a caller can read a GGUF's header before
// deciding to fetch the rest. It asks for a byte range and stops reading at n when a server ignores the Range. The bytes
// are not verified: the digest covers the whole file.
func Head(ctx context.Context, repo string, f File, n int64) ([]byte, error) {
	if !safeRepoPath(f.Path) {
		return nil, fmt.Errorf("reading %s from %s: unsafe path", f.Path, repo)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, resolveURL(repo, f.Path), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", userAgent)
	req.Header.Set("Range", fmt.Sprintf("bytes=0-%d", n-1))
	resp, err := clientFrom(ctx).Do(req)
	if err != nil {
		return nil, fmt.Errorf("reading the head of %s: %w", f.Path, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusPartialContent && resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("reading the head of %s: %s", f.Path, resp.Status)
	}
	return io.ReadAll(io.LimitReader(resp.Body, n))
}

// Download streams f from repo into dir, verifying the sha256 HF declared for it, and returns the
// final path.
//
// The digest is VERIFIED, not merely printed: HF hands it over before the transfer (the tree API's LFS
// oid is the file's sha256).
//
// Writes to a .part file and renames only after the digest matches, so an interrupted or corrupted
// pull can never leave something at the final path that later looks loadable.
func Download(ctx context.Context, repo string, f File, dir string, progress func(done, total int64)) (string, error) {
	if !safeRepoPath(f.Path) {
		return "", fmt.Errorf("downloading from %s: unsafe path %q", repo, f.Path)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	final := filepath.Join(dir, filepath.Base(f.Path))

	// Already present and intact ⇒ nothing to do.
	if path, ok := cachedIntact(dir, f); ok {
		return path, nil
	}

	// Resume from a previous interrupted attempt when one is on disk: these files are multi-gigabyte,
	// and losing 4 GB to a dropped connection is the difference between an annoyance and an unusable
	// command on a flaky link.
	part := final + ".part"
	var resumeFrom int64
	h := sha256.New()
	if st, err := os.Stat(part); err == nil && st.Size() > 0 && (f.Size <= 0 || st.Size() < f.Size) {
		// The running digest has to cover the bytes already on disk, so re-read them through the hash. That
		// is a local read, trivial beside re-fetching, and it keeps the end-to-end sha256 check covering the
		// whole file rather than only the tail.
		if n, err := hashPrefix(h, part); err == nil {
			resumeFrom = n
		} else {
			h.Reset()
		}
	}

	resp, err := getRange(ctx, resolveURL(repo, f.Path), resumeFrom)
	if err != nil {
		return "", fmt.Errorf("downloading %s: %w", f.Path, err)
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusPartialContent:
		// Server honoured the Range: append.
	case http.StatusOK:
		// Server ignored the Range (or we asked for none): this body is the WHOLE file, so any
		// partial on disk is now meaningless. Reset both the offset and the digest — appending
		// here would silently produce a corrupt file that fails the checksum with no clue why.
		resumeFrom = 0
		h.Reset()
	case http.StatusRequestedRangeNotSatisfiable:
		// resumeFrom is at or past EOF: the .part file already covers everything the server has. The common
		// cause is f.Size <= 0 (a non-LFS file with no declared size), where the resume guard above admits ANY
		// existing .part, so a prior run that fetched every byte but was interrupted before the digest check
		// re-requests a Range starting exactly at EOF and gets 416, not 206/200. h already covers the whole.
		// part (hashPrefix, above); verify it directly instead of copying a body a 416 response does not have.
		if f.Size > 0 && resumeFrom != f.Size {
			// The server has no byte at resumeFrom, short of the declared size, so this .part can never resume from it: kept,
			// every retry would send the same Range and get the same 416.
			os.Remove(part)
			return "", fmt.Errorf("downloading %s: the server refused a resume at %s of the declared %d bytes; the partial download was removed, re-run to fetch from the start", f.Path, humanBytes(resumeFrom), f.Size)
		}
		if f.SHA256 != "" {
			if got := hex.EncodeToString(h.Sum(nil)); got != f.SHA256 {
				os.Remove(part)
				return "", fmt.Errorf("checksum mismatch for %s:\n  want %s (declared by HuggingFace)\n  got  %s\nthe local partial download was already complete but corrupt; removed, re-run to refetch", f.Path, f.SHA256, got)
			}
		}
		if err := os.Rename(part, final); err != nil {
			return "", err
		}
		recordVerifiedDigest(final, f.SHA256)
		return final, nil
	default:
		return "", fmt.Errorf("downloading %s: HuggingFace returned %s", f.Path, resp.Status)
	}

	flags := os.O_CREATE | os.O_WRONLY
	if resumeFrom > 0 {
		flags |= os.O_APPEND
	} else {
		flags |= os.O_TRUNC
	}
	out, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return "", err
	}
	total := f.Size
	if total <= 0 {
		total = resumeFrom + resp.ContentLength
	}
	pw := &progressWriter{w: io.MultiWriter(out, h), done: resumeFrom, total: total, report: progress, last: time.Now()}
	var body io.Reader = resp.Body
	if f.Size > 0 {
		// One byte past the declared size is enough to detect a body that would overrun it.
		body = io.LimitReader(resp.Body, f.Size-resumeFrom+1)
	}
	_, copyErr := io.Copy(pw, body)
	closeErr := out.Close()
	if f.Size > 0 && pw.done > f.Size {
		os.Remove(part)
		return "", fmt.Errorf("downloading %s: the server sent more than the declared %d bytes; nothing was written", f.Path, f.Size)
	}
	if copyErr != nil {
		// Deliberately NOT removed: the bytes already fetched are the whole point of resume.
		// A digest mismatch below still deletes, because that partial is known-bad.
		return "", fmt.Errorf("downloading %s (%s fetched; re-run to resume): %w", f.Path, humanBytes(pw.done), copyErr)
	}
	if closeErr != nil {
		return "", closeErr
	}
	if f.Size > 0 && pw.done < f.Size {
		// A clean EOF short of the declared size: kept, like a dropped connection, so a re-run resumes it.
		return "", fmt.Errorf("downloading %s: the body ended at %s of the declared %d bytes (re-run to resume)", f.Path, humanBytes(pw.done), f.Size)
	}
	if f.SHA256 != "" {
		if got := hex.EncodeToString(h.Sum(nil)); got != f.SHA256 {
			os.Remove(part)
			return "", fmt.Errorf("checksum mismatch for %s:\n  want %s (declared by HuggingFace)\n  got  %s\nthe download was corrupted or the file changed upstream; nothing was written", f.Path, f.SHA256, got)
		}
	}
	if err := os.Rename(part, final); err != nil {
		return "", err
	}
	recordVerifiedDigest(final, f.SHA256)
	return final, nil
}

// recordVerifiedDigest writes path's digest sidecar from a digest Download has JUST verified against
// the streamed bytes, so the first Resolve after a pull (cachedIntact) does not read the whole file
// again to arrive at it. A no-op when no digest was declared (sum == ""), so nothing unverified is ever
// recorded. Best-effort like cachedFileSHA256's own write: a failure only costs the next call a re-hash.
func recordVerifiedDigest(path, sum string) {
	if sum == "" {
		return
	}
	st, err := os.Stat(path)
	if err != nil {
		return
	}
	writeDigestSidecar(path, st, sum)
}

func writeDigestSidecar(path string, st os.FileInfo, sum string) {
	if b, err := json.Marshal(digestSidecar{Size: st.Size(), ModTime: st.ModTime().UnixNano(), SHA256: sum}); err == nil {
		_ = os.WriteFile(sidecarPath(path), b, 0o644)
	}
}

// hashPrefix feeds path's current contents into h and returns how many bytes it covered.
func hashPrefix(h io.Writer, path string) (int64, error) {
	fh, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer fh.Close()
	return io.Copy(h, fh)
}

// cachedIntact reports whether dir already holds f, verified: it re-checks the digest rather than
// trusting the filename, so a truncated earlier attempt is re-fetched instead of silently served.
// Shared by Download's own cache check and Resolve's offline-capable early return, so the two never
// verify a "cache hit" differently.
func cachedIntact(dir string, f File) (string, bool) {
	final := filepath.Join(dir, filepath.Base(f.Path))
	st, err := os.Stat(final)
	if err != nil || st.Size() != f.Size {
		return "", false
	}
	if f.SHA256 == "" {
		return final, true
	}
	if sum, err := cachedFileSHA256(final); err == nil && sum == f.SHA256 {
		return final, true
	}
	return "", false
}

func fileSHA256(path string) (string, error) {
	fh, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer fh.Close()
	h := sha256.New()
	if _, err := io.Copy(h, fh); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// digestSidecar records path's SHA-256 alongside the (size, mtime) it was computed against: a
// sidecar cache for the hash, as the .giw is for the transcode.
type digestSidecar struct {
	Size    int64  `json:"size"`
	ModTime int64  `json:"mod_time_unix_nano"`
	SHA256  string `json:"sha256"`
}

// sidecarPath is path's digest cache file — a dotfile so it doesn't clutter a directory listing
// or get mistaken for a second checkpoint.
func sidecarPath(path string) string {
	return filepath.Join(filepath.Dir(path), "."+filepath.Base(path)+".sha256")
}

// cachedFileSHA256 is fileSHA256 behind a sidecar cache keyed on (size, mtime), so cachedIntact does
// not re-hash the WHOLE checkpoint on every serve start (Resolve's offline check, Download's own cache
// check). A hit means the file's size and mtime are exactly what they were when the SHA-256 was
// computed: the staleness signal make and rsync use, one stat against a full read of a multi-GB file.
// A mismatch, or a missing or corrupt sidecar, falls through to the real hash and rewrites the sidecar;
// a sidecar write failure is not fatal and only means the NEXT call re-hashes too.
func cachedFileSHA256(path string) (string, error) {
	st, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	sp := sidecarPath(path)
	if b, err := os.ReadFile(sp); err == nil {
		var sc digestSidecar
		if json.Unmarshal(b, &sc) == nil && sc.Size == st.Size() && sc.ModTime == st.ModTime().UnixNano() && sc.SHA256 != "" {
			return sc.SHA256, nil
		}
	}
	sum, err := hashFile(path)
	if err != nil {
		return "", err
	}
	writeDigestSidecar(path, st, sum) // best-effort: a failed write just costs the next call a re-hash
	return sum, nil
}

// hashFile is fileSHA256 behind a variable so a test can count full-file reads.
var hashFile = fileSHA256

// progressWriter reports throughput on a TIME ticker rather than every N bytes, so the line updates
// about once a second whatever the transfer rate: a multi-GB pull runs for minutes, and a stalled
// transfer must be distinguishable from a quiet one.
type progressWriter struct {
	w      io.Writer
	done   int64
	total  int64
	report func(done, total int64)
	last   time.Time
}

func (p *progressWriter) Write(b []byte) (int, error) {
	n, err := p.w.Write(b)
	p.done += int64(n)
	if p.report != nil && time.Since(p.last) >= time.Second {
		p.last = time.Now()
		p.report(p.done, p.total)
	}
	return n, err
}

func humanBytes(n int64) string {
	const u = 1024
	if n < u {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(u), 0
	for m := n / u; m >= u; m /= u {
		div *= u
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}

// HumanBytes is humanBytes for callers rendering their own progress line.
func HumanBytes(n int64) string { return humanBytes(n) }
