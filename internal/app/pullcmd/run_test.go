package pullcmd

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"

	"github.com/townsendmerino/goinfer/pull"
)

// hubFile is one file the fake hub serves: its bytes, and the sha256 its tree listing declares ("" for none, as HF lists a
// small non-LFS file).
type hubFile struct {
	body   []byte
	sha256 string
}

// hub is a local stand-in for HuggingFace: per repo, its gating and its files. It records every path asked of it.
type hub struct {
	gated map[string]string // repo -> "manual" for a gated one
	repos map[string]map[string]hubFile

	mu   sync.Mutex
	asks []string
}

func (h *hub) asked(prefix string) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, a := range h.asks {
		if strings.HasPrefix(a, prefix) {
			return true
		}
	}
	return false
}

func (h *hub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.mu.Lock()
	h.asks = append(h.asks, r.URL.Path)
	h.mu.Unlock()
	if rest, ok := strings.CutPrefix(r.URL.Path, "/api/models/"); ok {
		repo, tree := strings.CutSuffix(rest, "/tree/main")
		files, known := h.repos[repo]
		if !known {
			http.NotFound(w, r)
			return
		}
		if !tree {
			gated := any(false)
			if g := h.gated[repo]; g != "" {
				gated = g
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"gated": gated, "private": false})
			return
		}
		var entries []map[string]any
		for path, f := range files {
			e := map[string]any{"type": "file", "path": path, "size": len(f.body)}
			if f.sha256 != "" {
				e["lfs"] = map[string]string{"oid": f.sha256}
			}
			entries = append(entries, e)
		}
		_ = json.NewEncoder(w).Encode(entries)
		return
	}
	for repo, files := range h.repos {
		if path, ok := strings.CutPrefix(r.URL.Path, "/"+repo+"/resolve/main/"); ok {
			if f, ok := files[path]; ok {
				_, _ = w.Write(f.body)
				return
			}
		}
	}
	http.NotFound(w, r)
}

// toHub sends every request to huggingface.co to h and fails the test on any other host, so nothing here reaches the network.
type toHub struct {
	t    *testing.T
	base string
}

func (rt toHub) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Host != "huggingface.co" {
		rt.t.Errorf("a request to %s, outside the test hub", r.URL)
		return nil, errors.New("outside the test hub")
	}
	r2 := r.Clone(r.Context())
	r2.URL.Scheme, r2.URL.Host, r2.Host = "http", rt.base, ""
	return http.DefaultTransport.RoundTrip(r2)
}

// withHub serves h for the test's HTTP via pull.WithHTTPClient and gives the user cache dir a temp home, which it
// returns alongside a Run wrapper bound to h, with no HuggingFace token in the environment.
func withHub(t *testing.T, h *hub) (home string, runHub func([]string) int) {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	ctx := pull.WithHTTPClient(context.Background(), &http.Client{
		Transport: toHub{t: t, base: strings.TrimPrefix(srv.URL, "http://")},
	})
	runHub = func(args []string) int { return runWithContext(ctx, args) }
	home = t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, ".cache"))
	t.Setenv("LocalAppData", filepath.Join(home, "AppData", "Local"))
	for _, token := range []string{"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} {
		t.Setenv(token, "") // registers the restore
		os.Unsetenv(token)
	}
	return home, runHub
}

// run calls f with stdout and stderr captured, and returns its exit code and what each stream got.
func run(t *testing.T, f func([]string) int, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	dir := t.TempDir()
	out, err := os.Create(filepath.Join(dir, "stdout"))
	if err != nil {
		t.Fatal(err)
	}
	errf, err := os.Create(filepath.Join(dir, "stderr"))
	if err != nil {
		t.Fatal(err)
	}
	prevOut, prevErr := os.Stdout, os.Stderr
	os.Stdout, os.Stderr = out, errf
	func() {
		defer func() { os.Stdout, os.Stderr = prevOut, prevErr }()
		code = f(args)
	}()
	out.Close()
	errf.Close()
	o, _ := os.ReadFile(out.Name())
	e, _ := os.ReadFile(errf.Name())
	return code, string(o), string(e)
}

func digest(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// A repo with two quants and a README: the bare ref lists the two .gguf files, with how to fetch one, and exits 0.
func TestRun_listsARepo(t *testing.T) {
	q4, q8 := []byte("q4 weights"), []byte("q8 weights, longer")
	_, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": {
		"m-Q4_K_M.gguf": {q4, digest(q4)}, "m-Q8_0.gguf": {q8, digest(q8)}, "README.md": {[]byte("hi"), ""},
	}}})
	code, stdout, _ := run(t, runHub, "o/r")
	if code != 0 || !strings.Contains(stdout, "o/r — 2 GGUF file(s):") || !strings.Contains(stdout, "m-Q4_K_M.gguf") ||
		!strings.Contains(stdout, "m-Q8_0.gguf") || strings.Contains(stdout, "README") || !strings.Contains(stdout, "fetch one with:") {
		t.Errorf("exit %d, stdout:\n%s", code, stdout)
	}
}

// A quant selector fetches that file into -o, verified against the declared sha256: the bytes land under the file's name, no
// .part is left, and the summary says it was verified and how to run it.
func TestRun_fetchesAndVerifiesAQuant(t *testing.T) {
	q4 := []byte("q4 weights")
	_, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": {"m-Q4_K_M.gguf": {q4, digest(q4)}, "m-Q8_0.gguf": {[]byte("q8"), digest([]byte("q8"))}}}})
	dir := t.TempDir()
	code, stdout, stderr := run(t, runHub, "o/r:q4_k_m", "-o", dir)
	got, err := os.ReadFile(filepath.Join(dir, "m-Q4_K_M.gguf"))
	if code != 0 || err != nil || string(got) != string(q4) {
		t.Fatalf("exit %d, file %q (%v); stderr:\n%s", code, got, err, stderr)
	}
	if _, err := os.Stat(filepath.Join(dir, "m-Q4_K_M.gguf.part")); err == nil {
		t.Error("the .part file was left behind")
	}
	if _, err := os.Stat(filepath.Join(dir, "m-Q8_0.gguf")); err == nil {
		t.Error("the other quant was fetched too")
	}
	if !strings.Contains(stdout, "sha256 verified") || !strings.Contains(stdout, "--model "+filepath.Join(dir, "m-Q4_K_M.gguf")) {
		t.Errorf("stdout:\n%s", stdout)
	}
}

// A file whose bytes do not match the declared sha256 is refused, exit 1, and nothing is kept: no file, no .part.
func TestRun_refusesADigestMismatch(t *testing.T) {
	_, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": {"m-Q4_K_M.gguf": {[]byte("served"), digest([]byte("declared"))}}}})
	dir := t.TempDir()
	code, _, stderr := run(t, runHub, "o/r:q4_k_m", "-o", dir)
	if code != 1 || !strings.Contains(stderr, "checksum mismatch") {
		t.Fatalf("exit %d, stderr:\n%s", code, stderr)
	}
	for _, name := range []string{"m-Q4_K_M.gguf", "m-Q4_K_M.gguf.part"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err == nil {
			t.Errorf("%s was kept after the mismatch", name)
		}
	}
}

// A file HuggingFace declares no sha256 for is fetched, and the summary says it was NOT verified rather than implying it was.
func TestRun_saysWhenNothingWasVerified(t *testing.T) {
	_, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": {"m-Q4_K_M.gguf": {[]byte("small"), ""}}}})
	code, stdout, _ := run(t, runHub, "o/r:q4_k_m", "-o", t.TempDir())
	if code != 0 || !strings.Contains(stdout, "NOT verified") || strings.Contains(stdout, "sha256 verified") {
		t.Errorf("exit %d, stdout:\n%s", code, stdout)
	}
}

// A gated repo fails at once, exit 1, naming the gate, before the listing or any byte is asked for.
func TestRun_gatedRepoFailsBeforeAnyTransfer(t *testing.T) {
	h := &hub{gated: map[string]string{"o/r": "manual"}, repos: map[string]map[string]hubFile{"o/r": {"m-Q4_K_M.gguf": {[]byte("w"), digest([]byte("w"))}}}}
	_, runHub := withHub(t, h)
	code, _, stderr := run(t, runHub, "o/r:q4_k_m", "-o", t.TempDir())
	if code != 1 || !strings.Contains(stderr, "gated (manual)") {
		t.Errorf("exit %d, stderr:\n%s", code, stderr)
	}
	if h.asked("/api/models/o/r/tree") || h.asked("/o/r/resolve/") {
		t.Errorf("a gated repo was listed or fetched: %v", h.asks)
	}
}

// -embed takes one GGUF file, so a split quant is refused before any shard is fetched. PATH is emptied so that, were the
// refusal missing, -embed would stop at finding no go toolchain rather than run the embed build.
func TestRun_embedRefusesASplitSetBeforeFetching(t *testing.T) {
	s1, s2 := []byte("shard one"), []byte("shard two")
	h := &hub{repos: map[string]map[string]hubFile{"o/r": {
		"Q8_0/m-Q8_0-00001-of-00002.gguf": {s1, digest(s1)}, "Q8_0/m-Q8_0-00002-of-00002.gguf": {s2, digest(s2)},
	}}}
	_, runHub := withHub(t, h)
	t.Setenv("PATH", t.TempDir())
	code, _, stderr := run(t, runHub, "o/r:q8_0", "-embed", "-o", t.TempDir())
	if code != 1 || !strings.Contains(stderr, "split set") {
		t.Errorf("exit %d, stderr:\n%s", code, stderr)
	}
	if h.asked("/o/r/resolve/") {
		t.Errorf("a shard was fetched: %v", h.asks)
	}
}

// Malformed command lines exit 2 before any request: no ref, an os/arch target without -embed, and a ref that is neither
// owner/repo nor a known model name (which also lists the known names).
func TestRun_commandLineErrorsExit2WithoutARequest(t *testing.T) {
	h := &hub{repos: map[string]map[string]hubFile{}}
	_, runHub := withHub(t, h)
	for _, c := range []struct {
		args []string
		want string
	}{
		{nil, "pull <owner/repo>"},
		{[]string{"o/r:q4_k_m", "linux/amd64"}, "only meaningful with -embed"},
		{[]string{"no-such-model-name"}, "known model names"},
	} {
		code, _, stderr := run(t, runHub, c.args...)
		if code != 2 || !strings.Contains(stderr, c.want) {
			t.Errorf("Run(%q): exit %d, stderr:\n%s", c.args, code, stderr)
		}
	}
	if len(h.asks) != 0 {
		t.Errorf("a malformed command line reached the hub: %v", h.asks)
	}
	_, _, stderr := run(t, runHub, "no-such-model-name")
	names := pull.RecommendedNames()
	if len(names) == 0 {
		t.Fatal("no known model names to list")
	}
	for _, name := range names {
		if !strings.Contains(stderr, "\n  "+name+"\n") {
			t.Errorf("the unknown-name error does not list %q\nstderr:\n%s", name, stderr)
		}
	}
}

// A pull with no -o lands in the user cache under the home it is given, prints the --model path to run it, and the cache command
// then lists that path, complete.
func TestRun_pullLandsInTheCacheThatCacheLists(t *testing.T) {
	q4 := []byte("q4 weights")
	home, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": {"m-Q4_K_M.gguf": {q4, digest(q4)}}}})
	if code, stdout, _ := run(t, runCacheV17); code != 0 || !strings.Contains(stdout, "holds no models") {
		t.Fatalf("an empty cache: exit %d, stdout:\n%s", code, stdout)
	}
	code, stdout, stderr := run(t, runHub, "o/r:q4_k_m")
	if code != 0 {
		t.Fatalf("pull: exit %d, stderr:\n%s", code, stderr)
	}
	_, after, ok := strings.Cut(stdout, "--model ")
	path := strings.TrimSpace(after)
	if !ok || !strings.HasPrefix(path, home) || filepath.Base(path) != "m-Q4_K_M.gguf" {
		t.Fatalf("the pull's --model path %q (found %v) is not the file under the temp home %s\nstdout:\n%s", path, ok, home, stdout)
	}
	if got, err := os.ReadFile(path); err != nil || string(got) != string(q4) {
		t.Fatalf("the cached file: %q (%v)", got, err)
	}
	code, stdout, _ = run(t, runCacheV17)
	if code != 0 || !strings.Contains(stdout, "o/r") || !strings.Contains(stdout, path) || strings.Contains(stdout, "INCOMPLETE") ||
		!strings.Contains(stdout, "1 model(s)") {
		t.Errorf("cache after the pull: exit %d, stdout:\n%s", code, stdout)
	}
	if code, _, stderr := run(t, runCacheV17, "extra"); code != 2 || !strings.Contains(stderr, "takes no arguments") {
		t.Errorf("cache with an argument: exit %d, stderr:\n%s", code, stderr)
	}
}

// ckptRepo is a llama safetensors checkpoint whose weights serve weight and declare declared.
func ckptRepo(weight []byte, declared string) map[string]hubFile {
	cfg := []byte(`{"model_type":"llama","torch_dtype":"bfloat16"}`)
	tok := []byte(`{"model":{}}`)
	return map[string]hubFile{
		"config.json": {cfg, ""}, "tokenizer.json": {tok, ""}, "model.safetensors": {weight, declared}, "README.md": {[]byte("hi"), ""},
	}
}

// :safetensors fetches the repo's checkpoint as one directory: config, tokenizer and weights land at -o with their bytes, the
// weights verified, the README left out, and no staging directory left behind.
func TestRun_fetchesASafetensorsCheckpointAsOneVerifiedSet(t *testing.T) {
	weight := []byte("safetensors weights")
	_, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": ckptRepo(weight, digest(weight))}})
	dest := filepath.Join(t.TempDir(), "ckpt")
	code, stdout, stderr := run(t, runHub, "o/r:safetensors", "-o", dest)
	if code != 0 || !strings.Contains(stdout, "every weight file sha256 verified") {
		t.Fatalf("exit %d, stdout:\n%s\nstderr:\n%s", code, stdout, stderr)
	}
	for name, want := range map[string]string{"model.safetensors": string(weight), "config.json": `{"model_type":"llama","torch_dtype":"bfloat16"}`, "tokenizer.json": `{"model":{}}`} {
		if got, err := os.ReadFile(filepath.Join(dest, name)); err != nil || string(got) != want {
			t.Errorf("%s: %q (%v), want %q", name, got, err, want)
		}
	}
	if _, err := os.Stat(filepath.Join(dest, "README.md")); err == nil {
		t.Error("the README was fetched into the checkpoint")
	}
	if _, err := os.Stat(dest + ".partial"); err == nil {
		t.Error("the staging directory was left behind")
	}
}

// A checkpoint whose weights fail their sha256 publishes nothing at -o, and exits 1.
func TestRun_checkpointWithABadWeightPublishesNothing(t *testing.T) {
	_, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": ckptRepo([]byte("served"), digest([]byte("declared")))}})
	dest := filepath.Join(t.TempDir(), "ckpt")
	code, _, stderr := run(t, runHub, "o/r:safetensors", "-o", dest)
	if code != 1 || !strings.Contains(stderr, "checksum mismatch") {
		t.Errorf("exit %d, stderr:\n%s", code, stderr)
	}
	if _, err := os.Stat(dest); err == nil {
		t.Error("a checkpoint whose weights failed verification was published at -o")
	}
}

// A checkpoint of a family this build does not load is refused from its config, exit 1, before any weight byte is asked for.
func TestRun_checkpointOfAnUnknownFamilyFetchesNoWeights(t *testing.T) {
	files := ckptRepo([]byte("w"), digest([]byte("w")))
	files["config.json"] = hubFile{[]byte(`{"model_type":"nonesuch"}`), ""}
	h := &hub{repos: map[string]map[string]hubFile{"o/r": files}}
	_, runHub := withHub(t, h)
	code, _, stderr := run(t, runHub, "o/r:safetensors", "-o", filepath.Join(t.TempDir(), "ckpt"))
	if code != 1 || !strings.Contains(stderr, "nothing was downloaded") {
		t.Errorf("exit %d, stderr:\n%s", code, stderr)
	}
	if h.asked("/o/r/resolve/main/model.safetensors") {
		t.Errorf("the weights were asked for: %v", h.asks)
	}
}

// A repo with no .gguf lists its safetensors plan, with how to fetch it, and exits 0; -embed refuses a checkpoint, exit 2,
// since it bakes one GGUF file.
func TestRun_listsASafetensorsRepoAndEmbedRefusesIt(t *testing.T) {
	weight := []byte("w")
	h := &hub{repos: map[string]map[string]hubFile{"o/r": ckptRepo(weight, digest(weight))}}
	_, runHub := withHub(t, h)
	code, stdout, _ := run(t, runHub, "o/r")
	if code != 0 || !strings.Contains(stdout, "safetensors checkpoint, model_type llama") || !strings.Contains(stdout, "model.safetensors") ||
		!strings.Contains(stdout, "o/r:safetensors") {
		t.Errorf("listing: exit %d, stdout:\n%s", code, stdout)
	}
	fresh := &hub{repos: h.repos}
	_, runFresh := withHub(t, fresh)
	code, _, stderr := run(t, runFresh, "o/r:safetensors", "-embed")
	if code != 2 || !strings.Contains(stderr, "-embed bakes one GGUF file") {
		t.Errorf("-embed on a checkpoint: exit %d, stderr:\n%s", code, stderr)
	}
	if len(fresh.asks) != 1 || fresh.asks[0] != "/api/models/o/r" { // the access check, then the refusal
		t.Errorf("-embed on a checkpoint asked %v, want only the access check", fresh.asks)
	}
}

// runCacheV17 is RunCache under a build that reads .giw v17.
func runCacheV17(args []string) int { return RunCache(args, 17) }

// TestRunCache_pruneSidecars drives `cache prune-sidecars` against a temp directory: the dry run lists the stale version and
// deletes nothing, -apply deletes it and leaves the current one.
func TestRunCache_pruneSidecars(t *testing.T) {
	dir, err := filepath.EvalSymlinks(t.TempDir()) // the form the command prints paths in
	if err != nil {
		t.Fatal(err)
	}
	oldGIW := filepath.Join(dir, "m.int4.cpu.v16.giw")
	curGIW := filepath.Join(dir, "m.int4.cpu.v17.giw")
	for _, p := range []string{oldGIW, curGIW} {
		if err := os.WriteFile(p, make([]byte, 2048), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	code, stdout, _ := run(t, runCacheV17, "prune-sidecars", "-dir", dir)
	if code != 0 || !strings.Contains(stdout, oldGIW) || strings.Contains(stdout, curGIW) || !strings.Contains(stdout, "-apply") {
		t.Fatalf("dry run: exit %d, stdout:\n%s", code, stdout)
	}
	if _, err := os.Stat(oldGIW); err != nil {
		t.Fatalf("the dry run deleted %s: %v", oldGIW, err)
	}
	code, stdout, _ = run(t, runCacheV17, "prune-sidecars", "-apply", "-dir", dir)
	if code != 0 || !strings.Contains(stdout, "removed") {
		t.Fatalf("-apply: exit %d, stdout:\n%s", code, stdout)
	}
	if _, err := os.Stat(oldGIW); !os.IsNotExist(err) {
		t.Errorf("-apply left %s (stat err %v)", oldGIW, err)
	}
	if _, err := os.Stat(curGIW); err != nil {
		t.Errorf("-apply touched the current version %s: %v", curGIW, err)
	}
	if code, stdout, _ = run(t, runCacheV17, "prune-sidecars", "-dir", dir); code != 0 || !strings.Contains(stdout, "No stale") {
		t.Errorf("after -apply: exit %d, stdout:\n%s", code, stdout)
	}
}

// TestRunCache_pruneSidecarsRefusesAFileDir: -dir naming a regular file is refused up front, dry run and -apply alike.
func TestRunCache_pruneSidecarsRefusesAFileDir(t *testing.T) {
	f := filepath.Join(t.TempDir(), "m.int4.cpu.v16.giw")
	if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{"prune-sidecars", "-dir", f}, {"prune-sidecars", "-apply", "-dir", f}} {
		code, stdout, stderr := run(t, runCacheV17, args...)
		if code == 0 || !strings.Contains(stderr, "not a directory") {
			t.Errorf("%v: exit %d, stdout:\n%s\nstderr:\n%s", args, code, stdout, stderr)
		}
	}
	if _, err := os.Stat(f); err != nil {
		t.Errorf("%s removed: %v", f, err)
	}
}

// TestRunCache_pruneSidecarsMarkerFailure: a sidecar removed whose marker could not be is reported as removed, with the
// marker's failure; the companion after it is still removed, and the command exits 1.
func TestRunCache_pruneSidecarsMarkerFailure(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "m.int4.cpu.v16.giw")
	if err := os.WriteFile(p, make([]byte, 2048), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(p+".verified", "x"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p+".wscales", []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	code, stdout, _ := run(t, runCacheV17, "prune-sidecars", "-apply", "-dir", dir)
	if code != 1 || !strings.Contains(stdout, "removed v16") || !strings.Contains(stdout, "FAILED") ||
		!strings.Contains(stdout, ".verified") || !strings.Contains(stdout, "2 of 3 file(s) removed") {
		t.Errorf("-apply with an unremovable marker: exit %d, stdout:\n%s", code, stdout)
	}
	if _, err := os.Stat(p + ".wscales"); !os.IsNotExist(err) {
		t.Errorf("the companion after the failed marker was not removed (stat err %v)", err)
	}
}

// TestRunCache_pruneSidecarsReportsUnreadable: a directory under -dir that cannot be read is named on stderr, the summary
// calls the listing incomplete, and the exit is 1.
func TestRunCache_pruneSidecarsReportsUnreadable(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("directory permissions do not deny reads here")
	}
	dir := t.TempDir()
	locked := filepath.Join(dir, "locked")
	if err := os.MkdirAll(locked, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(locked, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })
	code, stdout, stderr := run(t, runCacheV17, "prune-sidecars", "-dir", dir)
	if code != 1 || !strings.Contains(stderr, "locked") || !strings.Contains(stdout, "incomplete") {
		t.Errorf("unreadable subdirectory: exit %d, stdout:\n%s\nstderr:\n%s", code, stdout, stderr)
	}
}

// TestRunCache_pruneSidecarsCompanions: the files a build writes beside a sidecar (its LoRA record, its weight-scales
// marker, its verified marker, the LoRA record's write temp, a bundle a publish moved aside) go with a stale sidecar as
// one unit: the dry run lists them and deletes nothing, -apply deletes them, and the bytes reported include them. The
// same names left after their stale sidecar is already gone are found and deleted too. A current sidecar's companions,
// a hand-named bundle's, and files that only end like a companion stay.
func TestRunCache_pruneSidecarsCompanions(t *testing.T) {
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	write := func(name string, n int) string {
		t.Helper()
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	oldGIW := write("m.int4.cpu.v16.giw", 4096)
	gone := []string{
		oldGIW,
		write("m.int4.cpu.v16.giw.verified", 1024),
		write("m.int4.cpu.v16.giw.lora.json", 1024),
		write("m.int4.cpu.v16.giw.lora.json.tmp", 1024),
		write("m.int4.cpu.v16.giw.wscales", 1024),
		write("m.int4.cpu.v16.giw.replaced-41-1700000000", 1024),
		// orphans: their v15 sidecar was removed earlier
		write("m.int4.cpu.v15.giw.lora.json", 1024),
		write("m.int4.cpu.v15.giw.wscales", 1024),
		write("m.int4.cpu.v15.giw.verified", 1024),
	}
	kept := []string{
		write("m.int4.cpu.v17.giw", 4096),
		write("m.int4.cpu.v17.giw.lora.json", 512),
		write("m.int4.cpu.v17.giw.wscales", 512),
		write("m.int4.cpu.v17.giw.verified", 512),
		write("m.int4.cpu.v17.giw.replaced-41-1700000000", 512),
		write("m.int4.cpu.v18.giw.lora.json", 512), // a newer build's
		write("bundle.giw.lora.json", 512),         // a hand-named bundle's
		write("m.int4.cpu.giw.wscales", 512),       // a legacy unversioned sidecar's
		write("adapter.lora.json", 512),            // look-alikes with no versioned sidecar name in front
		write("notes.wscales", 512),
		write("m.int4.cpu.v16.lora.json", 512),
		write("m.int4.cpu.v16.giw.lora.json.bak", 512),
		write("m.int4.cpu.v16.giw.wscales.old", 512),
		write("m.int4.cpu.v16.giw.replaced-x", 512),
		write("m.int4.cpu.v16.4242-00c0ffee.tmp.giw.verified", 512), // a transcode temp's marker
	}
	code, stdout, _ := run(t, runCacheV17, "prune-sidecars", "-dir", dir)
	if code != 0 {
		t.Fatalf("dry run: exit %d, stdout:\n%s", code, stdout)
	}
	for _, p := range gone {
		if !strings.Contains(stdout, p+"\n") && !strings.Contains(stdout, p+" ") {
			t.Errorf("dry run does not list %s; stdout:\n%s", filepath.Base(p), stdout)
		}
		if _, err := os.Stat(p); err != nil {
			t.Errorf("the dry run deleted %s: %v", filepath.Base(p), err)
		}
	}
	for _, p := range kept {
		if strings.Contains(stdout, p+"\n") || strings.Contains(stdout, p+" ") {
			t.Errorf("dry run lists %s, which stays; stdout:\n%s", filepath.Base(p), stdout)
		}
	}
	if !strings.Contains(stdout, "12.0 KiB to reclaim") {
		t.Errorf("dry run total: want 12.0 KiB to reclaim (the sidecar and its 8 companions); stdout:\n%s", stdout)
	}
	code, stdout, _ = run(t, runCacheV17, "prune-sidecars", "-apply", "-dir", dir)
	if code != 0 || !strings.Contains(stdout, "12.0 KiB reclaimed") {
		t.Errorf("-apply: exit %d, want 0 and 12.0 KiB reclaimed; stdout:\n%s", code, stdout)
	}
	for _, p := range gone {
		if _, err := os.Lstat(p); !os.IsNotExist(err) {
			t.Errorf("-apply left %s (lstat err %v)", filepath.Base(p), err)
		}
	}
	for _, p := range kept {
		if _, err := os.Stat(p); err != nil {
			t.Errorf("-apply touched %s: %v", filepath.Base(p), err)
		}
	}
	if code, stdout, _ = run(t, runCacheV17, "prune-sidecars", "-dir", dir); code != 0 || !strings.Contains(stdout, "No stale") {
		t.Errorf("after -apply: exit %d, stdout:\n%s", code, stdout)
	}
}

// TestRunCache_pruneSidecarsCountsFailuresNotLines: a failed path whose name holds a newline is one failure in the
// summary, not one per line of its error.
func TestRunCache_pruneSidecarsCountsFailuresNotLines(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "a\nb.int4.cpu.v16.giw")
	if err := os.WriteFile(p, make([]byte, 2048), 0o644); err != nil {
		t.Skipf("no newline in file names here: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(p+".verified", "x"), 0o755); err != nil {
		t.Fatal(err)
	}
	code, stdout, _ := run(t, runCacheV17, "prune-sidecars", "-apply", "-dir", dir)
	if code != 1 || !strings.Contains(stdout, "1 of 2 file(s) removed") || !strings.Contains(stdout, "; 1 failed.") {
		t.Errorf("-apply with an unremovable marker under a name with a newline: exit %d, stdout:\n%s", code, stdout)
	}
}

// TestRunCache_pruneSidecarsSidecarFailure: when a stale sidecar itself cannot be removed, its companions are not tried,
// and the summary says so: removed, failed and not tried add up to the files listed.
func TestRunCache_pruneSidecarsSidecarFailure(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("directory permissions do not deny removal here")
	}
	dir := t.TempDir()
	p := filepath.Join(dir, "m.int4.cpu.v16.giw")
	for _, f := range []string{p, p + ".wscales", p + ".lora.json"} {
		if err := os.WriteFile(f, make([]byte, 2048), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Chmod(dir, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
	code, stdout, _ := run(t, runCacheV17, "prune-sidecars", "-apply", "-dir", dir)
	if code != 1 || !strings.Contains(stdout, "0 of 3 file(s) removed") || !strings.Contains(stdout, "; 1 failed, 2 not tried.") {
		t.Errorf("-apply with an unremovable sidecar: exit %d, stdout:\n%s", code, stdout)
	}
}

// TestRunCache_pruneSidecarsVanishedCompanion: a companion that is gone by the time its removal comes (another prune, a
// manual delete) is not reported as removed, and the summary counts only what this run removed.
func TestRunCache_pruneSidecarsVanishedCompanion(t *testing.T) {
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, "m.int4.cpu.v16.giw")
	for _, f := range []string{p, p + ".wscales", p + ".lora.json"} {
		if err := os.WriteFile(f, make([]byte, 2048), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	removeAfterVanish := func(root string, s pull.StaleSidecar, v int) ([]string, error) {
		if err := os.Remove(p + ".lora.json"); err != nil {
			t.Fatal(err)
		}
		return pull.RemoveStaleSidecar(root, s, v)
	}
	code, stdout, _ := run(t, func(args []string) int { return runPruneSidecars(args, 17, removeAfterVanish) }, "-apply", "-dir", dir)
	if code != 0 || !strings.Contains(stdout, "1 stale sidecar(s) and 1 companion file(s) removed, 4.0 KiB reclaimed; 1 listed file(s) already gone.") ||
		strings.Contains(stdout, p+".lora.json") {
		t.Errorf("-apply with a companion gone before its removal: exit %d, stdout:\n%s", code, stdout)
	}
}

// TestRunCache_pruneSidecarsRefusedOrphans: an entry whose sidecar is already gone, refused as a whole, is one failure,
// and every companion listed under it is not tried.
func TestRunCache_pruneSidecarsRefusedOrphans(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "m.int4.cpu.v15.giw")
	for _, f := range []string{p + ".wscales", p + ".lora.json"} {
		if err := os.WriteFile(f, make([]byte, 2048), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	elsewhere := t.TempDir()
	refuse := func(_ string, s pull.StaleSidecar, v int) ([]string, error) {
		return pull.RemoveStaleSidecar(elsewhere, s, v) // a root the entry is not under: refused, nothing removed
	}
	code, stdout, _ := run(t, func(args []string) int { return runPruneSidecars(args, 17, refuse) }, "-apply", "-dir", dir)
	if code != 1 || !strings.Contains(stdout, "0 of 2 file(s) removed, 0 B reclaimed; 1 failed, 2 not tried.") {
		t.Errorf("-apply with a refused orphans entry: exit %d, stdout:\n%s", code, stdout)
	}
}

// TestRunCache_pruneSidecarsOrphansLine: an entry whose sidecar was already gone at listing is reported, after -apply,
// under the sidecar's name as already gone, with the companions it removed.
func TestRunCache_pruneSidecarsOrphansLine(t *testing.T) {
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, "m.int4.cpu.v15.giw")
	if err := os.WriteFile(p+".wscales", make([]byte, 2048), 0o644); err != nil {
		t.Fatal(err)
	}
	code, stdout, _ := run(t, runCacheV17, "prune-sidecars", "-apply", "-dir", dir)
	want := "removed v15           -  " + p + "  (already gone: its companion files only)\n"
	if code != 0 || !strings.Contains(stdout, want) || !strings.Contains(stdout, p+".wscales\n") ||
		!strings.Contains(stdout, "0 stale sidecar(s) and 1 companion file(s) removed, 2.0 KiB reclaimed.") {
		t.Errorf("-apply of an orphans entry: exit %d, stdout:\n%s\nwant the line %q", code, stdout, want)
	}
}

// TestRunCache_pruneSidecarsVanishedSidecar: a sidecar gone between listing and removal stops its entry (its removal
// fails), and the summary counts that one failure and its companions as not tried; a later run lists them as orphans.
func TestRunCache_pruneSidecarsVanishedSidecar(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "m.int4.cpu.v16.giw")
	for _, f := range []string{p, p + ".wscales"} {
		if err := os.WriteFile(f, make([]byte, 2048), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	vanish := func(root string, s pull.StaleSidecar, v int) ([]string, error) {
		if err := os.Remove(p); err != nil {
			t.Fatal(err)
		}
		return pull.RemoveStaleSidecar(root, s, v)
	}
	code, stdout, _ := run(t, func(args []string) int { return runPruneSidecars(args, 17, vanish) }, "-apply", "-dir", dir)
	if code != 1 || !strings.Contains(stdout, "0 of 2 file(s) removed, 0 B reclaimed; 1 failed, 1 not tried.") {
		t.Errorf("-apply with a sidecar gone before its removal: exit %d, stdout:\n%s", code, stdout)
	}
	if code, stdout, _ = run(t, runCacheV17, "prune-sidecars", "-dir", dir); code != 0 || !strings.Contains(stdout, "already gone") {
		t.Errorf("the next dry run: exit %d, want the companion listed as an orphan; stdout:\n%s", code, stdout)
	}
}

// TestRunCache_pruneSidecarsListsOrphanedTemporaries: a sidecar build's temporary file whose process has exited (an
// interrupted load) is listed with its size, in a subdirectory too and with no stale sidecar beside it; a running build's
// temporary is not. Listing removes neither, with or without -apply.
func TestRunCache_pruneSidecarsListsOrphanedTemporaries(t *testing.T) {
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	exited := exec.Command(os.Args[0], "-test.run=^$")
	if err := exited.Run(); err != nil {
		t.Fatal(err)
	}
	sub := filepath.Join(dir, "org", "repo")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	orphan := filepath.Join(sub, fmt.Sprintf("m.int4.cpu.v17.%d-0123456789abcdef.tmp.giw", exited.Process.Pid))
	live := filepath.Join(dir, fmt.Sprintf("m.int4.cpu.v17.%d-fedcba9876543210.tmp.giw", os.Getpid()))
	for _, p := range []string{orphan, live} {
		if err := os.WriteFile(p, make([]byte, 3<<20), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, args := range [][]string{{"prune-sidecars", "-dir", dir}, {"prune-sidecars", "-apply", "-dir", dir}} {
		code, stdout, _ := run(t, runCacheV17, args...)
		line := ""
		for l := range strings.SplitSeq(stdout, "\n") {
			if strings.Contains(l, orphan) {
				line = l
			}
		}
		if code != 0 || line == "" || !strings.Contains(line, pull.HumanBytes(3<<20)) {
			t.Errorf("%v: exit %d; want the orphaned temporary listed with its size (%s):\n%s", args, code, pull.HumanBytes(3<<20), stdout)
		}
		if strings.Contains(stdout, live) {
			t.Errorf("%v: a running build's temporary is listed:\n%s", args, stdout)
		}
		for _, p := range []string{orphan, live} {
			if _, err := os.Stat(p); err != nil {
				t.Errorf("%v removed %s: %v", args, p, err)
			}
		}
	}
}
