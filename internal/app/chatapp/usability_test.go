package chatapp

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/pull"
)

func TestRepl_commentsPathsMultilineAliasesAndRollback(t *testing.T) {
	var seen []string
	var sysAtGen []string
	var out bytes.Buffer
	s := &session{
		plain:  true,
		out:    &out,
		system: defaultSystem,
		think:  chat.ThinkTemplate,
		maxTok: 100,
		sp:     decoder.SamplingParams{Temperature: 0.7, TopK: 20, TopP: 0.8},
	}
	failNext := false
	s.genFn = func() string {
		if len(s.history) == 0 {
			t.Fatal("genFn called with empty history")
		}
		seen = append(seen, s.history[len(s.history)-1].content)
		sysAtGen = append(sysAtGen, s.system)
		if failNext {
			failNext = false
			return "" // simulate error / cancellation / context overflow
		}
		return "ok-" + s.history[len(s.history)-1].content
	}

	input := strings.Join([]string{
		"// Dedup returns xs without duplicates.",
		"/Users/alice/src/main.go: explain this file",
		"```go",
		"// inside fence",
		"func f() {}",
		"```",
		`"""`,
		"first fenced line",
		"/help inside triple quotes",
		`"""`,
		`line one \`,
		`line two`,
		"/top-k 7",
		"/top-p 0.55",
		"/thinking off",
		"/undo",
		"/quit",
	}, "\n") + "\n"

	quietly(t, func() { s.repl(strings.NewReader(input)) })

	wantPrompts := []string{
		"// Dedup returns xs without duplicates.",
		"/Users/alice/src/main.go: explain this file",
		"```go\n// inside fence\nfunc f() {}\n```",
		"first fenced line\n/help inside triple quotes",
		"line one \nline two",
	}
	if len(seen) != len(wantPrompts) {
		t.Fatalf("seen %d prompts %q, want %d %q", len(seen), seen, len(wantPrompts), wantPrompts)
	}
	for i, w := range wantPrompts {
		if seen[i] != w {
			t.Errorf("prompt[%d] = %q, want %q", i, seen[i], w)
		}
	}
	if s.sp.TopK != 7 || s.sp.TopP != 0.55 || s.think != chat.ThinkOff {
		t.Errorf("hyphenated aliases not applied: TopK=%d TopP=%v think=%v", s.sp.TopK, s.sp.TopP, s.think)
	}
	// 5 turns succeeded -> 10 messages, then /undo popped the last pair -> 8 messages.
	if len(s.history) != 8 {
		t.Fatalf("len(history) after /undo = %d, want 8: %+v", len(s.history), s.history)
	}

	// Failed/cancelled turn rolls back the user message instead of leaving a dangling user turn.
	failNext = true
	quietly(t, func() { s.repl(strings.NewReader("this prompt overflows\n/quit\n")) })
	if len(s.history) != 8 {
		t.Errorf("failed turn was not rolled back; len(history) = %d: %+v", len(s.history), s.history)
	}

	// /clear empties history like /reset.
	quietly(t, func() { s.command("/clear") })
	if len(s.history) != 0 {
		t.Errorf("/clear left %d messages in history", len(s.history))
	}
}

func TestMain_oneShotDropsDefaultSystemAndReadsPipedStdin(t *testing.T) {
	dir := tinyChatModel(t)
	const prompt = "The quick brown fox jumps over the lazy dog"

	// 1. -p without --system must match -p with --system "" (empty system prompt, not defaultSystem).
	code1, noSysFlag, stderr1 := runMain(t, "", "--model", dir, "--no-selftest", "-p", prompt, "--max", "6", "--temp", "0")
	code2, explicitEmptySys, stderr2 := runMain(t, "", "--model", dir, "--no-selftest", "--system", "", "-p", prompt, "--max", "6", "--temp", "0")
	if code1 != 0 || code2 != 0 {
		t.Fatalf("codes %d/%d\nstderr1:\n%s\nstderr2:\n%s", code1, code2, stderr1, stderr2)
	}
	if noSysFlag != explicitEmptySys {
		t.Errorf("-p without --system (%q) != -p with --system \"\" (%q); defaultSystem leaked into one-shot mode", noSysFlag, explicitEmptySys)
	}

	// 2. Multi-line piped stdin (with a // comment line!) runs ONE generation, not one per line.
	multi := "// comment line\n" + prompt + "\n"
	codePipe, outPipe, errPipe := runMain(t, multi, "--model", dir, "--no-selftest", "--max", "6", "--temp", "0")
	if codePipe != 0 || strings.TrimSpace(outPipe) == "" {
		t.Fatalf("piped stdin: exit %d, stdout %q\nstderr:\n%s", codePipe, outPipe, errPipe)
	}
	if n := strings.Count(errPipe, "[6 tok"); n != 1 {
		t.Errorf("piped multi-line stdin ran %d generations, want 1\nstderr:\n%s", n, errPipe)
	}
	if strings.Contains(outPipe, "unknown command") || strings.Contains(errPipe, "unknown command") {
		t.Errorf("// comment line was treated as slash command:\nstdout:%s\nstderr:%s", outPipe, errPipe)
	}

	// 3. Combining -p + piped stdin matches sending `-p + "\n\n" + stdin` directly via -p.
	codeCombined, outCombined, _ := runMain(t, "world\n", "--model", dir, "--no-selftest", "-p", "hello", "--max", "6", "--temp", "0")
	codeDirect, outDirect, _ := runMain(t, "", "--model", dir, "--no-selftest", "-p", "hello\n\nworld", "--max", "6", "--temp", "0")
	if codeCombined != 0 || codeDirect != 0 || outCombined != outDirect {
		t.Errorf("-p + stdin (%d, %q) != direct combined -p (%d, %q)", codeCombined, outCombined, codeDirect, outDirect)
	}
}

func TestMain_shortHelpOnErrorsAndHelpOnStdout(t *testing.T) {
	// Missing --model (in non-embedded builds) prints 1-line error + shortHelp (not 400-line flag dump), exits 2.
	if !hasEmbeddedModel {
		code, stdout, stderr := runMain(t, "", "-p", "hi")
		if code != 2 || stdout != "" {
			t.Fatalf("missing --model: code=%d stdout=%q", code, stdout)
		}
		if !strings.Contains(stderr, "--model is required") || !strings.Contains(stderr, "Flags for a first run:") {
			t.Errorf("missing --model stderr missing error or shortHelp:\n%s", stderr)
		}
		if strings.Contains(stderr, "All flags:") {
			t.Errorf("missing --model dumped full 400-line help instead of shortHelp:\n%s", stderr)
		}
	}

	// Unknown flag prints error + shortHelp, exits 2.
	code, stdout, stderr := runMain(t, "", "--not-a-real-flag")
	if code != 2 || stdout != "" || !strings.Contains(stderr, "Flags for a first run:") || strings.Contains(stderr, "All flags:") {
		t.Errorf("unknown flag: code=%d stdout=%q stderr:\n%s", code, stdout, stderr)
	}

	// Explicit -h, --help, help, and models -h exit 0 on stdout with empty stderr.
	for _, args := range [][]string{{"-h"}, {"--help"}, {"help"}, {"models", "-h"}} {
		c, out, errOut := runMain(t, "", args...)
		if c != 0 || out == "" || errOut != "" {
			t.Errorf("%v: code=%d len(stdout)=%d stderr=%q", args, c, len(out), errOut)
		}
	}
}

func TestPlanMedia_resolvesShortNameAndRef(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, ".cache"))
	t.Setenv("LocalAppData", filepath.Join(home, "AppData", "Local"))

	c, ok := pull.Recommended("qwen3-vl-2b")
	if !ok {
		t.Fatal("qwen3-vl-2b missing in registry")
	}
	ckDir, err := pull.CacheDir(c.Repo)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(ckDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := []byte(`{"model_type":"qwen3_vl","vision_config":{"depth":2,"deepstack_visual_indexes":[0]}}`)
	pre := []byte(glmTestPre)
	if err := os.WriteFile(filepath.Join(ckDir, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ckDir, "preprocessor_config.json"), pre, 0o644); err != nil {
		t.Fatal(err)
	}
	mb, _ := json.Marshal(map[string]any{
		"repo": c.Repo,
		"files": []map[string]any{
			{"Path": "config.json", "Size": len(cfg), "SHA256": ""},
			{"Path": "preprocessor_config.json", "Size": len(pre), "SHA256": ""},
		},
	})
	if err := os.WriteFile(filepath.Join(ckDir, ".goinfer-checkpoint.json"), mb, 0o644); err != nil {
		t.Fatal(err)
	}

	for _, spec := range []string{"qwen3-vl-2b", "hf:" + c.Repo + ":safetensors"} {
		kind, err := planMedia(spec, "img.png", "", "")
		if err != nil || kind != mediaImage {
			t.Errorf("planMedia(%q): kind=%v err=%v, want mediaImage", spec, kind, err)
		}
	}
}

func TestWriteModels_scrubsBoxClassAndDanglingFamilyRef(t *testing.T) {
	var buf bytes.Buffer
	writeModels(&buf, "goinfer-chat")
	out := buf.String()
	for _, bad := range []string{"box class S:", "box class M:", "see this family's description above"} {
		if strings.Contains(out, bad) {
			t.Errorf("writeModels output still contains %q:\n%s", bad, out)
		}
	}
}

func TestServeOnlyInvocation_redirectsNewServeSubcommands(t *testing.T) {
	fs := chatFlagSet()
	for _, sub := range []string{"connect", "status", "ls", "cancel", "halt", "resume"} {
		if got := serveOnlyInvocation([]string{sub}, fs); got != sub {
			t.Errorf("serveOnlyInvocation([%q]) = %q, want %q", sub, got, sub)
		}
	}
}

type hubRoundTrip struct {
	base string
}

func (rt hubRoundTrip) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Host != "huggingface.co" {
		return nil, errors.New("outside fake hub")
	}
	r2 := r.Clone(r.Context())
	r2.URL.Scheme, r2.URL.Host, r2.Host = "http", rt.base, ""
	return http.DefaultTransport.RoundTrip(r2)
}

func TestChatLoadContext_attachesHFTokenForGatedRef(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, ".cache"))
	t.Setenv("LocalAppData", filepath.Join(home, "AppData", "Local"))
	t.Setenv("HF_TOKEN", "hf_test_secret_token")

	body := []byte("pretend-weights")
	sum := sha256.Sum256(body)
	oid := hex.EncodeToString(sum[:])

	var sawAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if auth := r.Header.Get("Authorization"); auth != "" {
			sawAuth = auth
		}
		switch r.URL.Path {
		case "/api/models/gated/repo":
			if r.Header.Get("Authorization") != "Bearer hf_test_secret_token" {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"gated": "manual", "private": false})
		case "/api/models/gated/repo/tree/main":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{"type": "file", "path": "m-q4_k_m.gguf", "size": len(body), "lfs": map[string]string{"oid": oid}},
			})
		case "/gated/repo/resolve/main/m-q4_k_m.gguf":
			_, _ = w.Write(body)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	base := pull.WithHTTPClient(context.Background(), &http.Client{
		Transport: hubRoundTrip{base: strings.TrimPrefix(srv.URL, "http://")},
	})
	spec := "hf:gated/repo:q4_k_m"
	ctx, stop, err := chatLoadContext(base, spec)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()

	path, err := pull.ResolveVerbose(ctx, spec)
	if err != nil {
		t.Fatalf("ResolveVerbose on gated repo with HF_TOKEN failed: %v", err)
	}
	if sawAuth != "Bearer hf_test_secret_token" {
		t.Errorf("Authorization header = %q, want Bearer hf_test_secret_token", sawAuth)
	}
	if got, rerr := os.ReadFile(path); rerr != nil || string(got) != string(body) {
		t.Errorf("downloaded %q (%v), want %q", got, rerr, body)
	}
}
