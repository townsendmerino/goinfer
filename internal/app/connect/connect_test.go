package connect

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

var testSettings = settings{URL: "http://127.0.0.1:8080", Key: "goinfer", Model: "coder", Window: 32768, Output: 8192}

// A JSON file keeps its other settings, in the order they were written, and gains only the agent's block.
func TestPatch_claudeCodeKeepsOtherSettings(t *testing.T) {
	old := []byte(`{"theme": "dark", "env": {"EDITOR": "vi", "ANTHROPIC_MODEL": "old"}, "permissions": {"allow": ["Bash(ls:*)"]}}`)
	out, err := harnesses["claude-code"].patch(old, testSettings)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Theme string            `json:"theme"`
		Env   map[string]string `json:"env"`
		Perm  struct {
			Allow []string `json:"allow"`
		} `json:"permissions"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("the patched file is not JSON: %v\n%s", err, out)
	}
	want := map[string]string{"EDITOR": "vi", "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080", "ANTHROPIC_AUTH_TOKEN": "goinfer", "ANTHROPIC_MODEL": "coder",
		"ANTHROPIC_DEFAULT_HAIKU_MODEL": "coder", "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "8192", "CLAUDE_CODE_ATTRIBUTION_HEADER": "0"}
	for _, slot := range claudeCodeModelSlots {
		want[slot] = "coder"
	}
	want["CLAUDE_CODE_SUBAGENT_MODEL_FORCE"] = "1"
	if got.Theme != "dark" || len(got.Perm.Allow) != 1 || len(got.Env) != len(want) {
		t.Errorf("other settings were not kept, or env has the wrong keys:\n%s", out)
	}
	for k, v := range want {
		if got.Env[k] != v {
			t.Errorf("env[%s] = %q, want %q", k, got.Env[k], v)
		}
	}
	text := string(out)
	if i, j, k := strings.Index(text, `"theme"`), strings.Index(text, `"env"`), strings.Index(text, `"permissions"`); i < 0 || i >= j || j >= k {
		t.Errorf("the top-level keys were reordered:\n%s", out)
	}
	if e, m := strings.Index(text, `"EDITOR"`), strings.Index(text, `"ANTHROPIC_MODEL"`); e >= m {
		t.Errorf("the env keys were reordered:\n%s", out)
	}
	if again, _ := harnesses["claude-code"].patch(out, testSettings); !bytes.Equal(again, out) {
		t.Errorf("patching a patched file changed it")
	}
}

// opencode: a fresh file gets the schema line and the provider with the served window; an existing provider list keeps
// its other entries; a file with comments is refused, not rewritten without them.
func TestPatch_opencode(t *testing.T) {
	out, err := harnesses["opencode"].patch(nil, testSettings)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Schema   string `json:"$schema"`
		Provider map[string]struct {
			NPM     string `json:"npm"`
			Options struct {
				BaseURL string `json:"baseURL"`
			} `json:"options"`
			Models map[string]struct {
				Limit struct{ Context, Output int } `json:"limit"`
			} `json:"models"`
		} `json:"provider"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	p := got.Provider["goinfer"]
	if got.Schema == "" || p.NPM != "@ai-sdk/openai-compatible" || p.Options.BaseURL != "http://127.0.0.1:8080/v1" || p.Models["coder"].Limit.Context != 32768 || p.Models["coder"].Limit.Output != 8192 {
		t.Errorf("a fresh opencode.json:\n%s", out)
	}
	out, err = harnesses["opencode"].patch([]byte(`{"provider": {"other": {"npm": "x"}}, "model": "other/m"}`), testSettings)
	if err != nil || !strings.Contains(string(out), `"other"`) || !strings.Contains(string(out), `"goinfer"`) || !strings.Contains(string(out), `"model": "other/m"`) {
		t.Errorf("an existing provider list was not kept (%v):\n%s", err, out)
	}
	if _, err := harnesses["opencode"].patch([]byte("{\n  // my providers\n  \"provider\": {}\n}\n"), testSettings); err == nil || !strings.Contains(err.Error(), "comments") {
		t.Errorf("a file with comments was patched or refused without saying why: %v", err)
	}
}

// Codex's TOML is patched as text: the top-level keys are set above the first table, an existing goinfer provider table
// is replaced, every other line stays, and a form the patcher cannot see as one block is refused.
func TestPatch_codexTOML(t *testing.T) {
	patch := harnesses["codex"].patch
	fresh, err := patch(nil, testSettings)
	want := "model = \"coder\"\nmodel_provider = \"goinfer\"\nmodel_context_window = 32768\nmodel_auto_compact_token_limit = 24576\n\n" +
		"[model_providers.goinfer]\nname = \"goinfer\"\nbase_url = \"http://127.0.0.1:8080/v1\"\nwire_api = \"responses\"\nenv_key = \"GOINFER_API_KEY\"\n"
	if err != nil || string(fresh) != want {
		t.Errorf("a fresh config.toml (%v):\n%s\nwant:\n%s", err, fresh, want)
	}
	old := "# my codex\nmodel = \"gpt-6\"\napproval_policy = \"on-request\"\n\n[model_providers.goinfer]\nname = \"old\"\nbase_url = \"http://old/v1\"\n\n[profiles.fast]\nmodel = \"small\"\n\n[mcp_servers.docs]\ncommand = \"docs-mcp\"\n"
	out, err := patch([]byte(old), testSettings)
	if err != nil {
		t.Fatal(err)
	}
	got := string(out)
	for _, keep := range []string{"# my codex\n", "approval_policy = \"on-request\"\n", "[profiles.fast]\nmodel = \"small\"\n", "[mcp_servers.docs]\ncommand = \"docs-mcp\"\n"} {
		if !strings.Contains(got, keep) {
			t.Errorf("a line the patch had no business with is gone: %q\n%s", keep, got)
		}
	}
	for _, gone := range []string{"gpt-6", "http://old/v1", "name = \"old\""} {
		if strings.Contains(got, gone) {
			t.Errorf("%q survived the patch:\n%s", gone, got)
		}
	}
	if strings.Count(got, "[model_providers.goinfer]") != 1 || strings.Index(got, "model_provider = \"goinfer\"") > strings.Index(got, "[model_providers.goinfer]") ||
		!strings.Contains(got, "[model_providers.goinfer]\nname = \"goinfer\"\nbase_url = \"http://127.0.0.1:8080/v1\"\nwire_api = \"responses\"\nenv_key = \"GOINFER_API_KEY\"\n\n[profiles.fast]") {
		t.Errorf("the provider table or the top-level keys are misplaced:\n%s", got)
	}
	if again, _ := patch(out, testSettings); !bytes.Equal(again, out) {
		t.Errorf("patching a patched file changed it:\n%s", again)
	}
	for _, bad := range []string{
		"model_providers = { goinfer = { name = \"x\" } }\n",
		"model_providers.goinfer.name = \"x\"\n",
		"[model_providers]\ngoinfer = { name = \"x\" }\n",
	} {
		if _, err := patch([]byte(bad), testSettings); err == nil {
			t.Errorf("a provider written as %q was patched; it cannot be seen as one table", bad)
		}
	}
}

// -write then -undo leaves the file byte for byte as it was, for a file that existed and for one that did not; a second
// -write keeps the first backup; -undo refuses a file changed since, unless forced.
func TestWriteThenUndoIsByteIdentical(t *testing.T) {
	isolateConnectCache(t)
	for name, h := range harnesses {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, "cfg")
			orig := []byte("{\n\t\"keep\":   [1,2,3]\n}\n")
			if name == "codex" {
				orig = []byte("#   odd   spacing\nmodel   =   \"x\"\n\n\n[profiles.a]\nmodel=\"y\"")
			}
			if err := os.WriteFile(path, orig, 0o644); err != nil {
				t.Fatal(err)
			}
			if err := write(h, path, testSettings); err != nil {
				t.Fatal(err)
			}
			second := testSettings
			second.Window = 16384
			if err := write(h, path, second); err != nil {
				t.Fatal(err)
			}
			if cur, _ := os.ReadFile(path); bytes.Equal(cur, orig) || !strings.Contains(string(cur), "16384") {
				t.Fatalf("the second write did not take:\n%s", cur)
			}
			if err := undo(path, false); err != nil {
				t.Fatal(err)
			}
			if cur, _ := os.ReadFile(path); !bytes.Equal(cur, orig) {
				t.Errorf("after -undo the file is not what it was:\n%q\nwant\n%q", cur, orig)
			}
			if left, _ := filepath.Glob(path + ".goinfer-*"); len(left) != 0 {
				t.Errorf("-undo left %v behind", left)
			}

			fresh := filepath.Join(dir, "sub", "new")
			if err := write(h, fresh, testSettings); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(fresh, []byte("edited since"), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := undo(fresh, false); err == nil || !strings.Contains(err.Error(), "changed since") {
				t.Errorf("-undo over a file edited since: %v, want a refusal", err)
			}
			if err := undo(fresh, true); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(fresh); !os.IsNotExist(err) {
				t.Errorf("-undo of a file that did not exist left it in place (%v)", err)
			}
			if err := undo(fresh, false); err == nil {
				t.Error("-undo with nothing to undo did not say so")
			}
		})
	}
}

// Through Run against a server: the window is read from /v1/models, the configuration is printed without touching
// the file, -write patches it, an agent whose first request does not fit is refused, and several models need -model.
func TestRun(t *testing.T) {
	isolateConnectCache(t)
	models := `{"object":"list","data":[{"id":"coder","context_window":32768},{"id":"embed"}]}`
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		if models == "auth" && r.Header.Get("Authorization") != "Bearer k" {
			http.Error(w, "no", http.StatusUnauthorized)
			return
		}
		if models == "auth" {
			w.Write([]byte(`{"data":[{"id":"coder","context_window":32768}]}`))
			return
		}
		w.Write([]byte(models))
	}))
	defer ts.Close()
	path := filepath.Join(t.TempDir(), "opencode.json")
	run := func(args ...string) (int, string) {
		var out bytes.Buffer
		return Run(args, "goinfer-serve", &out), out.String()
	}
	rc, out := run("opencode", "-file", path, ts.URL)
	if _, err := os.Stat(path); rc != 0 || !os.IsNotExist(err) || !strings.Contains(out, `"context": 32768`) || !strings.Contains(out, "viable in this window") {
		t.Errorf("printing: rc %d, file exists %v:\n%s", rc, err == nil, out)
	}
	rc, out = run("opencode", "-file", path, "-write", ts.URL+"/v1/")
	if raw, _ := os.ReadFile(path); rc != 0 || !strings.Contains(string(raw), `"baseURL": "`+ts.URL+`/v1"`) {
		t.Errorf("-write: rc %d\n%s\n%s", rc, out, raw)
	}
	if rc, out = run("opencode", "-file", path, "-undo"); rc != 0 {
		t.Errorf("-undo: rc %d\n%s", rc, out)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Errorf("-undo left the file it created")
	}

	// Flags after the URL are read, not dropped: -write writes and -undo restores.
	rc, out = run("opencode", ts.URL, "-file", path, "-write")
	if raw, _ := os.ReadFile(path); rc != 0 || !strings.Contains(string(raw), `"baseURL"`) {
		t.Errorf("-write after the URL did not write: rc %d\n%s\n%s", rc, out, raw)
	}
	if rc, out = run("opencode", ts.URL, "-file", path, "-undo"); rc != 0 {
		t.Errorf("-undo after the URL: rc %d\n%s", rc, out)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Errorf("-undo after the URL left the file it created")
	}
	if rc, out = run("opencode", ts.URL, "http://other"); rc != 2 || !strings.Contains(out, "unexpected argument") {
		t.Errorf("two URLs: rc %d\n%s", rc, out)
	}

	models = `{"data":[{"id":"coder","context_window":16384}]}`
	cc := filepath.Join(t.TempDir(), "settings.json")
	rc, out = run("claude-code", "-file", cc, "-write", ts.URL)
	if _, err := os.Stat(cc); rc != 1 || !os.IsNotExist(err) || !strings.Contains(out, "not viable") || !strings.Contains(out, "-ctx 25248") {
		t.Errorf("an agent whose first request does not fit was written (rc %d):\n%s", rc, out)
	}
	if rc, _ = run("claude-code", "-file", cc, "-write", "-force", ts.URL); rc != 0 {
		t.Errorf("-force did not write")
	}

	models = `{"data":[{"id":"a","context_window":8192},{"id":"b","context_window":8192}]}`
	if rc, out = run("codex", "-file", cc, ts.URL); rc != 1 || !strings.Contains(out, "choose one with -model") {
		t.Errorf("two models and no -model: rc %d\n%s", rc, out)
	}
	if rc, out = run("codex", "-file", filepath.Join(t.TempDir(), "c.toml"), "-model", "b", ts.URL); rc != 0 || !strings.Contains(out, `model = "b"`) {
		t.Errorf("-model b: rc %d\n%s", rc, out)
	}
	models = "auth"
	if rc, out = run("codex", "-file", cc, ts.URL); rc != 1 || !strings.Contains(out, "-api-key") {
		t.Errorf("a keyed server and no key: rc %d\n%s", rc, out)
	}
	if rc, out = run("codex", "-file", filepath.Join(t.TempDir(), "c.toml"), "-api-key", "k", ts.URL); rc != 0 || !strings.Contains(out, "export GOINFER_API_KEY=k") {
		t.Errorf("a keyed server with its key: rc %d\n%s", rc, out)
	}
	if rc, _ = run("emacs", ts.URL); rc != 2 {
		t.Errorf("an unknown agent: rc %d, want 2", rc)
	}
}

func TestFitAndOutputLimit(t *testing.T) {
	h := harness{FirstRequest: 20000}
	for window, want := range map[int]string{32768: "viable", 25000: "viable", 24999: "marginal", 20001: "marginal", 20000: "not viable", 16384: "not viable"} {
		if got := h.fit(window); got != want {
			t.Errorf("fit(%d) = %q, want %q", window, got, want)
		}
	}
	for window, want := range map[int]int{32768: 8192, 16384: 4096, 4096: 1024, 2048: 1024, 1024: 512, 131072: 8192} {
		if got := OutputLimit(window); got != want {
			t.Errorf("OutputLimit(%d) = %d, want %d", window, got, want)
		}
	}
}

// Every model slot Claude Code's documentation lists (https://code.claude.com/docs/en/model-config § "Environment
// variables" and § "Set a default model for new sessions"; https://code.claude.com/docs/en/env-vars) names the served
// model after -write, including over a stale value, so no alias, subagent or background request names a model the
// server does not serve. The list is written out here rather than read from the code, so a slot dropped there fails here.
func TestWrite_claudeCodeFillsEveryModelSlot(t *testing.T) {
	isolateConnectCache(t)
	path := filepath.Join(t.TempDir(), "settings.json")
	if err := os.WriteFile(path, []byte(`{"env": {"ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-5-5"}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := write(harnesses["claude-code"], path, testSettings); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Env map[string]string `json:"env"`
	}
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("the written file is not JSON: %v\n%s", err, raw)
	}
	for _, slot := range []string{
		"ANTHROPIC_MODEL",                // the session's model
		"ANTHROPIC_DEFAULT_MODEL",        // the model a new session starts on
		"ANTHROPIC_DEFAULT_FABLE_MODEL",  // fable, and best where fable is available
		"ANTHROPIC_DEFAULT_OPUS_MODEL",   // opus, and opusplan in plan mode
		"ANTHROPIC_DEFAULT_SONNET_MODEL", // sonnet, and opusplan outside plan mode
		"ANTHROPIC_DEFAULT_HAIKU_MODEL",  // haiku, and background work
		"CLAUDE_CODE_SUBAGENT_MODEL",     // subagents, teammates and workflow agents not assigned a model
		"ANTHROPIC_SMALL_FAST_MODEL",     // deprecated in favour of ANTHROPIC_DEFAULT_HAIKU_MODEL
	} {
		t.Run(slot, func(t *testing.T) {
			if v, ok := got.Env[slot]; !ok || v != testSettings.Model {
				t.Errorf("env[%s] = %q (set %v), want the served model %q", slot, v, ok, testSettings.Model)
			}
		})
	}
	// A subagent definition that names its own model is overridden too (Claude Code 2.1.257 and later).
	t.Run("CLAUDE_CODE_SUBAGENT_MODEL_FORCE", func(t *testing.T) {
		if v := got.Env["CLAUDE_CODE_SUBAGENT_MODEL_FORCE"]; v != "1" {
			t.Errorf("env[CLAUDE_CODE_SUBAGENT_MODEL_FORCE] = %q, want \"1\"", v)
		}
	})
}

func isolateConnectCache(t *testing.T) string {
	t.Helper()
	tmp := t.TempDir()
	cache := filepath.Join(tmp, "cache")
	home := filepath.Join(tmp, "home")
	t.Setenv("XDG_CACHE_HOME", cache)
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("LocalAppData", cache)
	if got, err := os.UserHomeDir(); err != nil || got != home {
		t.Fatalf("UserHomeDir() = %q (%v), want %q", got, err, home)
	}
	return home
}

// Default claude-code target is project-local ./.claude/settings.local.json; -global selects ~/.claude/settings.json.
// Flags may precede <agent>, -h/--help exits 0, -api-key defaults to $GOINFER_API_KEY, and a 0-model server explains how to load one.
func TestRun_claudeCodeLocalDefaultGlobalAndErgonomics(t *testing.T) {
	home := isolateConnectCache(t)
	proj := t.TempDir()
	t.Chdir(proj)

	models := `{"data":[{"id":"coder","context_window":32768}]}`
	wantAuth := ""
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if wantAuth != "" && r.Header.Get("Authorization") != wantAuth {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		_, _ = w.Write([]byte(models))
	}))
	defer ts.Close()

	run := func(args ...string) (int, string) {
		var out bytes.Buffer
		return Run(args, "goinfer-serve", &out), out.String()
	}

	for _, flagArg := range []string{"-h", "--help"} {
		if rc, out := run(flagArg); rc != 0 || !strings.Contains(out, "goinfer-serve connect") {
			t.Errorf("connect %s: rc=%d, want 0 with usage:\n%s", flagArg, rc, out)
		}
	}

	// Flags before <agent>, defaulting to ./.claude/settings.local.json.
	if rc, out := run("-write", "claude-code", ts.URL); rc != 0 {
		t.Fatalf("connect -write claude-code: rc=%d\n%s", rc, out)
	}
	localFile := filepath.Join(proj, ".claude", "settings.local.json")
	if _, err := os.Stat(localFile); err != nil {
		t.Fatalf("expected project-local %s to be written: %v", localFile, err)
	}
	globalFile := filepath.Join(home, ".claude", "settings.json")
	if _, err := os.Stat(globalFile); !os.IsNotExist(err) {
		t.Errorf("global %s was written without -global", globalFile)
	}
	if rc, out := run("-undo", "claude-code"); rc != 0 {
		t.Fatalf("connect -undo claude-code: rc=%d\n%s", rc, out)
	}

	// -global targets ~/.claude/settings.json.
	if rc, out := run("claude-code", "-global", "-write", ts.URL); rc != 0 {
		t.Fatalf("connect claude-code -global -write: rc=%d\n%s", rc, out)
	}
	if _, err := os.Stat(globalFile); err != nil {
		t.Fatalf("expected global %s to be written with -global: %v", globalFile, err)
	}
	if rc, out := run("claude-code", "-global", "-undo"); rc != 0 {
		t.Fatalf("connect claude-code -global -undo: rc=%d\n%s", rc, out)
	}

	// GOINFER_API_KEY defaults -api-key.
	wantAuth = "Bearer env-secret"
	t.Setenv("GOINFER_API_KEY", "env-secret")
	if rc, out := run("opencode", ts.URL); rc != 0 || !strings.Contains(out, `"apiKey": "env-secret"`) {
		t.Errorf("GOINFER_API_KEY default not used: rc=%d\n%s", rc, out)
	}
	wantAuth = ""

	// Zero generative models loaded produces an actionable message without empty parens.
	models = `{"data":[{"id":"embed-only"}]}`
	rc, out := run("opencode", ts.URL)
	const wantZeroMsg = "the server has no generative model loaded (load one in the web UI or start goinfer-serve with -model)"
	if rc != 1 || !strings.Contains(out, wantZeroMsg) || strings.Contains(out, "()") {
		t.Errorf("0-model error: rc=%d, got:\n%s\nwant substring %q", rc, out, wantZeroMsg)
	}
}

// Restore records live under os.UserCacheDir()/goinfer/connect/ (leaving zero sibling .goinfer-* files in the target dir),
// key-scoped -undo preserves unrelated edits made after connect -write, hand-editing connect's own keys still requires -force
// (and -force still preserves unrelated keys), and legacy sibling .goinfer-restore.json records still undo cleanly.
func TestWriteAndUndo_keyScopedAndCacheStored(t *testing.T) {
	isolateConnectCache(t)

	t.Run("claude-code preserves unrelated edits", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, ".claude", "settings.local.json")
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(`{"theme":"dark","env":{"EDITOR":"vi","ANTHROPIC_MODEL":"prev"}}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := write(harnesses["claude-code"], path, fastSettings); err != nil {
			t.Fatal(err)
		}
		if left, _ := filepath.Glob(path + ".goinfer-*"); len(left) != 0 {
			t.Fatalf("write left sibling backup/restore files in project dir: %v", left)
		}
		// User adds permissions and an extra env var after connect -write.
		var edited map[string]any
		raw, _ := os.ReadFile(path)
		if err := json.Unmarshal(raw, &edited); err != nil {
			t.Fatal(err)
		}
		edited["permissions"] = map[string]any{"allow": []string{"Read"}}
		edited["env"].(map[string]any)["PAGER"] = "less"
		b, _ := json.MarshalIndent(edited, "", "  ")
		if err := os.WriteFile(path, append(b, '\n'), 0o600); err != nil {
			t.Fatal(err)
		}

		if err := undo(path, false); err != nil {
			t.Fatalf("undo after unrelated edit refused: %v", err)
		}
		afterRaw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var after struct {
			Theme string            `json:"theme"`
			Env   map[string]string `json:"env"`
			Perm  struct {
				Allow []string `json:"allow"`
			} `json:"permissions"`
		}
		if err := json.Unmarshal(afterRaw, &after); err != nil {
			t.Fatalf("after undo not valid JSON: %v\n%s", err, afterRaw)
		}
		if after.Theme != "dark" || len(after.Perm.Allow) != 1 || after.Perm.Allow[0] != "Read" {
			t.Errorf("unrelated top-level edits lost:\n%s", afterRaw)
		}
		wantEnv := map[string]string{"EDITOR": "vi", "PAGER": "less", "ANTHROPIC_MODEL": "prev"}
		if len(after.Env) != len(wantEnv) {
			t.Errorf("env after undo = %v, want %v", after.Env, wantEnv)
		}
		for k, v := range wantEnv {
			if after.Env[k] != v {
				t.Errorf("env[%s] = %q, want %q", k, after.Env[k], v)
			}
		}
	})

	t.Run("opencode preserves unrelated providers and guards connect keys", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "opencode.json")
		if err := write(harnesses["opencode"], path, fastSettings); err != nil {
			t.Fatal(err)
		}
		if left, _ := filepath.Glob(path + ".goinfer-*"); len(left) != 0 {
			t.Fatalf("write left sibling backup/restore files: %v", left)
		}
		// User adds their own setting and edits connect's own small_model.
		var doc map[string]any
		raw, _ := os.ReadFile(path)
		_ = json.Unmarshal(raw, &doc)
		doc["theme"] = "solarized"
		doc["small_model"] = "other/custom"
		b, _ := json.MarshalIndent(doc, "", "  ")
		_ = os.WriteFile(path, append(b, '\n'), 0o600)

		if err := undo(path, false); err == nil || !strings.Contains(err.Error(), "changed since") {
			t.Fatalf("undo when connect's own small_model changed: got %v, want refusal", err)
		}
		if err := undo(path, true); err != nil {
			t.Fatalf("undo -force failed: %v", err)
		}
		afterRaw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("file should remain because user added theme: %v", err)
		}
		var after map[string]any
		if err := json.Unmarshal(afterRaw, &after); err != nil {
			t.Fatal(err)
		}
		if after["theme"] != "solarized" || after["provider"] != nil || after["small_model"] != nil {
			t.Errorf("after forced key-scoped undo = %v, want only theme=solarized", after)
		}
	})

	t.Run("codex preserves unrelated TOML edits", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "config.toml")
		orig := "# header\nmodel = \"gpt-5\"\napproval_policy = \"on-request\"\n"
		if err := os.WriteFile(path, []byte(orig), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := write(harnesses["codex"], path, testSettings); err != nil {
			t.Fatal(err)
		}
		cur, _ := os.ReadFile(path)
		edited := string(cur) + "\n[mcp_servers.git]\ncommand = \"git-mcp\"\n"
		if err := os.WriteFile(path, []byte(edited), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := undo(path, false); err != nil {
			t.Fatalf("codex undo after adding mcp_servers table failed: %v", err)
		}
		afterRaw, _ := os.ReadFile(path)
		after := string(afterRaw)
		if !strings.Contains(after, `model = "gpt-5"`) || !strings.Contains(after, `[mcp_servers.git]`) || strings.Contains(after, `[model_providers.goinfer]`) || strings.Contains(after, `model_provider =`) {
			t.Errorf("codex TOML after key-scoped undo:\n%s", after)
		}
	})

	t.Run("legacy sibling restore record is still honored and cleaned up", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "opencode.json")
		orig := []byte("{\"theme\":\"legacy\"}\n")
		patched := []byte("{\"theme\":\"legacy\",\"small_model\":\"goinfer/coder-fast\"}\n")
		if err := os.WriteFile(path, patched, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path+".goinfer-backup", orig, 0o600); err != nil {
			t.Fatal(err)
		}
		rec, _ := json.Marshal(restoreRecord{Path: path, Existed: true, Written: sum(patched), When: "2026-10-01T00:00:00Z"})
		if err := os.WriteFile(path+".goinfer-restore.json", rec, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := undo(path, false); err != nil {
			t.Fatalf("legacy undo failed: %v", err)
		}
		if got, _ := os.ReadFile(path); !bytes.Equal(got, orig) {
			t.Errorf("legacy undo got %q, want %q", got, orig)
		}
		if left, _ := filepath.Glob(path + ".goinfer-*"); len(left) != 0 {
			t.Errorf("legacy undo left %v", left)
		}
	})
}
