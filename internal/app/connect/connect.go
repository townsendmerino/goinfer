// Package connect is `goinfer-serve connect`: it writes a coding agent's configuration for a running goinfer server,
// with the context window the server really serves. It reads the server's model list, prints the settings, and with
// -write patches the agent's own file in place, keeping what else is there and leaving a backup that -undo restores
// byte for byte. It never starts the agent and installs nothing into it.
package connect

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
)

// settings is what a configuration is built from: where the server is, which model, and its window.
type settings struct {
	URL    string // the server's base URL, no trailing slash and no /v1
	Key    string // the bearer token the agent sends; "goinfer" when the server has none
	Model  string
	Window int // context_window from /v1/models
	MaxPos int // max_positions from /v1/models, the model's own maximum context; 0 when the server does not publish it
	Output int // the output limit told to the agent
	// Fast is the alias the server advertises for the model (fast_model in /v1/models): the same weights with thinking off and
	// nothing else different. "" when the server does not advertise one (an older server, or -fast-alias=false), and then the
	// agent's small-model settings are left as they were.
	Fast string
}

// harness is one coding agent connect can configure.
type harness struct {
	Name string
	// FirstRequest is the size in tokens of the agent's first request, its system prompt and tool definitions, as
	// measured on the version named (docs/measurements/integration-harness-2026-10/harness-census-2026-10-12.md).
	FirstRequest int
	Version      string
	// path is the file -write patches. global picks the per-user file where the agent also has a per-project one.
	path func(home, dir string, global bool) string
	// patch returns the file's new contents given its old ones (empty for a file that does not exist).
	patch func(old []byte, s settings) ([]byte, error)
	// after is what the person still has to do: the environment to set, the command to run.
	after func(s settings) string
	// smallModel names the agent's small-model setting that points at the server's fast alias, "" when the agent has none.
	smallModel string
	// format is "json" or "toml", and sharedContainers names top-level JSON objects whose sibling keys belong to the user.
	format           string
	sharedContainers map[string]bool
}

// claudeCodeModelSlots is every variable Claude Code reads a model name from, as its documentation lists them
// (https://code.claude.com/docs/en/model-config, https://code.claude.com/docs/en/env-vars). connect sets each to the
// served model: a slot left unset resolves to an Anthropic model id, which the server answers with 404, so an alias,
// a subagent or a background request that reads it fails. ANTHROPIC_SMALL_FAST_MODEL is deprecated in favour of
// ANTHROPIC_DEFAULT_HAIKU_MODEL and set as well, for a version that still reads it.
var claudeCodeModelSlots = []string{
	"ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_MODEL",
	"ANTHROPIC_DEFAULT_FABLE_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
	"CLAUDE_CODE_SUBAGENT_MODEL", "ANTHROPIC_SMALL_FAST_MODEL",
}

var codexTopKeys = []string{"model", "model_provider", "model_context_window", "model_auto_compact_token_limit"}

var harnesses = map[string]harness{
	"claude-code": {
		Name: "Claude Code", FirstRequest: 20199, Version: "2.1.296", smallModel: "small/fast model",
		format: "json", sharedContainers: map[string]bool{"env": true},
		path: func(home, dir string, global bool) string {
			if global {
				return filepath.Join(home, ".claude", "settings.json")
			}
			return filepath.Join(dir, ".claude", "settings.local.json")
		},
		patch: func(old []byte, s settings) ([]byte, error) {
			return patchJSON(old, func(o *object) error {
				env, err := o.get("env")
				if err != nil {
					return err
				}
				// The background model is named so the session-title request does not go looking for a model the
				// server does not serve.
				for _, kv := range [][2]string{{"ANTHROPIC_BASE_URL", s.URL}, {"ANTHROPIC_AUTH_TOKEN", s.Key}, {"ANTHROPIC_MODEL", s.Model},
					{"ANTHROPIC_DEFAULT_HAIKU_MODEL", s.Model}, {"CLAUDE_CODE_MAX_CONTEXT_TOKENS", strconv.Itoa(s.Window)},
					// Claude Code asks for 32,000 output tokens on every request and counts them against the window it
					// is told, so at 32,768 it sees no room and tries to compact at once.
					{"CLAUDE_CODE_MAX_OUTPUT_TOKENS", strconv.Itoa(s.Output)},
					// Claude Code opens its system prompt with a hash of the conversation's first message, at token 22, so a prefix
					// match between two conversations ends there. Off, they share the preamble before the user's own text. The
					// server does not rewrite the line: this is the client's setting (docs/integrations/claude-code.md).
					{"CLAUDE_CODE_ATTRIBUTION_HEADER", "0"}} {
					env.set(kv[0], kv[1])
				}
				for _, slot := range claudeCodeModelSlots {
					env.set(slot, s.Model)
				}
				// A subagent whose definition names a model of its own would otherwise ask for it; the server serves one.
				env.set("CLAUDE_CODE_SUBAGENT_MODEL_FORCE", "1")
				// The small/fast model's two settings name the server's fast alias, when it has one: session titles and the other
				// bookkeeping requests Claude Code sends there then run with thinking off and a short output. The main model's
				// settings, and every other slot, stay the served model.
				if s.Fast != "" {
					env.set("ANTHROPIC_DEFAULT_HAIKU_MODEL", s.Fast)
					env.set("ANTHROPIC_SMALL_FAST_MODEL", s.Fast)
				}
				o.set("env", env)
				return nil
			})
		},
		after: func(s settings) string {
			return "run: claude   (or for a small window: ANTHROPIC_BASE_URL=" + s.URL + " ANTHROPIC_API_KEY=" + s.Key + " ANTHROPIC_MODEL=" + s.Model + " claude --bare)"
		},
	},
	"opencode": {
		Name: "opencode", FirstRequest: 7165, Version: "1.19.0", smallModel: "small_model",
		format: "json", sharedContainers: map[string]bool{"provider": true},
		path: func(home, dir string, global bool) string {
			if global {
				return filepath.Join(home, ".config", "opencode", "opencode.json")
			}
			return filepath.Join(dir, "opencode.json")
		},
		patch: func(old []byte, s settings) ([]byte, error) {
			return patchJSON(old, func(o *object) error {
				if len(*o) == 0 {
					o.set("$schema", "https://opencode.ai/config.json")
				}
				prov, err := o.get("provider")
				if err != nil {
					return err
				}
				// Without limit.context opencode never compacts, and runs the conversation into the window.
				models := map[string]any{s.Model: map[string]any{"name": s.Model, "limit": map[string]any{"context": s.Window, "output": s.Output}}}
				if s.Fast != "" {
					models[s.Fast] = map[string]any{"name": s.Fast, "limit": map[string]any{"context": s.Window, "output": s.Output}}
				}
				prov.set("goinfer", map[string]any{
					"npm": "@ai-sdk/openai-compatible", "name": "goinfer",
					"options": map[string]any{"baseURL": s.URL + "/v1", "apiKey": s.Key},
					"models":  models,
				})
				o.set("provider", prov)
				// opencode names its titles with small_model. Pointing it at the server's fast alias keeps them off the main model's
				// thinking; the main model is chosen on the command line, as before, and is not set here. This replaces an existing
				// small_model; -undo restores the file.
				if s.Fast != "" {
					o.set("small_model", "goinfer/"+s.Fast)
				}
				return nil
			})
		},
		after: func(s settings) string { return "run: opencode -m goinfer/" + s.Model }},
	"codex": {
		Name: "Codex", FirstRequest: 5850, Version: "0.162.1",
		format: "toml",
		path: func(home, _ string, _ bool) string {
			if ch := os.Getenv("CODEX_HOME"); ch != "" {
				return filepath.Join(ch, "config.toml")
			}
			return filepath.Join(home, ".codex", "config.toml")
		},
		patch: func(old []byte, s settings) ([]byte, error) {
			q := strconv.Quote
			out, err := tomlEdit(string(old),
				[]tomlRow{{"model", q(s.Model)}, {"model_provider", q("goinfer")}, {"model_context_window", strconv.Itoa(s.Window)},
					{"model_auto_compact_token_limit", strconv.Itoa(s.Window - s.Output)}},
				"model_providers.goinfer",
				// wire_api is "responses": Codex rejects "chat" as a configuration error.
				[]tomlRow{{"name", q("goinfer")}, {"base_url", q(s.URL + "/v1")}, {"wire_api", q("responses")}, {"env_key", q("GOINFER_API_KEY")}})
			return []byte(out), err
		},
		after: func(s settings) string {
			return "Codex reads the key from the environment: export GOINFER_API_KEY=" + s.Key + "\nrun: codex"
		},
	},
}

// patchJSON applies edit to a JSON object file and returns it indented, with the keys it had in the order it had them.
func patchJSON(old []byte, edit func(*object) error) ([]byte, error) {
	var o object
	if len(bytes.TrimSpace(old)) > 0 {
		var err error
		if o, err = parseObject(old); err != nil {
			return nil, fmt.Errorf("it is not plain JSON (%w); a file with comments cannot be patched without losing them", err)
		}
	}
	if err := edit(&o); err != nil {
		return nil, err
	}
	return o.text(), nil
}

// OutputLimit is the output limit told to an agent: a quarter of the window, at least 1,024 and at most 8,192 (and never
// more than half a small window). serve gives the same limit to a /v1/responses request that names none, so an agent
// that sends no cap of its own gets the one its configuration was written with.
func OutputLimit(window int) int { return min(max(window/4, 1024), 8192, max(window/2, 1)) }

// fit says whether an agent's first request fits a window: "viable" with a quarter to spare, "marginal" when only the
// request itself fits, "not viable" otherwise.
func (h harness) fit(window int) string {
	switch {
	case h.FirstRequest+h.FirstRequest/4 <= window:
		return "viable"
	case h.FirstRequest < window:
		return "marginal"
	}
	return "not viable"
}

// probe reads the server's model list and returns the chosen model's settings. model "" takes the only model, and is
// an error when there are several.
func probe(c *http.Client, url, key, model string) (settings, error) {
	req, err := http.NewRequest("GET", url+"/v1/models", nil)
	if err != nil {
		return settings{}, err
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := c.Do(req)
	if err != nil {
		return settings{}, fmt.Errorf("no goinfer server answered at %s: %w", url, err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != 200 {
		return settings{}, fmt.Errorf("GET %s/v1/models: %s (pass -api-key if the server was started with one)", url, resp.Status)
	}
	var list struct {
		Data []struct {
			ID     string `json:"id"`
			Window int    `json:"context_window"`
			MaxPos int    `json:"max_positions"`
			Fast   string `json:"fast_model"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &list); err != nil {
		return settings{}, fmt.Errorf("GET %s/v1/models: not a model list: %w", url, err)
	}
	var ids []string
	for _, m := range list.Data {
		if m.Window > 0 {
			ids = append(ids, m.ID)
		}
	}
	slices.Sort(ids)
	if len(ids) == 0 {
		return settings{}, errors.New("the server has no generative model loaded (load one in the web UI or start goinfer-serve with -model)")
	}
	if model == "" {
		if len(ids) != 1 {
			return settings{}, fmt.Errorf("the server serves %d generative models (%s); choose one with -model", len(ids), strings.Join(ids, ", "))
		}
		model = ids[0]
	}
	for _, m := range list.Data {
		if m.ID == model && m.Window > 0 {
			s := settings{URL: url, Key: key, Model: model, Window: m.Window, Output: OutputLimit(m.Window)}
			if s.Key == "" {
				s.Key = "goinfer" // agents refuse an empty key; a server with none accepts any
			}
			s.MaxPos = m.MaxPos
			s.Fast = m.Fast
			return s, nil
		}
	}
	return settings{}, fmt.Errorf("the server does not serve a generative model named %q (it serves: %s)", model, strings.Join(ids, ", "))
}

// restoreRecord stores what -write touched under os.UserCacheDir()/goinfer/connect/ so -undo can restore an unchanged
// file byte for byte or undo only connect's keys when unrelated settings were edited afterward.
type restoreRecord struct {
	Path    string      `json:"path"`
	Existed bool        `json:"existed"`
	Written string      `json:"written_sha256"`
	When    string      `json:"when"`
	Format  string      `json:"format,omitempty"`
	Changes []keyChange `json:"changes,omitempty"`
}

func legacyBackupPath(p string) string { return p + ".goinfer-backup" }
func legacyRecordPath(p string) string { return p + ".goinfer-restore.json" }

// canonicalTargetPath resolves symlinks on the deepest existing ancestor of p so the cache key matches before and after p is created.
func canonicalTargetPath(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		abs = filepath.Clean(p)
	}
	var tail []string
	cur := abs
	for {
		if resolved, err := filepath.EvalSymlinks(cur); err == nil {
			for _, t := range slices.Backward(tail) {
				resolved = filepath.Join(resolved, t)
			}
			return resolved
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return abs
		}
		tail = append(tail, filepath.Base(cur))
		cur = parent
	}
}

func cacheStorePaths(p string) (recFile, bakFile string, err error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", "", err
	}
	dir := filepath.Join(base, "goinfer", "connect")
	key := sum([]byte(canonicalTargetPath(p)))
	return filepath.Join(dir, key+".json"), filepath.Join(dir, key+".backup"), nil
}

func sum(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }

func computeChanges(h harness, old, next []byte) ([]keyChange, error) {
	if h.format == "toml" {
		return diffTOML(string(old), string(next), codexTopKeys, "model_providers.goinfer"), nil
	}
	return diffJSON(old, next, h.sharedContainers)
}

// write patches path with h's settings. Restore metadata and the first pre-connect backup live under
// os.UserCacheDir()/goinfer/connect/ so project directories stay clean; a subsequent -write keeps the original
// baseline for every key connect touched.
func write(h harness, path string, s settings) error {
	old, err := os.ReadFile(path)
	existed := err == nil
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	next, err := h.patch(old, s)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	changes, err := computeChanges(h, old, next)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	recFile, bakFile, err := cacheStorePaths(path)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(recFile), 0o700); err != nil {
		return err
	}
	prev, prevBak, hasPrev, rerr := findRecord(path)
	if rerr != nil && !os.IsNotExist(rerr) {
		return rerr
	}
	if !hasPrev {
		if existed {
			if err := os.WriteFile(bakFile, old, 0o600); err != nil {
				return err
			}
		}
	} else {
		existed = prev.Existed
		changes = mergeKeyChanges(prev.Changes, changes)
		if prevBak != bakFile && existed {
			if orig, berr := os.ReadFile(prevBak); berr == nil {
				if err := os.WriteFile(bakFile, orig, 0o600); err != nil {
					return err
				}
			}
		}
		_ = os.Remove(legacyBackupPath(path))
		_ = os.Remove(legacyRecordPath(path))
	}
	rec, _ := json.MarshalIndent(restoreRecord{
		Path:    canonicalTargetPath(path),
		Existed: existed,
		Written: sum(next),
		When:    time.Now().UTC().Format(time.RFC3339),
		Format:  h.format,
		Changes: changes,
	}, "", "  ")
	if err := os.WriteFile(recFile, append(rec, '\n'), 0o600); err != nil {
		return err
	}
	return os.WriteFile(path, next, 0o600)
}

func findRecord(path string) (rec restoreRecord, bakFile string, found bool, err error) {
	if recFile, cBak, cerr := cacheStorePaths(path); cerr == nil {
		if raw, rerr := os.ReadFile(recFile); rerr == nil {
			return rec, cBak, true, json.Unmarshal(raw, &rec)
		} else if !os.IsNotExist(rerr) {
			return rec, "", false, rerr
		}
	}
	raw, lerr := os.ReadFile(legacyRecordPath(path))
	if lerr != nil {
		return rec, "", false, lerr
	}
	return rec, legacyBackupPath(path), true, json.Unmarshal(raw, &rec)
}

func cleanupRecordFiles(path string) error {
	_ = os.Remove(legacyBackupPath(path))
	legacyErr := os.Remove(legacyRecordPath(path))
	if recFile, bakFile, err := cacheStorePaths(path); err == nil {
		_ = os.Remove(bakFile)
		if rerr := os.Remove(recFile); rerr == nil || !os.IsNotExist(rerr) {
			return rerr
		}
	}
	if legacyErr != nil && !os.IsNotExist(legacyErr) {
		return legacyErr
	}
	return nil
}

// undo restores path: byte for byte when the file is untouched since connect -write, or key by key when unrelated
// settings were edited afterward. Hand-edits to connect's own keys still require -force, and -force preserves
// unrelated settings whenever the file remains parseable.
func undo(path string, force bool) error {
	rec, bakFile, found, err := findRecord(path)
	if !found && os.IsNotExist(err) {
		return fmt.Errorf("%s was not written by `connect -write`", path)
	}
	if err != nil {
		return err
	}
	cur, err := os.ReadFile(path)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	if sum(cur) == rec.Written {
		if err := restoreRawBackup(path, bakFile, rec.Existed); err != nil {
			return err
		}
		return cleanupRecordFiles(path)
	}
	if len(rec.Changes) == 0 {
		if !force {
			return changedSinceErr(path)
		}
		if err := restoreRawBackup(path, bakFile, rec.Existed); err != nil {
			return err
		}
		return cleanupRecordFiles(path)
	}
	var (
		restored   []byte
		deleteFile bool
		fallback   bool
		uerr       error
	)
	if rec.Format == "toml" {
		restored, deleteFile, fallback, uerr = undoTOML(string(cur), path, rec, force)
	} else {
		restored, deleteFile, fallback, uerr = undoJSON(cur, path, rec, force)
	}
	if uerr != nil {
		return uerr
	}
	switch {
	case fallback:
		if err := restoreRawBackup(path, bakFile, rec.Existed); err != nil {
			return err
		}
	case deleteFile:
		if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
			return err
		}
	default:
		if err := os.WriteFile(path, restored, 0o600); err != nil {
			return err
		}
	}
	return cleanupRecordFiles(path)
}

func restoreRawBackup(path, bakFile string, existed bool) error {
	if existed {
		orig, err := os.ReadFile(bakFile)
		if err != nil {
			return fmt.Errorf("the backup is missing: %w", err)
		}
		return os.WriteFile(path, orig, 0o600)
	}
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

const usage = `%[1]s connect — write a coding agent's configuration for a running goinfer server

  %[1]s connect [flags] <agent> [url]      agent: %[2]s; url default http://127.0.0.1:8080

Prints the configuration, with the context window the server serves. -write patches the agent's own
file in place, keeping its other settings; -undo restores or removes only the settings connect wrote.
It never starts the agent.

`

// Run implements `serve connect`. args excludes the program name and the "connect" word.
func Run(args []string, self string, out io.Writer) int {
	names := slices.Sorted(maps.Keys(harnesses))
	fs := flag.NewFlagSet("connect", flag.ContinueOnError)
	fs.SetOutput(out)
	fs.Usage = func() { fmt.Fprintf(out, usage, self, strings.Join(names, ", ")); fs.PrintDefaults() }
	model := fs.String("model", "", "served model id (default: the only generative model the server serves)")
	apiKey := fs.String("api-key", os.Getenv("GOINFER_API_KEY"), "bearer token, if the server was started with -api-key (default: $GOINFER_API_KEY)")
	doWrite := fs.Bool("write", false, "patch the agent's configuration file in place (default: print the configuration)")
	doUndo := fs.Bool("undo", false, "restore the file -write patched to what it was before")
	force := fs.Bool("force", false, "with -write: write although the agent's first request does not fit the window; with -undo: restore although connect's settings changed since")
	global := fs.Bool("global", false, "claude-code / opencode: patch the per-user file (~/.claude/settings.json, ~/.config/opencode/opencode.json) instead of the project-local one")
	file := fs.String("file", "", "the configuration file to patch or restore, instead of the agent's usual one")
	// Flags may appear before <agent>, between <agent> and [url], or after [url].
	var operands []string
	for rest := args; ; {
		if err := fs.Parse(rest); err != nil {
			if errors.Is(err, flag.ErrHelp) {
				return 0
			}
			return 2
		}
		if fs.NArg() == 0 {
			break
		}
		operands = append(operands, fs.Arg(0))
		rest = fs.Args()[1:]
	}
	if len(operands) == 0 {
		fs.Usage()
		return 2
	}
	agentName := operands[0]
	h, ok := harnesses[agentName]
	if !ok {
		fmt.Fprintf(out, "connect: unknown agent %q (known: %s)\n", agentName, strings.Join(names, ", "))
		return 2
	}
	if len(operands) > 2 {
		fmt.Fprintf(out, "connect: unexpected argument %q (one server URL at most)\n", operands[2])
		return 2
	}
	url := "http://127.0.0.1:8080"
	if len(operands) == 2 {
		url = operands[1]
	}
	if !strings.Contains(url, "://") {
		url = "http://" + url
	}
	url = strings.TrimSuffix(strings.TrimSuffix(strings.TrimRight(url, "/"), "/v1"), "/")
	home, _ := os.UserHomeDir()
	dir, _ := os.Getwd()
	path := h.path(home, dir, *global)
	if *file != "" {
		path = *file
	}
	if *doUndo {
		if err := undo(path, *force); err != nil {
			fmt.Fprintf(out, "connect: %v\n", err)
			return 1
		}
		fmt.Fprintf(out, "restored %s\n", path)
		return 0
	}
	s, err := probe(&http.Client{Timeout: 10 * time.Second}, url, *apiKey, *model)
	if err != nil {
		fmt.Fprintf(out, "connect: %v\n", err)
		return 1
	}
	return connect(out, agentName, h, path, s, *doWrite, *force)
}

// connect prints the configuration for s and, with doWrite, patches path. It refuses to write a configuration whose
// agent cannot fit its first request in the window, unless force.
func connect(out io.Writer, name string, h harness, path string, s settings, doWrite, force bool) int {
	s = claudeCodeSettings(name, h, s)
	verdict := h.fit(s.Window)
	fmt.Fprintf(out, "%s -> %s, model %s, context window %d tokens (output limit %d)\n", h.Name, s.URL, s.Model, s.Window, s.Output)
	fmt.Fprintf(out, "first request: %d tokens (%s %s, measured) — %s in this window\n", h.FirstRequest, h.Name, h.Version, verdict)
	if s.Fast != "" && h.smallModel != "" {
		fmt.Fprintf(out, "%s: %s (the same model, thinking off), for the agent's titles and other small requests\n", h.smallModel, s.Fast)
	}
	switch verdict {
	case "marginal":
		fmt.Fprintf(out, "  the first request fits, with less than a quarter of it to spare: the session will compact almost at once\n")
	case "not viable":
		fmt.Fprintf(out, "  the first request does not fit: restart goinfer-serve with -ctx %d or more\n", h.FirstRequest+h.FirstRequest/4)
	}
	fmt.Fprint(out, claudeCodeWarnings(name, h, s))
	old, err := os.ReadFile(path)
	if err != nil && !os.IsNotExist(err) {
		fmt.Fprintf(out, "connect: %v\n", err)
		return 1
	}
	next, perr := h.patch(old, s)
	if !doWrite {
		if perr != nil {
			// The file cannot be patched; show what a fresh one would hold, for pasting.
			fmt.Fprintf(out, "\n%s cannot be patched: %v\nthe settings, for a file of their own:\n\n", path, perr)
			if next, err = h.patch(nil, s); err != nil {
				fmt.Fprintf(out, "connect: %v\n", err)
				return 1
			}
		} else {
			fmt.Fprintf(out, "\n%s would hold (-write patches it, -undo restores it):\n\n", path)
		}
		out.Write(next)
		fmt.Fprintf(out, "\n%s\n", h.after(s))
		return 0
	}
	if perr != nil {
		fmt.Fprintf(out, "connect: %s: %v\n", path, perr)
		return 1
	}
	if verdict == "not viable" && !force {
		fmt.Fprintf(out, "connect: not written (-force writes it anyway)\n")
		return 1
	}
	if err := write(h, path, s); err != nil {
		fmt.Fprintf(out, "connect: %v\n", err)
		return 1
	}
	fmt.Fprintf(out, "\nwrote %s (`connect %s -undo` restores it)\n%s\n", path, name, h.after(s))
	return 0
}
