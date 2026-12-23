package chatapp

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/townsendmerino/goinfer/chat"
)

// repl is the read–eval–print loop. Lines starting with `/<letter|?>` (without another `/` in the command word) are
// slash commands; multi-line prompts are read via ``` or """ fences or trailing `\` line continuations.
func (s *session) repl(r io.Reader) {
	if !s.plain {
		fmt.Fprintf(s.stdout(), "\ngoinfer chat — %d msgs of history, system prompt steers it. /help for commands, /quit to exit.\n", 0)
		fmt.Fprintf(s.stdout(), "system: %s\n\n", short(s.system))
	}
	in := bufio.NewScanner(r)
	in.Buffer(make([]byte, 0, 1<<20), 1<<20) // allow long pasted prompts
	promptLabel := func(cont bool) {
		if s.plain {
			return
		}
		if cont {
			fmt.Fprint(s.stdout(), "\033[2m...>\033[0m ")
			return
		}
		fmt.Fprint(s.stdout(), "\033[1myou>\033[0m ")
	}
	for {
		line, fenced, ok := readReplTurn(in, promptLabel)
		if !ok {
			if !s.plain {
				fmt.Fprintln(s.stdout(), "\nbye")
			}
			return
		}
		if line == "" {
			continue
		}
		if !fenced && isSlashCommand(line) {
			if s.command(line) {
				return // /quit
			}
			continue
		}
		s.runReplTurn(line)
	}
}

// isSlashCommand reports whether line starts with a REPL slash command (`/[a-zA-Z?]` with no further `/` in the command
// token), so Go comments (`// ...`, `/* ... */`) and file paths (`/Users/...`, `/etc/hosts`) remain ordinary user text.
func isSlashCommand(line string) bool {
	if len(line) < 2 || line[0] != '/' {
		return false
	}
	c := line[1]
	if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '?') {
		return false
	}
	cmd, _, _ := strings.Cut(line, " ")
	return !strings.Contains(cmd[1:], "/")
}

// readReplTurn reads one logical user turn from in, joining multi-line blocks delimited by """...""", ```...``` code
// fences, or trailing '\' line continuations. fenced reports whether outer fences were used.
func readReplTurn(in *bufio.Scanner, onPrompt func(cont bool)) (turn string, fenced, ok bool) {
	onPrompt(false)
	if !in.Scan() {
		return "", false, false
	}
	first := strings.TrimSuffix(in.Text(), "\r")
	trimmed := strings.TrimSpace(first)
	if trimmed == "" {
		return "", false, true
	}
	if after, isTriple := strings.CutPrefix(trimmed, `"""`); isTriple {
		if body, closed := strings.CutSuffix(after, `"""`); closed && len(after) >= 3 {
			return strings.TrimSpace(body), true, true
		}
		var lines []string
		if after != "" {
			lines = append(lines, after)
		}
		for {
			onPrompt(true)
			if !in.Scan() {
				break
			}
			l := strings.TrimSuffix(in.Text(), "\r")
			lt := strings.TrimRight(l, " \t")
			if before, closed := strings.CutSuffix(lt, `"""`); closed {
				if strings.TrimSpace(before) != "" || (len(lines) > 0 && before != "") {
					lines = append(lines, before)
				}
				break
			}
			lines = append(lines, l)
		}
		return strings.Join(lines, "\n"), true, true
	}

	inFence := strings.Count(first, "```")%2 == 1
	usedFence := inFence
	cont := false
	if !inFence && strings.HasSuffix(first, `\`) {
		first = strings.TrimSuffix(first, `\`)
		cont = true
	}
	if !inFence && !cont {
		return trimmed, false, true
	}
	lines := []string{first}
	for inFence || cont {
		onPrompt(true)
		if !in.Scan() {
			break
		}
		l := strings.TrimSuffix(in.Text(), "\r")
		if strings.Count(l, "```")%2 == 1 {
			inFence = !inFence
			usedFence = true
		}
		cont = false
		if !inFence && strings.HasSuffix(l, `\`) {
			l = strings.TrimSuffix(l, `\`)
			cont = true
		}
		lines = append(lines, l)
	}
	return strings.Join(lines, "\n"), usedFence, true
}

// runReplTurn runs one user turn and commits (user, assistant) to history only when generation succeeds with non-empty
// output, rolling back the user turn on cancellation, error, or context overflow.
func (s *session) runReplTurn(prompt string) {
	prev := len(s.history)
	s.history = append(s.history, msg{"user", prompt})
	gen := s.generate
	if s.genFn != nil {
		gen = s.genFn
	}
	if reply := gen(); reply != "" {
		s.history = append(s.history, msg{"assistant", reply})
		return
	}
	s.history = s.history[:prev]
	if len(s.history) == 0 {
		s.history = nil
	}
}

// command handles a /slash line; returns true to quit.
func (s *session) command(line string) bool {
	cmd, arg, _ := strings.Cut(line, " ")
	arg = strings.TrimSpace(arg)
	switch cmd {
	case "/quit", "/exit":
		if !s.plain {
			fmt.Fprintln(s.stdout(), "bye")
		}
		return true
	case "/help", "/?":
		fmt.Print(helpText)
	case "/reset", "/clear":
		s.history = nil
		fmt.Println("(history cleared)")
	case "/undo":
		if len(s.history) == 0 {
			fmt.Println("(nothing to undo)")
			break
		}
		if s.history[len(s.history)-1].role == "assistant" {
			s.history = s.history[:len(s.history)-1]
		}
		if len(s.history) > 0 && s.history[len(s.history)-1].role == "user" {
			s.history = s.history[:len(s.history)-1]
		}
		if len(s.history) == 0 {
			s.history = nil
		}
		fmt.Printf("(undone; %d msgs in history)\n", len(s.history))
	case "/system":
		s.system = arg
		s.history = nil
		fmt.Printf("(system set; history cleared)\nsystem: %s\n", short(s.system))
	case "/temp":
		s.sp.Temperature = parseF(arg, s.sp.Temperature)
	case "/topk", "/top-k":
		s.sp.TopK = parseI(arg, s.sp.TopK)
	case "/topp", "/top-p":
		s.sp.TopP = parseF(arg, s.sp.TopP)
	case "/seed":
		s.sp.Seed = int64(parseI(arg, int(s.sp.Seed)))
	case "/max":
		s.maxTok = parseI(arg, s.maxTok)
	case "/think", "/thinking":
		if arg == "" {
			fmt.Printf("(thinking: %s, reasoning shown: %v — /think template|asis|on|off)\n", s.think, s.showThinking)
			break
		}
		m, ok := chat.ParseThinkMode(arg)
		if !ok {
			fmt.Printf("(bad mode %q — want template, asis, on or off)\n", arg)
			break
		}
		s.think = m
		fmt.Printf("(thinking: %s)\n", s.think)
	case "/effort":
		if arg == "" {
			fmt.Printf("(reasoning effort: %s — /effort low|medium|high|xhigh|off; gpt-oss, Inkling 2 and Qwen 4)\n", effortLabel(s.effort))
			break
		}
		e, err := sessionEffort(s.tmpl, arg)
		if err != nil {
			fmt.Printf("(bad effort %q — %v)\n", arg, err)
			break
		}
		s.effort = e
		fmt.Printf("(reasoning effort: %s)\n", e)
	case "/json":
		s.jsonOut = !s.jsonOut
		fmt.Printf("(json-constrained output: %v)\n", s.jsonOut)
	case "/params":
		s.printParams()
	case "/demos", "/examples":
		fmt.Println("canned demo prompts — run with /demo <n|name>:")
		for i, d := range demos {
			tag := ""
			if d.tier == "big" {
				tag += "  \033[2m[1.5B]\033[0m"
			}
			if d.json {
				tag += "  \033[2m[json]\033[0m"
			}
			fmt.Printf("  %d  %-8s %s%s\n", i+1, d.name, firstLine(d.prompt), tag)
		}
	case "/demo", "/ex":
		d, ok := pickDemo(arg)
		if !ok {
			fmt.Printf("(no such demo %q — /demos to list)\n", arg)
			break
		}
		if d.system != "" {
			s.system = d.system
			s.history = nil
			fmt.Printf("\033[2m(system: %s)\033[0m\n", short(s.system))
		}
		prevJSON := s.jsonOut
		s.jsonOut = d.json
		fmt.Printf("\033[1myou>\033[0m %s\n", d.prompt) // echo so viewers see the prompt
		s.runReplTurn(d.prompt)
		s.jsonOut = prevJSON // restore; the demo's json setting was one-shot
	default:
		fmt.Printf("unknown command %q — /help for the list\n", cmd)
	}
	return false
}

// effortLabel names an effort for display: "" is the template's own default.
func effortLabel(e string) string {
	if e == "" {
		return "template default"
	}
	return e
}

// sessionEffort is the effort --reasoning-effort, /effort or a batch line names, accepted as serve
// accepts reasoning_effort (chat.RequestEffort) and refused when tm's family declares it does not
// take it (chat.Template.CheckReasoningEffort: Qwen 4 has no medium).
func sessionEffort(tm *chat.Template, raw string) (string, error) {
	e, ok := chat.RequestEffort(raw)
	if !ok {
		return "", fmt.Errorf("want low, medium, high, xhigh or off")
	}
	if err := tm.CheckReasoningEffort(e); err != nil {
		return "", err
	}
	return e, nil
}

func (s *session) printParams() {
	fmt.Printf("temp=%.2f topK=%d topP=%.2f seed=%d max=%d json=%v thinking=%s effort=%s history=%d turns\nsystem: %s\n",
		s.sp.Temperature, s.sp.TopK, s.sp.TopP, s.sp.Seed, s.maxTok, s.jsonOut, s.think, effortLabel(s.effort), len(s.history), short(s.system))
}

func parseF(s string, def float64) float64 {
	if v, err := strconv.ParseFloat(s, 64); err == nil {
		return v
	}
	fmt.Printf("(bad number %q, keeping %v)\n", s, def)
	return def
}

func parseI(s string, def int) int {
	if v, err := strconv.Atoi(s); err == nil {
		return v
	}
	fmt.Printf("(bad integer %q, keeping %v)\n", s, def)
	return def
}

func short(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "(none)"
	}
	if len(s) > 100 {
		return s[:97] + "..."
	}
	return s
}

// demo is a canned prompt so a live or recorded session can trigger a known-good result with a couple of keystrokes
// instead of typing a long prompt. Run with /demo <n|name>.
type demo struct {
	name, system, prompt string
	json                 bool   // one-shot JSON-constrained output for this prompt
	tier                 string // "" / "fast" run great on the 0.5B; "big" flatter the 1.5B
}

var demos = []demo{
	{
		name:   "bug",
		prompt: "What's the bug, and what's the fix?\n\nfunc Sum(xs []int) int {\n\ttotal := 0\n\tfor i := 1; i <= len(xs); i++ {\n\t\ttotal += xs[i]\n\t}\n\treturn total\n}",
	},
	{
		name:   "dedup",
		prompt: "Complete this function:\n\n// Dedup returns xs with duplicates removed, preserving first-seen order.\nfunc Dedup[T comparable](xs []T) []T {",
	},
	{
		name:   "mutex",
		prompt: "Write a thread-safe counter in Go using sync.Mutex. Code only, then one sentence.",
	},
	{
		name:   "reverse",
		prompt: "Write a Go function that reverses a slice of ints in place.",
	},
	{
		name:   "fim",
		prompt: "Fill in the body. Return only the completed function.\n\n// Clamp returns v limited to the range [lo, hi].\nfunc Clamp(v, lo, hi int) int {\n\t// <fill in>\n}",
	},
	{
		name:   "range",
		prompt: "Rewrite this loop to use range, keeping behavior identical:\n\nfor i := 0; i < len(items); i++ {\n\tfmt.Println(i, items[i])\n}",
	},
	{
		name:   "json",
		json:   true,
		prompt: "Extract the name, version, and language as a JSON object from:\nken v0.4.0 — a fast Go code-search tool for agents",
	},
	{name: "race", tier: "big", prompt: "What's the bug and the fix?\n\nfunc main() {\n\tfor i := 0; i < 3; i++ {\n\t\tgo func() { fmt.Println(i) }()\n\t}\n\ttime.Sleep(time.Second)\n}"},
	{name: "lru", tier: "big", prompt: "Implement an LRU cache in Go with O(1) Get and Put. Code only, brief."},
	{name: "pool", tier: "big", prompt: "Write a worker pool in Go: N goroutines consume a jobs channel and send results on another channel, coordinated with sync.WaitGroup. Concise."},
	{name: "test", tier: "big", prompt: "Write IsBalanced(s string) bool that checks balanced (), [], and {}, plus a table-driven test for it. Concise."},
	{name: "niltl", tier: "big", prompt: "Explain the difference between a nil slice and an empty slice in Go, with a one-line example of each. Two sentences."},
	{name: "wrap", tier: "big", prompt: "Write a Go function that opens a file and returns a wrapped error with %w, then show a caller using errors.Is. Concise."},
	{name: "extract", json: true, prompt: "Extract repo, version, language, and license as a JSON object from:\nken v0.4.0 is an MIT-licensed Go code-search tool."},
}

// pickDemo resolves a /demo argument by 1-based index or by name.
func pickDemo(arg string) (demo, bool) {
	arg = strings.TrimSpace(arg)
	if arg == "" {
		return demo{}, false
	}
	if n, err := strconv.Atoi(arg); err == nil {
		if n >= 1 && n <= len(demos) {
			return demos[n-1], true
		}
		return demo{}, false
	}
	for _, d := range demos {
		if strings.EqualFold(d.name, arg) {
			return d, true
		}
	}
	return demo{}, false
}

// firstLine renders a one-line preview of a (possibly multi-line) prompt.
func firstLine(s string) string {
	if before, _, ok := strings.Cut(s, "\n"); ok {
		s = before + " …"
	}
	if len(s) > 60 {
		s = s[:57] + "..."
	}
	return s
}

const helpText = `commands:
  /system <text>  set system prompt (steers the model) and reset history
  /temp <f>       temperature (0 = greedy)      /top-k <n> top-k (0=off; also /topk)
  /top-p <f>      nucleus (0=off; also /topp)   /seed <n>  RNG seed
  /max <n>        max tokens per reply          /json      toggle JSON-only output
  /thinking <m>   thinking: template | asis | on | off (also /think; no arg: show)
  /effort <level> reasoning effort: low | medium | high | xhigh | off (gpt-oss, Inkling 2, Qwen 4; no arg: show)
  /undo           remove the last turn          /clear     clear history (also /reset)
  /params         show settings                 /demos     list canned demo prompts (/demo <n>)
  /help           this list (also /?)           /quit      exit
multi-line input: wrap with ` + "```" + ` or """, or end a line with \
`
