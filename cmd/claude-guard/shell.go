package main

import (
	"maps"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// A segment is one simple command: its leading NAME=value assignments and its words, with quotes removed. A quoted
// argument is one word, so a commit message that quotes a refused command is an argument, never a command.
type segment struct {
	env   map[string]string
	words []string
}

// lexer splits a command line into simple commands the way a shell does, closely enough to find the commands it runs:
// quotes, backslashes and comments; ; & | && || newlines and parentheses as separators; redirections (2>&1, >file,
// &>file), which are dropped with their target; heredoc bodies, read from the line after their unquoted << operator; and
// $( ), <( ) and backtick substitutions, whose commands run too and are lexed as commands of their own. A heredoc body is
// data, except that an unquoted delimiter's body has its substitutions run, and a body fed to a shell or to ssh is a script.
type lexer struct {
	s       string
	i       int
	segs    [][]string
	pending []heredoc
	ok      bool
}

type heredoc struct {
	delim  string
	tabs   bool // <<-: leading tabs are stripped from body lines
	quoted bool // <<'EOF', <<"EOF", <<\EOF: the body is not expanded
	script bool // the command reads its stdin as commands (bash, ssh host)
}

// split lexes s into its simple commands. ok is false on an unterminated quote or substitution, and the caller then
// refuses the command (PX1).
func split(s string) ([][]string, bool) {
	lx := &lexer{s: s, ok: true}
	lx.run(false)
	return lx.segs, lx.ok
}

// run lexes until the end of s, or, when inSub, until the ) that closes a $( substitution (consumed).
func (lx *lexer) run(inSub bool) {
	var cur []string
	var word strings.Builder
	inWord, depth, dropNext := false, 0, false
	flushWord := func() {
		if inWord {
			if dropNext {
				dropNext = false // a redirection's target
			} else {
				cur = append(cur, word.String())
			}
			word.Reset()
			inWord = false
		}
	}
	flushSeg := func() {
		flushWord()
		if len(cur) > 0 {
			lx.segs = append(lx.segs, cur)
			cur = nil
		}
	}
	defer flushSeg()
	s := lx.s
	for lx.i < len(s) {
		c := s[lx.i]
		switch {
		case c == '\'':
			j := strings.IndexByte(s[lx.i+1:], '\'')
			if j < 0 {
				lx.ok = false
				lx.i = len(s)
				return
			}
			word.WriteString(s[lx.i+1 : lx.i+1+j])
			inWord = true
			lx.i += j + 2
		case c == '"':
			lx.i++
			lx.doubleQuoted(&word)
			inWord = true
		case c == '\\' && lx.i+1 < len(s):
			if s[lx.i+1] != '\n' {
				word.WriteByte(s[lx.i+1])
				inWord = true
			}
			lx.i += 2
		case c == '$' && strings.HasPrefix(s[lx.i:], "$(("):
			lx.arithmetic(&word)
			inWord = true
		case c == '$' && strings.HasPrefix(s[lx.i:], "$("):
			lx.i += 2
			lx.substitution()
			word.WriteString("$(…)")
			inWord = true
		case c == '`':
			lx.backtick()
			word.WriteString("`…`")
			inWord = true
		case c == '#' && !inWord:
			for lx.i < len(s) && s[lx.i] != '\n' {
				lx.i++
			}
		case c == '<' && strings.HasPrefix(s[lx.i:], "<<<"):
			flushWord()
			lx.i += 3
		case c == '<' && strings.HasPrefix(s[lx.i:], "<<"):
			flushWord()
			lx.i += 2
			lx.heredocOperator(cur)
		case (c == '<' || c == '>') && strings.HasPrefix(s[lx.i+1:], "("):
			lx.i += 2 // process substitution
			lx.substitution()
			word.WriteString("<(…)")
			inWord = true
		case c == '<' || c == '>' || c == '&' && strings.HasPrefix(s[lx.i:], "&>"):
			if inWord && strings.Trim(word.String(), "0123456789") == "" {
				word.Reset() // the fd number of 2>&1
				inWord = false
			}
			flushWord()
			lx.redirectionOperator()
			dropNext = true
		case c == '\n':
			flushSeg()
			lx.i++
			lx.skipHeredocBodies(inSub)
		case c == '(':
			flushSeg()
			depth++
			lx.i++
		case c == ')':
			flushSeg()
			lx.i++
			if depth == 0 && inSub {
				return
			}
			if depth > 0 {
				depth--
			}
		case c == ';' || c == '&' || c == '|':
			flushSeg()
			lx.i++
		case c == ' ' || c == '\t':
			flushWord()
			lx.i++
		default:
			word.WriteByte(c)
			inWord = true
			lx.i++
		}
	}
	if inSub {
		lx.ok = false
	}
}

// doubleQuoted reads a double-quoted string's body after its opening quote, into word; substitutions inside it are
// lexed as commands.
func (lx *lexer) doubleQuoted(word *strings.Builder) {
	s := lx.s
	for lx.i < len(s) {
		c := s[lx.i]
		switch {
		case c == '"':
			lx.i++
			return
		case c == '\\' && lx.i+1 < len(s) && strings.IndexByte("\"\\$`\n", s[lx.i+1]) >= 0:
			word.WriteByte(s[lx.i+1])
			lx.i += 2
		case c == '$' && strings.HasPrefix(s[lx.i:], "$(("):
			lx.arithmetic(word)
		case c == '$' && strings.HasPrefix(s[lx.i:], "$("):
			lx.i += 2
			lx.substitution()
			word.WriteString("$(…)")
		case c == '`':
			lx.backtick()
			word.WriteString("`…`")
		default:
			word.WriteByte(c)
			lx.i++
		}
	}
	lx.ok = false
}

// redirectionOperator consumes one redirection operator: < > >> >& >| <& <> &> &>>.
func (lx *lexer) redirectionOperator() {
	s := lx.s
	if s[lx.i] == '&' {
		lx.i++
	}
	lx.i++
	if lx.i < len(s) && strings.IndexByte(">&|", s[lx.i]) >= 0 {
		lx.i++
	}
	for lx.i < len(s) && (s[lx.i] == ' ' || s[lx.i] == '\t') {
		lx.i++
	}
}

// substitution lexes the commands of a $( ) whose $( has been consumed, through its closing ).
func (lx *lexer) substitution() {
	sub := &lexer{s: lx.s, i: lx.i, ok: true}
	sub.run(true)
	lx.segs = append(lx.segs, sub.segs...)
	lx.i = sub.i
	lx.ok = lx.ok && sub.ok
}

// backtick lexes the commands of a `…` substitution, through its closing backtick.
func (lx *lexer) backtick() {
	s := lx.s
	j := lx.i + 1
	var body strings.Builder
	for ; j < len(s) && s[j] != '`'; j++ {
		if s[j] == '\\' && j+1 < len(s) {
			j++
		}
		body.WriteByte(s[j])
	}
	if j >= len(s) {
		lx.ok = false
		lx.i = len(s)
		return
	}
	segs, ok := split(body.String())
	lx.segs = append(lx.segs, segs...)
	lx.ok = lx.ok && ok
	lx.i = j + 1
}

// arithmetic copies a $(( )) expression into word: its << is a shift, not a heredoc.
func (lx *lexer) arithmetic(word *strings.Builder) {
	s := lx.s
	depth := 0
	for lx.i < len(s) {
		c := s[lx.i]
		if c == '$' && strings.HasPrefix(s[lx.i:], "$(") && !strings.HasPrefix(s[lx.i:], "$((") && depth > 0 {
			lx.i += 2
			lx.substitution()
			word.WriteString("$(…)")
			continue
		}
		if c == '`' && depth > 0 {
			lx.backtick()
			continue
		}
		word.WriteByte(c)
		lx.i++
		if c == '(' {
			depth++
		} else if c == ')' {
			depth--
			if depth == 0 {
				return
			}
		}
	}
	lx.ok = false
}

// heredocOperator reads the delimiter after an unquoted << (consumed): <<EOF, <<-EOF, <<'EOF', <<"EOF", <<\EOF. cur is the
// command's words so far, which decide whether the body is a script.
func (lx *lexer) heredocOperator(cur []string) {
	s := lx.s
	h := heredoc{}
	if lx.i < len(s) && s[lx.i] == '-' {
		h.tabs = true
		lx.i++
	}
	for lx.i < len(s) && (s[lx.i] == ' ' || s[lx.i] == '\t') {
		lx.i++
	}
	var d strings.Builder
	for lx.i < len(s) && strings.IndexByte(" \t\n;&|()<>", s[lx.i]) < 0 {
		switch c := s[lx.i]; c {
		case '\'', '"':
			j := strings.IndexByte(s[lx.i+1:], c)
			if j < 0 {
				lx.ok = false
				lx.i = len(s)
				return
			}
			d.WriteString(s[lx.i+1 : lx.i+1+j])
			h.quoted = true
			lx.i += j + 2
		case '\\':
			if lx.i+1 < len(s) {
				d.WriteByte(s[lx.i+1])
			}
			h.quoted = true
			lx.i += 2
		default:
			d.WriteByte(c)
			lx.i++
		}
	}
	if d.Len() > 0 {
		h.delim, h.script = d.String(), readsScript(cur)
		lx.pending = append(lx.pending, h)
	}
}

// skipHeredocBodies reads, after a newline, the body of each heredoc opened on the line just ended. A body ends at its
// delimiter alone on a line or, inside a $( ) (inSub), at the delimiter followed by the ) that closes it. A script body is
// lexed as commands; an unquoted delimiter's body has its substitutions lexed; any other body is skipped.
func (lx *lexer) skipHeredocBodies(inSub bool) {
	s := lx.s
	for _, h := range lx.pending {
		start := lx.i
		bodyEnd := len(s)
		for lx.i < len(s) {
			end := strings.IndexByte(s[lx.i:], '\n')
			line := s[lx.i:]
			if end >= 0 {
				line = s[lx.i : lx.i+end]
			}
			t := line
			if h.tabs {
				t = strings.TrimLeft(t, "\t")
			}
			if t == h.delim {
				bodyEnd = lx.i
				lx.i += len(line)
				if end >= 0 {
					lx.i++
				}
				break
			}
			if inSub && strings.HasPrefix(t, h.delim+")") {
				bodyEnd = lx.i
				lx.i += len(line) - len(t) + len(h.delim)
				break
			}
			if end < 0 {
				lx.i = len(s)
				break
			}
			lx.i += end + 1
		}
		body := s[start:min(bodyEnd, len(s))]
		switch {
		case h.script:
			segs, ok := split(body)
			lx.segs = append(lx.segs, segs...)
			lx.ok = lx.ok && ok
		case !h.quoted:
			lx.expandBody(body)
		}
	}
	lx.pending = nil
}

// expandBody lexes the substitutions in an unquoted heredoc's body, which the shell runs while it expands the body.
func (lx *lexer) expandBody(body string) {
	sub := &lexer{s: body, ok: true}
	var word strings.Builder
	for sub.i < len(body) {
		switch c := body[sub.i]; {
		case c == '\\':
			sub.i += 2
		case strings.HasPrefix(body[sub.i:], "$(("):
			sub.arithmetic(&word)
		case strings.HasPrefix(body[sub.i:], "$("):
			sub.i += 2
			sub.substitution()
		case c == '`':
			sub.backtick()
		default:
			sub.i++
		}
	}
	lx.segs = append(lx.segs, sub.segs...)
	lx.ok = lx.ok && sub.ok
}

// readsScript reports whether a command reads its stdin as commands: a shell with no -c and no script file, or ssh with no
// remote command or with a remote shell of that kind (ssh host bash -s).
func readsScript(words []string) bool {
	for len(words) > 0 && assignRe.MatchString(words[0]) {
		words = words[1:]
	}
	if len(words) == 0 {
		return false
	}
	base := filepath.Base(words[0])
	if base == "ssh" {
		rest := skipOptions(words[1:], sshArgOpts)
		return len(rest) == 1 || len(rest) > 1 && readsScript(rest[1:])
	}
	switch base {
	case "bash", "sh", "zsh", "dash", "ksh":
	default:
		return false
	}
	for i := 1; i < len(words); i++ {
		w := words[i]
		switch {
		case w == "-o" || w == "+o" || w == "-O" || w == "+O" || w == "--rcfile" || w == "--init-file":
			i++
		case strings.HasPrefix(w, "--"):
		case strings.HasPrefix(w, "-") || strings.HasPrefix(w, "+"):
			if strings.Contains(w[1:], "c") {
				return false
			}
		default:
			return false // a script file reads the heredoc as its stdin
		}
	}
	return true
}

var assignRe = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*=`)

// reserved are shell words that can precede a command in the same simple-command position.
var reserved = map[string]bool{"{": true, "}": true, "!": true, "if": true, "then": true, "else": true, "elif": true,
	"do": true, "while": true, "until": true, "fi": true, "done": true}

// wrappers run the rest of their words as a command. The value lists the short options that take a value, and positional
// is how many words after the options are the wrapper's own (timeout's duration) before the command starts.
var wrappers = map[string]struct {
	argOpts    string
	positional int
}{
	"sudo": {"ugCDhpUrtT", 0}, "env": {"uCS", 0}, "nice": {"n", 0}, "timeout": {"sk", 1}, "nohup": {"", 0},
	"time": {"fo", 0}, "command": {"", 0}, "exec": {"a", 0}, "caffeinate": {"tw", 0},
}

// skipOptions drops the leading options of an argument list, consuming the value of an option in argOpts (as the next
// word, or the rest of its cluster). Long options are taken as --name or --name=value. It stops at -- (consumed).
func skipOptions(words []string, argOpts string) []string {
	for len(words) > 0 {
		w := words[0]
		if w == "--" {
			return words[1:]
		}
		if !strings.HasPrefix(w, "-") || w == "-" {
			return words
		}
		words = words[1:]
		if strings.HasPrefix(w, "--") {
			continue
		}
		for k := 1; k < len(w); k++ {
			if strings.IndexByte(argOpts, w[k]) >= 0 {
				if k == len(w)-1 && len(words) > 0 {
					words = words[1:]
				}
				break
			}
		}
	}
	return words
}

// commands expands a command line into the segments it runs: assignments are lifted off each segment, reserved words and
// wrappers (env, sudo, timeout, `repotool timing-lock run … --`) are unwrapped, and `bash -c '…'` and `ssh host …` are parsed
// inside, to depth 4. An `export NAME=value` applies to the segments after it.
func commands(s string) ([]segment, bool) {
	return commandsDepth(s, 0, map[string]string{})
}

func commandsDepth(s string, depth int, exported map[string]string) ([]segment, bool) {
	segs, ok := split(s)
	if !ok || depth > 4 {
		return nil, false
	}
	if exported == nil {
		exported = map[string]string{}
	}
	var out []segment
	for _, words := range segs {
		env := make(map[string]string, len(exported))
		maps.Copy(env, exported)
		seg := segment{env: env}
		for len(words) > 0 {
			words = liftEnv(words, seg.env)
			if len(words) == 0 {
				break
			}
			base := filepath.Base(words[0])
			if reserved[words[0]] {
				words = words[1:]
				continue
			}
			if w, ok := wrappers[base]; ok {
				words = skipOptions(words[1:], w.argOpts)
				if w.positional <= len(words) {
					words = words[w.positional:]
				}
				continue
			}
			if timingLockRun(base, words) {
				if i := slices.Index(words, "--"); i >= 0 {
					words = words[i+1:]
					continue
				}
			}
			break
		}
		if len(words) == 0 {
			continue
		}
		base := filepath.Base(words[0])
		if base == "export" {
			for _, w := range words[1:] {
				if assignRe.MatchString(w) {
					k, v, _ := strings.Cut(w, "=")
					exported[k] = v
				}
			}
			continue
		}
		if inner, ok := shellScript(base, words); ok {
			sub, subOK := commandsDepth(inner, depth+1, maps.Clone(seg.env))
			if !subOK {
				return nil, false
			}
			out = append(out, sub...)
			continue
		}
		if base == "ssh" {
			if remote := sshRemote(words); remote != "" {
				sub, subOK := commandsDepth(remote, depth+1, map[string]string{})
				if !subOK {
					return nil, false
				}
				out = append(out, sub...)
			}
			continue
		}
		seg.words = words
		out = append(out, seg)
	}
	return out, true
}

// timingLockRun reports whether words start the timing-lock wrapper, whose command follows `--`: `repotool timing-lock run`,
// as a built binary or `go run ./cmd/repotool`, or the older `[python3] timing_lock.py`.
func timingLockRun(base string, words []string) bool {
	if strings.HasSuffix(base, "timing_lock.py") || (strings.HasPrefix(base, "python") && len(words) > 1 && strings.HasSuffix(words[1], "timing_lock.py")) {
		return true
	}
	if base == "go" && len(words) > 2 && words[1] == "run" {
		words = words[2:]
		i := slices.IndexFunc(words, func(w string) bool { return filepath.Base(w) == "repotool" })
		if i < 0 {
			return false
		}
		words = words[i:]
	} else if base != "repotool" {
		return false
	}
	return len(words) > 2 && words[1] == "timing-lock" && words[2] == "run"
}

func liftEnv(words []string, env map[string]string) []string {
	for len(words) > 0 && assignRe.MatchString(words[0]) {
		k, v, _ := strings.Cut(words[0], "=")
		env[k] = v
		words = words[1:]
	}
	return words
}

// shellScript returns the script of `bash|sh|zsh|dash|ksh [options] -c SCRIPT`: the c may share a cluster (-lc, -ec),
// long options (--norc, --login) and -o/+o pairs may come first.
func shellScript(base string, words []string) (string, bool) {
	switch base {
	case "bash", "sh", "zsh", "dash", "ksh":
	default:
		return "", false
	}
	for i := 1; i < len(words); i++ {
		w := words[i]
		switch {
		case w == "--":
			return "", false
		case w == "--rcfile" || w == "--init-file":
			i++
		case strings.HasPrefix(w, "--"):
		case w == "-o" || w == "+o" || w == "-O" || w == "+O":
			i++
		case strings.HasPrefix(w, "-") || strings.HasPrefix(w, "+"):
			if strings.Contains(w[1:], "c") && i+1 < len(words) {
				return words[i+1], true
			}
		default:
			return "", false // a script file, not -c
		}
	}
	return "", false
}

// sshArgOpts are ssh's options that take a value.
const sshArgOpts = "BbcDEeFIiJLlmOopQRSWw"

// sshRemote returns the command an ssh invocation runs on the remote host. ssh joins its remaining words with spaces and
// the remote shell splits that string again, so the join is what runs there: `ssh host git commit -m "a b"` sends
// `git commit -m a b`.
func sshRemote(words []string) string {
	rest := skipOptions(words[1:], sshArgOpts)
	if len(rest) < 2 {
		return ""
	}
	return strings.Join(rest[1:], " ")
}
