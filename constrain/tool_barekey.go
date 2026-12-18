package constrain

import (
	"fmt"
	"slices"
	"strings"
)

// BareKeyToolCallsGrammar is NamedToolCallsGrammar for a family that writes the arguments as an object with unquoted keys
// and its strings between copies of one marker, unescaped (Gemma 4's `{city:<|"|>Paris<|"|>,days:3}`). The arguments are
// held to each tool's schema as a JSON object's would be, and no whitespace is written between them. A tool whose property
// names or string literals this form cannot write (a name holding a colon, an enum value holding the marker) is an error.
// The marker must hold a double quote and not repeat its first byte.
func BareKeyToolCallsGrammar(tools []ToolSpec, marker string, wrap func(name string) (prefix, suffix string)) (Grammar, error) {
	if !strings.Contains(marker, `"`) || strings.Contains(marker[1:], marker[:1]) {
		return nil, fmt.Errorf("constrain: string marker %q holds no double quote or repeats its first byte", marker)
	}
	for _, t := range tools {
		if err := bareKeyWritable(toolArgsNode(t.Parameters, 0), marker, map[*node]bool{}); err != nil {
			return nil, fmt.Errorf("constrain: tool %q: %w", t.Name, err)
		}
	}
	return namedCalls(tools, func(root *node) stepGrammar {
		return &bareKeyGrammar{inner: &schemaGrammar{root: root}, marker: marker}
	}, wrap)
}

// bareKeyWritable reports the first property name or literal under n the form cannot write.
func bareKeyWritable(n *node, marker string, seen map[*node]bool) error {
	if n == nil || seen[n] {
		return nil
	}
	seen[n] = true
	for _, p := range n.props {
		for i := range len(p.name) {
			if !bareKeyByte(p.name[i], i == 0) {
				return fmt.Errorf("property name %q cannot be written unquoted", p.name)
			}
		}
		if p.name == "" || strings.HasSuffix(p.name, " ") {
			return fmt.Errorf("property name %q cannot be written unquoted", p.name)
		}
		if err := bareKeyWritable(p.schema, marker, seen); err != nil {
			return err
		}
	}
	quoted := string(appendEscaped(nil, marker))
	for _, lit := range n.enum {
		if lit[0] == '{' || lit[0] == '[' || strings.Contains(string(lit), quoted) {
			return fmt.Errorf("literal %s cannot be written between %s markers", lit, marker)
		}
	}
	if err := bareKeyWritable(n.items, marker, seen); err != nil {
		return err
	}
	for _, alt := range n.alts {
		if err := bareKeyWritable(alt, marker, seen); err != nil {
			return err
		}
	}
	return nil
}

// bareKeyByte reports whether b can stand in an unquoted key: none of the form's own punctuation, no byte JSON would
// escape, and no '<', which may open a marker.
func bareKeyByte(b byte, first bool) bool {
	return b >= 0x20 && !strings.ContainsRune(`{}[],:"\<`, rune(b)) && !(first && b == ' ')
}

// bareKeyGrammar reads the bare-key form and steps inner over the JSON it stands for.
type bareKeyGrammar struct {
	inner  *schemaGrammar
	marker string
	bareKeyState
	saved bareKeyState
	probe schemaGrammar // peek's scratch copy of inner
}

type bareKeyState struct {
	mode  bareKeyMode
	held  int // bytes of marker matched: the opening one in bkOpen, a possible closing one in bkString
	space bool
}

type bareKeyMode uint8

const (
	bkValue  bareKeyMode = iota // punctuation, numbers and the true/false/null literals, which read as JSON does
	bkKey                       // inside a key; space: its last byte is a space
	bkOpen                      // inside a string's opening marker
	bkString                    // inside a string; held bytes of it may begin the closing marker
)

func (g *bareKeyGrammar) Reset() {
	g.inner.Reset()
	g.bareKeyState = bareKeyState{}
}

func (g *bareKeyGrammar) Clone() Grammar {
	c := *g
	c.inner = g.inner.Clone().(*schemaGrammar)
	c.probe = schemaGrammar{}
	return &c
}

func (g *bareKeyGrammar) CanEnd() bool { return g.mode == bkValue && g.inner.CanEnd() }

// InPlainString: a token with no quote, backslash or control byte is legal in a string here whenever it is in the JSON
// string inner is in and no part of a closing marker is pending: the marker holds a quote, so such a token cannot close it.
func (g *bareKeyGrammar) InPlainString() bool {
	return g.mode == bkString && g.held == 0 && g.inner.InPlainString()
}

func (g *bareKeyGrammar) TryBytes(bs []byte) bool {
	g.snapshot()
	ok := !slices.ContainsFunc(bs, func(b byte) bool { return !g.step(b) })
	g.restore()
	return ok
}

func (g *bareKeyGrammar) Commit(bs []byte) {
	for _, b := range bs {
		g.step(b)
	}
}

func (g *bareKeyGrammar) snapshot() {
	g.saved = g.bareKeyState
	g.inner.snapshot()
}

func (g *bareKeyGrammar) restore() {
	g.bareKeyState = g.saved
	g.inner.restore()
}

func (g *bareKeyGrammar) step(b byte) bool {
	switch g.mode {
	case bkKey:
		if b == ':' {
			g.mode = bkValue
			return !g.space && g.inner.step('"') && g.inner.step(':')
		}
		g.space = b == ' '
		return bareKeyByte(b, false) && g.inner.step(b)
	case bkOpen:
		if b != g.marker[g.held] {
			return false
		}
		if g.held++; g.held == len(g.marker) {
			g.mode, g.held = bkString, 0
			return g.inner.step('"')
		}
		return true
	case bkString:
		return g.stringStep(b)
	}
	switch {
	case isWS(b) || b == '"':
		return false
	case g.inner.awaitsKey() && b != '}':
		g.mode, g.space = bkKey, false
		return bareKeyByte(b, true) && g.inner.step('"') && g.inner.step(b)
	case b == g.marker[0]:
		g.mode, g.held = bkOpen, 1
		return g.peek(`"`)
	}
	return g.inner.step(b)
}

// stringStep reads one byte of a string. Bytes that may begin the closing marker are held back from inner until the next
// byte decides, and only while one of the two readings is still open, so a held byte is never a dead end.
func (g *bareKeyGrammar) stringStep(b byte) bool {
	if b == g.marker[g.held] {
		if g.held++; g.held == len(g.marker) {
			g.mode, g.held = bkValue, 0
			return g.inner.step('"')
		}
		return g.inner.InPlainString() || g.peek(`"`) || g.peek(g.marker[:g.held])
	}
	held := g.marker[:g.held]
	g.held = 0
	for i := range len(held) {
		if !g.stepContent(held[i]) {
			return false
		}
	}
	if b == g.marker[0] {
		return g.stringStep(b)
	}
	return g.stepContent(b)
}

// stepContent steps inner over the JSON spelling of one byte of string content.
func (g *bareKeyGrammar) stepContent(b byte) bool {
	var buf [6]byte
	for _, c := range appendEscapedByte(buf[:0], b) {
		if !g.inner.step(c) {
			return false
		}
	}
	return true
}

// peek reports whether inner accepts s next: `"` as itself, anything else as string content. TryBytes cannot be used
// here: it would overwrite the snapshot this grammar's own TryBytes holds.
func (g *bareKeyGrammar) peek(s string) bool {
	p := &g.probe
	p.root, p.done, p.ws = g.inner.root, g.inner.done, g.inner.ws
	p.stack = append(p.stack[:0], g.inner.stack...)
	p.wide = append(p.wide[:0], g.inner.wide...)
	if s == `"` {
		return p.step('"')
	}
	var buf [6]byte
	for i := range len(s) {
		for _, c := range appendEscapedByte(buf[:0], s[i]) {
			if !p.step(c) {
				return false
			}
		}
	}
	return true
}

func appendEscaped(dst []byte, s string) []byte {
	for i := range len(s) {
		dst = appendEscapedByte(dst, s[i])
	}
	return dst
}

// appendEscapedByte appends the JSON string spelling of b, the one encodeLiteral gives an enum's literals.
func appendEscapedByte(dst []byte, b byte) []byte {
	const hex = "0123456789abcdef"
	switch b {
	case '"', '\\':
		return append(dst, '\\', b)
	case '\b':
		return append(dst, '\\', 'b')
	case '\f':
		return append(dst, '\\', 'f')
	case '\n':
		return append(dst, '\\', 'n')
	case '\r':
		return append(dst, '\\', 'r')
	case '\t':
		return append(dst, '\\', 't')
	}
	if b < 0x20 {
		return append(dst, '\\', 'u', '0', '0', hex[b>>4], hex[b&15])
	}
	return append(dst, b)
}
