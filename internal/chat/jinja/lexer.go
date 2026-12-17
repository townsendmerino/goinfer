package jinja

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// piece is one part of a template's source: literal text, or the inside of a {{ }} or {% %} tag. Comments are dropped
// once their whitespace control has been applied.
type piece struct {
	kind  pieceKind
	text  string // the literal text, or the tag's inside without its delimiters and control marks
	line  int
	toks  []token // a tag's expression tokens
	ltrim bool    // the tag opened with {{- / {%- / {#-
	rtrim bool    // the tag closed with -}} / -%} / -#}
	plusL bool    // {%+: lstrip_blocks does not apply
	plusR bool    // +%}: trim_blocks does not apply
}

type pieceKind int

const (
	pText pieceKind = iota
	pOutput
	pBlock
	pComment
)

// split cuts src into pieces and applies whitespace control as Hugging Face's environment sets it (trim_blocks and
// lstrip_blocks on): "-" strips all whitespace on its side, a block or comment tag drops the first newline after it, and
// a block or comment tag alone on its line takes the line's leading spaces and tabs with it.
func split(src string) ([]piece, error) {
	var ps []piece
	line := 1
	for len(src) > 0 {
		i := strings.Index(src, "{")
		for i >= 0 && (i+1 >= len(src) || !strings.ContainsRune("{%#", rune(src[i+1]))) {
			j := strings.Index(src[i+1:], "{")
			if j < 0 {
				i = -1
				break
			}
			i += j + 1
		}
		if i < 0 {
			ps = append(ps, piece{kind: pText, text: src, line: line})
			break
		}
		if i > 0 {
			ps = append(ps, piece{kind: pText, text: src[:i], line: line})
			line += strings.Count(src[:i], "\n")
		}
		open := src[i+1]
		src = src[i+2:]
		p := piece{line: line}
		switch open {
		case '{':
			p.kind = pOutput
		case '%':
			p.kind = pBlock
		default:
			p.kind = pComment
		}
		if len(src) > 0 && src[0] == '-' {
			p.ltrim, src = true, src[1:]
		} else if len(src) > 0 && src[0] == '+' {
			p.plusL, src = true, src[1:]
		}
		var end int
		var err error
		if p.kind == pComment {
			end = strings.Index(src, "#}")
			if end < 0 {
				return nil, fmt.Errorf("line %d: unclosed comment", line)
			}
			p.text = src[:end]
		} else {
			closer := "}}"
			if p.kind == pBlock {
				closer = "%}"
			}
			p.toks, end, err = lexTag(src, closer, line)
			if err != nil {
				return nil, err
			}
			p.text = src[:end]
		}
		body := p.text
		if strings.HasSuffix(body, "-") {
			p.rtrim, p.text = true, body[:len(body)-1]
		} else if strings.HasSuffix(body, "+") && p.kind != pOutput {
			p.plusR, p.text = true, body[:len(body)-1]
		}
		line += strings.Count(src[:end+2], "\n")
		src = src[end+2:]
		ps = append(ps, p)
	}
	applyWhitespace(ps)
	out := ps[:0]
	for _, p := range ps {
		if p.kind == pComment || (p.kind == pText && p.text == "") {
			continue
		}
		out = append(out, p)
	}
	return out, nil
}

// applyWhitespace trims the text pieces around each tag in place. Each cut is decided on the source text, as Jinja's
// lexer decides it, then both ends of a piece are cut at once.
func applyWhitespace(ps []piece) {
	lo := make([]int, len(ps))
	hi := make([]int, len(ps))
	for i, p := range ps {
		hi[i] = len(p.text)
	}
	for i, p := range ps {
		if p.kind == pText {
			continue
		}
		block := p.kind != pOutput
		if i > 0 && ps[i-1].kind == pText {
			prev := ps[i-1].text
			switch {
			case p.ltrim:
				hi[i-1] = len(strings.TrimRightFunc(prev, unicode.IsSpace))
			case block && !p.plusL:
				// lstrip_blocks: the spaces and tabs between the line's start and the tag go.
				k := strings.LastIndexByte(prev, '\n')
				if strings.Trim(prev[k+1:], " \t") == "" && (k >= 0 || i-1 == 0) {
					hi[i-1] = k + 1
				}
			}
		}
		if i+1 < len(ps) && ps[i+1].kind == pText {
			next := ps[i+1].text
			switch {
			case p.rtrim:
				lo[i+1] = len(next) - len(strings.TrimLeftFunc(next, unicode.IsSpace))
			case block && !p.plusR:
				// trim_blocks: the first newline after a block tag goes.
				if strings.HasPrefix(next, "\r\n") {
					lo[i+1] = 2
				} else if strings.HasPrefix(next, "\n") {
					lo[i+1] = 1
				}
			}
		}
	}
	for i := range ps {
		if ps[i].kind != pText {
			continue
		}
		if lo[i] >= hi[i] {
			ps[i].text = ""
		} else {
			ps[i].text = ps[i].text[lo[i]:hi[i]]
		}
	}
}

// token is one lexeme of an expression.
type token struct {
	kind tokKind
	s    string // a name, an operator, or a string literal's decoded value
	num  any    // int64 or float64 for a number
	line int
}

type tokKind int

const (
	tName tokKind = iota
	tString
	tNumber
	tOp
	tEOF
)

// ops lists the operators, longest first so "//" is not read as two "/".
var ops = []string{"**", "//", "==", "!=", "<=", ">=", "+", "-", "*", "/", "%", "~", "|", ".", ",", ":", "(", ")", "[", "]", "{", "}", "<", ">", "="}

// lexTag reads expression tokens from src up to closer at the top level (outside string literals), and returns them
// with closer's offset. A "-" or "+" just before closer is left for the caller to read as whitespace control.
func lexTag(src, closer string, line int) ([]token, int, error) {
	var toks []token
	i := 0
	for {
		for i < len(src) && (src[i] == ' ' || src[i] == '\t' || src[i] == '\n' || src[i] == '\r') {
			if src[i] == '\n' {
				line++
			}
			i++
		}
		if i >= len(src) {
			return nil, 0, fmt.Errorf("line %d: tag not closed with %q", line, closer)
		}
		if strings.HasPrefix(src[i:], closer) {
			toks = append(toks, token{kind: tEOF, line: line})
			return toks, i, nil
		}
		if (src[i] == '-' || src[i] == '+') && strings.HasPrefix(src[i+1:], closer) {
			toks = append(toks, token{kind: tEOF, line: line})
			return toks, i + 1, nil
		}
		c := src[i]
		switch {
		case c == '\'' || c == '"':
			s, n, err := lexString(src[i:])
			if err != nil {
				return nil, 0, fmt.Errorf("line %d: %w", line, err)
			}
			toks = append(toks, token{kind: tString, s: s, line: line})
			line += strings.Count(src[i:i+n], "\n")
			i += n
		case c >= '0' && c <= '9':
			j := i
			for j < len(src) && (src[j] >= '0' && src[j] <= '9' || src[j] == '_') {
				j++
			}
			isFloat := false
			if j+1 < len(src) && src[j] == '.' && src[j+1] >= '0' && src[j+1] <= '9' {
				isFloat = true
				j++
				for j < len(src) && src[j] >= '0' && src[j] <= '9' {
					j++
				}
			}
			if j < len(src) && (src[j] == 'e' || src[j] == 'E') {
				k := j + 1
				if k < len(src) && (src[k] == '+' || src[k] == '-') {
					k++
				}
				if k < len(src) && src[k] >= '0' && src[k] <= '9' {
					isFloat = true
					j = k
					for j < len(src) && src[j] >= '0' && src[j] <= '9' {
						j++
					}
				}
			}
			lit := strings.ReplaceAll(src[i:j], "_", "")
			var num any
			if isFloat {
				var f float64
				if _, err := fmt.Sscan(lit, &f); err != nil {
					return nil, 0, fmt.Errorf("line %d: bad number %q", line, lit)
				}
				num = f
			} else {
				var n int64
				if _, err := fmt.Sscan(lit, &n); err != nil {
					return nil, 0, fmt.Errorf("line %d: bad number %q", line, lit)
				}
				num = n
			}
			toks = append(toks, token{kind: tNumber, num: num, line: line})
			i = j
		case c == '_' || isLetter(src[i:]):
			j := i
			for j < len(src) {
				r, n := utf8.DecodeRuneInString(src[j:])
				if r != '_' && !unicode.IsLetter(r) && !unicode.IsDigit(r) {
					break
				}
				j += n
			}
			toks = append(toks, token{kind: tName, s: src[i:j], line: line})
			i = j
		default:
			matched := false
			for _, op := range ops {
				if strings.HasPrefix(src[i:], op) {
					toks = append(toks, token{kind: tOp, s: op, line: line})
					i += len(op)
					matched = true
					break
				}
			}
			if !matched {
				return nil, 0, fmt.Errorf("line %d: unexpected character %q", line, src[i])
			}
		}
	}
}

func isLetter(s string) bool {
	r, _ := utf8.DecodeRuneInString(s)
	return unicode.IsLetter(r)
}

// lexString decodes the Python string literal at the start of s and returns its value and length in bytes.
func lexString(s string) (string, int, error) {
	q := s[0]
	var b strings.Builder
	for i := 1; i < len(s); i++ {
		c := s[i]
		switch {
		case c == q:
			return b.String(), i + 1, nil
		case c == '\\' && i+1 < len(s):
			i++
			switch e := s[i]; e {
			case 'n':
				b.WriteByte('\n')
			case 't':
				b.WriteByte('\t')
			case 'r':
				b.WriteByte('\r')
			case '0':
				b.WriteByte(0)
			case 'b':
				b.WriteByte('\b')
			case 'f':
				b.WriteByte('\f')
			case '\\', '\'', '"':
				b.WriteByte(e)
			case '\n':
				// a backslash-newline continues the literal
			case 'x', 'u', 'U':
				n := map[byte]int{'x': 2, 'u': 4, 'U': 8}[e]
				if i+n >= len(s) {
					return "", 0, fmt.Errorf("short \\%c escape", e)
				}
				r, err := strconv.ParseUint(s[i+1:i+1+n], 16, 32)
				if err != nil {
					return "", 0, fmt.Errorf("bad \\%c escape", e)
				}
				b.WriteRune(rune(r))
				i += n
			default:
				b.WriteByte('\\')
				b.WriteByte(e)
			}
		default:
			b.WriteByte(c)
		}
	}
	return "", 0, fmt.Errorf("unterminated string literal")
}
