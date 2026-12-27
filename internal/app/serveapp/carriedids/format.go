package carriedids

import (
	"strings"

	"github.com/townsendmerino/goinfer/chat"
)

// Format is the closed list of differences between a reply's own bytes and the template's render of its turn that are
// template-owned formatting, not content. A carried turn whose bytes differ from the render only by these keeps its ids, the
// model's bytes taking the place of the template's for that span; any other difference falls back.
//
//  1. A run of newlines next to a reasoning or tool-call delimiter (the template writes its own newlines around
//     reasoning tags and before or after tool-call blocks, stripping the reply's own).
//  2. JSON whitespace inside a tool-call block, outside string literals and next to a structural character ({}[]:,): the
//     template writes its own separators around the call object.
//  3. Equivalent JSON string escapes for HTML/Jinja characters (<, >, &, ' versus \u003c, \u003e, \u0026, \u0027) inside
//     a tool-call string literal: standard Go json.Marshal and Jinja htmlsafe_json_dumps escape these characters on echo.
//
// Each whitespace run may be empty. Whitespace inside a JSON string, inside the reasoning or answer text, or anywhere
// else is content. Evidence: ids-carried-2026-10-15.md, "G-ids-3: graded".
type Format struct {
	ROpen, RClose string // the reasoning delimiters, "" when the template has none
	COpen, CClose string // the tool-call block's markers, "" when the family has no JSON call form
}

// NewFormat extracts the template's reasoning and tool-call formatting delimiters.
func NewFormat(tm *chat.Template) Format {
	if tm == nil {
		return Format{}
	}
	var f Format
	if r := tm.Reasoning(); r != nil {
		f.ROpen, f.RClose = r.Open(), r.Close()
	}
	if pre, suf, _, _, ok := tm.ToolCallWrapper(); ok && strings.TrimSpace(pre) != "" && strings.TrimSpace(suf) != "" {
		f.COpen, f.CClose = strings.TrimSpace(pre), strings.TrimSpace(suf)
	}
	return f
}

// HasDelimiter reports whether s contains at least one non-empty reasoning or tool-call delimiter of f.
func (f Format) HasDelimiter(s string) bool {
	for _, tag := range []string{f.ROpen, f.RClose, f.COpen, f.CClose} {
		if tag != "" && strings.Contains(s, tag) {
			return true
		}
	}
	return false
}

// Align walks d (the reply's bytes) against t from t's start. ok reports that d is consumed with every difference on the closed
// list; end is where d ends in t, at[i] is the byte of t that d[i] stands for (at[len(d)] == end), and differs reports that
// some difference was skipped. The first bytes must match: a difference before them would take in the template's bytes
// ahead of the reply (the newline after the assistant header, next to an opening delimiter). at grows with the walk, so a start whose
// first byte differs allocates nothing: a caller tries every start of a long text against every cached reply.
func (f Format) Align(d, t string) (end int, at []int, differs, ok bool) {
	i, j := 0, 0
	inCall, inStr, esc := false, false, false
	for i < len(d) {
		if j < len(t) && d[i] == t[j] {
			at = append(at, j)
			if c := d[i]; inStr {
				switch {
				case esc:
					esc = false
				case c == '\\':
					esc = true
				case c == '"':
					inStr = false
				}
			} else if inCall && c == '"' {
				inStr = true
			}
			i, j = i+1, j+1
			if !inStr && f.COpen != "" {
				if strings.HasSuffix(d[:i], f.COpen) {
					inCall = true
				} else if inCall && strings.HasSuffix(d[:i], f.CClose) {
					inCall = false
				}
			}
			continue
		}
		if i == 0 {
			return 0, nil, false, false
		}
		var wd, wt int
		switch {
		case inCall && inStr && !esc:
			var ok bool
			if wd, wt, ok = jsonHTMLEscapePair(d[i:], t[j:]); !ok {
				return 0, nil, false, false
			}
		case inCall && !inStr:
			wd, wt = wsRun(d, i, " \t\r\n"), wsRun(t, j, " \t\r\n")
			if (wd == 0 && wt == 0) || !(jsonStructural(prevNonWS(d, i)) || jsonStructural(nextByte(d, i+wd))) {
				return 0, nil, false, false
			}
		case !inStr && (f.ROpen != "" || f.COpen != ""):
			wd, wt = wsRun(d, i, "\n"), wsRun(t, j, "\n")
			if (wd == 0 && wt == 0) || !f.nearDelimiter(d, i, wd) || !f.nearDelimiter(t, j, wt) {
				return 0, nil, false, false
			}
		default:
			return 0, nil, false, false
		}
		for range wd {
			at = append(at, j)
		}
		i, j, differs = i+wd, j+wt, true
	}
	return j, append(at, j), differs, true
}

// nearDelimiter reports whether the newline run s[i:i+w], with the newlines just before it, touches a non-empty delimiter of f.
func (f Format) nearDelimiter(s string, i, w int) bool {
	lo := i
	for lo > 0 && s[lo-1] == '\n' {
		lo--
	}
	before, after := s[:lo], s[i+w:]
	for _, tag := range []string{f.ROpen, f.RClose, f.COpen, f.CClose} {
		if tag != "" && (strings.HasSuffix(before, tag) || strings.HasPrefix(after, tag)) {
			return true
		}
	}
	return false
}

func jsonHTMLEscapePair(d, t string) (wd, wt int, ok bool) {
	if len(d) > 0 && hasHTMLHexEscape(t, d[0]) {
		return 1, 6, true
	}
	if len(t) > 0 && hasHTMLHexEscape(d, t[0]) {
		return 6, 1, true
	}
	return 0, 0, false
}

func hasHTMLHexEscape(s string, c byte) bool {
	if len(s) < 6 || s[0] != '\\' || s[1] != 'u' || s[2] != '0' || s[3] != '0' {
		return false
	}
	switch c {
	case '<':
		return s[4] == '3' && (s[5] == 'c' || s[5] == 'C')
	case '>':
		return s[4] == '3' && (s[5] == 'e' || s[5] == 'E')
	case '&':
		return s[4] == '2' && s[5] == '6'
	case '\'':
		return s[4] == '2' && s[5] == '7'
	}
	return false
}

func wsRun(s string, i int, set string) int {
	n := 0
	for i+n < len(s) && strings.IndexByte(set, s[i+n]) >= 0 {
		n++
	}
	return n
}

func prevNonWS(s string, i int) byte {
	for i--; i >= 0; i-- {
		if strings.IndexByte(" \t\r\n", s[i]) < 0 {
			return s[i]
		}
	}
	return 0
}

func nextByte(s string, i int) byte {
	if i < len(s) {
		return s[i]
	}
	return 0
}

func jsonStructural(c byte) bool { return c != 0 && strings.IndexByte("{}[]:,", c) >= 0 }

// alignedAt is aligned for a reply whose bytes stand at at[] in the rendered text: each special piece on exactly one special
// segment, and no ordinary run over a special segment.
func (p *segPlan) alignedAt(at []int, ps []piece) bool {
	return p.alignedAtSpan(at, 0, 0, ps)
}

// alignedReplyAt is alignedAt for a verified ReplyCache entry: ordinary runs may cover template special segments
// strictly inside [minSp, maxSp) (the assistant turn's own diff span), never outside it (such as turn markers).
func (p *segPlan) alignedReplyAt(at []int, minSp, maxSp int, ps []piece) bool {
	return p.alignedAtSpan(at, minSp, maxSp, ps)
}

func (p *segPlan) alignedAtSpan(at []int, minSp, maxSp int, ps []piece) bool {
	x := 0
	for _, pc := range ps {
		a, b := at[x], at[x+len(pc.text)]
		if pc.special {
			i := p.segAt(a)
			if p.starts[i] != a || p.starts[i+1] != b || !p.segs[i].Special {
				return false
			}
		} else if b > a {
			for i := p.segAt(a); i < len(p.segs) && p.starts[i] < b; i++ {
				if p.segs[i].Special && !(minSp < maxSp && p.starts[i] >= minSp && p.starts[i+1] <= maxSp) {
					return false
				}
			}
		}
		x += len(pc.text)
	}
	return true
}
