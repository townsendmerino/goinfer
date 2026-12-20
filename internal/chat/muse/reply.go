package muse

import (
	"bytes"
	"encoding/json"
	"errors"
	"html"
	"regexp"
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

var (
	errUnnamedResult = errors.New("a tool result has no name and no matching tool_call_id")
	errArguments     = errors.New("tool call arguments must be a JSON object")
)

var markers = []string{Start, Message, EOM, EOT, EndOfText}

type state uint8

const (
	inHeader state = iota // reading "assistant to=NAME" up to <|message|>
	inBody
	between // after <|eom|>, waiting for <|start|>
	done
)

type route uint8

const (
	toContent route = iota
	toReasoning
	toCall
)

// Splitter separates a streamed reply, the model's continuation of "<|start|>assistant", into reasoning (the self
// channel), answer (commentary and user) and tool calls (a message addressed to a tool).
type Splitter struct {
	buf      string
	state    state
	header   strings.Builder
	first    bool // still in the reply's first header, which may turn out to be a bare answer
	route    route
	call     strings.Builder
	emitted  [2]bool // toContent, toReasoning
	started  bool    // the current message has emitted text
	reasoned bool
	answered bool
	calls    []chatcore.ToolCall
}

// NewSplitter returns a splitter at the start of a reply.
func NewSplitter() *Splitter { return &Splitter{first: true} }

// InReasoning reports whether the reply has reasoned and not yet answered or called a tool.
func (s *Splitter) InReasoning() bool { return s.reasoned && !s.answered }

// ToolCalls is the calls of the messages read so far, every parameter value as its text (TypeCalls types them).
func (s *Splitter) ToolCalls() []chatcore.ToolCall { return s.calls }

// holdback is the length of the tail of s that may be the start of a marker.
func holdback(s string) int {
	i := strings.LastIndexByte(s, '<')
	if i < 0 {
		return 0
	}
	for _, m := range markers {
		if len(s)-i < len(m) && strings.HasPrefix(m, s[i:]) {
			return len(s) - i
		}
	}
	return 0
}

func firstMarker(s string) (int, string) {
	best, bm := -1, ""
	for _, m := range markers {
		if i := strings.Index(s, m); i >= 0 && (best < 0 || i < best) {
			best, bm = i, m
		}
	}
	return best, bm
}

// Push feeds the next decoded chunk and returns the reasoning and answer text safe to emit.
func (s *Splitter) Push(chunk string) (reasoning, content string) {
	s.buf += chunk
	var out [2]strings.Builder
	for s.state != done {
		i, m := firstMarker(s.buf)
		if i < 0 {
			keep := holdback(s.buf)
			s.text(s.buf[:len(s.buf)-keep], &out)
			s.buf = s.buf[len(s.buf)-keep:]
			break
		}
		s.text(s.buf[:i], &out)
		s.buf = s.buf[i+len(m):]
		switch m {
		case Message:
			if s.state == inHeader {
				s.open(s.header.String())
			}
		case Start:
			s.close()
			s.state, s.first = inHeader, false
			s.header.Reset()
		case EOM:
			s.close()
		case EOT, EndOfText:
			s.close()
			s.state = done
		}
	}
	return out[toReasoning].String(), out[toContent].String()
}

// text takes a run that holds no marker.
func (s *Splitter) text(t string, out *[2]strings.Builder) {
	if t == "" {
		return
	}
	switch s.state {
	case inHeader:
		s.header.WriteString(t)
		if s.first && !couldBeHeader(s.header.String()) {
			s.state, s.first, s.route = inBody, false, toContent
			head := s.header.String()
			s.header.Reset()
			s.emit(head, out)
		}
	case between:
		if strings.TrimSpace(t) != "" { // a message with no header is an answer
			s.state, s.route, s.started = inBody, toContent, false
			s.emit(t, out)
		}
	case inBody:
		s.emit(t, out)
	}
}

// couldBeHeader reports whether h may still become " to=NAME<|message|>".
func couldBeHeader(h string) bool {
	h = strings.TrimLeft(h, " \n")
	return strings.HasPrefix("to=", h) || strings.HasPrefix(h, "to=") && !strings.ContainsAny(h, "\n<>")
}

func (s *Splitter) emit(t string, out *[2]strings.Builder) {
	if s.route == toCall {
		s.call.WriteString(t)
		return
	}
	if !s.started {
		s.started = true
		if s.emitted[s.route] {
			t = "\n\n" + t
		}
		s.emitted[s.route] = true
	}
	if s.route == toContent {
		s.answered = true
	} else {
		s.reasoned = true
	}
	out[s.route].WriteString(t)
}

// open starts the body of the message header addresses.
func (s *Splitter) open(header string) {
	to := ""
	if _, after, ok := strings.Cut(header, "to="); ok {
		if f := strings.Fields(after); len(f) > 0 {
			to = f[0]
		}
	}
	// A header naming another role ("tool …", "user") is not the assistant's to write: the reply is over.
	if role, _, _ := strings.Cut(strings.TrimSpace(header), " "); !s.first && role != "assistant" {
		s.state = done
		return
	}
	s.state, s.first, s.started = inBody, false, false
	s.call.Reset()
	switch to {
	case "", "user", "commentary":
		s.route = toContent
	case "self":
		s.route, s.reasoned = toReasoning, true
	default:
		s.route, s.answered = toCall, true
	}
}

func (s *Splitter) close() {
	if s.state == inBody && s.route == toCall {
		s.calls = append(s.calls, parseInvokes(s.call.String())...)
		s.call.Reset()
	}
	if s.state != done {
		s.state = between
	}
}

// Flush ends the reply and returns any held-back reasoning or answer text.
func (s *Splitter) Flush() (reasoning, content string) {
	var out [2]strings.Builder
	rest := s.buf
	s.buf = ""
	if s.state != done {
		if s.state == inHeader && s.first { // the reply ended inside what looked like a header
			rest, s.state, s.route = s.header.String()+rest, inBody, toContent
			if strings.TrimSpace(rest) == "" {
				rest = ""
			}
		}
		s.text(rest, &out)
		s.close()
		s.state = done
	}
	return out[toReasoning].String(), out[toContent].String()
}

var (
	invokeOpen = regexp.MustCompile(`<atem:invoke\b[^>]*?\bname="([^"]+)">`)
	paramOpen  = regexp.MustCompile(`<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>`)
)

const (
	invokeClose = "</atem:invoke>"
	paramClose  = "</atem:parameter>"
)

// parseInvokes reads the complete invoke blocks of a call message. It walks them in order, so a parameter value that
// holds a closing tag of the invoke stays part of the value; a block cut off before its end is no call.
func parseInvokes(body string) []chatcore.ToolCall {
	var calls []chatcore.ToolCall
	for {
		m := invokeOpen.FindStringSubmatchIndex(body)
		if m == nil {
			return calls
		}
		name := html.UnescapeString(body[m[2]:m[3]])
		body = body[m[1]:]
		var keys []string
		vals := map[string]string{}
		for {
			end := strings.Index(body, invokeClose)
			p := paramOpen.FindStringSubmatchIndex(body)
			if p == nil || end >= 0 && end < p[0] {
				if end < 0 {
					return calls
				}
				body = body[end+len(invokeClose):]
				break
			}
			key := html.UnescapeString(body[p[2]:p[3]])
			val, after, ok := strings.Cut(body[p[1]:], paramClose)
			if !ok {
				return calls
			}
			if _, dup := vals[key]; !dup {
				keys = append(keys, key)
			}
			vals[key], body = val, after
		}
		calls = append(calls, chatcore.ToolCall{Name: name, Arguments: object(keys, func(k string) []byte { return quote(vals[k]) })})
	}
}

func quote(s string) []byte {
	var b bytes.Buffer
	e := json.NewEncoder(&b)
	e.SetEscapeHTML(false)
	_ = e.Encode(s)
	return bytes.TrimRight(b.Bytes(), "\n")
}

// object writes a JSON object with keys in the given order.
func object(keys []string, val func(string) []byte) json.RawMessage {
	var b bytes.Buffer
	b.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		b.Write(quote(k))
		b.WriteByte(':')
		b.Write(val(k))
	}
	b.WriteByte('}')
	return b.Bytes()
}

// TypeCalls types each parameter the splitter collected as text by the offered tool's schema; one the schema does not
// declare is JSON when it parses as a non-string, else the text.
func TypeCalls(calls []chatcore.ToolCall, tools []chatcore.Tool) []chatcore.ToolCall {
	out := make([]chatcore.ToolCall, len(calls))
	for i, c := range calls {
		out[i] = c
		v, err := chatcore.ParseJV(c.Arguments)
		if err != nil || v.Kind != chatcore.JObj {
			continue
		}
		types := chatcore.ParamTypes(c.Name, tools)
		out[i].Arguments = object(v.Keys, func(k string) []byte {
			if p := v.Vals[k]; p.Kind == chatcore.JStr {
				return chatcore.TypedParam(p.S, types[k])
			}
			return []byte(chatcore.PyDumps(v.Vals[k]))
		})
	}
	return out
}

// ParseTools reads a whole reply: its typed tool calls and the answer before them. Text with no call, such as prose that
// only quotes the call markup, comes back as it was.
func ParseTools(out string, tools []chatcore.Tool) ([]chatcore.ToolCall, string) {
	s := NewSplitter()
	_, c1 := s.Push(out)
	_, c2 := s.Flush()
	if len(s.calls) == 0 {
		return nil, out
	}
	return TypeCalls(s.calls, tools), strings.TrimSpace(c1 + c2)
}
