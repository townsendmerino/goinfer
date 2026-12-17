package jinja

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// Values the evaluator works on:
//
//	nil        Python None
//	undefined  a name, key or attribute that does not exist
//	bool, int64, float64
//	Str        a string, with which of its bytes came from the caller's data (untrusted) and which from the template
//	[]any      a list (or tuple)
//	*Dict      a mapping that keeps its insertion order; a namespace() is one with ns set
//	*macro, builtin, boundMethod   callables
type undefined struct{ name string }

// Str is a string value as runs of text, each marked trusted (the template's own literals) or not (the caller's data).
// Concatenation keeps the runs apart; any other operation on a string returns one run, untrusted if any input run was.
type Str struct{ runs []Run }

// Run is one span of rendered output and whether the template itself wrote it.
type Run struct {
	Text    string
	Trusted bool
}

// Trusted is a string the caller vouches for as template text (a BOS or EOS token): a variable holding one renders
// like a literal in the template. A plain Go string in the variables is the caller's data and renders untrusted.
type Trusted string

func trustedStr(s string) Str { return Str{runs: []Run{{Text: s, Trusted: true}}} }

func untrustedStr(s string) Str { return Str{runs: []Run{{Text: s}}} }

func (s Str) String() string {
	if len(s.runs) == 1 {
		return s.runs[0].Text
	}
	var b strings.Builder
	for _, r := range s.runs {
		b.WriteString(r.Text)
	}
	return b.String()
}

// trusted reports whether every run of s is the template's.
func (s Str) trusted() bool {
	for _, r := range s.runs {
		if !r.Trusted && r.Text != "" {
			return false
		}
	}
	return true
}

// derive is text computed from the inputs: trusted only when every input was.
func derive(text string, from ...any) Str {
	t := true
	for _, v := range from {
		if !isTrusted(v) {
			t = false
			break
		}
	}
	return Str{runs: []Run{{Text: text, Trusted: t}}}
}

// isTrusted reports whether v holds no caller data: a trusted string, or a number, bool or None.
func isTrusted(v any) bool {
	switch x := v.(type) {
	case Str:
		return x.trusted()
	case []any:
		for _, e := range x {
			if !isTrusted(e) {
				return false
			}
		}
		return true
	case *Dict:
		for _, k := range x.keys {
			if !isTrusted(x.m[k]) || !x.keyTrusted[k] {
				return false
			}
		}
		return true
	}
	return true
}

func concat(a, b Str) Str {
	runs := make([]Run, 0, len(a.runs)+len(b.runs))
	runs = append(runs, a.runs...)
	return Str{runs: append(runs, b.runs...)}
}

// Dict is a mapping that keeps its keys in insertion order, as Python's dict does: tojson and items() read that order.
type Dict struct {
	keys       []string
	m          map[string]any
	keyTrusted map[string]bool
	ns         bool // a namespace(): the one mapping a template may assign attributes on
}

// NewDict returns an empty Dict.
func NewDict() *Dict { return &Dict{m: map[string]any{}, keyTrusted: map[string]bool{}} }

// Set stores v under k, appending k to the order when it is new. v may be any value Render accepts as a variable.
func (d *Dict) Set(k string, v any) { d.set(k, convert(v), false) }

func (d *Dict) set(k string, v any, trustedKey bool) {
	if _, ok := d.m[k]; !ok {
		d.keys = append(d.keys, k)
	}
	d.m[k] = v
	d.keyTrusted[k] = trustedKey
}

func (d *Dict) get(k string) (any, bool) {
	v, ok := d.m[k]
	return v, ok
}

// FromJSON decodes raw into the values Render takes, objects as Dicts in their source order and every string as caller
// data. An integer literal decodes to an int, any other number to a float.
func FromJSON(raw []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	v, err := decodeJSON(dec)
	if err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, fmt.Errorf("jinja: trailing data after JSON value")
	}
	return v, nil
}

func decodeJSON(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			d := NewDict()
			for dec.More() {
				kt, err := dec.Token()
				if err != nil {
					return nil, err
				}
				v, err := decodeJSON(dec)
				if err != nil {
					return nil, err
				}
				d.set(kt.(string), v, false)
			}
			_, err := dec.Token()
			return d, err
		case '[':
			l := []any{}
			for dec.More() {
				v, err := decodeJSON(dec)
				if err != nil {
					return nil, err
				}
				l = append(l, v)
			}
			_, err := dec.Token()
			return l, err
		}
	case json.Number:
		if i, err := strconv.ParseInt(string(t), 10, 64); err == nil {
			return i, nil
		}
		f, err := strconv.ParseFloat(string(t), 64)
		return f, err
	case string:
		return untrustedStr(t), nil
	case bool:
		return t, nil
	case nil:
		return nil, nil
	}
	return nil, fmt.Errorf("jinja: unexpected JSON token %v", tok)
}

// convert maps a caller's Go value onto the evaluator's values. A plain string is caller data; Trusted is template text.
func convert(v any) any {
	switch x := v.(type) {
	case nil, bool, int64, float64, Str, *Dict, []any:
		if l, ok := x.([]any); ok {
			out := make([]any, len(l))
			for i, e := range l {
				out[i] = convert(e)
			}
			return out
		}
		return x
	case int:
		return int64(x)
	case float32:
		return float64(x)
	case string:
		return untrustedStr(x)
	case Trusted:
		return trustedStr(string(x))
	case []string:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = untrustedStr(e)
		}
		return out
	case map[string]any:
		d := NewDict()
		for _, k := range slices.Sorted(mapKeys(x)) {
			d.Set(k, x[k])
		}
		return d
	case json.RawMessage:
		if r, err := FromJSON(x); err == nil {
			return r
		}
		return untrustedStr(string(x))
	}
	return untrustedStr(fmt.Sprint(v))
}

func mapKeys(m map[string]any) func(func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}

// truthy is Python's truth value.
func truthy(v any) bool {
	switch x := v.(type) {
	case nil, undefined:
		return false
	case bool:
		return x
	case int64:
		return x != 0
	case float64:
		return x != 0
	case Str:
		return x.String() != ""
	case []any:
		return len(x) > 0
	case *Dict:
		return len(x.keys) > 0
	}
	return true
}

// pyStr is Python's str(v): what {{ v }} prints.
func pyStr(v any) string {
	switch x := v.(type) {
	case undefined:
		return ""
	case Str:
		return x.String()
	}
	return pyRepr(v)
}

// pyRepr is Python's repr(v), which str() of a container uses for its elements.
func pyRepr(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case undefined:
		return ""
	case bool:
		if x {
			return "True"
		}
		return "False"
	case int64:
		return strconv.FormatInt(x, 10)
	case float64:
		return pyFloat(x)
	case Str:
		return pyQuote(x.String())
	case []any:
		parts := make([]string, len(x))
		for i, e := range x {
			parts[i] = pyRepr(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case *Dict:
		parts := make([]string, len(x.keys))
		for i, k := range x.keys {
			parts[i] = pyQuote(k) + ": " + pyRepr(x.m[k])
		}
		return "{" + strings.Join(parts, ", ") + "}"
	case *macro:
		return "<macro " + x.name + ">"
	}
	return fmt.Sprint(v)
}

// pyQuote is repr of a Python str: single quotes unless the text holds one and no double quote.
func pyQuote(s string) string {
	q := byte('\'')
	if strings.ContainsRune(s, '\'') && !strings.ContainsRune(s, '"') {
		q = '"'
	}
	var b strings.Builder
	b.WriteByte(q)
	for _, r := range s {
		switch {
		case r == '\\':
			b.WriteString(`\\`)
		case r == rune(q):
			b.WriteByte('\\')
			b.WriteRune(r)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case r < 0x20 || r == 0x7f:
			fmt.Fprintf(&b, `\x%02x`, r)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte(q)
	return b.String()
}

// pyFloat is Python's repr of a float: the shortest round-trip digits, scientific below 1e-4 and from 1e16.
func pyFloat(f float64) string {
	switch {
	case math.IsInf(f, 1):
		return "inf"
	case math.IsInf(f, -1):
		return "-inf"
	case math.IsNaN(f):
		return "nan"
	}
	if f == 0 {
		if math.Signbit(f) {
			return "-0.0"
		}
		return "0.0"
	}
	sci := strconv.FormatFloat(f, 'e', -1, 64) // Go writes the exponent as Python does: e-05, e+16
	_, e, _ := strings.Cut(sci, "e")
	if exp, _ := strconv.Atoi(e); exp < -4 || exp >= 16 {
		return sci
	}
	s := strconv.FormatFloat(f, 'f', -1, 64)
	if !strings.ContainsAny(s, ".") {
		s += ".0"
	}
	return s
}

// jsonOpts are json.dumps's arguments that tojson passes through.
type jsonOpts struct {
	indent         int
	itemSep        string // ", " by default, "," with an indent
	keySep         string // ": "
	ensureASCII    bool
	sortKeys       bool
	indentExplicit bool
}

// toJSON is Python's json.dumps(v, ...) with the tojson defaults Hugging Face sets: ensure_ascii off.
func toJSON(v any, o jsonOpts, b *strings.Builder, depth int) error {
	if depth > maxJSONDepth {
		return fmt.Errorf("tojson: nesting deeper than %d", maxJSONDepth)
	}
	nl := func(d int) {
		if o.indentExplicit {
			b.WriteByte('\n')
			b.WriteString(strings.Repeat(" ", o.indent*d))
		}
	}
	switch x := v.(type) {
	case nil:
		b.WriteString("null")
	case bool:
		b.WriteString(strconv.FormatBool(x))
	case int64:
		b.WriteString(strconv.FormatInt(x, 10))
	case float64:
		switch {
		case math.IsNaN(x):
			b.WriteString("NaN")
		case math.IsInf(x, 1):
			b.WriteString("Infinity")
		case math.IsInf(x, -1):
			b.WriteString("-Infinity")
		default:
			b.WriteString(pyFloat(x))
		}
	case Str:
		jsonQuote(x.String(), o.ensureASCII, b)
	case []any:
		if len(x) == 0 {
			b.WriteString("[]")
			return nil
		}
		b.WriteByte('[')
		for i, e := range x {
			if i > 0 {
				b.WriteString(o.itemSep)
			}
			nl(depth + 1)
			if err := toJSON(e, o, b, depth+1); err != nil {
				return err
			}
		}
		nl(depth)
		b.WriteByte(']')
	case *Dict:
		if len(x.keys) == 0 {
			b.WriteString("{}")
			return nil
		}
		keys := x.keys
		if o.sortKeys {
			keys = slices.Sorted(slices.Values(keys))
		}
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteString(o.itemSep)
			}
			nl(depth + 1)
			jsonQuote(k, o.ensureASCII, b)
			b.WriteString(o.keySep)
			if err := toJSON(x.m[k], o, b, depth+1); err != nil {
				return err
			}
		}
		nl(depth)
		b.WriteByte('}')
	default:
		return fmt.Errorf("tojson: object of type %s is not JSON serializable", typeName(v))
	}
	return nil
}

const maxJSONDepth = 200

// jsonQuote is json.dumps of a str: ", \ and control characters escaped, and with ensureASCII every character past
// U+007F as \uXXXX (a surrogate pair above U+FFFF).
func jsonQuote(s string, ensureASCII bool, b *strings.Builder) {
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			switch {
			case r < 0x20 || (ensureASCII && r > 0x7e && r <= 0xffff):
				fmt.Fprintf(b, `\u%04x`, r)
			case ensureASCII && r > 0xffff:
				r -= 0x10000
				fmt.Fprintf(b, `\u%04x\u%04x`, 0xd800+(r>>10), 0xdc00+(r&0x3ff))
			default:
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
}

func typeName(v any) string {
	switch v.(type) {
	case nil:
		return "None"
	case undefined:
		return "Undefined"
	case bool:
		return "bool"
	case int64:
		return "int"
	case float64:
		return "float"
	case Str:
		return "str"
	case []any:
		return "list"
	case *Dict:
		return "dict"
	}
	return "callable"
}
