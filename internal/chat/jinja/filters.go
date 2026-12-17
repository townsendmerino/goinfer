package jinja

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
)

// globalFuncs are the functions a template can call by name.
var globalFuncs = map[string]func(r *renderer, args []any, kw map[string]any) (any, error){
	"raise_exception": func(_ *renderer, args []any, _ map[string]any) (any, error) {
		msg := ""
		if len(args) > 0 {
			msg = pyStr(args[0])
		}
		return nil, &RaiseError{Message: msg}
	},
	"namespace": func(_ *renderer, args []any, kw map[string]any) (any, error) {
		d := NewDict()
		d.ns = true
		if len(args) > 0 {
			if src, ok := args[0].(*Dict); ok {
				for _, k := range src.keys {
					d.set(k, src.m[k], src.keyTrusted[k])
				}
			}
		}
		for _, k := range slices.Sorted(mapKeysAny(kw)) {
			d.set(k, kw[k], true)
		}
		return d, nil
	},
	"dict": func(_ *renderer, args []any, kw map[string]any) (any, error) {
		d := NewDict()
		if len(args) > 0 {
			if src, ok := args[0].(*Dict); ok {
				for _, k := range src.keys {
					d.set(k, src.m[k], src.keyTrusted[k])
				}
			}
		}
		for _, k := range slices.Sorted(mapKeysAny(kw)) {
			d.set(k, kw[k], true)
		}
		return d, nil
	},
	"range": func(r *renderer, args []any, _ map[string]any) (any, error) {
		var n [3]int64
		n[2] = 1
		for i, a := range args {
			v, ok := a.(int64)
			if !ok || i > 2 {
				return nil, fmt.Errorf("range takes up to three integers")
			}
			n[i] = v
		}
		lo, hi, st := int64(0), n[0], n[2]
		if len(args) >= 2 {
			lo, hi = n[0], n[1]
		}
		if st == 0 {
			return nil, fmt.Errorf("range step cannot be zero")
		}
		var out []any
		for i := lo; (st > 0 && i < hi) || (st < 0 && i > hi); i += st {
			if err := r.step(); err != nil {
				return nil, err
			}
			out = append(out, i)
		}
		return out, nil
	},
	"strftime_now": func(r *renderer, args []any, _ map[string]any) (any, error) {
		if len(args) != 1 {
			return nil, fmt.Errorf("strftime_now takes one format")
		}
		return derive(strftime(r.now(), pyStr(args[0])), args[0]), nil
	},
}

func mapKeysAny(m map[string]any) func(func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}

// strftime formats t by Python's strftime directives (C locale).
func strftime(t time.Time, f string) string {
	var b strings.Builder
	for i := 0; i < len(f); i++ {
		if f[i] != '%' || i+1 >= len(f) {
			b.WriteByte(f[i])
			continue
		}
		i++
		switch f[i] {
		case 'd':
			fmt.Fprintf(&b, "%02d", t.Day())
		case 'e':
			fmt.Fprintf(&b, "%2d", t.Day())
		case 'm':
			fmt.Fprintf(&b, "%02d", int(t.Month()))
		case 'Y':
			fmt.Fprintf(&b, "%d", t.Year())
		case 'y':
			fmt.Fprintf(&b, "%02d", t.Year()%100)
		case 'b', 'h':
			b.WriteString(t.Month().String()[:3])
		case 'B':
			b.WriteString(t.Month().String())
		case 'a':
			b.WriteString(t.Weekday().String()[:3])
		case 'A':
			b.WriteString(t.Weekday().String())
		case 'H':
			fmt.Fprintf(&b, "%02d", t.Hour())
		case 'I':
			h := t.Hour() % 12
			if h == 0 {
				h = 12
			}
			fmt.Fprintf(&b, "%02d", h)
		case 'M':
			fmt.Fprintf(&b, "%02d", t.Minute())
		case 'S':
			fmt.Fprintf(&b, "%02d", t.Second())
		case 'p':
			if t.Hour() < 12 {
				b.WriteString("AM")
			} else {
				b.WriteString("PM")
			}
		case 'j':
			fmt.Fprintf(&b, "%03d", t.YearDay())
		case 'Z':
			z, _ := t.Zone()
			b.WriteString(z)
		case '%':
			b.WriteByte('%')
		default:
			b.WriteByte('%')
			b.WriteByte(f[i])
		}
	}
	return b.String()
}

// applyFilter is obj | name(args).
func (r *renderer) applyFilter(name string, obj any, args []any, kw map[string]any) (any, error) {
	v, err := r.seqFilter(name, obj, args, kw)
	if err == errNotSeqFilter {
		return r.valueFilter(name, obj, args, kw)
	}
	return v, err
}

// errNotSeqFilter is seqFilter's answer for a name it does not apply.
var errNotSeqFilter = errors.New("not a sequence filter")

// seqFilter applies the filters over a sequence or mapping.
func (r *renderer) seqFilter(name string, obj any, args []any, kw map[string]any) (any, error) {
	arg := func(i int, key string) (any, bool) {
		if i < len(args) {
			return args[i], true
		}
		v, ok := kw[key]
		return v, ok
	}
	switch name {
	case "length", "count":
		return length(obj)
	case "first", "last":
		items, err := iterate(obj)
		if err != nil {
			return nil, err
		}
		if len(items) == 0 {
			return undefined{}, nil
		}
		if name == "first" {
			return items[0], nil
		}
		return items[len(items)-1], nil
	case "join":
		items, err := iterate(obj)
		if err != nil {
			return nil, err
		}
		sep := trustedStr("")
		if v, ok := arg(0, "d"); ok {
			sep = asStr(v)
		}
		attr, hasAttr := kw["attribute"]
		var out Str
		for i, it := range items {
			if i > 0 {
				out = concat(out, sep)
			}
			if hasAttr {
				it = getAttr(it, pyStr(attr))
			}
			out = concat(out, asStr(it))
		}
		return out, nil
	case "list":
		items, err := iterate(obj)
		if err != nil {
			return nil, err
		}
		return slices.Clone(items), nil
	case "reverse":
		if s, ok := obj.(Str); ok {
			rs := []rune(s.String())
			slices.Reverse(rs)
			return derive(string(rs), s), nil
		}
		items, err := iterate(obj)
		if err != nil {
			return nil, err
		}
		out := slices.Clone(items)
		slices.Reverse(out)
		return out, nil
	case "items":
		d, ok := obj.(*Dict)
		if !ok {
			return nil, fmt.Errorf("items of %s", typeName(obj))
		}
		return dictItems(d), nil
	case "unique":
		items, err := iterate(obj)
		if err != nil {
			return nil, err
		}
		var out []any
		for _, it := range items {
			if !slices.ContainsFunc(out, func(o any) bool { return equal(o, it) }) {
				out = append(out, it)
			}
		}
		return out, nil
	case "sort":
		items, err := iterate(obj)
		if err != nil {
			return nil, err
		}
		out := slices.Clone(items)
		attr, hasAttr := kw["attribute"]
		key := func(v any) any {
			if hasAttr {
				return getAttr(v, pyStr(attr))
			}
			return v
		}
		var cmpErr error
		slices.SortStableFunc(out, func(a, b any) int {
			c, err := compare(key(a), key(b))
			if err != nil {
				cmpErr = err
			}
			return c
		})
		if v, ok := arg(0, "reverse"); ok && truthy(v) {
			slices.Reverse(out)
		}
		return out, cmpErr
	case "selectattr", "rejectattr":
		return r.selectAttr(name == "selectattr", obj, args)
	case "select", "reject":
		return r.selectItems(name == "select", obj, args)
	case "map":
		items, err := iterate(obj)
		if err != nil {
			return nil, err
		}
		out := make([]any, len(items))
		if attr, ok := kw["attribute"]; ok {
			def, hasDef := kw["default"]
			for i, it := range items {
				v := getAttr(it, pyStr(attr))
				if _, undef := v.(undefined); undef && hasDef {
					v = def
				}
				out[i] = v
			}
			return out, nil
		}
		if len(args) == 0 {
			return nil, fmt.Errorf("map takes a filter name or attribute=")
		}
		f := pyStr(args[0])
		for i, it := range items {
			v, err := r.applyFilter(f, it, args[1:], nil)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	case "dictsort":
		d, ok := obj.(*Dict)
		if !ok {
			return nil, fmt.Errorf("dictsort of %s", typeName(obj))
		}
		items := dictItems(d)
		slices.SortStableFunc(items, func(a, b any) int {
			return strings.Compare(pyStr(a.([]any)[0]), pyStr(b.([]any)[0]))
		})
		return items, nil
	}
	return nil, errNotSeqFilter
}

// valueFilter applies the filters over one value: a string, a number or a value to serialize.
func (r *renderer) valueFilter(name string, obj any, args []any, kw map[string]any) (any, error) {
	arg := func(i int, key string) (any, bool) {
		if i < len(args) {
			return args[i], true
		}
		v, ok := kw[key]
		return v, ok
	}
	switch name {
	case "tojson":
		// Hugging Face's tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False).
		o := jsonOpts{itemSep: ", ", keySep: ": "}
		if v, ok := arg(0, "ensure_ascii"); ok {
			o.ensureASCII = truthy(v)
		}
		if v, ok := arg(1, "indent"); ok {
			if n, ok := v.(int64); ok {
				o.indent, o.indentExplicit, o.itemSep = int(n), true, ","
			}
		}
		if v, ok := arg(2, "separators"); ok {
			if l, ok := v.([]any); ok && len(l) == 2 {
				o.itemSep, o.keySep = pyStr(l[0]), pyStr(l[1])
			}
		}
		if v, ok := arg(3, "sort_keys"); ok {
			o.sortKeys = truthy(v)
		}
		var b strings.Builder
		if err := toJSON(obj, o, &b, 0); err != nil {
			return nil, err
		}
		return derive(b.String(), obj), nil
	case "trim":
		s := asStr(obj)
		if v, ok := arg(0, "chars"); ok && v != nil {
			return derive(strings.Trim(s.String(), pyStr(v)), s), nil
		}
		return derive(pyTrimSpace(s.String()), s), nil
	case "default", "d":
		def, _ := arg(0, "default_value")
		boolean := false
		if v, ok := arg(1, "boolean"); ok {
			boolean = truthy(v)
		}
		if _, isUndef := obj.(undefined); isUndef || (boolean && !truthy(obj)) {
			if def == nil {
				return trustedStr(""), nil
			}
			return def, nil
		}
		return obj, nil
	case "string":
		return asStr(obj), nil
	case "safe", "e", "escape":
		if name == "safe" {
			return obj, nil
		}
		s := asStr(obj)
		return derive(htmlEscape(s.String()), s), nil
	case "int":
		def := int64(0)
		if v, ok := arg(0, "default"); ok {
			if n, ok := v.(int64); ok {
				def = n
			}
		}
		switch x := obj.(type) {
		case int64:
			return x, nil
		case float64:
			return int64(x), nil
		case bool:
			return boolInt(x), nil
		case Str:
			s := pyTrimSpace(x.String())
			if n, err := strconv.ParseInt(s, 10, 64); err == nil {
				return n, nil
			}
			if f, err := strconv.ParseFloat(s, 64); err == nil {
				return int64(f), nil
			}
		}
		return def, nil
	case "float":
		switch x := obj.(type) {
		case int64:
			return float64(x), nil
		case float64:
			return x, nil
		case Str:
			if f, err := strconv.ParseFloat(pyTrimSpace(x.String()), 64); err == nil {
				return f, nil
			}
		}
		return 0.0, nil
	case "abs":
		switch x := obj.(type) {
		case int64:
			if x < 0 {
				return -x, nil
			}
			return x, nil
		case float64:
			return math.Abs(x), nil
		}
		return nil, fmt.Errorf("abs of %s", typeName(obj))
	case "round":
		f, ok := toFloat(obj)
		if !ok {
			return nil, fmt.Errorf("round of %s", typeName(obj))
		}
		prec := int64(0)
		if v, ok := arg(0, "precision"); ok {
			prec, _ = v.(int64)
		}
		p := math.Pow(10, float64(prec))
		return math.RoundToEven(f*p) / p, nil
	case "lower", "upper", "title", "capitalize":
		s := asStr(obj)
		return derive(caseMap(name, s.String()), s), nil
	case "replace":
		if len(args) < 2 {
			return nil, fmt.Errorf("replace takes two arguments")
		}
		s := asStr(obj)
		n := -1
		if len(args) > 2 {
			if c, ok := args[2].(int64); ok {
				n = int(c)
			}
		}
		return derive(strings.Replace(s.String(), pyStr(args[0]), pyStr(args[1]), n), s, args[1]), nil
	case "indent":
		width := int64(4)
		if v, ok := arg(0, "width"); ok {
			if n, ok := v.(int64); ok {
				width = n
			}
		}
		first := false
		if v, ok := arg(1, "first"); ok {
			first = truthy(v)
		}
		s := asStr(obj)
		pad := strings.Repeat(" ", int(max(width, 0)))
		lines := strings.Split(s.String(), "\n")
		for i := range lines {
			if (i > 0 || first) && lines[i] != "" {
				lines[i] = pad + lines[i]
			}
		}
		return derive(strings.Join(lines, "\n"), s), nil
	case "format":
		// Python's printf-style "fmt % args": %s, %r, %d, %i and %%.
		f := asStr(obj)
		var b strings.Builder
		text, next := f.String(), 0
		for i := 0; i < len(text); i++ {
			if text[i] != '%' || i+1 >= len(text) {
				b.WriteByte(text[i])
				continue
			}
			i++
			if text[i] == '%' {
				b.WriteByte('%')
				continue
			}
			if next >= len(args) {
				return nil, fmt.Errorf("not enough arguments for format string")
			}
			a := args[next]
			next++
			switch text[i] {
			case 's':
				b.WriteString(pyStr(a))
			case 'r':
				b.WriteString(pyRepr(a))
			case 'd', 'i':
				n, ok := toFloat(a)
				if !ok {
					return nil, fmt.Errorf("%%d format: a number is required, not %s", typeName(a))
				}
				b.WriteString(strconv.FormatInt(int64(n), 10))
			default:
				return nil, fmt.Errorf("unsupported format character %q", text[i])
			}
		}
		return derive(b.String(), append([]any{f}, args...)...), nil
	case "wordcount":
		return int64(len(strings.FieldsFunc(pyStr(obj), pyIsSpace))), nil
	}
	return nil, fmt.Errorf("unsupported filter %q", name)
}

func (r *renderer) selectAttr(keep bool, obj any, args []any) (any, error) {
	items, err := iterate(obj)
	if err != nil {
		return nil, err
	}
	if len(args) == 0 {
		return nil, fmt.Errorf("selectattr takes an attribute name")
	}
	attr := pyStr(args[0])
	var out []any
	for _, it := range items {
		if err := r.step(); err != nil {
			return nil, err
		}
		v := getAttr(it, attr)
		ok := truthy(v)
		if len(args) > 1 {
			if ok, err = applyTest(pyStr(args[1]), v, args[2:]); err != nil {
				return nil, err
			}
		}
		if ok == keep {
			out = append(out, it)
		}
	}
	return out, nil
}

func (r *renderer) selectItems(keep bool, obj any, args []any) (any, error) {
	items, err := iterate(obj)
	if err != nil {
		return nil, err
	}
	var out []any
	for _, it := range items {
		ok := truthy(it)
		if len(args) > 0 {
			if ok, err = applyTest(pyStr(args[0]), it, args[1:]); err != nil {
				return nil, err
			}
		}
		if ok == keep {
			out = append(out, it)
		}
	}
	return out, nil
}

func length(v any) (any, error) {
	switch x := v.(type) {
	case Str:
		return int64(len([]rune(x.String()))), nil
	case []any:
		return int64(len(x)), nil
	case *Dict:
		return int64(len(x.keys)), nil
	case undefined, nil:
		return int64(0), nil
	}
	return nil, fmt.Errorf("object of type %s has no length", typeName(v))
}

func dictItems(d *Dict) []any {
	out := make([]any, len(d.keys))
	for i, k := range d.keys {
		out[i] = []any{derive(k, boolTrust(d.keyTrusted[k])), d.m[k]}
	}
	return out
}

func caseMap(name, s string) string {
	switch name {
	case "lower":
		return strings.ToLower(s)
	case "upper":
		return strings.ToUpper(s)
	case "capitalize":
		rs := []rune(strings.ToLower(s))
		if len(rs) > 0 {
			rs[0] = unicode.ToUpper(rs[0])
		}
		return string(rs)
	}
	// title: upper-case each letter that follows a non-letter, lower-case the rest.
	rs := []rune(s)
	prev := false
	for i, c := range rs {
		if unicode.IsLetter(c) {
			if prev {
				rs[i] = unicode.ToLower(c)
			} else {
				rs[i] = unicode.ToUpper(c)
			}
			prev = true
		} else {
			prev = false
		}
	}
	return string(rs)
}

func htmlEscape(s string) string {
	return strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&#34;", "'", "&#39;").Replace(s)
}

// applyTest is "obj is name(args)".
func applyTest(name string, obj any, args []any) (bool, error) {
	_, isUndef := obj.(undefined)
	switch name {
	case "defined":
		return !isUndef, nil
	case "undefined":
		return isUndef, nil
	case "none":
		return obj == nil, nil
	case "string":
		_, ok := obj.(Str)
		return ok, nil
	case "mapping":
		_, ok := obj.(*Dict)
		return ok, nil
	case "iterable":
		switch obj.(type) {
		case Str, []any, *Dict:
			return true, nil
		}
		return false, nil
	case "sequence":
		switch obj.(type) {
		case Str, []any, *Dict:
			return true, nil
		}
		return false, nil
	case "boolean":
		_, ok := obj.(bool)
		return ok, nil
	case "true":
		b, ok := obj.(bool)
		return ok && b, nil
	case "false":
		b, ok := obj.(bool)
		return ok && !b, nil
	case "number":
		switch obj.(type) {
		case int64, float64:
			return true, nil
		}
		return false, nil
	case "integer":
		_, ok := obj.(int64)
		return ok, nil
	case "float":
		_, ok := obj.(float64)
		return ok, nil
	case "callable":
		switch obj.(type) {
		case builtin, boundMethod, boundMacro:
			return true, nil
		}
		return false, nil
	case "odd", "even":
		n, ok := obj.(int64)
		if !ok {
			return false, fmt.Errorf("%s test of %s", name, typeName(obj))
		}
		return (n%2 != 0) == (name == "odd"), nil
	case "divisibleby":
		n, ok1 := obj.(int64)
		if len(args) != 1 {
			return false, fmt.Errorf("divisibleby takes one argument")
		}
		d, ok2 := args[0].(int64)
		if !ok1 || !ok2 || d == 0 {
			return false, fmt.Errorf("divisibleby needs nonzero integers")
		}
		return n%d == 0, nil
	case "equalto", "eq", "==", "sameas":
		if len(args) != 1 {
			return false, fmt.Errorf("%s takes one argument", name)
		}
		return equal(obj, args[0]), nil
	case "ne", "!=":
		if len(args) != 1 {
			return false, fmt.Errorf("%s takes one argument", name)
		}
		return !equal(obj, args[0]), nil
	case "in":
		if len(args) != 1 {
			return false, fmt.Errorf("in takes one argument")
		}
		return contains(args[0], obj)
	case "lower":
		s, ok := obj.(Str)
		return ok && strings.ToLower(s.String()) == s.String(), nil
	case "upper":
		s, ok := obj.(Str)
		return ok && strings.ToUpper(s.String()) == s.String(), nil
	case "gt", "ge", "lt", "le", ">", ">=", "<", "<=":
		if len(args) != 1 {
			return false, fmt.Errorf("%s takes one argument", name)
		}
		c, err := compare(obj, args[0])
		if err != nil {
			return false, err
		}
		switch name {
		case "gt", ">":
			return c > 0, nil
		case "ge", ">=":
			return c >= 0, nil
		case "lt", "<":
			return c < 0, nil
		}
		return c <= 0, nil
	}
	return false, fmt.Errorf("unsupported test %q", name)
}

// Methods: Python's str, dict and list methods a chat template calls.
var (
	strMethods = map[string]bool{
		"strip": true, "lstrip": true, "rstrip": true, "split": true, "rsplit": true, "startswith": true, "endswith": true,
		"upper": true, "lower": true, "title": true, "capitalize": true, "replace": true, "find": true, "rfind": true,
		"count": true, "join": true, "splitlines": true, "format": true, "isdigit": true, "isspace": true,
		"isalpha": true, "isalnum": true, "index": true,
	}
	dictMethods = map[string]bool{"items": true, "keys": true, "values": true, "get": true}
	listMethods = map[string]bool{"index": true, "count": true}
)

func callMethod(m boundMethod, args []any, kw map[string]any) (any, error) {
	switch recv := m.recv.(type) {
	case Str:
		return strMethod(recv, m.name, args)
	case *Dict:
		switch m.name {
		case "items":
			return dictItems(recv), nil
		case "keys":
			out := make([]any, len(recv.keys))
			for i, k := range recv.keys {
				out[i] = derive(k, boolTrust(recv.keyTrusted[k]))
			}
			return out, nil
		case "values":
			out := make([]any, len(recv.keys))
			for i, k := range recv.keys {
				out[i] = recv.m[k]
			}
			return out, nil
		case "get":
			if len(args) == 0 {
				return nil, fmt.Errorf("get takes a key")
			}
			if v, ok := recv.get(pyStr(args[0])); ok {
				return v, nil
			}
			if len(args) > 1 {
				return args[1], nil
			}
			if v, ok := kw["default"]; ok {
				return v, nil
			}
			return nil, nil
		}
	case []any:
		if len(args) != 1 {
			return nil, fmt.Errorf("list.%s takes one argument", m.name)
		}
		switch m.name {
		case "count":
			n := int64(0)
			for _, e := range recv {
				if equal(e, args[0]) {
					n++
				}
			}
			return n, nil
		case "index":
			for i, e := range recv {
				if equal(e, args[0]) {
					return int64(i), nil
				}
			}
			return nil, fmt.Errorf("value is not in list")
		}
	}
	return nil, fmt.Errorf("unsupported method %s", m.name)
}

func strMethod(s Str, name string, args []any) (any, error) {
	text := s.String()
	argStr := func(i int) (string, bool) {
		if i < len(args) && args[i] != nil {
			return pyStr(args[i]), true
		}
		return "", false
	}
	switch name {
	case "strip", "lstrip", "rstrip":
		chars, ok := argStr(0)
		var out string
		switch {
		case !ok && name == "strip":
			out = pyTrimSpace(text)
		case !ok && name == "lstrip":
			out = strings.TrimLeftFunc(text, pyIsSpace)
		case !ok:
			out = strings.TrimRightFunc(text, pyIsSpace)
		case name == "strip":
			out = strings.Trim(text, chars)
		case name == "lstrip":
			out = strings.TrimLeft(text, chars)
		default:
			out = strings.TrimRight(text, chars)
		}
		return derive(out, s), nil
	case "split", "rsplit":
		sep, hasSep := argStr(0)
		maxsplit := -1
		if len(args) > 1 {
			if n, ok := args[1].(int64); ok {
				maxsplit = int(n)
			}
		}
		var parts []string
		switch {
		case !hasSep:
			parts = strings.FieldsFunc(text, pyIsSpace)
			if maxsplit >= 0 && len(parts) > maxsplit+1 {
				parts = fieldsN(text, maxsplit, name == "rsplit")
			}
		case sep == "":
			return nil, fmt.Errorf("empty separator")
		case name == "rsplit" && maxsplit >= 0:
			parts = rsplitN(text, sep, maxsplit)
		default:
			n := -1
			if maxsplit >= 0 {
				n = maxsplit + 1
			}
			parts = strings.SplitN(text, sep, n)
		}
		out := make([]any, len(parts))
		for i, p := range parts {
			out[i] = derive(p, s)
		}
		return out, nil
	case "splitlines":
		lines := strings.FieldsFunc(text, func(r rune) bool { return r == '\n' })
		if !strings.Contains(text, "\n") && text != "" {
			lines = []string{text}
		}
		out := make([]any, len(lines))
		for i, p := range lines {
			out[i] = derive(strings.TrimSuffix(p, "\r"), s)
		}
		return out, nil
	case "startswith", "endswith":
		if len(args) == 0 {
			return nil, fmt.Errorf("%s takes a prefix", name)
		}
		cands := []any{args[0]}
		if l, ok := args[0].([]any); ok {
			cands = l
		}
		for _, c := range cands {
			p := pyStr(c)
			if (name == "startswith" && strings.HasPrefix(text, p)) || (name == "endswith" && strings.HasSuffix(text, p)) {
				return true, nil
			}
		}
		return false, nil
	case "upper", "lower", "title", "capitalize":
		return derive(caseMap(name, text), s), nil
	case "replace":
		if len(args) < 2 {
			return nil, fmt.Errorf("replace takes two arguments")
		}
		n := -1
		if len(args) > 2 {
			if c, ok := args[2].(int64); ok {
				n = int(c)
			}
		}
		return derive(strings.Replace(text, pyStr(args[0]), pyStr(args[1]), n), s, args[1]), nil
	case "find", "rfind", "index":
		sub, _ := argStr(0)
		var i int
		if name == "rfind" {
			i = strings.LastIndex(text, sub)
		} else {
			i = strings.Index(text, sub)
		}
		if i < 0 {
			if name == "index" {
				return nil, fmt.Errorf("substring not found")
			}
			return int64(-1), nil
		}
		return int64(len([]rune(text[:i]))), nil
	case "count":
		sub, _ := argStr(0)
		if sub == "" {
			return int64(len([]rune(text)) + 1), nil
		}
		return int64(strings.Count(text, sub)), nil
	case "join":
		if len(args) != 1 {
			return nil, fmt.Errorf("join takes one argument")
		}
		items, err := iterate(args[0])
		if err != nil {
			return nil, err
		}
		var out Str
		for i, it := range items {
			if i > 0 {
				out = concat(out, s)
			}
			out = concat(out, asStr(it))
		}
		return out, nil
	case "format":
		out := text
		for _, a := range args {
			out = strings.Replace(out, "{}", pyStr(a), 1)
		}
		return derive(out, append([]any{s}, args...)...), nil
	case "isdigit", "isspace", "isalpha", "isalnum":
		if text == "" {
			return false, nil
		}
		for _, c := range text {
			ok := false
			switch name {
			case "isdigit":
				ok = unicode.IsDigit(c)
			case "isspace":
				ok = pyIsSpace(c)
			case "isalpha":
				ok = unicode.IsLetter(c)
			default:
				ok = unicode.IsLetter(c) || unicode.IsDigit(c)
			}
			if !ok {
				return false, nil
			}
		}
		return true, nil
	}
	return nil, fmt.Errorf("unsupported method str.%s", name)
}

// fieldsN is Python's whitespace split with maxsplit: n splits from the left (or the right), the rest kept whole.
func fieldsN(text string, n int, fromRight bool) []string {
	if fromRight {
		t := strings.TrimRightFunc(text, pyIsSpace)
		var out []string
		for len(out) < n {
			i := strings.LastIndexFunc(t, pyIsSpace)
			if i < 0 {
				break
			}
			out = append([]string{t[i+1:]}, out...)
			t = strings.TrimRightFunc(t[:i], pyIsSpace)
		}
		if t != "" {
			out = append([]string{t}, out...)
		}
		return out
	}
	t := strings.TrimLeftFunc(text, pyIsSpace)
	var out []string
	for len(out) < n {
		i := strings.IndexFunc(t, pyIsSpace)
		if i < 0 {
			break
		}
		out = append(out, t[:i])
		t = strings.TrimLeftFunc(t[i:], pyIsSpace)
	}
	if t != "" {
		out = append(out, t)
	}
	return out
}

func rsplitN(text, sep string, n int) []string {
	var out []string
	for len(out) < n {
		i := strings.LastIndex(text, sep)
		if i < 0 {
			break
		}
		out = append([]string{text[i+len(sep):]}, out...)
		text = text[:i]
	}
	return append([]string{text}, out...)
}

// pyIsSpace is Python's str.isspace for one character, which also counts the separators U+001C to U+001F.
func pyIsSpace(r rune) bool { return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f) }

func pyTrimSpace(s string) string { return strings.TrimFunc(s, pyIsSpace) }
