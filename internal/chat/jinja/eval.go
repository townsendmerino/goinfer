// Package jinja interprets the subset of Jinja2 that Hugging Face chat templates use, with the environment
// apply_chat_template sets (trim_blocks, lstrip_blocks, loop controls, raise_exception, tojson, strftime_now). It has
// no dependency outside the standard library.
//
// Rendering tracks where each output byte came from: text the template wrote (its literals, and variables passed as
// Trusted) comes back as trusted runs, and text from the caller's data (every plain string in the variables) as
// untrusted ones, so a caller can keep a control-token string a user typed from becoming a control token. Evaluation is
// bounded by Limits; a template that exceeds one fails with ErrLimit rather than running on.
package jinja

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
)

// Template is a parsed template, safe for concurrent Render calls.
type Template struct {
	body []stmt
}

// Parse parses src.
func Parse(src string) (*Template, error) {
	ps, err := split(src)
	if err != nil {
		return nil, fmt.Errorf("jinja: %w", err)
	}
	body, err := parse(ps)
	if err != nil {
		return nil, fmt.Errorf("jinja: %w", err)
	}
	return &Template{body: body}, nil
}

// Limits bounds one Render. A zero field takes its default.
type Limits struct {
	Steps  int // statements and expressions evaluated (default 10,000,000)
	Depth  int // nested macro calls and expressions together (default 256)
	Output int // bytes rendered (default 64 MiB)
}

// Options configures one Render.
type Options struct {
	Limits Limits
	Now    func() time.Time // strftime_now's clock; nil is time.Now
}

// ErrLimit is wrapped by the error a Render returns when the template exceeds one of its Limits.
var ErrLimit = errors.New("jinja: evaluation limit exceeded")

// RaiseError is the error a template's raise_exception(message) returns.
type RaiseError struct{ Message string }

func (e *RaiseError) Error() string { return "jinja: raise_exception: " + e.Message }

// Render evaluates t with vars as its global variables and returns the output as runs, adjacent runs of the same trust
// merged. A variable's value may be nil, a bool, an int, int64 or float64, a string (the caller's data), Trusted, a
// []any, []string or map[string]any of those, a *Dict, a value from FromJSON, or a json.RawMessage.
func (t *Template) Render(vars map[string]any, opts Options) ([]Run, error) {
	lim := opts.Limits
	if lim.Steps <= 0 {
		lim.Steps = 10_000_000
	}
	if lim.Depth <= 0 {
		lim.Depth = 256
	}
	if lim.Output <= 0 {
		lim.Output = 64 << 20
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	g := &scope{vars: map[string]any{}}
	for k, v := range vars {
		g.vars[k] = convert(v)
	}
	r := &renderer{lim: lim, now: now, globals: g}
	out := &outBuf{r: r}
	if err := r.exec(t.body, g, out); err != nil {
		if errors.Is(err, errBreak) || errors.Is(err, errContinue) {
			return nil, errors.New("jinja: break or continue outside a loop")
		}
		return nil, err
	}
	return out.runs, nil
}

type scope struct {
	vars   map[string]any
	parent *scope
}

func (s *scope) lookup(name string) (any, bool) {
	for c := s; c != nil; c = c.parent {
		if v, ok := c.vars[name]; ok {
			return v, true
		}
	}
	return nil, false
}

type renderer struct {
	lim     Limits
	now     func() time.Time
	globals *scope
	steps   int
	depth   int
	bytes   int
}

var (
	errBreak    = errors.New("break")
	errContinue = errors.New("continue")
)

func (r *renderer) step() error {
	r.steps++
	if r.steps > r.lim.Steps {
		return fmt.Errorf("%w: more than %d steps", ErrLimit, r.lim.Steps)
	}
	return nil
}

// outBuf collects rendered runs, merging neighbours of the same trust.
type outBuf struct {
	r    *renderer
	runs []Run
}

func (o *outBuf) write(text string, trusted bool) error {
	if text == "" {
		return nil
	}
	o.r.bytes += len(text)
	if o.r.bytes > o.r.lim.Output {
		return fmt.Errorf("%w: output past %d bytes", ErrLimit, o.r.lim.Output)
	}
	if n := len(o.runs); n > 0 && o.runs[n-1].Trusted == trusted {
		o.runs[n-1].Text += text
		return nil
	}
	o.runs = append(o.runs, Run{Text: text, Trusted: trusted})
	return nil
}

func (o *outBuf) writeValue(v any) error {
	if s, ok := v.(Str); ok {
		for _, run := range s.runs {
			if err := o.write(run.Text, run.Trusted); err != nil {
				return err
			}
		}
		return nil
	}
	return o.write(pyStr(v), isTrusted(v))
}

func (o *outBuf) str() Str { return Str{runs: o.runs} }

func (r *renderer) exec(body []stmt, sc *scope, out *outBuf) error {
	for _, s := range body {
		if err := r.step(); err != nil {
			return err
		}
		if err := r.execOne(s, sc, out); err != nil {
			return err
		}
	}
	return nil
}

func (r *renderer) execOne(s stmt, sc *scope, out *outBuf) error {
	switch s := s.(type) {
	case *textStmt:
		return out.write(s.text, true)
	case *outputStmt:
		v, err := r.eval(s.e, sc)
		if err != nil {
			return lineErr(s.at, err)
		}
		return out.writeValue(v)
	case *ifStmt:
		for i, c := range s.conds {
			v, err := r.eval(c, sc)
			if err != nil {
				return lineErr(s.at, err)
			}
			if truthy(v) {
				return r.exec(s.bodies[i], sc, out)
			}
		}
		return r.exec(s.els, sc, out)
	case *forStmt:
		return r.execFor(s, sc, out)
	case *setStmt:
		return r.execSet(s, sc)
	case *macroStmt:
		sc.vars[s.m.name] = boundMacro{m: s.m, def: sc}
		return nil
	case *exprStmt:
		_, err := r.eval(s.e, sc)
		return lineErr(s.at, err)
	case *loopCtl:
		if s.brk {
			return errBreak
		}
		return errContinue
	}
	return fmt.Errorf("jinja: unknown statement %T", s)
}

func lineErr(line int, err error) error {
	var re *RaiseError
	if err == nil || errors.As(err, &re) || errors.Is(err, ErrLimit) {
		return err
	}
	if strings.HasPrefix(err.Error(), "jinja: line ") {
		return err
	}
	return fmt.Errorf("jinja: line %d: %w", line, err)
}

func (r *renderer) execFor(s *forStmt, sc *scope, out *outBuf) error {
	it, err := r.eval(s.iter, sc)
	if err != nil {
		return lineErr(s.at, err)
	}
	items, err := iterate(it)
	if err != nil {
		return lineErr(s.at, err)
	}
	if s.filter != nil {
		kept := items[:0:0]
		for _, item := range items {
			inner := &scope{vars: map[string]any{}, parent: sc}
			if err := bind(inner, s.targets, item); err != nil {
				return lineErr(s.at, err)
			}
			v, err := r.eval(s.filter, inner)
			if err != nil {
				return lineErr(s.at, err)
			}
			if truthy(v) {
				kept = append(kept, item)
			}
		}
		items = kept
	}
	if len(items) == 0 {
		return r.exec(s.els, sc, out)
	}
	n := int64(len(items))
	for i, item := range items {
		if err := r.step(); err != nil {
			return err
		}
		inner := &scope{vars: map[string]any{}, parent: sc}
		if err := bind(inner, s.targets, item); err != nil {
			return lineErr(s.at, err)
		}
		loop := NewDict()
		k := int64(i)
		loop.set("index", k+1, true)
		loop.set("index0", k, true)
		loop.set("revindex", n-k, true)
		loop.set("revindex0", n-k-1, true)
		loop.set("first", i == 0, true)
		loop.set("last", k == n-1, true)
		loop.set("length", n, true)
		loop.set("depth", int64(1), true)
		loop.set("depth0", int64(0), true)
		if i > 0 {
			loop.set("previtem", items[i-1], true)
		} else {
			loop.set("previtem", undefined{name: "previtem"}, true)
		}
		if k < n-1 {
			loop.set("nextitem", items[i+1], true)
		} else {
			loop.set("nextitem", undefined{name: "nextitem"}, true)
		}
		inner.vars["loop"] = loop
		err := r.exec(s.body, inner, out)
		if errors.Is(err, errBreak) {
			break
		}
		if err != nil && !errors.Is(err, errContinue) {
			return err
		}
	}
	return nil
}

// bind assigns item to one name, or unpacks it over several.
func bind(sc *scope, names []string, item any) error {
	if len(names) == 1 {
		sc.vars[names[0]] = item
		return nil
	}
	l, ok := item.([]any)
	if !ok || len(l) != len(names) {
		return fmt.Errorf("cannot unpack %s into %d names", typeName(item), len(names))
	}
	for i, n := range names {
		sc.vars[n] = l[i]
	}
	return nil
}

func (r *renderer) execSet(s *setStmt, sc *scope) error {
	var v any
	if s.body != nil {
		buf := &outBuf{r: r}
		if err := r.exec(s.body, sc, buf); err != nil {
			return err
		}
		v = buf.str()
	} else {
		var err error
		if v, err = r.eval(s.value, sc); err != nil {
			return lineErr(s.at, err)
		}
	}
	if s.attr != "" {
		obj, _ := sc.lookup(s.targets[0])
		d, ok := obj.(*Dict)
		if !ok || !d.ns {
			return fmt.Errorf("jinja: line %d: cannot assign attribute %s on %s: only a namespace() takes one", s.at, s.attr, typeName(obj))
		}
		d.set(s.attr, v, true)
		return nil
	}
	return lineErr(s.at, bind(sc, s.targets, v))
}

// iterate is the items a for loop visits: a list's elements, a dict's keys, a string's characters.
func iterate(v any) ([]any, error) {
	switch x := v.(type) {
	case []any:
		return x, nil
	case *Dict:
		out := make([]any, len(x.keys))
		for i, k := range x.keys {
			out[i] = derive(k, boolTrust(x.keyTrusted[k]))
		}
		return out, nil
	case Str:
		var out []any
		for _, c := range x.String() {
			out = append(out, derive(string(c), x))
		}
		return out, nil
	case undefined:
		return nil, nil
	}
	return nil, fmt.Errorf("'%s' object is not iterable", typeName(v))
}

// boolTrust is a stand-in value whose trust is t, for derive.
func boolTrust(t bool) any {
	if t {
		return nil
	}
	return untrustedStr("x")
}

// Expressions.

func (r *renderer) eval(e expr, sc *scope) (any, error) {
	if err := r.step(); err != nil {
		return nil, err
	}
	r.depth++
	defer func() { r.depth-- }()
	if r.depth > r.lim.Depth {
		return nil, fmt.Errorf("%w: expressions nested deeper than %d", ErrLimit, r.lim.Depth)
	}
	switch e := e.(type) {
	case *litExpr:
		return e.v, nil
	case *nameExpr:
		if v, ok := sc.lookup(e.name); ok {
			return v, nil
		}
		if f, ok := globalFuncs[e.name]; ok {
			return builtin{name: e.name, fn: f}, nil
		}
		return undefined{name: e.name}, nil
	case *listExpr:
		out := make([]any, len(e.items))
		for i, it := range e.items {
			v, err := r.eval(it, sc)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	case *dictExpr:
		d := NewDict()
		for i := range e.keys {
			k, err := r.eval(e.keys[i], sc)
			if err != nil {
				return nil, err
			}
			v, err := r.eval(e.vals[i], sc)
			if err != nil {
				return nil, err
			}
			d.set(pyStr(k), v, isTrusted(k))
		}
		return d, nil
	case *attrExpr:
		obj, err := r.eval(e.obj, sc)
		if err != nil {
			return nil, err
		}
		if u, ok := obj.(undefined); ok {
			return nil, fmt.Errorf("%s is undefined, so it has no attribute %q", describeUndefined(u), e.name)
		}
		return getAttr(obj, e.name), nil
	case *indexExpr:
		obj, err := r.eval(e.obj, sc)
		if err != nil {
			return nil, err
		}
		idx, err := r.eval(e.idx, sc)
		if err != nil {
			return nil, err
		}
		if u, ok := obj.(undefined); ok {
			return nil, fmt.Errorf("%s is undefined, so it has no item %s", describeUndefined(u), pyRepr(idx))
		}
		return getItem(obj, idx), nil
	case *sliceExpr:
		return r.evalSlice(e, sc)
	case *callExpr:
		return r.evalCall(e, sc)
	case *filterExpr:
		obj, err := r.eval(e.obj, sc)
		if err != nil {
			return nil, err
		}
		args, kw, err := r.evalArgs(e.args, e.kwargs, sc)
		if err != nil {
			return nil, err
		}
		return r.applyFilter(e.name, obj, args, kw)
	case *testExpr:
		obj, err := r.eval(e.obj, sc)
		if err != nil {
			return nil, err
		}
		args, _, err := r.evalArgs(e.args, nil, sc)
		if err != nil {
			return nil, err
		}
		ok, err := applyTest(e.name, obj, args)
		if err != nil {
			return nil, err
		}
		return ok != e.neg, nil
	case *unaryExpr:
		x, err := r.eval(e.x, sc)
		if err != nil {
			return nil, err
		}
		switch e.op {
		case "not":
			return !truthy(x), nil
		case "-":
			switch n := x.(type) {
			case int64:
				return -n, nil
			case float64:
				return -n, nil
			}
			return nil, fmt.Errorf("bad operand for unary -: %s", typeName(x))
		case "+":
			return x, nil
		}
	case *binExpr:
		return r.evalBin(e, sc)
	case *condExpr:
		c, err := r.eval(e.cond, sc)
		if err != nil {
			return nil, err
		}
		if truthy(c) {
			return r.eval(e.yes, sc)
		}
		if e.no == nil {
			return undefined{}, nil
		}
		return r.eval(e.no, sc)
	}
	return nil, fmt.Errorf("unknown expression %T", e)
}

func (r *renderer) evalArgs(args []expr, kwargs []kwarg, sc *scope) ([]any, map[string]any, error) {
	out := make([]any, len(args))
	for i, a := range args {
		v, err := r.eval(a, sc)
		if err != nil {
			return nil, nil, err
		}
		out[i] = v
	}
	var kw map[string]any
	if len(kwargs) > 0 {
		kw = map[string]any{}
		for _, k := range kwargs {
			v, err := r.eval(k.v, sc)
			if err != nil {
				return nil, nil, err
			}
			kw[k.name] = v
		}
	}
	return out, kw, nil
}

func (r *renderer) evalBin(e *binExpr, sc *scope) (any, error) {
	l, err := r.eval(e.l, sc)
	if err != nil {
		return nil, err
	}
	switch e.op {
	case "and":
		if !truthy(l) {
			return l, nil
		}
		return r.eval(e.r, sc)
	case "or":
		if truthy(l) {
			return l, nil
		}
		return r.eval(e.r, sc)
	}
	rv, err := r.eval(e.r, sc)
	if err != nil {
		return nil, err
	}
	switch e.op {
	case "~":
		return concat(asStr(l), asStr(rv)), nil
	case "==":
		return equal(l, rv), nil
	case "!=":
		return !equal(l, rv), nil
	case "<", ">", "<=", ">=":
		c, err := compare(l, rv)
		if err != nil {
			return nil, err
		}
		switch e.op {
		case "<":
			return c < 0, nil
		case ">":
			return c > 0, nil
		case "<=":
			return c <= 0, nil
		}
		return c >= 0, nil
	case "in", "not in":
		in, err := contains(rv, l)
		if err != nil {
			return nil, err
		}
		return in == (e.op == "in"), nil
	case "+":
		switch a := l.(type) {
		case Str:
			if b, ok := rv.(Str); ok {
				return concat(a, b), nil
			}
		case []any:
			if b, ok := rv.([]any); ok {
				out := make([]any, 0, len(a)+len(b))
				return append(append(out, a...), b...), nil
			}
		}
		return arith(e.op, l, rv)
	case "*":
		if s, ok := l.(Str); ok {
			if n, ok := rv.(int64); ok {
				if n < 0 {
					n = 0
				}
				if int(n)*len(s.String()) > r.lim.Output {
					return nil, fmt.Errorf("%w: string repeat past %d bytes", ErrLimit, r.lim.Output)
				}
				return derive(strings.Repeat(s.String(), int(n)), s), nil
			}
		}
		return arith(e.op, l, rv)
	}
	return arith(e.op, l, rv)
}

// asStr is v as a string value for ~ and string methods, keeping a string's runs.
func asStr(v any) Str {
	if s, ok := v.(Str); ok {
		return s
	}
	return derive(pyStr(v), v)
}

func arith(op string, l, r any) (any, error) {
	if b, ok := l.(bool); ok {
		l = boolInt(b)
	}
	if b, ok := r.(bool); ok {
		r = boolInt(b)
	}
	li, lInt := l.(int64)
	ri, rInt := r.(int64)
	if lInt && rInt {
		switch op {
		case "+":
			return li + ri, nil
		case "-":
			return li - ri, nil
		case "*":
			return li * ri, nil
		case "/":
			if ri == 0 {
				return nil, errors.New("division by zero")
			}
			return float64(li) / float64(ri), nil
		case "//":
			if ri == 0 {
				return nil, errors.New("division by zero")
			}
			q := li / ri
			if (li%ri != 0) && ((li < 0) != (ri < 0)) {
				q--
			}
			return q, nil
		case "%":
			if ri == 0 {
				return nil, errors.New("modulo by zero")
			}
			m := li % ri
			if m != 0 && ((m < 0) != (ri < 0)) {
				m += ri
			}
			return m, nil
		case "**":
			if ri >= 0 && ri < 64 {
				out := int64(1)
				for range ri {
					out *= li
				}
				return out, nil
			}
			return math.Pow(float64(li), float64(ri)), nil
		}
	}
	lf, lok := toFloat(l)
	rf, rok := toFloat(r)
	if !lok || !rok {
		return nil, fmt.Errorf("unsupported operand types for %s: %s and %s", op, typeName(l), typeName(r))
	}
	switch op {
	case "+":
		return lf + rf, nil
	case "-":
		return lf - rf, nil
	case "*":
		return lf * rf, nil
	case "/":
		if rf == 0 {
			return nil, errors.New("division by zero")
		}
		return lf / rf, nil
	case "//":
		if rf == 0 {
			return nil, errors.New("division by zero")
		}
		return math.Floor(lf / rf), nil
	case "%":
		if rf == 0 {
			return nil, errors.New("modulo by zero")
		}
		m := math.Mod(lf, rf)
		if m != 0 && ((m < 0) != (rf < 0)) {
			m += rf
		}
		return m, nil
	case "**":
		return math.Pow(lf, rf), nil
	}
	return nil, fmt.Errorf("unknown operator %s", op)
}

func boolInt(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

func toFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case int64:
		return float64(x), true
	case float64:
		return x, true
	case bool:
		return float64(boolInt(x)), true
	}
	return 0, false
}

// equal is Python ==.
func equal(a, b any) bool {
	switch x := a.(type) {
	case nil:
		return b == nil
	case undefined:
		_, ok := b.(undefined)
		return ok
	case Str:
		y, ok := b.(Str)
		return ok && x.String() == y.String()
	case []any:
		y, ok := b.([]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for i := range x {
			if !equal(x[i], y[i]) {
				return false
			}
		}
		return true
	case *Dict:
		y, ok := b.(*Dict)
		if !ok || len(x.keys) != len(y.keys) {
			return false
		}
		for _, k := range x.keys {
			yv, ok := y.m[k]
			if !ok || !equal(x.m[k], yv) {
				return false
			}
		}
		return true
	}
	af, aok := toFloat(a)
	bf, bok := toFloat(b)
	if aok && bok {
		return af == bf
	}
	return false
}

func compare(a, b any) (int, error) {
	if x, ok := a.(Str); ok {
		if y, ok := b.(Str); ok {
			return strings.Compare(x.String(), y.String()), nil
		}
	}
	af, aok := toFloat(a)
	bf, bok := toFloat(b)
	if !aok || !bok {
		return 0, fmt.Errorf("cannot order %s and %s", typeName(a), typeName(b))
	}
	switch {
	case af < bf:
		return -1, nil
	case af > bf:
		return 1, nil
	}
	return 0, nil
}

// contains is Python's "needle in hay".
func contains(hay, needle any) (bool, error) {
	switch h := hay.(type) {
	case Str:
		n, ok := needle.(Str)
		if !ok {
			return false, fmt.Errorf("'in <string>' requires a string, not %s", typeName(needle))
		}
		return strings.Contains(h.String(), n.String()), nil
	case []any:
		for _, e := range h {
			if equal(e, needle) {
				return true, nil
			}
		}
		return false, nil
	case *Dict:
		_, ok := h.m[pyStr(needle)]
		return ok, nil
	case undefined, nil:
		return false, nil
	}
	return false, fmt.Errorf("argument of type %s is not iterable", typeName(hay))
}

// getAttr is obj.name: a method of a string, list or dict when it has one by that name, else a dict's key.
func getAttr(obj any, name string) any {
	switch x := obj.(type) {
	case Str:
		if _, ok := strMethods[name]; ok {
			return boundMethod{recv: x, name: name}
		}
	case *Dict:
		if !x.ns {
			if _, ok := dictMethods[name]; ok {
				return boundMethod{recv: x, name: name}
			}
		}
		if v, ok := x.get(name); ok {
			return v
		}
	case []any:
		if _, ok := listMethods[name]; ok {
			return boundMethod{recv: x, name: name}
		}
	}
	return undefined{name: name}
}

// getItem is obj[idx]: a dict's key, or a list's or string's index counted from the end when negative.
func getItem(obj, idx any) any {
	switch x := obj.(type) {
	case *Dict:
		if v, ok := x.get(pyStr(idx)); ok {
			return v
		}
		if s, ok := idx.(Str); ok {
			if _, isMethod := dictMethods[s.String()]; isMethod && !x.ns {
				return boundMethod{recv: x, name: s.String()}
			}
		}
	case []any:
		if i, ok := idx.(int64); ok {
			if i < 0 {
				i += int64(len(x))
			}
			if i >= 0 && i < int64(len(x)) {
				return x[i]
			}
		}
	case Str:
		if i, ok := idx.(int64); ok {
			rs := []rune(x.String())
			if i < 0 {
				i += int64(len(rs))
			}
			if i >= 0 && i < int64(len(rs)) {
				return derive(string(rs[i]), x)
			}
		}
	}
	return undefined{name: pyStr(idx)}
}

func (r *renderer) evalSlice(e *sliceExpr, sc *scope) (any, error) {
	obj, err := r.eval(e.obj, sc)
	if err != nil {
		return nil, err
	}
	bound := func(x expr) (*int64, error) {
		if x == nil {
			return nil, nil
		}
		v, err := r.eval(x, sc)
		if err != nil {
			return nil, err
		}
		switch n := v.(type) {
		case nil, undefined:
			return nil, nil
		case int64:
			return &n, nil
		}
		return nil, fmt.Errorf("slice indices must be integers, not %s", typeName(v))
	}
	lo, err := bound(e.lo)
	if err != nil {
		return nil, err
	}
	hi, err := bound(e.hi)
	if err != nil {
		return nil, err
	}
	st, err := bound(e.step)
	if err != nil {
		return nil, err
	}
	step := int64(1)
	if st != nil {
		step = *st
	}
	if step == 0 {
		return nil, errors.New("slice step cannot be zero")
	}
	switch x := obj.(type) {
	case []any:
		idx := sliceIndices(int64(len(x)), lo, hi, step)
		out := make([]any, len(idx))
		for i, j := range idx {
			out[i] = x[j]
		}
		return out, nil
	case Str:
		rs := []rune(x.String())
		idx := sliceIndices(int64(len(rs)), lo, hi, step)
		out := make([]rune, len(idx))
		for i, j := range idx {
			out[i] = rs[j]
		}
		return derive(string(out), x), nil
	case undefined, nil:
		return undefined{}, nil
	}
	return nil, fmt.Errorf("%s cannot be sliced", typeName(obj))
}

// sliceIndices is the indices Python's seq[lo:hi:step] selects from a sequence of length n.
func sliceIndices(n int64, lo, hi *int64, step int64) []int64 {
	norm := func(p *int64, def, min, max int64) int64 {
		if p == nil {
			return def
		}
		v := *p
		if v < 0 {
			v += n
		}
		if v < min {
			v = min
		}
		if v > max {
			v = max
		}
		return v
	}
	var out []int64
	if step > 0 {
		start, stop := norm(lo, 0, 0, n), norm(hi, n, 0, n)
		for i := start; i < stop; i += step {
			out = append(out, i)
		}
	} else {
		start, stop := norm(lo, n-1, -1, n-1), norm(hi, -1, -1, n-1)
		if hi == nil {
			stop = -1
		}
		for i := start; i > stop; i += step {
			out = append(out, i)
		}
	}
	return out
}

// Callables.

type builtin struct {
	name string
	fn   func(r *renderer, args []any, kw map[string]any) (any, error)
}

type boundMethod struct {
	recv any
	name string
}

type boundMacro struct {
	m   *macro
	def *scope
}

func (r *renderer) evalCall(e *callExpr, sc *scope) (any, error) {
	fn, err := r.eval(e.fn, sc)
	if err != nil {
		return nil, err
	}
	args, kw, err := r.evalArgs(e.args, e.kwargs, sc)
	if err != nil {
		return nil, err
	}
	switch f := fn.(type) {
	case builtin:
		return f.fn(r, args, kw)
	case boundMethod:
		return callMethod(f, args, kw)
	case boundMacro:
		return r.callMacro(f, args, kw)
	case undefined:
		return nil, fmt.Errorf("%s is undefined and cannot be called", describeUndefined(f))
	}
	return nil, fmt.Errorf("%s is not callable", typeName(fn))
}

func hasKey(m map[string]any, k string) bool {
	_, ok := m[k]
	return ok
}

func describeUndefined(u undefined) string {
	if u.name == "" {
		return "a value"
	}
	return "'" + u.name + "'"
}

func (r *renderer) callMacro(b boundMacro, args []any, kw map[string]any) (any, error) {
	r.depth++
	defer func() { r.depth-- }()
	if r.depth > r.lim.Depth {
		return nil, fmt.Errorf("%w: macro calls nested deeper than %d", ErrLimit, r.lim.Depth)
	}
	m := b.m
	if len(args) > len(m.params) {
		return nil, fmt.Errorf("macro %s takes %d arguments, %d given", m.name, len(m.params), len(args))
	}
	sc := &scope{vars: map[string]any{}, parent: b.def}
	for i, p := range m.params {
		switch {
		case i < len(args):
			sc.vars[p] = args[i]
		case hasKey(kw, p):
			sc.vars[p] = kw[p]
		case m.defaults[p] != nil:
			v, err := r.eval(m.defaults[p], sc)
			if err != nil {
				return nil, err
			}
			sc.vars[p] = v
		default:
			sc.vars[p] = undefined{name: p}
		}
	}
	for k, v := range kw {
		if _, ok := sc.vars[k]; !ok {
			sc.vars[k] = v
		}
	}
	buf := &outBuf{r: r}
	if err := r.exec(m.body, sc, buf); err != nil {
		return nil, err
	}
	return buf.str(), nil
}
