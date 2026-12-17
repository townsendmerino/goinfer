package jinja

import (
	"fmt"
	"slices"
)

// Statements.
type (
	stmt interface{ line() int }

	textStmt struct {
		at   int
		text string
	}
	outputStmt struct {
		at int
		e  expr
	}
	ifStmt struct {
		at     int
		conds  []expr   // if, then each elif
		bodies [][]stmt // one per cond
		els    []stmt
	}
	forStmt struct {
		at      int
		targets []string // one name, or several to unpack each item into
		iter    expr
		filter  expr // the loop's "if" clause, or nil
		body    []stmt
		els     []stmt // run when no item passes
	}
	setStmt struct {
		at      int
		targets []string // a name, or names to unpack into
		attr    string   // set ns.attr = ...: targets holds ns
		value   expr     // nil for a block set
		body    []stmt   // {% set x %}...{% endset %}
	}
	macroStmt struct {
		at int
		m  *macro
	}
	exprStmt struct { // a bare call statement: {% do x %} has no other use here
		at int
		e  expr
	}
	loopCtl struct {
		at  int
		brk bool
	}
)

func (s *textStmt) line() int   { return s.at }
func (s *outputStmt) line() int { return s.at }
func (s *ifStmt) line() int     { return s.at }
func (s *forStmt) line() int    { return s.at }
func (s *setStmt) line() int    { return s.at }
func (s *macroStmt) line() int  { return s.at }
func (s *exprStmt) line() int   { return s.at }
func (s *loopCtl) line() int    { return s.at }

// Expressions.
type (
	expr interface{}

	litExpr  struct{ v any }
	nameExpr struct{ name string }
	listExpr struct{ items []expr }
	dictExpr struct{ keys, vals []expr }
	attrExpr struct {
		obj  expr
		name string
	}
	indexExpr struct{ obj, idx expr }
	sliceExpr struct{ obj, lo, hi, step expr }
	callExpr  struct {
		fn     expr
		args   []expr
		kwargs []kwarg
	}
	filterExpr struct {
		obj    expr
		name   string
		args   []expr
		kwargs []kwarg
	}
	testExpr struct {
		obj  expr
		name string
		args []expr
		neg  bool
	}
	binExpr struct {
		op   string
		l, r expr
	}
	unaryExpr struct {
		op string
		x  expr
	}
	condExpr struct{ cond, yes, no expr } // no is nil when the else is omitted
)

type kwarg struct {
	name string
	v    expr
}

type macro struct {
	name     string
	params   []string
	defaults map[string]expr
	body     []stmt
}

// parser builds statements from a template's pieces.
type parser struct {
	ps    []piece
	pos   int
	depth int
	// within one tag
	toks []token
	tp   int
}

const maxParseDepth = 128

func parse(ps []piece) ([]stmt, error) {
	p := &parser{ps: ps}
	body, end, err := p.block()
	if err != nil {
		return nil, err
	}
	if end != "" {
		return nil, fmt.Errorf("line %d: unexpected {%% %s %%}", p.ps[p.pos-1].line, end)
	}
	return body, nil
}

// block parses statements until a block tag whose keyword is one a caller ends on (endif, else, endfor, ...), or the
// end of the template ("" then). The ending tag's tokens are left in p.toks after its keyword.
func (p *parser) block(ends ...string) ([]stmt, string, error) {
	p.depth++
	defer func() { p.depth-- }()
	if p.depth > maxParseDepth {
		return nil, "", fmt.Errorf("template nesting deeper than %d", maxParseDepth)
	}
	var out []stmt
	for p.pos < len(p.ps) {
		pc := p.ps[p.pos]
		p.pos++
		switch pc.kind {
		case pText:
			out = append(out, &textStmt{at: pc.line, text: pc.text})
		case pOutput:
			p.toks, p.tp = pc.toks, 0
			e, err := p.expr()
			if err != nil {
				return nil, "", err
			}
			if err := p.expectEOF(); err != nil {
				return nil, "", err
			}
			out = append(out, &outputStmt{at: pc.line, e: e})
		case pBlock:
			p.toks, p.tp = pc.toks, 0
			kw := p.next()
			if kw.kind != tName {
				return nil, "", fmt.Errorf("line %d: a block tag starts with a keyword", pc.line)
			}
			if slices.Contains(ends, kw.s) {
				return out, kw.s, nil
			}
			s, err := p.statement(kw.s, pc.line)
			if err != nil {
				return nil, "", err
			}
			if s != nil {
				out = append(out, s)
			}
		}
	}
	if len(ends) > 0 {
		return nil, "", fmt.Errorf("template ends before {%% %s %%}", ends[len(ends)-1])
	}
	return out, "", nil
}

func (p *parser) statement(kw string, line int) (stmt, error) {
	switch kw {
	case "if":
		return p.ifStmt(line)
	case "for":
		return p.forStmt(line)
	case "set":
		return p.setStmt(line)
	case "macro":
		return p.macroStmt(line)
	case "break", "continue":
		if err := p.expectEOF(); err != nil {
			return nil, err
		}
		return &loopCtl{at: line, brk: kw == "break"}, nil
	case "do":
		e, err := p.expr()
		if err != nil {
			return nil, err
		}
		return &exprStmt{at: line, e: e}, p.expectEOF()
	case "generation", "endgeneration":
		// Hugging Face's AssistantTracker marks assistant spans for training masks; it renders nothing.
		return nil, p.expectEOF()
	}
	return nil, fmt.Errorf("line %d: unsupported tag {%% %s %%}", line, kw)
}

func (p *parser) ifStmt(line int) (stmt, error) {
	s := &ifStmt{at: line}
	cond, err := p.expr()
	if err != nil {
		return nil, err
	}
	if err := p.expectEOF(); err != nil {
		return nil, err
	}
	for {
		body, end, err := p.block("elif", "else", "endif")
		if err != nil {
			return nil, err
		}
		s.conds, s.bodies = append(s.conds, cond), append(s.bodies, body)
		switch end {
		case "elif":
			if cond, err = p.expr(); err != nil {
				return nil, err
			}
			if err := p.expectEOF(); err != nil {
				return nil, err
			}
			continue
		case "else":
			if err := p.expectEOF(); err != nil {
				return nil, err
			}
			if s.els, _, err = p.block("endif"); err != nil {
				return nil, err
			}
		}
		return s, p.expectEOF()
	}
}

func (p *parser) forStmt(line int) (stmt, error) {
	s := &forStmt{at: line}
	paren := p.accept(tOp, "(")
	for {
		t := p.next()
		if t.kind != tName {
			return nil, fmt.Errorf("line %d: for takes a name", line)
		}
		s.targets = append(s.targets, t.s)
		if !p.accept(tOp, ",") {
			break
		}
	}
	if paren && !p.accept(tOp, ")") {
		return nil, fmt.Errorf("line %d: unclosed ( in for", line)
	}
	if !p.accept(tName, "in") {
		return nil, fmt.Errorf("line %d: for without in", line)
	}
	var err error
	// The iterable is parsed without the ternary, so the loop's own "if" clause is not read as one.
	if s.iter, err = p.orExpr(); err != nil {
		return nil, err
	}
	if p.accept(tName, "if") {
		if s.filter, err = p.expr(); err != nil {
			return nil, err
		}
	}
	p.accept(tName, "recursive")
	if err := p.expectEOF(); err != nil {
		return nil, err
	}
	body, end, err := p.block("else", "endfor")
	if err != nil {
		return nil, err
	}
	s.body = body
	if end == "else" {
		if err := p.expectEOF(); err != nil {
			return nil, err
		}
		if s.els, _, err = p.block("endfor"); err != nil {
			return nil, err
		}
	}
	return s, p.expectEOF()
}

func (p *parser) setStmt(line int) (stmt, error) {
	s := &setStmt{at: line}
	for {
		t := p.next()
		if t.kind != tName {
			return nil, fmt.Errorf("line %d: set takes a name", line)
		}
		s.targets = append(s.targets, t.s)
		if len(s.targets) == 1 && p.accept(tOp, ".") {
			a := p.next()
			if a.kind != tName {
				return nil, fmt.Errorf("line %d: set %s. takes an attribute name", line, t.s)
			}
			s.attr = a.s
			break
		}
		if !p.accept(tOp, ",") {
			break
		}
	}
	if p.accept(tOp, "=") {
		var err error
		if s.value, err = p.tupleExpr(); err != nil {
			return nil, err
		}
		return s, p.expectEOF()
	}
	if err := p.expectEOF(); err != nil {
		return nil, err
	}
	if len(s.targets) != 1 || s.attr != "" {
		return nil, fmt.Errorf("line %d: a block set takes one name", line)
	}
	body, _, err := p.block("endset")
	if err != nil {
		return nil, err
	}
	s.body = body
	return s, p.expectEOF()
}

func (p *parser) macroStmt(line int) (stmt, error) {
	name := p.next()
	if name.kind != tName || !p.accept(tOp, "(") {
		return nil, fmt.Errorf("line %d: macro takes a name and a parameter list", line)
	}
	m := &macro{name: name.s, defaults: map[string]expr{}}
	for !p.accept(tOp, ")") {
		t := p.next()
		if t.kind != tName {
			return nil, fmt.Errorf("line %d: macro %s: bad parameter", line, name.s)
		}
		m.params = append(m.params, t.s)
		if p.accept(tOp, "=") {
			d, err := p.expr()
			if err != nil {
				return nil, err
			}
			m.defaults[t.s] = d
		}
		if !p.accept(tOp, ",") && !p.peekIs(tOp, ")") {
			return nil, fmt.Errorf("line %d: macro %s: expected , or )", line, name.s)
		}
	}
	if err := p.expectEOF(); err != nil {
		return nil, err
	}
	body, _, err := p.block("endmacro")
	if err != nil {
		return nil, err
	}
	m.body = body
	return &macroStmt{at: line, m: m}, p.expectEOF()
}

// Token helpers.

func (p *parser) peek() token {
	if p.tp < len(p.toks) {
		return p.toks[p.tp]
	}
	return token{kind: tEOF}
}

func (p *parser) next() token {
	t := p.peek()
	if p.tp < len(p.toks) {
		p.tp++
	}
	return t
}

func (p *parser) peekIs(k tokKind, s string) bool {
	t := p.peek()
	return t.kind == k && t.s == s
}

func (p *parser) accept(k tokKind, s string) bool {
	if p.peekIs(k, s) {
		p.tp++
		return true
	}
	return false
}

func (p *parser) expectEOF() error {
	if t := p.peek(); t.kind != tEOF {
		return fmt.Errorf("line %d: unexpected %s", t.line, describe(t))
	}
	return nil
}

func describe(t token) string {
	switch t.kind {
	case tString:
		return fmt.Sprintf("string %q", t.s)
	case tNumber:
		return fmt.Sprintf("number %v", t.num)
	case tEOF:
		return "end of tag"
	}
	return fmt.Sprintf("%q", t.s)
}

// Expressions, loosest first: ternary, or, and, not, comparison, + -, ~, * / // %, **, unary, then a primary with its
// postfix operators, filters and tests.

func (p *parser) tupleExpr() (expr, error) {
	e, err := p.expr()
	if err != nil || !p.peekIs(tOp, ",") {
		return e, err
	}
	items := []expr{e}
	for p.accept(tOp, ",") {
		if p.peek().kind == tEOF {
			break
		}
		e, err := p.expr()
		if err != nil {
			return nil, err
		}
		items = append(items, e)
	}
	return &listExpr{items: items}, nil
}

func (p *parser) expr() (expr, error) {
	p.depth++
	defer func() { p.depth-- }()
	if p.depth > maxParseDepth {
		return nil, fmt.Errorf("expression nesting deeper than %d", maxParseDepth)
	}
	yes, err := p.orExpr()
	if err != nil {
		return nil, err
	}
	for p.accept(tName, "if") {
		cond, err := p.orExpr()
		if err != nil {
			return nil, err
		}
		var no expr
		if p.accept(tName, "else") {
			if no, err = p.expr(); err != nil {
				return nil, err
			}
		}
		yes = &condExpr{cond: cond, yes: yes, no: no}
	}
	return yes, nil
}

func (p *parser) orExpr() (expr, error) {
	l, err := p.andExpr()
	for err == nil && p.accept(tName, "or") {
		var r expr
		if r, err = p.andExpr(); err == nil {
			l = &binExpr{op: "or", l: l, r: r}
		}
	}
	return l, err
}

func (p *parser) andExpr() (expr, error) {
	l, err := p.notExpr()
	for err == nil && p.accept(tName, "and") {
		var r expr
		if r, err = p.notExpr(); err == nil {
			l = &binExpr{op: "and", l: l, r: r}
		}
	}
	return l, err
}

func (p *parser) notExpr() (expr, error) {
	if p.accept(tName, "not") {
		x, err := p.notExpr()
		return &unaryExpr{op: "not", x: x}, err
	}
	return p.cmpExpr()
}

func (p *parser) cmpExpr() (expr, error) {
	l, err := p.addExpr()
	if err != nil {
		return nil, err
	}
	for {
		var op string
		t := p.peek()
		switch {
		case t.kind == tOp && slices.Contains([]string{"==", "!=", "<", ">", "<=", ">="}, t.s):
			op = t.s
			p.tp++
		case t.kind == tName && t.s == "in":
			op = "in"
			p.tp++
		case t.kind == tName && t.s == "not" && p.tp+1 < len(p.toks) && p.toks[p.tp+1].kind == tName && p.toks[p.tp+1].s == "in":
			op = "not in"
			p.tp += 2
		default:
			return l, nil
		}
		r, err := p.addExpr()
		if err != nil {
			return nil, err
		}
		l = &binExpr{op: op, l: l, r: r}
	}
}

func (p *parser) addExpr() (expr, error) {
	l, err := p.concatExpr()
	for err == nil && (p.peekIs(tOp, "+") || p.peekIs(tOp, "-")) {
		op := p.next().s
		var r expr
		if r, err = p.concatExpr(); err == nil {
			l = &binExpr{op: op, l: l, r: r}
		}
	}
	return l, err
}

func (p *parser) concatExpr() (expr, error) {
	l, err := p.mulExpr()
	for err == nil && p.accept(tOp, "~") {
		var r expr
		if r, err = p.mulExpr(); err == nil {
			l = &binExpr{op: "~", l: l, r: r}
		}
	}
	return l, err
}

func (p *parser) mulExpr() (expr, error) {
	l, err := p.powExpr()
	for err == nil && (p.peekIs(tOp, "*") || p.peekIs(tOp, "/") || p.peekIs(tOp, "//") || p.peekIs(tOp, "%")) {
		op := p.next().s
		var r expr
		if r, err = p.powExpr(); err == nil {
			l = &binExpr{op: op, l: l, r: r}
		}
	}
	return l, err
}

func (p *parser) powExpr() (expr, error) {
	l, err := p.unary()
	for err == nil && p.accept(tOp, "**") {
		var r expr
		if r, err = p.unary(); err == nil {
			l = &binExpr{op: "**", l: l, r: r}
		}
	}
	return l, err
}

func (p *parser) unary() (expr, error) {
	if p.peekIs(tOp, "-") || p.peekIs(tOp, "+") {
		op := p.next().s
		p.depth++
		defer func() { p.depth-- }()
		if p.depth > maxParseDepth {
			return nil, fmt.Errorf("expression nesting deeper than %d", maxParseDepth)
		}
		x, err := p.unary()
		if err != nil {
			return nil, err
		}
		return p.filters(&unaryExpr{op: op, x: x})
	}
	x, err := p.primary()
	if err != nil {
		return nil, err
	}
	if x, err = p.postfix(x); err != nil {
		return nil, err
	}
	return p.filters(x)
}

func (p *parser) primary() (expr, error) {
	t := p.next()
	switch t.kind {
	case tString:
		s := t.s
		for p.peek().kind == tString { // adjacent literals join, as in Python
			s += p.next().s
		}
		return &litExpr{v: trustedStr(s)}, nil
	case tNumber:
		return &litExpr{v: t.num}, nil
	case tName:
		switch t.s {
		case "true", "True":
			return &litExpr{v: true}, nil
		case "false", "False":
			return &litExpr{v: false}, nil
		case "none", "None":
			return &litExpr{v: nil}, nil
		}
		return &nameExpr{name: t.s}, nil
	case tOp:
		switch t.s {
		case "(":
			if p.accept(tOp, ")") {
				return &listExpr{}, nil
			}
			e, err := p.expr()
			if err != nil {
				return nil, err
			}
			if p.peekIs(tOp, ",") {
				items := []expr{e}
				for p.accept(tOp, ",") && !p.peekIs(tOp, ")") {
					x, err := p.expr()
					if err != nil {
						return nil, err
					}
					items = append(items, x)
				}
				e = &listExpr{items: items}
			}
			if !p.accept(tOp, ")") {
				return nil, fmt.Errorf("line %d: unclosed (", t.line)
			}
			return e, nil
		case "[":
			l := &listExpr{}
			for !p.accept(tOp, "]") {
				x, err := p.expr()
				if err != nil {
					return nil, err
				}
				l.items = append(l.items, x)
				if !p.accept(tOp, ",") && !p.peekIs(tOp, "]") {
					return nil, fmt.Errorf("line %d: expected , or ] in a list", t.line)
				}
			}
			return l, nil
		case "{":
			d := &dictExpr{}
			for !p.accept(tOp, "}") {
				k, err := p.expr()
				if err != nil {
					return nil, err
				}
				if !p.accept(tOp, ":") {
					return nil, fmt.Errorf("line %d: expected : in a dict", t.line)
				}
				v, err := p.expr()
				if err != nil {
					return nil, err
				}
				d.keys, d.vals = append(d.keys, k), append(d.vals, v)
				if !p.accept(tOp, ",") && !p.peekIs(tOp, "}") {
					return nil, fmt.Errorf("line %d: expected , or } in a dict", t.line)
				}
			}
			return d, nil
		}
	}
	return nil, fmt.Errorf("line %d: unexpected %s", t.line, describe(t))
}

func (p *parser) postfix(x expr) (expr, error) {
	for {
		switch {
		case p.accept(tOp, "."):
			t := p.next()
			switch t.kind {
			case tName:
				x = &attrExpr{obj: x, name: t.s}
			case tNumber:
				x = &indexExpr{obj: x, idx: &litExpr{v: t.num}}
			default:
				return nil, fmt.Errorf("line %d: expected a name after a dot", t.line)
			}
		case p.accept(tOp, "["):
			var parts [3]expr
			n := 0
			isSlice := false
			for {
				if !p.peekIs(tOp, ":") && !p.peekIs(tOp, "]") {
					e, err := p.expr()
					if err != nil {
						return nil, err
					}
					parts[n] = e
				}
				if p.accept(tOp, ":") {
					isSlice = true
					n++
					if n > 2 {
						return nil, fmt.Errorf("line %d: too many : in a slice", p.peek().line)
					}
					continue
				}
				break
			}
			if !p.accept(tOp, "]") {
				return nil, fmt.Errorf("line %d: unclosed [", p.peek().line)
			}
			if isSlice {
				x = &sliceExpr{obj: x, lo: parts[0], hi: parts[1], step: parts[2]}
			} else {
				x = &indexExpr{obj: x, idx: parts[0]}
			}
		case p.peekIs(tOp, "("):
			p.tp++
			args, kwargs, err := p.callArgs()
			if err != nil {
				return nil, err
			}
			x = &callExpr{fn: x, args: args, kwargs: kwargs}
		default:
			return x, nil
		}
	}
}

// callArgs reads arguments after "(" through ")".
func (p *parser) callArgs() ([]expr, []kwarg, error) {
	var args []expr
	var kwargs []kwarg
	for !p.accept(tOp, ")") {
		if t := p.peek(); t.kind == tName && p.tp+1 < len(p.toks) && p.toks[p.tp+1].kind == tOp && p.toks[p.tp+1].s == "=" {
			p.tp += 2
			v, err := p.expr()
			if err != nil {
				return nil, nil, err
			}
			kwargs = append(kwargs, kwarg{name: t.s, v: v})
		} else {
			v, err := p.expr()
			if err != nil {
				return nil, nil, err
			}
			args = append(args, v)
		}
		if !p.accept(tOp, ",") && !p.peekIs(tOp, ")") {
			return nil, nil, fmt.Errorf("line %d: expected , or ) in a call", p.peek().line)
		}
	}
	return args, kwargs, nil
}

// filters reads the "| name(args)" and "is [not] test" chain after x.
func (p *parser) filters(x expr) (expr, error) {
	for {
		switch {
		case p.accept(tOp, "|"):
			t := p.next()
			if t.kind != tName {
				return nil, fmt.Errorf("line %d: expected a filter name after |", t.line)
			}
			f := &filterExpr{obj: x, name: t.s}
			if p.accept(tOp, "(") {
				var err error
				if f.args, f.kwargs, err = p.callArgs(); err != nil {
					return nil, err
				}
			}
			x = f
		case p.accept(tName, "is"):
			te := &testExpr{obj: x, neg: p.accept(tName, "not")}
			t := p.next()
			if t.kind != tName {
				return nil, fmt.Errorf("line %d: expected a test name after is", t.line)
			}
			te.name = t.s
			if p.accept(tOp, "(") {
				args, _, err := p.callArgs()
				if err != nil {
					return nil, err
				}
				te.args = args
			} else if k := p.peek(); k.kind == tString || k.kind == tNumber || (k.kind == tName && !isKeyword(k.s)) {
				arg, err := p.primary()
				if err != nil {
					return nil, err
				}
				te.args = []expr{arg}
			}
			x = te
		default:
			return x, nil
		}
	}
}

func isKeyword(s string) bool {
	switch s {
	case "and", "or", "not", "in", "is", "if", "else", "recursive":
		return true
	}
	return false
}
