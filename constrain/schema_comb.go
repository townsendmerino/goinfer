package constrain

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"math/big"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// allOf and not. A value has to fit every branch of an `allOf` and every assertion beside it, so the branches are merged
// into one schema that says the same, which then compiles as any other does. `not` takes types and literals away from
// the schema it stands in. A combination with no exact merged form, or one no value fits, is an error that names it.
// A lenient compile takes such a schema as any value (compositeKeywords) and never comes here.

// combined reports that s is compiled through its merged form.
func combined(s map[string]any) bool {
	_, all := s["allOf"]
	_, not := s["not"]
	return all || not
}

// mergeKey is a merged schema: the schemas that were merged, by the identity of their maps.
type mergeKey string

// combState is what a document's merged schemas share. A merge is kept, so that a recursive document has finitely many
// schemas and each merged one is compiled once per nesting level.
type combState struct {
	merged map[mergeKey]map[string]any
	done   map[combSite]*node // nil while it is being compiled: met again then, it is a cycle with no nesting in it
}

type combSite struct {
	s     uintptr // the merged schema's map
	depth int
}

func mapID(m map[string]any) uintptr { return reflect.ValueOf(m).Pointer() }

// compileCombined compiles s, which carries allOf or not.
func (c compiler) compileCombined(s map[string]any, depth int) (*node, error) {
	m, err := c.refs.combine(s)
	if err != nil {
		return nil, err
	}
	comb := &c.refs.comb
	site := combSite{mapID(m), depth}
	if n, ok := comb.done[site]; ok {
		if n == nil {
			return nil, fmt.Errorf("constrain: an allOf refers to itself with no object or array in between")
		}
		return n, nil
	}
	if comb.done == nil {
		comb.done = map[combSite]*node{}
	}
	comb.done[site] = nil
	n, err := c.compile(m, depth)
	if err != nil {
		return nil, err
	}
	comb.done[site] = n
	return n, nil
}

// combine is the one schema equivalent to s, without allOf or not.
func (r *refState) combine(s map[string]any) (map[string]any, error) {
	parts, err := r.conjuncts(nil, s, 0)
	if err != nil {
		return nil, err
	}
	var id strings.Builder
	for _, p := range parts {
		fmt.Fprintf(&id, "%x,", mapID(p))
	}
	key := mergeKey(id.String())
	if m, ok := r.comb.merged[key]; ok {
		return m, nil
	}
	m, err := r.mergeParts(parts)
	if err != nil {
		return nil, err
	}
	if r.comb.merged == nil {
		r.comb.merged = map[mergeKey]map[string]any{}
	}
	r.comb.merged[key] = m
	return m, nil
}

// conjuncts appends to parts the schemas s requires a value to fit: s itself when it asserts something, the branches of
// its allOf, and in place of a branch that is a reference the schema it names. No schema is listed twice.
func (r *refState) conjuncts(parts []map[string]any, s map[string]any, chain int) ([]map[string]any, error) {
	if chain > maxRefChain {
		return nil, fmt.Errorf("constrain: allOf nests more than %d references and branches with no object or array in between", maxRefChain)
	}
	if r.work++; r.work > maxRefWork {
		return nil, fmt.Errorf("constrain: the schema's allOf branches pass %d schemas", maxRefWork)
	}
	if _, has := s["$id"].(string); has && !sameMap(s, r.root) {
		r.rebased = true
	}
	if err := checkSchemaKeys(s); err != nil {
		return nil, err
	}
	if raw, ok := s["$ref"]; ok {
		ref, ok := raw.(string)
		if !ok {
			return nil, fmt.Errorf("constrain: $ref must be a string")
		}
		if k := assertionBeside(s, "$ref"); k != "" {
			return nil, fmt.Errorf("constrain: %q beside $ref %q is not supported; make the reference a branch of the allOf", k, ref)
		}
		target, _, err := r.resolve(ref)
		if err != nil {
			return nil, err
		}
		r.used, r.combRef = true, true
		return r.conjuncts(parts, target, chain+1)
	}
	if raw, ok := s["allOf"]; ok {
		list, ok := raw.([]any)
		if !ok || len(list) == 0 {
			return nil, fmt.Errorf("constrain: allOf must be a non-empty array")
		}
		for i, b := range list {
			branch, ok := b.(map[string]any)
			if !ok {
				return nil, fmt.Errorf("constrain: allOf branch %d is not a schema", i)
			}
			var err error
			if parts, err = r.conjuncts(parts, branch, chain+1); err != nil {
				return nil, err
			}
		}
	}
	if assertionBeside(s, "allOf") != "" && !slices.ContainsFunc(parts, func(p map[string]any) bool { return sameMap(p, s) }) {
		parts = append(parts, s)
	}
	return parts, nil
}

// assertionBeside is the first keyword of s, in name order, that asserts something and is not key; "" for none.
func assertionBeside(s map[string]any, key string) string {
	for _, k := range slices.Sorted(maps.Keys(s)) {
		if k != key && !annotationKeywords[k] {
			return k
		}
	}
	return ""
}

// merger holds the parts merged so far: out the schema without its literals, lits the enum or const values every part
// allows (nil when none lists any), and nots the schemas a value must not fit.
type merger struct {
	refs   *refState
	out    map[string]any
	lits   []any
	nots   []map[string]any
	closed []map[string]any // the declared properties of each part with additionalProperties false
}

// mergeParts is the one schema equivalent to all of parts.
func (r *refState) mergeParts(parts []map[string]any) (map[string]any, error) {
	m := &merger{refs: r, out: map[string]any{}}
	for _, p := range parts {
		if key := unionKeyword(p); key != "" {
			if len(parts) == 1 && assertionBeside(p, key) == "" {
				return p, nil
			}
			return nil, fmt.Errorf("constrain: %s beside other assertions in an allOf is not supported (each alternative would have to be merged with them); write the shared part into the alternatives", key)
		}
		for _, k := range slices.Sorted(maps.Keys(p)) {
			if k == "allOf" || annotationKeywords[k] {
				continue
			}
			if err := m.add(k, p[k], p); err != nil {
				return nil, err
			}
		}
	}
	if err := m.checkClosed(); err != nil {
		return nil, err
	}
	for _, n := range m.nots {
		if err := m.exclude(n); err != nil {
			return nil, err
		}
	}
	if m.lits == nil {
		return m.out, nil
	}
	fit, err := fitting(m.lits, m.out)
	if err != nil {
		return nil, err
	}
	if len(fit) == 0 {
		return nil, fmt.Errorf("constrain: no enum or const value fits every assertion of the allOf or not beside it")
	}
	return map[string]any{"enum": fit}, nil
}

// add merges keyword k of part p, with value v.
func (m *merger) add(k string, v any, p map[string]any) error {
	old, had := m.out[k]
	switch k {
	case "const", "enum":
		vals := []any{v}
		if k == "enum" {
			list, ok := v.([]any)
			if !ok || len(list) == 0 || len(list) > maxEnum {
				return fmt.Errorf("constrain: enum must be a non-empty array of at most %d values", maxEnum)
			}
			vals = list
		}
		if m.lits == nil {
			m.lits = vals
			return nil
		}
		m.lits = slices.DeleteFunc(slices.Clone(m.lits), func(a any) bool { return !containsLiteral(vals, a) })
		return nil
	case "not":
		n, ok := v.(map[string]any)
		if !ok {
			return fmt.Errorf("constrain: not is not a schema")
		}
		m.nots = append(m.nots, n)
		return nil
	case "properties":
		return m.addProperties(v)
	case "additionalProperties":
		if v == false {
			props, _ := p["properties"].(map[string]any)
			m.closed = append(m.closed, props)
			m.out[k] = false
			return nil
		}
		if had && old == false && v == true {
			return nil
		}
	case "required":
		list, ok := v.([]any)
		if !ok {
			return fmt.Errorf("constrain: required must be an array of property names")
		}
		prev, _ := old.([]any)
		m.out[k] = append(slices.Clone(prev), list...)
		return nil
	}
	if !had {
		m.out[k] = v
		return nil
	}
	merged, err := mergeValue(k, old, v)
	if err != nil {
		return err
	}
	m.out[k] = merged
	return nil
}

// addProperties adds a part's declared properties: one declared before has to fit both schemas.
func (m *merger) addProperties(v any) error {
	props, ok := v.(map[string]any)
	if !ok {
		return fmt.Errorf("constrain: properties must be an object")
	}
	prev, _ := m.out["properties"].(map[string]any)
	all := maps.Clone(prev)
	if all == nil {
		all = make(map[string]any, len(props))
	}
	for name, p := range props {
		if q, ok := all[name]; ok {
			p = both(q, p)
		}
		all[name] = p
	}
	m.out["properties"] = all
	return nil
}

// both is the schema a value fits when it fits a and b.
func both(a, b any) any {
	ma, okA := a.(map[string]any)
	mb, okB := b.(map[string]any)
	if okA && okB && sameMap(ma, mb) {
		return a
	}
	return map[string]any{"allOf": []any{a, b}}
}

// checkClosed refuses a property one part declares and another, closed by additionalProperties false, does not: no
// object may carry it, which is rarely what the schema means.
func (m *merger) checkClosed() error {
	props, _ := m.out["properties"].(map[string]any)
	for _, declared := range m.closed {
		for _, name := range slices.Sorted(maps.Keys(props)) {
			if _, ok := declared[name]; !ok {
				return fmt.Errorf("constrain: allOf: property %q is declared by one branch and forbidden by the additionalProperties:false of another, which counts only the properties declared beside it; remove that additionalProperties (the grammar writes declared properties only)", name)
			}
		}
	}
	return nil
}

// mergeValue is the value of keyword k that asserts what a and b both do.
func mergeValue(k string, a, b any) (any, error) {
	if reflect.DeepEqual(a, b) {
		return a, nil
	}
	switch k {
	case "type":
		return mergeTypes(a, b)
	case "items":
		return both(a, b), nil
	case "minimum", "exclusiveMinimum", "minLength", "minItems", "maximum", "exclusiveMaximum", "maxLength", "maxItems":
		ra, okA := ratOf(a)
		rb, okB := ratOf(b)
		if !okA || !okB {
			return nil, fmt.Errorf("constrain: %s must be a number", k)
		}
		larger := k == "exclusiveMinimum" || strings.HasPrefix(k, "min")
		if (ra.Cmp(rb) > 0) == larger {
			return a, nil
		}
		return b, nil
	case "format":
		fa, _ := a.(string)
		fb, _ := b.(string)
		switch {
		case stringFormats[fa] == fmtNone:
			return b, nil
		case stringFormats[fb] == fmtNone:
			return a, nil
		}
	}
	return nil, fmt.Errorf("constrain: allOf branches give %s two values the grammar cannot hold at once: %v and %v", k, a, b)
}

// typeNames is the value of a `type` keyword as a list.
func typeNames(v any) ([]string, error) {
	list, ok := v.([]any)
	if !ok {
		list = []any{v}
	}
	var out []string
	for _, e := range list {
		name, ok := e.(string)
		if !ok || name == "" {
			return nil, fmt.Errorf("constrain: \"type\" must name types")
		}
		if !slices.Contains(out, name) {
			out = append(out, name)
		}
	}
	return out, nil
}

// typeValue is names as a `type` keyword.
func typeValue(names []string) any {
	if len(names) == 1 {
		return names[0]
	}
	out := make([]any, len(names))
	for i, n := range names {
		out[i] = n
	}
	return out
}

// mergeTypes is the types both a and b name, an integer being a number.
func mergeTypes(a, b any) (any, error) {
	na, err := typeNames(a)
	if err != nil {
		return nil, err
	}
	nb, err := typeNames(b)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, t := range na {
		switch {
		case slices.Contains(nb, t), t == "integer" && slices.Contains(nb, "number"):
			out = append(out, t)
		case t == "number" && slices.Contains(nb, "integer") && !slices.Contains(na, "integer"):
			out = append(out, "integer")
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("constrain: allOf branches share no type: %v and %v", a, b)
	}
	return typeValue(out), nil
}

// exclude takes the values that fit the schema n out of the merged one. n may assert types and literals only.
func (m *merger) exclude(n map[string]any) error {
	parts, err := m.refs.conjuncts(nil, n, 0)
	if err != nil {
		return fmt.Errorf("constrain: not: %w", err)
	}
	for _, p := range parts {
		for k := range p {
			if k != "type" && k != "enum" && k != "const" && k != "allOf" && !annotationKeywords[k] {
				return fmt.Errorf("constrain: %q inside not is not supported: only a type, an enum or a const can be excluded", k)
			}
		}
	}
	ex, err := m.refs.mergeParts(parts)
	if err != nil {
		return fmt.Errorf("constrain: not: %w", err)
	}
	if lits, ok := ex["enum"].([]any); ok {
		return m.excludeLiterals(lits)
	}
	names, err := typeNames(ex["type"])
	if err != nil {
		return fmt.Errorf("constrain: not needs a type, an enum or a const: %w", err)
	}
	return m.excludeTypes(names)
}

// excludeTypes takes whole types away.
func (m *merger) excludeTypes(names []string) error {
	if m.lits != nil {
		m.lits = slices.DeleteFunc(slices.Clone(m.lits), func(v any) bool { return hasType(v, names) })
		return nil
	}
	raw, ok := m.out["type"]
	if !ok {
		return fmt.Errorf("constrain: not excludes a type from a schema that names none; list the types it allows as its \"type\"")
	}
	have, err := typeNames(raw)
	if err != nil {
		return err
	}
	left := slices.DeleteFunc(have, func(t string) bool {
		return slices.Contains(names, t) || t == "integer" && slices.Contains(names, "number")
	})
	switch {
	case len(left) == 0:
		return fmt.Errorf("constrain: not excludes every type the schema allows (%v)", raw)
	case slices.Contains(left, "number") && slices.Contains(names, "integer"):
		return fmt.Errorf("constrain: a number that is not an integer is not supported")
	}
	m.out["type"] = typeValue(left)
	return nil
}

// excludeLiterals takes single values away: from a list of literals, or from a typed schema where the values left have
// a form of their own (null, a boolean, the empty string).
func (m *merger) excludeLiterals(lits []any) error {
	if m.lits != nil {
		m.lits = slices.DeleteFunc(slices.Clone(m.lits), func(v any) bool { return containsLiteral(lits, v) })
		return nil
	}
	raw, ok := m.out["type"]
	if !ok {
		return fmt.Errorf("constrain: not excludes a value from a schema that names no \"type\"")
	}
	for _, v := range lits {
		have, err := typeNames(m.out["type"])
		if err != nil {
			return err
		}
		if !hasType(v, have) {
			continue
		}
		switch {
		case v == nil:
			if err := m.excludeTypes([]string{"null"}); err != nil {
				return err
			}
		case v == "":
			if m.out["minLength"], err = atLeastOne(m.out["minLength"]); err != nil {
				return err
			}
		case reflect.TypeOf(v).Kind() == reflect.Bool && len(have) == 1:
			m.lits = []any{!v.(bool)}
			return m.excludeLiterals(lits)
		default:
			return fmt.Errorf("constrain: not excludes the value %v from type %v, which the grammar cannot write around; only null, the empty string and a lone boolean can be taken from a type (an enum can lose any value)", v, raw)
		}
	}
	return nil
}

// atLeastOne is a minLength of at least 1.
func atLeastOne(minLen any) (any, error) {
	if minLen == nil {
		return float64(1), nil
	}
	return mergeValue("minLength", minLen, float64(1))
}

// fitting is the literals that fit every assertion of s, which lists no literals itself.
func fitting(lits []any, s map[string]any) ([]any, error) {
	var out []any
	for _, v := range lits {
		ok, err := literalFits(v, s)
		if err != nil {
			return nil, err
		}
		if ok {
			out = append(out, v)
		}
	}
	return out, nil
}

// literalFits reports that the literal v fits s. An object or array held to more than its type is refused: it would
// have to be checked member by member.
func literalFits(v any, s map[string]any) (bool, error) {
	if t, ok := s["type"]; ok {
		names, err := typeNames(t)
		if err != nil {
			return false, err
		}
		if !hasType(v, names) {
			return false, nil
		}
	}
	switch x := v.(type) {
	case string:
		return stringFits(x, s)
	case map[string]any, []any:
		for _, k := range []string{"properties", "required", "additionalProperties", "items", "minItems", "maxItems"} {
			if _, ok := s[k]; ok {
				return false, fmt.Errorf("constrain: an object or array in an enum or const beside %q is not supported", k)
			}
		}
	case json.Number, float64:
		r, ok := ratOf(v)
		if !ok {
			return false, fmt.Errorf("constrain: the literal %v is out of range", v)
		}
		for k, out := range map[string]func(cmp int) bool{
			"minimum": func(c int) bool { return c < 0 }, "exclusiveMinimum": func(c int) bool { return c <= 0 },
			"maximum": func(c int) bool { return c > 0 }, "exclusiveMaximum": func(c int) bool { return c >= 0 },
		} {
			raw, ok := s[k]
			if !ok {
				continue
			}
			b, ok := ratOf(raw)
			if !ok {
				return false, fmt.Errorf("constrain: %s must be a number", k)
			}
			if out(r.Cmp(b)) {
				return false, nil
			}
		}
	}
	return true, nil
}

// stringFits reports that the string v fits the length, pattern and format of s.
func stringFits(v string, s map[string]any) (bool, error) {
	rule, err := compileStrRule(s)
	if err != nil {
		return false, err
	}
	if rule != nil {
		n := utf8.RuneCountInString(v)
		if n < rule.minLen || rule.maxLen >= 0 && n > rule.maxLen {
			return false, nil
		}
		if rule.dfa != nil {
			re, err := regexp.Compile(rule.pattern)
			if err != nil {
				return false, fmt.Errorf("constrain: pattern: %w", err)
			}
			if !re.MatchString(v) {
				return false, nil
			}
		}
	}
	f, _ := s["format"].(string)
	if stringFormats[f] == fmtNone {
		return true, nil
	}
	enc, err := encodeLiteral(v)
	return err == nil && nodeAccepts(&node{kind: kString, format: stringFormats[f]}, enc), err
}

// hasType reports that the literal v is of one of the types names. A number with no fractional part is an integer,
// however it is written.
func hasType(v any, names []string) bool {
	var t string
	switch v.(type) {
	case nil:
		t = "null"
	case bool:
		t = "boolean"
	case string:
		t = "string"
	case []any:
		t = "array"
	case map[string]any:
		t = "object"
	default:
		r, ok := ratOf(v)
		if ok && r.IsInt() && slices.Contains(names, "integer") {
			return true
		}
		t = "number"
	}
	return slices.Contains(names, t)
}

func containsLiteral(list []any, v any) bool {
	return slices.ContainsFunc(list, func(e any) bool { return sameLiteral(e, v) })
}

// sameLiteral reports that a and b are one JSON value: numbers by value, anything else by its encoding.
func sameLiteral(a, b any) bool {
	ra, okA := ratOf(a)
	rb, okB := ratOf(b)
	if okA && okB {
		return ra.Cmp(rb) == 0
	}
	ea, errA := encodeLiteral(a)
	eb, errB := encodeLiteral(b)
	return errA == nil && errB == nil && bytes.Equal(ea, eb)
}

// ratOf is the exact value of a JSON number; ok is false for anything else and for an exponent past ±400, which a
// rational would spell out digit by digit.
func ratOf(v any) (*big.Rat, bool) {
	var text string
	switch n := v.(type) {
	case json.Number:
		text = n.String()
	case float64:
		text = strconv.FormatFloat(n, 'g', -1, 64)
	default:
		return nil, false
	}
	if i := strings.IndexAny(text, "eE"); i >= 0 {
		if e, err := strconv.Atoi(text[i+1:]); err != nil || e < -400 || e > 400 {
			return nil, false
		}
	}
	return new(big.Rat).SetString(text)
}
