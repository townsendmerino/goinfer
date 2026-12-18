package constrain

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"slices"
	"strings"
)

// A JSON TEMPLATE is the empty-valued example of a schema's shape: the object with every key present and every value
// blank. It is what GLM-OCR's information-extraction prompt carries
// (`请按下列JSON格式输出图中信息:` followed by `{"id_number": "", "address": {"street": "", ...}}`, the model card's
// example): the model is told the SHAPE by example, not by a JSON Schema, and the grammar (JSONSchema /
// GrammarFromStruct) is what guarantees it. A schema-only request gives the model no template to read, and a
// template-only one gives no guarantee, so both are built from the one source.
//
// THE CONVENTION, one table for both entry points (a test pins every row):
//
//	object          every declared property, in the SCHEMA's order (TemplateFromSchema) or the struct's FIELD order
//	                (TemplateFromStruct), optional ones included; nested objects nest
//	string          ""
//	integer, number 0
//	boolean         false
//	null            null
//	enum            "" for string options, 0 for numeric ones, false/true/null for those literals (the first
//	                option's kind; the grammar, not the template, says which values are legal)
//	const           the constant itself
//	array           ONE example element in brackets (the element's own template), so a list of line items shows what
//	                one line item looks like. An array of strings is [""].
//	$ref            the referenced schema's template. A reference back into a schema that is being written out
//	                (a recursive definition) is {}, or [] when that schema is being written out as an array.
//	allOf           one schema with the properties of every branch, in branch order, and otherwise each keyword as the
//	                first branch to carry it gives it; the keywords beside the allOf come last. not adds nothing.
//	anyOf, oneOf    the first alternative that is not null, as a `type` list is its first entry that is not "null"
//
// Output is indented four spaces, as the card's example is. A key that spells a keyword ("type", "properties",
// "items", "required", "enum") is an ordinary key: only a schema node's own keywords are read as keywords.

// tmplNode is one node of the template tree: an object (keys/kids in order), an array (elem), or a literal.
type tmplNode struct {
	keys []string
	kids []*tmplNode
	elem *tmplNode
	lit  string // a scalar's rendering; "" with keys==nil && elem==nil means the string ""
	kind byte   // 'o' object, 'a' array, 'l' literal
}

// TemplateFromSchema returns the JSON template of a JSON Schema document (the subset JSONSchema compiles). Property
// order is the order the schema document lists them in, which is why this reads the raw bytes with an ordered decoder
// rather than going through a map.
func TemplateFromSchema(schema []byte) (string, error) {
	dec := json.NewDecoder(bytes.NewReader(schema))
	dec.UseNumber()
	doc, err := readOrdered(dec)
	if err != nil {
		return "", fmt.Errorf("constrain: parse schema: %w", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return "", fmt.Errorf("constrain: parse schema: unexpected data after the top-level value")
	}
	t := &templater{root: doc, open: map[*orderedObj]*orderedObj{}}
	n, err := t.node(doc, 0)
	if err != nil {
		return "", err
	}
	return n.render(), nil
}

// maxTemplateValues caps the values one template holds. References make a schema a graph, and its template is that
// graph written out in full, so a small document can ask for a very large one.
const maxTemplateValues = 1 << 16

// templater renders one schema document: root is what a `$ref` is read from, open the schemas being written out,
// and values the count against maxTemplateValues. An open schema is kept with the schema written in its place: itself,
// or the one its reference or its union stands for.
type templater struct {
	root   any
	open   map[*orderedObj]*orderedObj
	values int
}

// TemplateFromStruct returns the JSON template of a Go struct type, in the struct's field order: the zero value's shape
// with the template convention's blanks (so slices are one-element examples, not null, which a marshalled zero value
// would give). It refuses what SchemaFromStruct refuses, so the template and the grammar derived from the same value
// cannot disagree about which types are legal.
func TemplateFromStruct(v any) (string, error) {
	if _, err := SchemaFromStruct(v); err != nil {
		return "", err
	}
	t := reflect.TypeOf(v)
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	n, err := typeTemplate(t)
	if err != nil {
		return "", err
	}
	return n.render(), nil
}

// orderedObj is a JSON object that remembers its key order.
type orderedObj struct {
	keys []string
	vals map[string]any
}

// set adds the key k, which o does not have yet.
func (o *orderedObj) set(k string, v any) {
	o.keys = append(o.keys, k)
	o.vals[k] = v
}

// readOrdered decodes one JSON value, objects as *orderedObj, arrays as []any, scalars as decoded (json.Number for
// numbers).
func readOrdered(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	d, ok := tok.(json.Delim)
	if !ok {
		return tok, nil
	}
	switch d {
	case '{':
		o := &orderedObj{vals: map[string]any{}}
		for dec.More() {
			kt, err := dec.Token()
			if err != nil {
				return nil, err
			}
			k, _ := kt.(string)
			v, err := readOrdered(dec)
			if err != nil {
				return nil, err
			}
			if _, dup := o.vals[k]; !dup {
				o.keys = append(o.keys, k)
			}
			o.vals[k] = v
		}
		if _, err := dec.Token(); err != nil { // the closing }
			return nil, err
		}
		return o, nil
	case '[':
		arr := []any{}
		for dec.More() {
			v, err := readOrdered(dec)
			if err != nil {
				return nil, err
			}
			arr = append(arr, v)
		}
		if _, err := dec.Token(); err != nil { // the closing ]
			return nil, err
		}
		return arr, nil
	}
	return nil, fmt.Errorf("unexpected delimiter %v", d)
}

func (t *templater) node(v any, depth int) (*tmplNode, error) {
	if depth > maxSchemaDepth {
		return nil, fmt.Errorf("constrain: schema nests deeper than %d levels", maxSchemaDepth)
	}
	if t.values++; t.values > maxTemplateValues {
		return nil, fmt.Errorf("constrain: the schema's template passes %d values", maxTemplateValues)
	}
	s, ok := v.(*orderedObj)
	if !ok {
		return nil, fmt.Errorf("constrain: a schema node must be an object, got %T", v)
	}
	// A schema a reference entered can be met again as its enclosing schema's own child: it stays open, with the entry
	// it had, when this writing of it is done.
	outer := t.open[s]
	t.open[s] = s
	defer func() {
		if outer != nil {
			t.open[s] = outer
		} else {
			delete(t.open, s)
		}
	}()
	if ref, has := s.vals["$ref"]; has {
		return t.ref(s, ref, depth)
	}
	if _, has := s.vals["allOf"]; has {
		m := &orderedObj{vals: map[string]any{}}
		if err := t.mergeInto(m, s, 0); err != nil {
			return nil, err
		}
		t.open[s] = m
		return t.node(m, depth)
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		if alts, ok := s.vals[key].([]any); ok && len(alts) > 0 {
			return t.firstNotNull(s, alts, depth)
		}
	}
	if c, has := s.vals["const"]; has {
		return &tmplNode{kind: 'l', lit: literalOf(c)}, nil
	}
	if e, has := s.vals["enum"]; has {
		if arr, ok := e.([]any); ok && len(arr) > 0 {
			return &tmplNode{kind: 'l', lit: blankOf(arr[0])}, nil
		}
	}
	typ := schemaType(s)
	switch typ {
	case "object":
		n := &tmplNode{kind: 'o'}
		props, _ := s.vals["properties"].(*orderedObj)
		if props == nil {
			return n, nil
		}
		for _, k := range props.keys {
			kid, err := t.node(props.vals[k], depth+1)
			if err != nil {
				return nil, fmt.Errorf("property %q: %w", k, err)
			}
			n.keys = append(n.keys, k)
			n.kids = append(n.kids, kid)
		}
		return n, nil
	case "array":
		items, ok := s.vals["items"].(*orderedObj)
		if !ok {
			return nil, fmt.Errorf("constrain: array needs an \"items\" schema")
		}
		el, err := t.node(items, depth+1)
		if err != nil {
			return nil, fmt.Errorf("array items: %w", err)
		}
		return &tmplNode{kind: 'a', elem: el}, nil
	case "integer", "number":
		return &tmplNode{kind: 'l', lit: "0"}, nil
	case "boolean":
		return &tmplNode{kind: 'l', lit: "false"}, nil
	case "null":
		return &tmplNode{kind: 'l', lit: "null"}, nil
	}
	return &tmplNode{kind: 'l', lit: `""`}, nil
}

// mergeInto adds to m what the schema v says with its allOf branches and, in their place, the schemas its references
// name. A property more than one of them declares is an allOf in turn.
func (t *templater) mergeInto(m *orderedObj, v any, chain int) error {
	if t.values++; chain > maxRefChain || t.values > maxTemplateValues {
		return fmt.Errorf("constrain: the schema's allOf branches do not end, or its template passes %d values", maxTemplateValues)
	}
	s, ok := v.(*orderedObj)
	if !ok {
		return fmt.Errorf("constrain: a schema node must be an object, got %T", v)
	}
	if ref, has := s.vals["$ref"]; has {
		target, _, err := t.target(ref)
		if err != nil {
			return err
		}
		return t.mergeInto(m, target, chain+1)
	}
	branches, _ := s.vals["allOf"].([]any)
	for _, b := range branches {
		if err := t.mergeInto(m, b, chain+1); err != nil {
			return err
		}
	}
	for _, k := range s.keys {
		props, isObj := s.vals[k].(*orderedObj)
		switch {
		case k == "allOf":
		case k == "properties" && isObj:
			all, _ := m.vals[k].(*orderedObj)
			if all == nil {
				all = &orderedObj{vals: map[string]any{}}
				m.set(k, all)
			}
			for _, name := range props.keys {
				if was, dup := all.vals[name]; dup {
					all.vals[name] = &orderedObj{keys: []string{"allOf"}, vals: map[string]any{"allOf": []any{was, props.vals[name]}}}
					continue
				}
				all.set(name, props.vals[name])
			}
		default:
			if _, dup := m.vals[k]; !dup {
				m.set(k, s.vals[k])
			}
		}
	}
	return nil
}

// ref renders the schema that the `$ref` of the schema from names, in the reference's place.
func (t *templater) ref(from *orderedObj, raw any, depth int) (*tmplNode, error) {
	target, s, err := t.target(raw)
	if err != nil {
		return nil, err
	}
	if s != nil {
		if t.open[s] != nil {
			if schemaType(t.writtenAs(s)) == "array" {
				return &tmplNode{kind: 'l', lit: "[]"}, nil
			}
			return &tmplNode{kind: 'o'}, nil
		}
		t.open[from] = s
	}
	return t.node(target, depth)
}

// target is what a `$ref` with the value raw names, and the same as a schema, nil when it is none.
func (t *templater) target(raw any) (any, *orderedObj, error) {
	ref, ok := raw.(string)
	if !ok {
		return nil, nil, fmt.Errorf("constrain: $ref must be a string")
	}
	toks, err := pointerTokens(ref)
	if err != nil {
		return nil, nil, err
	}
	target := t.root
	for _, tok := range toks {
		next, found := pointerStep(target, tok)
		if !found {
			return nil, nil, fmt.Errorf("constrain: $ref %q: nothing in the document at %q", ref, tok)
		}
		target = next
	}
	s, _ := target.(*orderedObj)
	return target, s, nil
}

// writtenAs is the schema being written out in the place of the open schema s: s, or the one that the references and
// unions from s lead to.
func (t *templater) writtenAs(s *orderedObj) *orderedObj {
	for next := t.open[s]; next != nil && next != s; next = t.open[s] {
		s = next
	}
	return s
}

// firstNotNull renders the union of the schema from as its first alternative whose template is not null; null when
// every one is.
func (t *templater) firstNotNull(from *orderedObj, alts []any, depth int) (*tmplNode, error) {
	var n *tmplNode
	for _, alt := range alts {
		if s, ok := alt.(*orderedObj); ok {
			t.open[from] = s
		}
		var err error
		if n, err = t.node(alt, depth); err != nil || n.kind != 'l' || n.lit != "null" {
			return n, err
		}
	}
	return n, nil
}

// schemaType is the node's type: its "type" (the first non-null entry of a list), else inferred from the keywords
// that only one shape has, else "string".
func schemaType(s *orderedObj) string {
	switch t := s.vals["type"].(type) {
	case string:
		return t
	case []any:
		for _, e := range t {
			if str, ok := e.(string); ok && str != "null" {
				return str
			}
		}
	}
	if _, ok := s.vals["properties"]; ok {
		return "object"
	}
	if _, ok := s.vals["items"]; ok {
		return "array"
	}
	return "string"
}

// blankOf is the template literal for an enum whose first option is v: the blank of that option's kind.
func blankOf(v any) string {
	switch v.(type) {
	case json.Number:
		return "0"
	case bool:
		return "false"
	case nil:
		return "null"
	}
	return `""`
}

// literalOf renders a const's value.
func literalOf(v any) string {
	if b, err := encodeLiteral(v); err == nil {
		return string(b)
	}
	return `""`
}

// typeTemplate is templateNode's reflect twin: the same convention, struct field order. Embedded structs are promoted
// the way encoding/json (and structSchema) promote them.
func typeTemplate(t reflect.Type) (*tmplNode, error) {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t == timeType || t == rawMessageType || decodesFromText(t) {
		return &tmplNode{kind: 'l', lit: `""`}, nil // a string, as typeSchema maps it
	}
	switch t.Kind() {
	case reflect.String:
		return &tmplNode{kind: 'l', lit: `""`}, nil
	case reflect.Bool:
		return &tmplNode{kind: 'l', lit: "false"}, nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64,
		reflect.Float32, reflect.Float64:
		return &tmplNode{kind: 'l', lit: "0"}, nil
	case reflect.Struct:
		n := &tmplNode{kind: 'o'}
		if err := addStructFields(n, t); err != nil {
			return nil, err
		}
		return n, nil
	case reflect.Slice, reflect.Array:
		if t.Kind() == reflect.Slice && t.Elem().Kind() == reflect.Uint8 {
			return &tmplNode{kind: 'l', lit: `""`}, nil // []byte is a base64 string in JSON
		}
		el, err := typeTemplate(t.Elem())
		if err != nil {
			return nil, err
		}
		return &tmplNode{kind: 'a', elem: el}, nil
	}
	return nil, fmt.Errorf("unsupported type %v", t)
}

func addStructFields(n *tmplNode, t reflect.Type) error {
	for f := range t.Fields() {
		if f.Anonymous {
			et := f.Type
			if et.Kind() == reflect.Pointer {
				et = et.Elem()
			}
			if !f.IsExported() && (et.Kind() != reflect.Struct || f.Type.Kind() == reflect.Pointer) {
				continue // as structSchema skips it
			}
		} else if !f.IsExported() {
			continue
		}
		name, _, skip := jsonField(f)
		if skip {
			continue
		}
		ft := f.Type
		if ft.Kind() == reflect.Pointer {
			ft = ft.Elem()
		}
		if f.Anonymous && !hasJSONName(f) && ft.Kind() == reflect.Struct && !unmarshalsItself(f.Type) {
			sub := &tmplNode{kind: 'o'}
			if err := addStructFields(sub, ft); err != nil {
				return fmt.Errorf("embedded %s: %w", f.Name, err)
			}
			for i, k := range sub.keys {
				if !slices.Contains(n.keys, k) { // an outer field of the same name shadows the promoted one
					n.keys = append(n.keys, k)
					n.kids = append(n.kids, sub.kids[i])
				}
			}
			continue
		}
		var kid *tmplNode
		_, quoted, err := quotedSchema(f, ft)
		if quoted && err == nil {
			kid = &tmplNode{kind: 'l', lit: `""`} // a ,string field is a JSON string
		} else {
			kid, err = typeTemplate(ft)
		}
		if err != nil {
			return fmt.Errorf("field %s: %w", f.Name, err)
		}
		if i := slices.Index(n.keys, name); i >= 0 {
			n.kids[i] = kid // a same-named outer field replaces a promoted one in place
			continue
		}
		n.keys = append(n.keys, name)
		n.kids = append(n.kids, kid)
	}
	return nil
}

const templateIndent = "    "

// render writes the tree with four-space indentation, the card's layout.
func (n *tmplNode) render() string {
	var b strings.Builder
	n.write(&b, 0)
	return b.String()
}

func (n *tmplNode) write(b *strings.Builder, depth int) {
	pad := strings.Repeat(templateIndent, depth+1)
	switch n.kind {
	case 'o':
		if len(n.keys) == 0 {
			b.WriteString("{}")
			return
		}
		b.WriteString("{\n")
		for i, k := range n.keys {
			b.WriteString(pad)
			b.WriteString(jsonString(k))
			b.WriteString(": ")
			n.kids[i].write(b, depth+1)
			if i < len(n.keys)-1 {
				b.WriteByte(',')
			}
			b.WriteByte('\n')
		}
		b.WriteString(strings.Repeat(templateIndent, depth))
		b.WriteByte('}')
	case 'a':
		b.WriteString("[\n")
		b.WriteString(pad)
		n.elem.write(b, depth+1)
		b.WriteByte('\n')
		b.WriteString(strings.Repeat(templateIndent, depth))
		b.WriteByte(']')
	default:
		b.WriteString(n.lit)
	}
}

// jsonString quotes s without HTML escaping (a key spelled "a<b" stays that way in the prompt).
func jsonString(s string) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(s)
	return strings.TrimSuffix(buf.String(), "\n")
}
