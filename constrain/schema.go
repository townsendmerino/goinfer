package constrain

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"unicode/utf8"
)

// JSON Schema → Grammar. JSONSchema compiles a (subset of) JSON Schema into the
// same incremental byte-level Grammar the free JSON validator implements, so the
// streaming Masker drives it unchanged: at each step only the tokens that keep
// the output a valid prefix of a schema-conforming document survive the mask.
//
// Supported subset (the part that matters for structured output):
//   - object: properties (required + optional), additionalProperties:false (closed)
//   - string, number, integer, boolean, null
//   - enum, const
//   - minimum, for the value 0 only (no leading '-')
//   - array: items (one schema), minItems, maxItems
//   - $defs / definitions with a local $ref, recursive ones included (schema_ref.go)
//   - a type list, anyOf and oneOf, where a value's first byte tells the alternatives apart (schema_union.go)
//     or the alternatives are objects (schema_variant.go)
//   - arbitrary nesting of the above
//
// Unsupported keywords are a compile error rather than a silent no-op, so a
// caller never thinks a constraint is in force when it isn't.

// schemaKind is the compiled shape of a schema node. boolean/null/const collapse
// onto kEnum (a fixed set of literal encodings), so the grammar has five shapes.
type schemaKind int

const (
	kObject schemaKind = iota
	kArray
	kString
	kNumber  // integer is kNumber with intOnly
	kEnum    // enum / const / boolean / null: match one of a fixed literal set
	kAny     // any JSON value: the lenient tool-argument compile's node for a schema it cannot enforce
	kNever   // no value: a reference cycle cut at maxSchemaDepth. Compile-time only, never part of a grammar
	kUnion   // one of alts, picked by the value's first byte
	kVariant // one of the objects alts, followed as one object whose keys and values say which (schema_variant.go)
	kTagEnum // an enum inside a variant whose literal says which of the variant's alternatives the value fits
)

// node is a compiled schema node (immutable after compile; shared across frames).
type node struct {
	kind schemaKind

	// object
	props        []propNode // index i ↔ bit i in the seen/cand masks (≤maxProps props)
	requiredMask bits256    // bit i set if props[i] is required

	// array
	items    *node
	minItems int
	maxItems int // <0 = unbounded

	// number
	intOnly bool
	nonNeg  bool      // reject a leading '-' (unsigned Go kinds; JSON Schema minimum:0)
	bounds  *intRange // the number's bounds; nil for none. When not intOnly, in units of 10^-scale (schema_decimal.go)
	scale   int       // the most fraction digits of a bounded number that is not intOnly

	// enum: the allowed values' compact JSON encodings, sorted bytewise for a kEnum (≤maxEnum entries) so the literals a
	// prefix leaves are a contiguous range of them; in a kTagEnum, in the order of tags
	enum [][]byte

	// free: an object whose keys are any strings and whose values are any JSON values (anyObjNode)
	free bool

	// untyped: an object compiled from a schema with `properties` and no `type`. The grammar offers its objects only,
	// but as JSON Schema reads it the schema matches every value that is not an object, which unionState.excludes
	// has to count
	untyped bool

	// string: the `format` the grammar holds it to (fmtNone: any string)
	format strFormat
	str    *strRule // minLength, maxLength, pattern; nil for none

	// union: the alternatives, no two of which begin with the same byte. variant: the object alternatives, whose
	// properties are merged in props
	alts    []*node
	variant *variantInfo

	// a property's value inside a variant, when its schema differs between the variant's alternatives: per
	// alternative of this union or variant, or per literal of this enum, the variant's alternatives it belongs to
	tags []uint64
}

// The any-value shapes. A kAny frame becomes one of these on its first byte (schemaGrammar.dispatch).
var (
	anyNode    = &node{kind: kAny}
	anyObjNode = &node{kind: kObject, free: true}
	anyArrNode = &node{kind: kArray, items: anyNode, maxItems: -1}
	anyStrNode = &node{kind: kString}
	anyNumNode = &node{kind: kNumber}
	anyLitNode = enumNode([][]byte{[]byte("true"), []byte("false"), []byte("null")})
)

// neverNode is what a schema compiles to when no value fits it within maxSchemaDepth (compiler.overDepth). Whatever
// holds it drops it: an optional property is left out, an array takes no items, and a required property or a required
// item makes its parent neverNode in turn.
var neverNode = &node{kind: kNever}

// compiler compiles a schema strictly (JSONSchema: an unsupported keyword or shape is an error) or leniently (a tool's
// parameters: what the grammar cannot enforce is left to the tool). Lenient compiling never fails, and differs from strict
// only where strict would fail:
//   - an assertion the grammar does not check (maximum, pattern, minLength, ...) is not enforced;
//   - a value with no type, an unknown type, or a composite keyword (allOf, not, ...) is any JSON value;
//   - an object with no declared properties, or one past the grammar's limits, is any object;
//   - an object that allows undeclared keys is held to its declared ones.
//
// A `$ref`, a `type` list, `anyOf` and `oneOf` are held to in both modes; one the compiler cannot follow is a strict
// failure like any other. A `oneOf` is the exception: lenient compiling holds it as `anyOf` (schema_union.go;
// docs/code-notes/constrain.md#Lenient compiling of references and unions).
type compiler struct {
	lenient bool
	refs    *refState   // the document's local references (schema_ref.go)
	unions  *unionState // what its unions share (schema_union.go)
}

// compositeKeywords change a value's shape in ways the grammar does not model; lenient compiling makes such a value any
// JSON value rather than ignoring the keyword.
var compositeKeywords = map[string]bool{
	"allOf": true, "not": true, "$dynamicRef": true, "if": true, "then": true,
	"else": true, "patternProperties": true, "prefixItems": true, "dependentSchemas": true, "propertyNames": true,
	"contains": true, "unevaluatedProperties": true, "unevaluatedItems": true, "additionalItems": true,
}

// maxEnum is the most literals an enum may list.
const maxEnum = 1024

// enumNode is the kEnum over lits, sorted and without repeats.
func enumNode(lits [][]byte) *node {
	lits = slices.Clone(lits)
	slices.SortFunc(lits, bytes.Compare)
	return &node{kind: kEnum, enum: slices.CompactFunc(lits, bytes.Equal)}
}

type propNode struct {
	name   string
	schema *node
}

// JSONSchema compiles a JSON Schema document into a Grammar. It returns an error
// for an unsupported keyword/shape (so an unenforceable constraint is loud).
func JSONSchema(schema []byte) (Grammar, error) {
	// UseNumber, not plain Unmarshal: an integer enum/const above 2^53 decoded into float64
	// comes back out of encodeLiteral with different digits, and the grammar would then force a
	// literal the caller never wrote.
	dec := json.NewDecoder(bytes.NewReader(schema))
	dec.UseNumber()
	var doc map[string]any
	if err := dec.Decode(&doc); err != nil {
		return nil, fmt.Errorf("constrain: parse schema: %w", err)
	}
	// Decoder.Decode stops after the first top-level value and, unlike json.Unmarshal, does not
	// reject trailing data, so `{"type":"number"}0` would compile as if the schema were just the
	// object. A silently ignored piece of input is worse than a loud compile error: a caller who
	// concatenates or truncates a schema string must not get a Grammar that quietly compiled a
	// PREFIX of it.
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("constrain: parse schema: unexpected data after the top-level value")
	}
	n, err := compileDocument(doc, false, 0)
	if err != nil {
		return nil, err
	}
	g := &schemaGrammar{root: n}
	g.Reset()
	return g, nil
}

// compileDocument compiles a whole schema document, the root its local references are read from, with the document
// itself at nesting level depth. A lenient compile never fails: a document it cannot compile is any JSON value.
func compileDocument(doc map[string]any, lenient bool, depth int) (*node, error) {
	c := compiler{lenient: lenient, refs: newRefState(doc, lenient, depth), unions: &unionState{}}
	n, err := c.compile(doc, depth)
	if err == nil {
		err = c.refs.err()
	}
	if err == nil && n == neverNode {
		err = fmt.Errorf("constrain: no document fits the schema within %d levels of nesting: a $ref cycle runs through required values", maxSchemaDepth)
	}
	if err == nil && c.unions.oneOf && c.unions.untypedCut {
		err = fmt.Errorf("constrain: oneOf is not supported in a document whose $ref cycle leaves a schema with \"properties\" and no \"type\" no object within %d levels of nesting: that schema still matches every value that is not an object, which no alternative is checked against; give it \"type\":\"object\"", maxSchemaDepth)
	}
	if err != nil {
		if lenient {
			return anyNode, nil
		}
		return nil, err
	}
	return n, nil
}

// maxSchemaDepth caps object/array nesting. Unbounded depth would let a several-MB
// `response_format` body drive one mask step's frame-stack copy to O(vocab × depth). 64 is
// generous against any schema a human writes and small against that attack shape.
const maxSchemaDepth = 64

// schemaKeywords are the keywords compile enforces. With annotationKeywords they are every keyword a schema may
// carry: any other is an assertion this package does NOT enforce (multipleOf, if, uniqueItems, …), and the
// package contract is that it is a compile error, not a silent no-op, so a caller cannot believe a constraint is in
// force that isn't. `format` is enforced on a string for the formats stringFormats names; any other value is an
// annotation, as JSON Schema 2020-12 defines it, and is allowed and ignored.
var schemaKeywords = map[string]bool{
	"type": true, "enum": true, "const": true,
	"properties": true, "required": true, "additionalProperties": true, "items": true,
	"minItems": true, "maxItems": true, "format": true, "$ref": true,
	"minimum": true, "maximum": true, "exclusiveMinimum": true, "exclusiveMaximum": true,
	"minLength": true, "maxLength": true, "pattern": true,
	"anyOf": true, "oneOf": true, "allOf": true, "not": true,
}

// annotationKeywords assert nothing about a value: they are allowed and ignored, beside a `$ref` too. `$defs` and
// `definitions` hold schemas that only a `$ref` reaches, so what they hold is compiled where it is referenced.
var annotationKeywords = map[string]bool{
	"title": true, "description": true, "default": true, "examples": true,
	"$schema": true, "$id": true, "$comment": true,
	"deprecated": true, "readOnly": true, "writeOnly": true,
	"$defs": true, "definitions": true,
}

// checkSchemaKeys refuses a keyword compile does not enforce. `discriminator` is taken beside a union only, where it
// is an annotation (compiler.compileUnion).
func checkSchemaKeys(s map[string]any) error {
	for k := range s {
		if !schemaKeywords[k] && !annotationKeywords[k] && (k != "discriminator" || unionKeyword(s) == "") {
			return fmt.Errorf("constrain: unsupported schema keyword %q — it would be silently ignored, so the constraint the caller expects is not enforced; remove it or use a supported keyword", k)
		}
	}
	return nil
}

// compile turns one JSON Schema object into a node. depth is the nesting level this call
// compiles AT (0 for the top-level object), threaded through compileObject and compileArray so
// every object property and array items schema counts, not just object-under-object nesting.
func (c compiler) compile(s map[string]any, depth int) (*node, error) {
	n, err := c.compileStrict(s, depth)
	if err != nil && c.lenient {
		return anyNode, nil
	}
	return n, err
}

func (c compiler) compileStrict(s map[string]any, depth int) (*node, error) {
	if depth > maxSchemaDepth {
		return c.overDepth()
	}
	if err := c.refs.enter(s); err != nil {
		return nil, err
	}
	if c.lenient {
		for k := range s {
			if compositeKeywords[k] {
				return anyNode, nil
			}
		}
	} else if err := checkSchemaKeys(s); err != nil {
		return nil, err
	}
	if combined(s) {
		return c.compileCombined(s, depth)
	}
	if _, ok := s["$ref"]; ok {
		return c.compileRef(s, depth)
	}
	if key := unionKeyword(s); key != "" {
		return c.compileUnion(s, key, depth)
	}
	// enum / const first — they pin a fixed set of literals regardless of type.
	if c, ok := s["const"]; ok {
		enc, err := encodeLiteral(c)
		if err != nil {
			return nil, err
		}
		return enumNode([][]byte{enc}), nil
	}
	if e, ok := s["enum"]; ok {
		vals, ok := e.([]any)
		if !ok || len(vals) == 0 {
			return nil, fmt.Errorf("constrain: enum must be a non-empty array")
		}
		if len(vals) > maxEnum {
			return nil, fmt.Errorf("constrain: enum with more than %d entries unsupported", maxEnum)
		}
		enum := make([][]byte, len(vals))
		for i, v := range vals {
			enc, err := encodeLiteral(v)
			if err != nil {
				return nil, err
			}
			enum[i] = enc
		}
		return enumNode(enum), nil
	}

	switch typ := s["type"].(type) {
	case []any:
		return c.compileTypeList(s, typ, depth)
	case string:
		if typ != "" {
			return c.compileType(s, typ, depth)
		}
	}
	// "properties" with no explicit type is conventionally an object.
	if _, ok := s["properties"]; ok {
		n, err := c.compileObject(s, depth)
		switch {
		case err != nil:
			return nil, err
		case n == neverNode:
			c.unions.untypedCut = true
		case !n.free:
			n.untyped = true
		}
		return n, nil
	}
	return nil, fmt.Errorf("constrain: schema needs a \"type\", \"enum\", or \"const\"")
}

// compileType compiles s as a value of the one type typ, reading the keywords that type has.
func (c compiler) compileType(s map[string]any, typ string, depth int) (*node, error) {
	switch typ {
	case "object":
		return c.compileObject(s, depth)
	case "array":
		return c.compileArray(s, depth)
	case "string":
		f, _ := s["format"].(string)
		rule, err := compileStrRule(s)
		switch {
		case err != nil && !c.lenient:
			return nil, err
		case err != nil:
			rule = nil
		case rule != nil && stringFormats[f] != fmtNone:
			if !c.lenient {
				return nil, fmt.Errorf("constrain: format %q beside minLength, maxLength or pattern is not supported", f)
			}
			rule = nil
		}
		return &node{kind: kString, format: stringFormats[f], str: rule}, nil
	case "number", "integer":
		if typ == "number" {
			return c.compileNumber(s)
		}
		nn, bounds, err := integerKeywords(s)
		if err != nil && !c.lenient {
			return nil, err
		}
		return &node{kind: kNumber, intOnly: true, nonNeg: nn, bounds: bounds}, nil
	case "boolean":
		return enumNode([][]byte{[]byte("true"), []byte("false")}), nil
	case "null":
		return enumNode([][]byte{[]byte("null")}), nil
	}
	return nil, fmt.Errorf("constrain: unsupported type %q", typ)
}

// validPropertyName rejects property names the key grammar can't match byte-for-byte: keyStep
// treats an unescaped '"' as the key terminator and does not accept a JSON escape ('\'), and
// control bytes never appear literally in a JSON string. Such a name would compile but be
// unsatisfiable (every logit goes to −∞ mid-generation), so it is rejected at compile.
func validPropertyName(name string) error {
	for i := 0; i < len(name); i++ {
		if c := name[i]; c == '"' || c == '\\' || c < 0x20 || c == 0x7f {
			return fmt.Errorf("constrain: property name %q contains a byte (0x%02x) the key grammar cannot match (\", \\, or a control character)", name, c)
		}
	}
	return nil
}

func (c compiler) compileObject(s map[string]any, depth int) (*node, error) {
	// Closed objects only: the grammar can't enforce an open additionalProperties strictly. Reject an explicit `true`;
	// lenient compiling holds such an object to its declared keys, or makes it any object when it declares none.
	apClosed := false
	propsRaw, _ := s["properties"].(map[string]any)
	if ap, ok := s["additionalProperties"]; ok {
		if b, isBool := ap.(bool); !isBool || b {
			if !c.lenient {
				return nil, fmt.Errorf("constrain: only additionalProperties:false is supported")
			}
			if len(propsRaw) == 0 {
				return anyObjNode, nil
			}
		}
		apClosed = true
	}
	if len(propsRaw) > maxProps {
		if c.lenient {
			return anyObjNode, nil
		}
		return nil, fmt.Errorf("constrain: object with more than %d properties unsupported", maxProps)
	}
	// An object with no declared properties and no `additionalProperties:false` is the freeform
	// "any object" shape (the standard freeform tool-arguments schema). The grammar can only build
	// a CLOSED object, so it would compile to "{} only", far tighter than the schema means. Reject
	// it loudly; an explicit closed empty object (additionalProperties:false, no properties)
	// legitimately matches just "{}".
	if len(propsRaw) == 0 && !apClosed {
		if c.lenient {
			return anyObjNode, nil
		}
		return nil, fmt.Errorf("constrain: object with no properties is unconstrainable (a freeform object needs a free-JSON sub-grammar); declare properties or set additionalProperties:false for an empty object")
	}
	names := make([]string, 0, len(propsRaw))
	for name := range propsRaw {
		if err := validPropertyName(name); err != nil {
			return nil, err
		}
		names = append(names, name)
	}
	slices.Sort(names) // deterministic index→bit assignment
	declared := make(map[string]bool, len(names))
	for _, name := range names {
		declared[name] = true
	}
	// A `required` entry naming an undeclared property is unenforceable: the closed object can
	// never emit that key, so the masker would produce output the schema rejects. Reject it loudly.
	req := map[string]bool{}
	if rraw, present := s["required"]; present {
		rl, ok := rraw.([]any)
		if !ok {
			return nil, fmt.Errorf("constrain: required must be an array of property names")
		}
		for _, r := range rl {
			rs, ok := r.(string)
			if !ok {
				return nil, fmt.Errorf("constrain: required entries must be strings, got %T", r)
			}
			if !declared[rs] {
				if c.lenient {
					continue // the call is held to its declared keys, so an undeclared one cannot be required
				}
				return nil, fmt.Errorf("constrain: required property %q is not declared in properties", rs)
			}
			req[rs] = true
		}
	}
	n := &node{kind: kObject}
	for _, name := range names {
		ps, ok := propsRaw[name].(map[string]any)
		if !ok && !c.lenient {
			return nil, fmt.Errorf("constrain: property %q is not a schema object", name)
		}
		child, err := c.compile(ps, depth+1)
		if err != nil {
			return nil, fmt.Errorf("constrain: property %q: %w", name, err)
		}
		if child == neverNode {
			if req[name] {
				return neverNode, nil
			}
			continue
		}
		if req[name] {
			n.requiredMask = n.requiredMask.with(len(n.props))
		}
		n.props = append(n.props, propNode{name: name, schema: child})
	}
	return n, nil
}

func (c compiler) compileArray(s map[string]any, depth int) (*node, error) {
	itemsRaw, ok := s["items"].(map[string]any)
	if !ok {
		if c.lenient {
			return anyArrNode, nil
		}
		return nil, fmt.Errorf("constrain: array needs an \"items\" schema")
	}
	items, err := c.compile(itemsRaw, depth+1)
	if err != nil {
		return nil, fmt.Errorf("constrain: array items: %w", err)
	}
	n := &node{kind: kArray, items: items, maxItems: -1}
	if v, present, err := intKeyword(s, "minItems"); err != nil {
		return nil, err
	} else if present {
		n.minItems = v
	}
	if v, present, err := intKeyword(s, "maxItems"); err != nil {
		return nil, err
	} else if present {
		// maxItems < minItems is unsatisfiable: the masker could never close the
		// array (too few items to satisfy minItems, too many to add another), so
		// it would livelock on whitespace. Reject at compile.
		if v < n.minItems {
			return nil, fmt.Errorf("constrain: maxItems %d < minItems %d (unsatisfiable)", v, n.minItems)
		}
		n.maxItems = v
	}
	if items == neverNode {
		if n.minItems > 0 {
			return neverNode, nil
		}
		n.items, n.maxItems = anyNode, 0
	}
	return n, nil
}

// intKeyword reads a JSON Schema integer keyword. present is false when the key
// is absent; it errors for a non-numeric, non-integral, or negative value (the
// array-bound keywords are defined as non-negative integers).
func intKeyword(s map[string]any, key string) (val int, present bool, err error) {
	raw, ok := s[key]
	if !ok {
		return 0, false, nil
	}
	// Both forms: json.Number from the UseNumber decode above, float64 from a
	// map built in Go (mustMap, and callers that construct a schema directly).
	var f float64
	switch v := raw.(type) {
	case json.Number:
		p, err := v.Float64()
		if err != nil {
			return 0, true, fmt.Errorf("constrain: %s must be a number", key)
		}
		f = p
	case float64:
		f = v
	default:
		return 0, true, fmt.Errorf("constrain: %s must be a number", key)
	}
	if f < 0 || f != math.Trunc(f) {
		return 0, true, fmt.Errorf("constrain: %s must be a non-negative integer, got %v", key, raw)
	}
	// Converting a float64 that does not fit in an int is implementation-defined (it can come back
	// negative), and maxItems treats <0 as unbounded (node.maxItems), so a huge maxItems would
	// silently mean no limit. Refuse rather than clamp: there is no sane bounded interpretation.
	if f >= -float64(math.MinInt) { // 2^63 (2^31): exact, unlike float64(math.MaxInt), which rounds up to it
		return 0, true, fmt.Errorf("constrain: %s is too large (%v exceeds %d)", key, raw, math.MaxInt)
	}
	return int(f), true, nil
}

// encodeLiteral renders an enum/const value to the compact JSON bytes the model must
// reproduce exactly.
//
// NOT json.Marshal, which HTML-ESCAPES by default: {"enum":["<",">","="]} would become
// "\u003c", so the grammar would mask the natural `<` at −∞ and a greedy model would slide to
// whichever member IS reachable. The output still validates, so the failure is silent.
//
// json.Number is emitted VERBATIM: the schema is decoded with UseNumber so an integer enum
// above 2^53 is not re-encoded through float64 with lost precision.
func encodeLiteral(v any) ([]byte, error) {
	if n, ok := v.(json.Number); ok {
		return []byte(n.String()), nil
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, fmt.Errorf("constrain: encode enum/const literal: %w", err)
	}
	// Encode appends a newline; the literal must be the exact bytes and nothing more.
	return unescapeLineSeparators(bytes.TrimSuffix(buf.Bytes(), []byte("\n"))), nil
}

// unescapeLineSeparators turns the \u2028 and \u2029 escapes encoding/json always writes back into the characters,
// for the same reason the encoder above does not HTML-escape: the grammar would otherwise mask the character's natural
// spelling. It walks escapes pairwise, so an escaped backslash followed by the text u2028 is left alone.
func unescapeLineSeparators(b []byte) []byte {
	if !bytes.Contains(b, []byte(`\u202`)) {
		return b
	}
	out := make([]byte, 0, len(b))
	for i := 0; i < len(b); i++ {
		if b[i] != '\\' || i+1 >= len(b) {
			out = append(out, b[i])
			continue
		}
		if i+5 < len(b) && b[i+1] == 'u' && string(b[i+2:i+5]) == "202" && (b[i+5] == '8' || b[i+5] == '9') {
			out = utf8.AppendRune(out, rune(0x2028+int(b[i+5]-'8')))
			i += 5
			continue
		}
		out = append(out, b[i], b[i+1])
		i++
	}
	return out
}
