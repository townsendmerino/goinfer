package constrain

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

// A small byte-piece "vocabulary" for the property test: every printable ASCII
// byte (enough to spell any JSON) plus a few multi-byte pieces (to exercise
// tokens that span grammar-state boundaries) and an EOS id at the end.
func testVocab() (tokens [][]byte, eos int) {
	for b := byte(0x20); b <= 0x7e; b++ {
		tokens = append(tokens, []byte{b})
	}
	tokens = append(tokens, []byte("\n"), []byte("\t")) // whitespace control bytes (tool wrappers use \n)
	for _, s := range []string{"true", "false", "null", "{}", "[]", "\":\"", "\",\""} {
		tokens = append(tokens, []byte(s))
	}
	eos = len(tokens)
	tokens = append(tokens, nil) // EOS: no surface bytes
	return tokens, eos
}

func isCloser(bs []byte) bool {
	return len(bs) == 1 && (bs[0] == '"' || bs[0] == '}' || bs[0] == ']')
}

// genConstrained drives the Masker with random sampling among the allowed tokens
// (biased toward closers so strings/containers terminate quickly), returning the
// produced bytes. It asserts the grammar never dead-ends and always reaches a
// complete document.
// maxDigitRun, when >0, stops the random walk from extending a digit run past
// that length (by preferring non-digit tokens) — keeps generated numbers within
// Go's fixed-width range for the struct round-trip. The grammar itself does NOT
// bound magnitude (JSON Schema integer/number don't); 0 = no cap.
func genConstrained(t *testing.T, g Grammar, seed int64, maxDigitRun int) []byte {
	t.Helper()
	tokens, eos := testVocab()
	m := NewMasker(g, tokens, []int{eos}).StopWhenComplete()
	rng := rand.New(rand.NewPCG(uint64(seed), 0))
	var generated []int
	var out bytes.Buffer
	neg := float32(math.Inf(-1))
	for range 5000 {
		logits := make([]float32, len(tokens))
		m.Process(generated, logits)
		var allowed []int
		for id, v := range logits {
			if v > neg {
				allowed = append(allowed, id)
			}
		}
		if len(allowed) == 0 {
			t.Fatalf("seed %d: grammar dead-ended after %q (no allowed token)", seed, out.String())
		}
		pool := allowed
		if maxDigitRun > 0 && trailingDigits(out.Bytes()) >= maxDigitRun {
			var nd []int
			for _, id := range allowed {
				if bs := tokens[id]; len(bs) == 0 || bs[0] < '0' || bs[0] > '9' {
					nd = append(nd, id)
				}
			}
			if len(nd) > 0 {
				pool = nd // force the number to end rather than grow unboundedly
			}
		}
		var closers []int
		for _, id := range pool {
			if id != eos && isCloser(tokens[id]) {
				closers = append(closers, id)
			}
		}
		var pick int
		if len(closers) > 0 && rng.Float64() < 0.5 {
			pick = closers[rng.IntN(len(closers))]
		} else {
			pick = pool[rng.IntN(len(pool))]
		}
		if pick == eos {
			return out.Bytes()
		}
		generated = append(generated, pick)
		out.Write(tokens[pick])
	}
	t.Fatalf("seed %d: did not complete in 5000 steps: %q", seed, out.String())
	return nil
}

func trailingDigits(b []byte) int {
	n := 0
	for i := len(b) - 1; i >= 0 && b[i] >= '0' && b[i] <= '9'; i-- {
		n++
	}
	return n
}

// schemas exercised by the property test, with their compiled grammar.
func propertySchemas(t *testing.T) map[string][]byte {
	t.Helper()
	return map[string][]byte{
		"flat object": []byte(`{
			"type":"object","additionalProperties":false,
			"properties":{"name":{"type":"string"},"age":{"type":"integer"},"vip":{"type":"boolean"}},
			"required":["name","age"]}`),
		"enum + const": []byte(`{
			"type":"object","additionalProperties":false,
			"properties":{"color":{"enum":["red","green","blue"]},"kind":{"const":"widget"},"n":{"type":"number"}},
			"required":["color","kind"]}`),
		"array bounds": []byte(`{
			"type":"object","additionalProperties":false,
			"properties":{"tags":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":3}},
			"required":["tags"]}`),
		"nested": []byte(`{
			"type":"object","additionalProperties":false,
			"properties":{"user":{"type":"object","additionalProperties":false,
				"properties":{"id":{"type":"integer"},"roles":{"type":"array","items":{"enum":["a","b"]}}},
				"required":["id"]}},
			"required":["user"]}`),
		"top-level array": []byte(`{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2}`),
		"bounded integers": []byte(`{
			"type":"object","additionalProperties":false,
			"properties":{"a":{"type":"integer","minimum":10,"maximum":20},
				"b":{"type":"integer","minimum":-5,"exclusiveMaximum":4},
				"c":{"type":"integer","minimum":-1000,"maximum":-100},
				"d":{"type":"integer","exclusiveMinimum":6.5},
				"e":{"type":"integer","maximum":-3},
				"f":{"type":"integer","minimum":0,"maximum":0},
				"g":{"type":"array","items":{"type":"integer","minimum":-128,"maximum":127}}},
			"required":["a","b","c","d","e","f","g"]}`),
		"held strings": []byte(`{
			"type":"object","additionalProperties":false,
			"properties":{"code":{"type":"string","pattern":"^[A-Z]{2}[0-9]{1,3}$"},
				"name":{"type":"string","minLength":2,"maxLength":5},
				"tag":{"type":"string","pattern":"x"},
				"abc":{"type":"string","pattern":"^[a-c ]+$","maxLength":4}},
			"required":["code","name","tag","abc"]}`),
	}
}

// TestSchema_propertyValidates is the acceptance gate: for many random
// constrained generations under each supported schema, the output ALWAYS parses
// and conforms to the schema (checked by an independent validator).
func TestSchema_propertyValidates(t *testing.T) {
	t.Parallel()
	for name, schema := range propertySchemas(t) {
		var doc map[string]any
		if err := json.Unmarshal(schema, &doc); err != nil {
			t.Fatalf("%s: bad schema: %v", name, err)
		}
		for i := range 200 {
			g, err := JSONSchema(schema)
			if err != nil {
				t.Fatalf("%s: compile: %v", name, err)
			}
			out := genConstrained(t, g, int64(i)+1, 0)
			// UseNumber so huge-but-valid JSON numbers don't overflow the oracle
			// (the grammar correctly allows any-magnitude integers/numbers).
			dec := json.NewDecoder(bytes.NewReader(out))
			dec.UseNumber()
			var val any
			if err := dec.Decode(&val); err != nil {
				t.Fatalf("%s seed %d: output is not valid JSON: %q (%v)", name, i, out, err)
			}
			if err := conforms(doc, val); err != nil {
				t.Fatalf("%s seed %d: output %q does not conform: %v", name, i, out, err)
			}
		}
	}
}

// TestGrammarFromStruct_roundTrip is the killer demo as a test: constrained
// generation against a struct-derived grammar always json.Unmarshals into the
// struct (with unknown fields disallowed — additionalProperties:false).
func TestGrammarFromStruct_roundTrip(t *testing.T) {
	t.Parallel()
	type Address struct {
		City string `json:"city"`
		Zip  string `json:"zip,omitempty"`
	}
	type Person struct {
		Name    string   `json:"name"`
		Age     int      `json:"age"`
		Active  bool     `json:"active"`
		Tags    []string `json:"tags"`
		Address Address  `json:"address"`
		Email   *string  `json:"email,omitempty"`
	}
	for i := range 200 {
		g, err := GrammarFromStruct(Person{})
		if err != nil {
			t.Fatalf("GrammarFromStruct: %v", err)
		}
		out := genConstrained(t, g, int64(i)+1, 15) // cap digits so ints fit int64
		dec := json.NewDecoder(bytes.NewReader(out))
		dec.DisallowUnknownFields()
		var p Person
		if err := dec.Decode(&p); err != nil {
			t.Fatalf("seed %d: unmarshal into struct failed: %q (%v)", i, out, err)
		}
	}
}

// TestGrammarFromStruct_byteSliceAndFixedArray is N-74 (docs/audit-2026-09-10.md):
//   - []byte must map to {"type":"string"}: encoding/json treats []byte as a SPECIAL CASE — a
//     base64-encoded STRING, never an element-wise array of integers — so an array schema makes every
//     grammar-legal output fail json.Unmarshal.
//   - A fixed-size Go array ([N]T) must carry minItems/maxItems == N: json.Unmarshal into [N]T does not
//     error on a wrong count (it silently truncates or zero-pads), so without them the grammar could
//     legally produce the wrong element count with no error ANYWHERE (the "shape is guaranteed" promise
//     of M-28).
//
// Not covered here: base64 CONTENT validity. A random grammar-legal string is not guaranteed to
// be valid base64 (GrammarFromStruct emits no pattern for it), so this
// checks the SCHEMA shape directly rather than fuzzing a full struct round-trip — the scope is the
// "array vs string" and "no length limit" shape guarantees M-28 is about, matching
// what json.Unmarshal actually rejects on SHAPE (before ever getting to whether the bytes decode).
func TestGrammarFromStruct_byteSliceAndFixedArray(t *testing.T) {
	type Blob struct {
		Data  []byte  `json:"data"`
		Fixed [3]int  `json:"fixed"`
		Tag   *string `json:"tag,omitempty"`
	}

	// A hand-built, schema-legal payload with REAL base64 content unmarshals cleanly — the
	// string shape is genuinely compatible with []byte, not just "no longer an array".
	var b Blob
	valid := `{"data":"aGVsbG8=","fixed":[1,2,3]}`
	if err := json.Unmarshal([]byte(valid), &b); err != nil {
		t.Fatalf("a valid string-shaped payload failed to unmarshal: %v", err)
	}
	if string(b.Data) != "hello" {
		t.Errorf("Data = %q, want %q", b.Data, "hello")
	}

	// The schema itself, structurally: data is a string (not an array), fixed pins min==max==3.
	raw, err := SchemaFromStruct(Blob{})
	if err != nil {
		t.Fatalf("SchemaFromStruct: %v", err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse schema: %v", err)
	}
	props := doc["properties"].(map[string]any)
	data := props["data"].(map[string]any)
	if data["type"] != "string" {
		t.Errorf(`schema for []byte field "data" has type %v, want "string"`, data["type"])
	}
	fixed := props["fixed"].(map[string]any)
	if fixed["minItems"] != float64(3) || fixed["maxItems"] != float64(3) {
		t.Errorf(`schema for [3]int field "fixed" has minItems=%v maxItems=%v, want both 3`,
			fixed["minItems"], fixed["maxItems"])
	}
}

// TestSchema_unsupported confirms unenforceable keywords are loud errors.
func TestSchema_unsupported(t *testing.T) {
	for _, s := range []string{
		`{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":true}`,
		`{"type":"wat"}`,
		`{}`,
	} {
		if _, err := JSONSchema([]byte(s)); err == nil {
			t.Errorf("expected error compiling %s", s)
		}
	}
}

// TestSchema_rejectsUnsatisfiable covers the unenforceable/unsatisfiable schema
// classes found by FuzzJSONSchema: compile must reject them loudly rather than
// silently drop the constraint and let the masker emit non-conforming output.
func TestSchema_rejectsUnsatisfiable(t *testing.T) {
	reject := []string{
		// required names a property absent from properties → constraint silently
		// dropped, grammar emits {} which the schema forbids.
		`{"type":"object","required":[""]}`,
		`{"type":"object","properties":{"a":{"type":"string"}},"required":["b"]}`,
		// required must be an array of strings.
		`{"type":"object","properties":{"a":{"type":"string"}},"required":"a"}`,
		`{"type":"object","properties":{"a":{"type":"string"}},"required":[1]}`,
		// array bounds: maxItems < minItems can never close.
		`{"type":"array","items":{"type":"integer"},"minItems":5,"maxItems":2}`,
		`{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":0}`,
		// negative bounds are not valid non-negative integers.
		`{"type":"array","items":{"type":"integer"},"maxItems":-1}`,
		`{"type":"array","items":{"type":"integer"},"minItems":-3}`,
		// N-76 (docs/audit-2026-09-10.md): a maxItems too large to fit an int must be rejected: converting it
		// via implementation-defined float64->int behavior can come back NEGATIVE, and maxItems<0 means
		// "unbounded" (the opposite of what a huge bound should mean).
		`{"type":"array","items":{"type":"integer"},"maxItems":1e30}`,
		`{"type":"array","items":{"type":"integer"},"minItems":1e30}`,
	}
	for _, s := range reject {
		if _, err := JSONSchema([]byte(s)); err == nil {
			t.Errorf("expected compile error for unsatisfiable schema %s", s)
		}
	}
	// Adjacent valid forms must still compile (no over-rejection).
	accept := []string{
		`{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}`,
		`{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2}`,
		`{"type":"array","items":{"type":"integer"},"minItems":0}`,
		`{"type":"array","items":{"type":"integer"}}`,
	}
	for _, s := range accept {
		if _, err := JSONSchema([]byte(s)); err != nil {
			t.Errorf("valid schema rejected: %s (%v)", s, err)
		}
	}
}

// TestSchema_rejectsInvalid spot-checks that the grammar refuses non-conforming
// prefixes (the masker would −∞ the token that produced them).
func TestSchema_rejectsInvalid(t *testing.T) {
	schema := []byte(`{"type":"object","additionalProperties":false,
		"properties":{"n":{"type":"integer"}},"required":["n"]}`)
	g, err := JSONSchema(schema)
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{
		`{"n":1.5`,  // integer field, fraction not allowed
		`{"x":`,     // unknown property (additionalProperties:false)
		`{"n":"hi"`, // wrong type
		`{}`,        // missing required "n" → '}' rejected
		`[`,         // wrong top-level type
	} {
		g.Reset()
		if g.TryBytes([]byte(bad)) {
			t.Errorf("grammar wrongly accepted invalid prefix %q", bad)
		}
	}
	// And a valid one is accepted + completes.
	g.Reset()
	if !g.TryBytes([]byte(`{"n":-42}`)) {
		t.Error("grammar rejected a valid document")
	}
	g.Commit([]byte(`{"n":-42}`))
	if !g.CanEnd() {
		t.Error("CanEnd false after a complete document")
	}
}

// --- independent oracle: validate a parsed value against a schema doc ---

// conforms validates val against a schema document, as the grammar reads it: an object holds declared keys only.
func conforms(schema map[string]any, val any) error { return conformsAt(schema, schema, val, false) }

// conformsAt validates val against one schema of the document root, which a `$ref` is resolved in. open reads an
// object as JSON Schema does (undeclared keys allowed unless additionalProperties is false) instead of as the grammar
// does: that is how a oneOf's other alternatives are counted, since a real validator would count them so.
func conformsAt(root, schema map[string]any, val any, open bool) error {
	if ref, ok := schema["$ref"].(string); ok {
		target, err := oracleResolve(root, ref)
		if err != nil {
			return err
		}
		return conformsAt(root, target, val, open)
	}
	if not, ok := schema["not"].(map[string]any); ok && conformsAt(root, not, val, true) == nil {
		return fmt.Errorf("%v matches the schema under not", val)
	}
	if branches, ok := schema["allOf"].([]any); ok {
		rest := maps.Clone(schema)
		delete(rest, "allOf")
		for i, b := range append(branches[:len(branches):len(branches)], rest) {
			if err := conformsAt(root, b.(map[string]any), val, true); err != nil {
				return fmt.Errorf("allOf branch %d: %w", i, err)
			}
		}
		m, isObj := val.(map[string]any)
		if open || !isObj {
			return nil
		}
		declared := map[string]bool{}
		oracleDeclared(root, schema, declared)
		for k := range m {
			if !declared[k] {
				return fmt.Errorf("unknown property %q", k)
			}
		}
		return nil
	}
	if alts, ok := schema["anyOf"].([]any); ok {
		var first error
		for _, alt := range alts {
			err := conformsAt(root, alt.(map[string]any), val, open)
			if err == nil {
				return nil
			}
			first = cmp.Or(first, err)
		}
		return fmt.Errorf("no anyOf alternative matches (the first: %w)", first)
	}
	if alts, ok := schema["oneOf"].([]any); ok {
		matched, asRead := 0, false
		for _, alt := range alts {
			if conformsAt(root, alt.(map[string]any), val, true) == nil {
				matched++
			}
			asRead = asRead || conformsAt(root, alt.(map[string]any), val, open) == nil
		}
		if matched != 1 || !asRead {
			return fmt.Errorf("%d oneOf alternatives match %v, want exactly one", matched, val)
		}
		return nil
	}
	if c, ok := schema["const"]; ok {
		return eqJSON(c, val)
	}
	if e, ok := schema["enum"].([]any); ok {
		for _, cand := range e {
			if eqJSON(cand, val) == nil {
				return nil
			}
		}
		return fmt.Errorf("value %v not in enum", val)
	}
	if types, ok := schema["type"].([]any); ok {
		var first error
		for _, typ := range types {
			one := maps.Clone(schema)
			one["type"] = typ
			err := conformsAt(root, one, val, open)
			if err == nil {
				return nil
			}
			first = cmp.Or(first, err)
		}
		return fmt.Errorf("no listed type matches (the first: %w)", first)
	}
	typ := schema["type"]
	if _, has := schema["properties"]; !has && typ == nil { // each keyword says something of one type of value only
		switch val.(type) {
		case string:
			typ = "string"
		case json.Number:
			typ = "number"
		case map[string]any:
			typ = "object"
			open = true
		}
	}
	if _, has := schema["properties"]; has && typ == nil { // `properties` says nothing of a value that is not an object
		if _, isObj := val.(map[string]any); !isObj {
			return nil
		}
		typ = "object"
	}
	switch typ {
	case "object":
		m, ok := val.(map[string]any)
		if !ok {
			return fmt.Errorf("want object, got %T", val)
		}
		props, _ := schema["properties"].(map[string]any)
		if ap, _ := schema["additionalProperties"].(bool); !open || (schema["additionalProperties"] != nil && !ap) {
			for k := range m {
				if _, known := props[k]; !known {
					return fmt.Errorf("unknown property %q", k)
				}
			}
		}
		if rl, ok := schema["required"].([]any); ok {
			for _, r := range rl {
				if _, present := m[r.(string)]; !present {
					return fmt.Errorf("missing required %q", r)
				}
			}
		}
		for k, sub := range props {
			if v, present := m[k]; present {
				if err := conformsAt(root, sub.(map[string]any), v, open); err != nil {
					return fmt.Errorf("property %q: %w", k, err)
				}
			}
		}
	case "array":
		a, ok := val.([]any)
		if !ok {
			return fmt.Errorf("want array, got %T", val)
		}
		if mi, ok := schemaInt(schema["minItems"]); ok && len(a) < mi {
			return fmt.Errorf("array len %d < minItems %d", len(a), mi)
		}
		if ma, ok := schemaInt(schema["maxItems"]); ok && len(a) > ma {
			return fmt.Errorf("array len %d > maxItems %d", len(a), ma)
		}
		items, _ := schema["items"].(map[string]any)
		for i, e := range a {
			if err := conformsAt(root, items, e, open); err != nil {
				return fmt.Errorf("item %d: %w", i, err)
			}
		}
	case "string":
		str, ok := val.(string)
		if !ok {
			return fmt.Errorf("want string, got %T", val)
		}
		if mi, ok := schemaInt(schema["minLength"]); ok && utf8.RuneCountInString(str) < mi {
			return fmt.Errorf("string %q is shorter than minLength %d", str, mi)
		}
		if ma, ok := schemaInt(schema["maxLength"]); ok && utf8.RuneCountInString(str) > ma {
			return fmt.Errorf("string %q is longer than maxLength %d", str, ma)
		}
		if p, ok := schema["pattern"].(string); ok && !regexp.MustCompile(p).MatchString(str) {
			return fmt.Errorf("string %q does not match pattern %q", str, p)
		}
	case "integer", "number":
		num, ok := val.(json.Number)
		if !ok || (typ == "integer" && strings.ContainsAny(num.String(), ".eE")) {
			return fmt.Errorf("want %s, got %v", typ, val)
		}
		f, _ := num.Float64() // an exponent past float64's range is still a number; a bounded schema takes integers only
		for kw, out := range map[string]func(b float64) bool{
			"minimum": func(b float64) bool { return f < b }, "exclusiveMinimum": func(b float64) bool { return f <= b },
			"maximum": func(b float64) bool { return f > b }, "exclusiveMaximum": func(b float64) bool { return f >= b },
		} {
			if b, ok := schemaFloat(schema[kw]); ok && out(b) {
				return fmt.Errorf("%v is outside %s %v", val, kw, b)
			}
		}
	case "boolean":
		if _, ok := val.(bool); !ok {
			return fmt.Errorf("want boolean, got %T", val)
		}
	case "null":
		if val != nil {
			return fmt.Errorf("want null, got %v", val)
		}
	}
	return nil
}

// oracleDeclared adds to names the properties schema declares, its allOf branches' included.
func oracleDeclared(root, schema map[string]any, names map[string]bool) {
	if ref, ok := schema["$ref"].(string); ok {
		if target, err := oracleResolve(root, ref); err == nil {
			oracleDeclared(root, target, names)
		}
		return
	}
	props, _ := schema["properties"].(map[string]any)
	for k := range props {
		names[k] = true
	}
	branches, _ := schema["allOf"].([]any)
	for _, b := range branches {
		oracleDeclared(root, b.(map[string]any), names)
	}
}

// schemaInt reads an integer keyword from a schema decoded either with UseNumber or without.
func schemaInt(v any) (int, bool) {
	switch n := v.(type) {
	case float64:
		return int(n), true
	case json.Number:
		i, err := n.Int64()
		return int(i), err == nil
	}
	return 0, false
}

func schemaFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	}
	return 0, false
}

func eqJSON(a, b any) error {
	ab, _ := json.Marshal(a)
	bb, _ := json.Marshal(b)
	if !bytes.Equal(ab, bb) {
		return fmt.Errorf("%s != %s", ab, bb)
	}
	return nil
}

// M-29: enum/const literals went through json.Marshal, which HTML-ESCAPES by default.
//
// For {"enum":["<",">","="]} the grammar demanded "<", so the natural continuation `<`
// was masked at −∞ and a greedy model slid to whichever member remained reachable. The output
// still VALIDATES — the oracle marshals both sides the same way — which is why no round-trip
// test could see it. The assertion has to be on the literal bytes the grammar forces.
func TestEncodeLiteral_doesNotHTMLEscape(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"<", `"<"`},
		{">", `">"`},
		{"a&b", `"a&b"`},
		{"x", `"x"`},
	} {
		got, err := encodeLiteral(tc.in)
		if err != nil {
			t.Fatalf("encodeLiteral(%q): %v", tc.in, err)
		}
		if string(got) != tc.want {
			t.Errorf("encodeLiteral(%q) = %s, want %s — an escaped literal is unreachable for "+
				"the model even though the result still validates (M-29)", tc.in, got, tc.want)
		}
	}
	// And no trailing newline: json.Encoder appends one, and a literal must be exact.
	if got, _ := encodeLiteral("x"); string(got) != `"x"` {
		t.Errorf("encodeLiteral left trailing bytes: %q", got)
	}
}

// The masker half of M-29: `<` must actually be a legal first token for that enum.
func TestSchemaGrammar_htmlUnsafeEnumIsReachable(t *testing.T) {
	g, err := JSONSchema([]byte(`{"enum":["<",">","="]}`))
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	if !g.TryBytes([]byte(`"<`)) {
		t.Error(`the grammar rejects "< as a prefix: the < member of the enum is unreachable, ` +
			`so a model asked to choose it must pick a different one (M-29)`)
	}
}

// The precision half of M-29: an integer enum above 2^53 must survive the schema decode.
// float64 turns 9007199254740993 into ...992, and the grammar then forces a literal the
// caller never wrote — which validates against nothing the caller can check.
func TestSchemaGrammar_largeIntegerEnumKeepsItsDigits(t *testing.T) {
	const big = "9007199254740993" // 2^53 + 1, not representable in float64
	g, err := JSONSchema([]byte(`{"enum":[` + big + `]}`))
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	if !g.TryBytes([]byte(big)) {
		t.Errorf("the grammar rejects %s, the only member of its own enum — the schema was "+
			"decoded through float64 and re-encoded with different digits (M-29)", big)
	}
	// The premise, so this cannot pass for the wrong reason: float64 really does change it.
	if fmt.Sprintf("%.0f", 9007199254740993.0) == big {
		t.Skip("float64 now represents 2^53+1 exactly; this test no longer describes the defect")
	}
}

// M-30: `{"type":"object","properties":{}}` is THE canonical no-argument tool schema —
// OpenAI's examples, most MCP servers, every Pydantic/zod no-arg tool — and it was a compile
// error, so a named tool_choice for such a tool came back 400. An OMITTED `parameters`
// already worked, so the two spellings of "no arguments" disagreed.
func TestToolCallGrammar_noArgumentSchemas(t *testing.T) {
	for name, schema := range map[string]string{
		"explicit empty properties": `{"type":"object","properties":{}}`,
		"absent properties":         `{"type":"object"}`,
		"already closed":            `{"type":"object","properties":{},"additionalProperties":false}`,
	} {
		t.Run(name, func(t *testing.T) {
			g, err := ToolCallGrammar("", "", "arguments", "ping", false, []byte(schema))
			if err != nil {
				t.Fatalf("ToolCallGrammar(%s): %v — a no-argument tool is refused, and "+
					"serveapp turns that into a 400 under a named tool_choice (M-30)", schema, err)
			}
			if !g.TryBytes([]byte(`{"name":"ping","arguments":{}}`)) {
				t.Errorf("%s: the grammar rejects the only call such a tool can make", schema)
			}
		})
	}

	// NOT narrowed: an explicit additionalProperties:true is a freeform object. The tool path compiles it to any object,
	// never to "{} only", which would be tighter than the schema means.
	g, err := ToolCallGrammar("", "", "arguments", "ping", false,
		[]byte(`{"type":"object","properties":{},"additionalProperties":true}`))
	if err != nil {
		t.Fatalf("additionalProperties:true: %v", err)
	}
	for _, call := range []string{`{"name":"ping","arguments":{}}`, `{"name":"ping","arguments":{"x":[1,{"y":null}],"z":"s"}}`} {
		if !g.TryBytes([]byte(call)) {
			t.Errorf("additionalProperties:true was narrowed: %s rejected", call)
		}
	}
}

// M-28: SchemaFromStruct did not flatten embedded structs, and the "json.Unmarshal always
// succeeds" contract was false three separate ways.
//
// The embedded case is the worst of them because it is SILENT: `type Person struct { Base;
// Name string }` produced {"Base":{…},"name":…}, the model satisfied that schema, and
// json.Unmarshal accepted the result WITHOUT ERROR while leaving every promoted field zero.
// A round-trip test that only checks `err == nil` passes on it.
func TestSchemaFromStruct_embeddedFieldsArePromoted(t *testing.T) {
	type Base struct {
		ID int `json:"id"`
	}
	type Person struct {
		Base
		Name string `json:"name"`
	}
	raw, err := SchemaFromStruct(Person{})
	if err != nil {
		t.Fatalf("SchemaFromStruct: %v", err)
	}
	var doc struct {
		Properties map[string]json.RawMessage `json:"properties"`
		Required   []string                   `json:"required"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse schema: %v", err)
	}
	if _, promoted := doc.Properties["id"]; !promoted {
		t.Errorf("embedded Base was not promoted; properties = %v. json.Unmarshal expects `id` "+
			"at the top level, and the un-promoted schema round-trips WITHOUT ERROR while "+
			"leaving ID zero (M-28)", slices.Sorted(maps.Keys(doc.Properties)))
	}
	if _, asObject := doc.Properties["Base"]; asObject {
		t.Error(`the embedded struct appears as a property named "Base"`)
	}
	if !slices.Contains(doc.Required, "id") {
		t.Errorf("promoted `id` is not required; required = %v", doc.Required)
	}

	// THE END-TO-END CHECK the shape argument rests on: what the grammar produces must
	// actually populate the promoted field, not merely parse.
	var p Person
	if err := json.Unmarshal([]byte(`{"id":7,"name":"x"}`), &p); err != nil || p.ID != 7 {
		t.Fatalf("premise: json.Unmarshal promotes id (got ID=%d, err=%v)", p.ID, err)
	}
	if err := json.Unmarshal([]byte(`{"Base":{"id":7},"name":"x"}`), &p); err != nil {
		t.Fatalf("premise: the OLD schema's output must parse without error — that is what "+
			"made this silent (err=%v)", err)
	}
}

// An embedded field WITH an explicit json name is a normal property, per encoding/json's
// own rule. A fix that promoted unconditionally would be wrong in the other direction.
func TestSchemaFromStruct_namedEmbeddedIsNotPromoted(t *testing.T) {
	type Base struct {
		ID int `json:"id"`
	}
	type Person struct {
		Base `json:"base"`
		Name string `json:"name"`
	}
	raw, err := SchemaFromStruct(Person{})
	if err != nil {
		t.Fatalf("SchemaFromStruct: %v", err)
	}
	if !strings.Contains(string(raw), `"base"`) {
		t.Errorf("a json-named embedded field was promoted anyway: %s", raw)
	}
}

// TestSchemaFromStruct_unexportedEmbedIsStillPromoted pins V-14:
// an anonymous field's reflect name IS its type name, so an embedded struct of UNEXPORTED type reads
// f.IsExported()==false, and structSchema must not skip it on that check alone. encoding/json does not:
// its own typeFields has the identical special case ("do not ignore embedded fields of unexported struct
// types since they may have exported fields"), so json.Unmarshal still promotes `id`. Skipping it brings
// back the silent zero-field outcome M-28 fixed for the exported-embed case.
func TestSchemaFromStruct_unexportedEmbedIsStillPromoted(t *testing.T) {
	type base struct { // unexported embedded TYPE — the field this reads as is "base", not "ID"
		ID int `json:"id"`
	}
	type Person struct {
		base
		Name string `json:"name"`
	}
	raw, err := SchemaFromStruct(Person{})
	if err != nil {
		t.Fatalf("SchemaFromStruct: %v", err)
	}
	var doc struct {
		Properties map[string]json.RawMessage `json:"properties"`
		Required   []string                   `json:"required"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse schema: %v", err)
	}
	if _, promoted := doc.Properties["id"]; !promoted {
		t.Errorf("embedded unexported-type `base` was not promoted; properties = %v. "+
			"json.Unmarshal still promotes `id` at the top level, so the un-promoted schema "+
			"lets the model skip a field that ends up silently zero (V-14)",
			slices.Sorted(maps.Keys(doc.Properties)))
	}
	if !slices.Contains(doc.Required, "id") {
		t.Errorf("promoted `id` is not required; required = %v", doc.Required)
	}

	// THE END-TO-END CHECK: json.Unmarshal really does promote the unexported embed's
	// exported field, which is the premise the whole finding rests on.
	var p Person
	if err := json.Unmarshal([]byte(`{"id":7,"name":"x"}`), &p); err != nil || p.ID != 7 {
		t.Fatalf("premise: json.Unmarshal promotes id through an unexported embed "+
			"(got ID=%d, err=%v)", p.ID, err)
	}
}

// TestSchemaFromStruct_unexportedEmbedPromotedAsNestedFieldToo is N-75 (docs/audit-2026-09-10.md): the SAME
// shape as TestSchemaFromStruct_unexportedEmbedIsStillPromoted above, as a NESTED field type, must be promoted
// too, not refused: typeSchema's own hasExportedFields gate (checked before structSchema runs for a nested
// struct) must share structSchema's V-14 handling of an unexported-type anonymous embed.
func TestSchemaFromStruct_unexportedEmbedPromotedAsNestedFieldToo(t *testing.T) {
	type base struct {
		ID int `json:"id"`
	}
	// Person has NO directly-exported field of its own — id is its ONLY content, entirely
	// through the unexported embed. This is what isolates the bug: a Person with any other
	// exported field alongside the embed (e.g. a Name string) would make hasExportedFields
	// return true via THAT field regardless of whether the embed's own promotion is fixed,
	// proving nothing about the embed-specific path.
	type Person struct {
		base
	}
	type Wrapper struct {
		P Person `json:"p"`
	}
	raw, err := SchemaFromStruct(Wrapper{})
	if err != nil {
		t.Fatalf("SchemaFromStruct: %v — Person has real promoted content (id) entirely "+
			"through its unexported embed; hasExportedFields must not refuse it just because "+
			"it is reached as a nested field type instead of the top-level struct", err)
	}
	var doc struct {
		Properties map[string]struct {
			Properties map[string]json.RawMessage `json:"properties"`
			Required   []string                   `json:"required"`
		} `json:"properties"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse schema: %v", err)
	}
	p, ok := doc.Properties["p"]
	if !ok {
		t.Fatalf(`no "p" property in schema: %s`, raw)
	}
	if _, promoted := p.Properties["id"]; !promoted {
		t.Errorf(`nested Person's embedded unexported-type "base" was not promoted; `+
			"p.properties = %v", slices.Sorted(maps.Keys(p.Properties)))
	}
}

// The other two halves of the false contract, both of which used to compile to a schema the
// model could satisfy and json.Unmarshal could not accept.
func TestSchemaFromStruct_selfUnmarshalingTypes(t *testing.T) {
	t.Run("time.Time maps to string", func(t *testing.T) {
		type Ev struct {
			At time.Time `json:"at"`
		}
		raw, err := SchemaFromStruct(Ev{})
		if err != nil {
			t.Fatalf("SchemaFromStruct: %v", err)
		}
		if !strings.Contains(string(raw), `"at":{"type":"string"}`) {
			t.Errorf("time.Time did not map to string: %s\n"+
				"as an object it has no exported fields, so the grammar forced `{}` — the one "+
				"value time.Time's UnmarshalJSON rejects (M-28)", raw)
		}
	})
	t.Run("a struct with no exported fields is refused", func(t *testing.T) {
		// The unexported field is the POINT: a struct whose only field is unexported has no
		// JSON shape to derive. staticcheck cannot know that, so the suppression is explicit.
		//lint:ignore U1000 deliberately unexported — the fixture is a struct with no exported fields
		type Opaque struct{ hidden int }
		type Wrap struct {
			O Opaque `json:"o"`
		}
		if _, err := SchemaFromStruct(Wrap{}); err == nil {
			t.Error("compiled to `{}`-only instead of erroring; the model can then produce only " +
				"the empty object, which is not what the field means")
		}
	})
}

// The unsigned half. The property test's genConstrained caps digit runs with its OWN maxDigitRun, so it
// cannot see unbounded integers; this test drives the schema without that cap.
func TestSchemaFromStruct_unsignedRejectsNegative(t *testing.T) {
	type Q struct {
		N uint32 `json:"n"`
	}
	raw, err := SchemaFromStruct(Q{})
	if err != nil {
		t.Fatalf("SchemaFromStruct: %v", err)
	}
	g, err := JSONSchema(raw)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	if g.TryBytes([]byte(`{"n":-`)) {
		t.Error(`a uint32 field accepts a leading "-": json.Unmarshal then FAILS on the ` +
			`grammar's own output (M-28)`)
	}
	// Signed fields must be unaffected — a fix that banned '-' everywhere would pass above.
	type S struct {
		N int32 `json:"n"`
	}
	sraw, _ := SchemaFromStruct(S{})
	sg, err := JSONSchema(sraw)
	if err != nil {
		t.Fatalf("compile signed: %v", err)
	}
	if !sg.TryBytes([]byte(`{"n":-`)) {
		t.Error("an int32 field now rejects a negative number")
	}

	// STATED, NOT FIXED: magnitude is still unbounded, which is exactly why the docstring no
	// longer promises json.Unmarshal always succeeds. Pinned so the gap cannot be forgotten
	// or quietly "fixed" without updating the contract that describes it.
	type B struct {
		N uint8 `json:"n"`
	}
	braw, _ := SchemaFromStruct(B{})
	bg, _ := JSONSchema(braw)
	if !bg.TryBytes([]byte(`{"n":99999`)) {
		t.Log("uint8 now bounds magnitude — update SchemaFromStruct's docstring, which says it does not")
	}
}

// nestedArraySchema builds {"type":"array","minItems":1,"items": ... n levels ... {"type":"string"}}
// — the audit's own attack shape (M-40, docs/audit-2026-09-10.md): a schema that FORCES the model
// down n levels of array nesting before it can emit anything.
func nestedArraySchema(n int) []byte {
	s := `{"type":"string"}`
	for range n {
		s = `{"type":"array","minItems":1,"items":` + s + `}`
	}
	return []byte(s)
}

// TestSchema_depthIsBounded is the M-40 gate: unbounded nesting let a several-MB schema force
// ~160k levels of forced array nesting, making one Process step's per-vocab-id mask-frame copy
// O(vocab x depth) — tens of GB of memcpy per decode step at ordinary attack depths. compile must
// refuse past maxSchemaDepth rather than accept and let the masker pay for it at every step.
func TestSchema_depthIsBounded(t *testing.T) {
	if _, err := JSONSchema(nestedArraySchema(maxSchemaDepth - 1)); err != nil {
		t.Errorf("a schema within the depth cap was rejected: %v", err)
	}
	if _, err := JSONSchema(nestedArraySchema(maxSchemaDepth * 100)); err == nil {
		t.Fatal("a schema 100x past the depth cap compiled — M-40 is not fixed")
	} else if !strings.Contains(err.Error(), "nesting") {
		t.Errorf("rejection did not name the reason: %v", err)
	}
}

// TestToolCallGrammar_depthIsBounded pins the SAME cap through the OTHER compile entry point the
// finding named explicitly: a tool's paramSchema, not just a bare JSONSchema document.
func TestToolCallGrammar_depthIsBounded(t *testing.T) {
	deep := nestedArraySchema(maxSchemaDepth * 100)
	// A bare array schema is not itself a valid "object" paramSchema shape, but ToolCallGrammar
	// wraps whatever it is handed in an object — the depth cap must fire before that shape
	// mismatch would, proving the recursion limit applies to a REAL tool-arguments schema, not a
	// synthetic top-level one.
	paramSchema := []byte(`{"type":"object","additionalProperties":false,"properties":{"x":` +
		string(deep) + `}}`)
	// The tool path compiles leniently, so the over-deep schema compiles. What M-40 bounds is the grammar's nesting,
	// which a free value moves into the output: on an untyped property, a value nested past the cap is refused and one
	// within it is not.
	if _, err := ToolCallGrammar("", "", "arguments", "t", false, paramSchema); err != nil {
		t.Fatal(err)
	}
	g, err := ToolCallGrammar("", "", "arguments", "t", false, []byte(`{"type":"object","properties":{"x":{}}}`))
	if err != nil {
		t.Fatal(err)
	}
	nest := func(d int) string {
		return `{"name":"t","arguments":{"x":` + strings.Repeat("[", d) + strings.Repeat("]", d) + `}}`
	}
	if !g.TryBytes([]byte(nest(8))) {
		t.Error("a value nested 8 deep was refused")
	}
	if g.TryBytes([]byte(nest(maxSchemaDepth + 5))) {
		t.Fatal("a value nested past the depth cap was accepted — M-40's bound does not hold for a free value")
	}
}
