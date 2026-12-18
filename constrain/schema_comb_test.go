package constrain

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// combCase is a schema with allOf, not or a decimal bound, and documents its grammar accepts and refuses. wide marks a
// bad document the schema itself allows: the grammar writes the value another way.
type combCase struct {
	name, schema string
	ok, bad      []string
	wide         []string
}

const combBase = `"$defs":{"Base":{"type":"object","properties":{"id":{"type":"integer","minimum":1}},"required":["id"]},
	"Named":{"type":"object","properties":{"name":{"type":"string","minLength":1}}}}`

var combCases = []combCase{
	{name: "one reference with a description", schema: `{` + combBase + `,"description":"d","allOf":[{"$ref":"#/$defs/Base"}]}`,
		ok: []string{`{"id":1}`}, bad: []string{`{}`, `{"id":0}`}, wide: []string{`{"id":1,"x":2}`}},
	{name: "inheritance", schema: `{` + combBase + `,"allOf":[{"$ref":"#/$defs/Base"},{"$ref":"#/$defs/Named"},
		{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["name"]}]}`,
		ok:  []string{`{"id":1,"name":"a"}`, `{"id":7,"name":"a","ok":true}`},
		bad: []string{`{"id":1}`, `{"name":"a"}`, `{"id":1,"name":""}`}},
	{name: "assertions beside the allOf", schema: `{` + combBase + `,"type":"object","properties":{"k":{"const":"x"}},"required":["k"],
		"allOf":[{"$ref":"#/$defs/Base"}]}`,
		ok: []string{`{"id":1,"k":"x"}`}, bad: []string{`{"id":1}`, `{"k":"x"}`}},
	{name: "one property in two branches", schema: `{"allOf":[
		{"type":"object","properties":{"n":{"type":"number","minimum":1.5},"o":{"type":"object","properties":{"a":{"type":"null"}}}}},
		{"type":"object","properties":{"n":{"type":"integer","maximum":4},"o":{"type":"object","properties":{"b":{"type":"null"}},"required":["b"]}}}]}`,
		ok:  []string{`{"n":2}`, `{"n":4,"o":{"a":null,"b":null}}`, `{}`},
		bad: []string{`{"n":1}`, `{"n":5}`, `{"o":{"a":null}}`}},
	{name: "closed branches with the same properties", schema: `{"allOf":[
		{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false},
		{"type":"object","properties":{"a":{"type":"integer","minimum":3}},"required":["a"],"additionalProperties":false}]}`,
		ok: []string{`{"a":3}`}, bad: []string{`{}`, `{"a":2}`, `{"a":3,"b":1}`}},
	{name: "a nested allOf", schema: `{"allOf":[{"allOf":[{"type":"integer","minimum":2},{"minimum":3}]},{"type":"integer","maximum":4}]}`,
		ok: []string{`3`, `4`}, bad: []string{`2`, `5`}},
	{name: "string assertions", schema: `{"allOf":[{"type":"string","minLength":2},{"maxLength":4,"minLength":1},{"pattern":"^[a-c]+$"}]}`,
		ok: []string{`"ab"`, `"abca"`}, bad: []string{`"a"`, `"abcab"`, `"xy"`, `3`}},
	{name: "array bounds and items", schema: `{"allOf":[{"type":"array","items":{"type":"integer","minimum":0},"minItems":1},
		{"type":"array","items":{"type":"integer","maximum":9},"maxItems":2}]}`,
		ok: []string{`[0]`, `[9,1]`}, bad: []string{`[]`, `[1,2,3]`, `[10]`, `[-1]`}},
	{name: "types", schema: `{"allOf":[{"type":["integer","string","null"]},{"type":["number","null"]}]}`,
		ok: []string{`1`, `null`}, bad: []string{`"a"`, `1.5`}},
	{name: "an enum and the type it is held to", schema: `{"allOf":[{"enum":["red","green",3,null,12]},{"type":["string","integer"]},{"maxLength":3,"maximum":5}]}`,
		ok: []string{`"red"`, `3`}, bad: []string{`"green"`, `null`, `12`}},
	{name: "two enums", schema: `{"allOf":[{"enum":[1,2,"a"]},{"enum":[2,"a","b"]}]}`,
		ok: []string{`2`, `"a"`}, bad: []string{`1`, `"b"`}},
	{name: "not a literal of an enum", schema: `{"enum":["a","b","c"],"not":{"enum":["b","z"]}}`,
		ok: []string{`"a"`, `"c"`}, bad: []string{`"b"`, `"z"`}},
	{name: "not a type", schema: `{"type":["string","integer","null"],"not":{"type":["null","number"]}}`,
		ok: []string{`"x"`}, bad: []string{`null`, `1`}},
	{name: "not null and not empty", schema: `{"type":["string","null"],"not":{"enum":[null,"",7]}}`,
		ok: []string{`"x"`}, bad: []string{`null`, `""`}},
	{name: "not true", schema: `{"type":"boolean","not":{"const":true}}`, ok: []string{`false`}, bad: []string{`true`}},
	{name: "not in a branch", schema: `{"allOf":[{"enum":["a","b"]},{"not":{"const":"a"}}]}`, ok: []string{`"b"`}, bad: []string{`"a"`}},
	{name: "a decimal range", schema: `{"type":"number","minimum":0,"maximum":1}`,
		ok: []string{`0`, `1`, `0.5`, `1.0`, `0.00000000000001`, `0.99999999999999`}, bad: []string{`1.1`, `1.00000000000001`, `-0.5`, `2`, `10`},
		wide: []string{`5e-1`, `0.000000000000001`, `-0`}},
	{name: "exclusive decimals", schema: `{"type":"number","exclusiveMinimum":0,"exclusiveMaximum":0.5}`,
		ok: []string{`0.1`, `0.49999999999999`, `0.00000000000001`}, bad: []string{`0`, `0.0`, `0.5`, `0.50`, `1`}},
	{name: "a range below zero", schema: `{"type":"number","minimum":-12.5,"exclusiveMaximum":-0.25}`,
		ok: []string{`-12.5`, `-0.26`, `-3`, `-12.49`, `-1`}, bad: []string{`-12.51`, `-13`, `-0.25`, `-0.2`, `0`, `3`, `-100`}},
	{name: "a range across zero", schema: `{"type":"number","minimum":-1.5,"maximum":20}`,
		ok: []string{`-1.5`, `-0.1`, `0`, `-0`, `20`, `20.0`, `19.99`}, bad: []string{`-1.6`, `-2`, `20.01`, `21`, `200`}},
	{name: "an open range above", schema: `{"type":"number","exclusiveMinimum":99.5}`,
		ok: []string{`99.6`, `100`, `123456789012345678901234567890`, `1000.25`}, bad: []string{`99.5`, `99`, `9`, `-100`}},
	{name: "an open range below", schema: `{"type":"number","maximum":-0.1}`,
		ok: []string{`-0.1`, `-7`, `-123456789012345678901234567890.5`}, bad: []string{`-0`, `0`, `-0.09`, `1`}},
	{name: "a single decimal", schema: `{"type":"number","minimum":2.5,"maximum":2.5}`,
		ok: []string{`2.5`, `2.50`}, bad: []string{`2`, `2.4`, `2.51`}, wide: []string{`25e-1`}},
	{name: "both lower bounds", schema: `{"type":"number","minimum":3,"exclusiveMinimum":3,"maximum":3.1}`,
		ok: []string{`3.1`, `3.05`}, bad: []string{`3`, `3.0`, `3.2`}},
	{name: "minimum 0 beside a maximum in a list", schema: `{"type":["number","null"],"minimum":0,"maximum":5}`,
		ok: []string{`null`, `5`, `4.5`}, bad: []string{`6`, `5.1`}},
}

func decodeNumber(t *testing.T, doc string) (v any) {
	t.Helper()
	dec := json.NewDecoder(strings.NewReader(doc))
	dec.UseNumber()
	if err := dec.Decode(&v); err != nil {
		t.Fatalf("%s: %v", doc, err)
	}
	return v
}

// TestSchema_combined: each grammar accepts and refuses the documents listed, and the independent validator agrees on
// every one of them.
func TestSchema_combined(t *testing.T) {
	for _, tc := range combCases {
		t.Run(tc.name, func(t *testing.T) {
			g := mustSchema(t, []byte(tc.schema))
			schema := decodeNumber(t, tc.schema).(map[string]any)
			for _, doc := range tc.ok {
				if !accepts(g, doc) {
					t.Errorf("refused %s", doc)
				}
				if err := conforms(schema, decodeNumber(t, doc)); err != nil {
					t.Errorf("the validator refuses %s: %v", doc, err)
				}
			}
			for _, doc := range tc.bad {
				if accepts(g, doc) {
					t.Errorf("accepted %s", doc)
				}
				if conforms(schema, decodeNumber(t, doc)) == nil {
					t.Errorf("the validator allows %s", doc)
				}
			}
			for _, doc := range tc.wide {
				if accepts(g, doc) {
					t.Errorf("accepted %s", doc)
				}
			}
		})
	}
}

// TestSchema_combinedWalksValidate: whatever a constrained walk writes under these schemas, and under a recursive one,
// parses and validates.
func TestSchema_combinedWalksValidate(t *testing.T) {
	t.Parallel()
	cases := append(combCases[:len(combCases):len(combCases)], combCase{name: "recursive", schema: combRecursive})
	for _, tc := range cases {
		schema := decodeNumber(t, tc.schema).(map[string]any)
		g := mustSchema(t, []byte(tc.schema))
		for seed := range 200 {
			g.Reset()
			out := genConstrained(t, g, int64(seed)+1, 0)
			if err := conforms(schema, decodeNumber(t, string(out))); err != nil {
				t.Fatalf("%s, seed %d: %s does not conform: %v", tc.name, seed, out, err)
			}
		}
	}
}

// combRecursive is a definition that extends a base and refers to itself through the extension.
const combRecursive = `{"$defs":{"Base":{"type":"object","properties":{"v":{"type":"integer","minimum":0,"maximum":9}},"required":["v"]},
	"Node":{"allOf":[{"$ref":"#/$defs/Base"},{"type":"object","properties":{"next":{"$ref":"#/$defs/Node"}}}]}},"$ref":"#/$defs/Node"}`

// TestSchema_combinedRecursion: a recursive allOf is followed to the nesting limit, also when the recursion runs through
// a property two branches declare; one with no nesting in it is an error.
func TestSchema_combinedRecursion(t *testing.T) {
	both := `{"$defs":{"A":{"type":"object","properties":{"v":{"type":"null"},"next":{"$ref":"#/$defs/A"}}},
		"B":{"type":"object","properties":{"w":{"type":"null"},"next":{"$ref":"#/$defs/B"}},"required":["w"]}},
		"allOf":[{"$ref":"#/$defs/A"},{"$ref":"#/$defs/B"}]}`
	for _, tc := range []struct{ schema, open string }{{combRecursive, `{"v":1`}, {both, `{"w":null`}} {
		g := mustSchema(t, []byte(tc.schema))
		nest := func(n int) string {
			return strings.Repeat(tc.open+`,"next":`, n) + tc.open + strings.Repeat("}", n+1)
		}
		if !accepts(g, nest(0)) || !accepts(g, nest(40)) {
			t.Errorf("%s: a document inside the nesting limit was refused", tc.schema)
		}
		if accepts(g, nest(maxSchemaDepth+1)) {
			t.Errorf("%s: a document past the nesting limit was accepted", tc.schema)
		}
		if accepts(g, `{"next":`+nest(0)+`}`) {
			t.Errorf("%s: a required property was left out", tc.schema)
		}
	}
	for _, s := range []string{
		`{"allOf":[{"$ref":"#"}]}`,
		`{"allOf":[{"$ref":"#"},{"$ref":"#"},{"type":"string"}]}`,
		`{"allOf":[{"anyOf":[{"$ref":"#"},{"type":"null"}]}]}`,
	} {
		if _, err := JSONSchema([]byte(s)); err == nil {
			t.Errorf("%s compiled; want an error", s)
		}
	}
}

// TestSchema_combinedErrors: a combination no value fits, or one the grammar cannot hold exactly, is an error that says
// which.
func TestSchema_combinedErrors(t *testing.T) {
	for _, tc := range []struct{ schema, want string }{
		{`{"allOf":[{"type":"string"},{"type":"integer"}]}`, "share no type"},
		{`{"allOf":[{"type":"integer","minimum":5},{"maximum":4}]}`, "admit no value"},
		{`{"allOf":[{"type":"string","minLength":5},{"maxLength":4}]}`, "unsatisfiable"},
		{`{"allOf":[{"const":"a"},{"const":"b"}]}`, "no enum or const value fits"},
		{`{"allOf":[{"enum":["a"]},{"type":"integer"}]}`, "no enum or const value fits"},
		{`{"allOf":[{"type":"string","pattern":"a"},{"pattern":"b"}]}`, "two values"},
		{`{"allOf":[{"type":"string","format":"date"},{"format":"uuid"}]}`, "two values"},
		{`{"allOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"a":{"type":"integer"}}}]}`, "share no type"},
		{`{"allOf":[{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":false},{"type":"object","properties":{"b":{"type":"string"}}}]}`, `property "b"`},
		{`{"allOf":[{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true}]}`, "additionalProperties:false"},
		{`{"allOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"required":["b"]}]}`, `"b"`},
		{`{"allOf":[{"type":"string"},{"anyOf":[{"type":"string"},{"type":"null"}]}]}`, "anyOf beside other assertions"},
		{`{"allOf":[{"type":"integer","multipleOf":2}]}`, "multipleOf"},
		{`{"allOf":[]}`, "non-empty"},
		{`{"allOf":[true]}`, "branch 0 is not a schema"},
		{`{"type":"object","properties":{"a":{"type":"null"}},"not":{"required":["a"]}}`, `"required" inside not`},
		{`{"type":"string","not":{"pattern":"a"}}`, `"pattern" inside not`},
		{`{"type":"string","not":{"const":"a"}}`, "cannot write around"},
		{`{"type":"string","not":{"type":"string"}}`, "every type"},
		{`{"type":"number","not":{"type":"integer"}}`, "not an integer"},
		{`{"enum":["a"],"not":{"const":"a"}}`, "no enum or const value fits"},
		{`{"type":"string","not":{}}`, "needs a type"},
		{`{"type":"string","not":true}`, "not is not a schema"},
		{`{"type":"number","minimum":2,"maximum":1}`, "admit no value"},
		{`{"type":"number","exclusiveMinimum":1,"maximum":1}`, "admit no value"},
		{`{"type":"number","maximum":1e15}`, "15 digits"},
		{`{"type":"number","minimum":0.0000000000000001}`, "15 digits"},
		{`{"type":"number","minimum":0.001,"maximum":100000000000}`, ""},
		{`{"type":"number","minimum":0.0001,"maximum":100000000000}`, "15 digits"},
		{`{"type":"number","maximum":"5"}`, "must be a number"},
		{`{"type":"number","maximum":1e999999999}`, "within the grammar's range"},
	} {
		_, err := JSONSchema([]byte(tc.schema))
		switch {
		case tc.want == "" && err != nil:
			t.Errorf("%s: %v", tc.schema, err)
		case tc.want != "" && err == nil:
			t.Errorf("%s compiled; want an error with %q", tc.schema, tc.want)
		case tc.want != "" && !strings.Contains(err.Error(), tc.want):
			t.Errorf("%s: error %q does not say %q", tc.schema, err, tc.want)
		}
	}
}

// TestSchema_combinedComparesNumbersByValue: 2 and 2.0 are one literal, written as the first list has it.
func TestSchema_combinedComparesNumbersByValue(t *testing.T) {
	g := mustSchema(t, []byte(`{"allOf":[{"enum":[1,2]},{"enum":[2.0,3]},{"not":{"const":10e-1}}]}`))
	if !accepts(g, `2`) || accepts(g, `1`) || accepts(g, `3`) {
		t.Error("want the grammar of 2 alone")
	}
}

// TestTemplateFromSchema_allOf: the template of an allOf shows every branch's properties, in branch order, and a
// recursive one ends.
func TestTemplateFromSchema_allOf(t *testing.T) {
	for _, tc := range []struct{ schema, want string }{
		{`{"$defs":{"B":{"type":"object","properties":{"z":{"type":"integer"},"o":{"type":"object","properties":{"a":{"type":"string"}}}}}},
			"allOf":[{"$ref":"#/$defs/B"},{"type":"object","properties":{"c":{"type":"boolean"},"o":{"type":"object","properties":{"b":{"type":"null"}}}}}]}`,
			`{"z":0,"o":{"a":"","b":null},"c":false}`},
		{`{"allOf":[{"type":"integer"},{"minimum":3}]}`, `0`},
		{combRecursive, `{"v":0,"next":{}}`},
	} {
		got, err := TemplateFromSchema([]byte(tc.schema))
		if err != nil {
			t.Errorf("%s: %v", tc.schema, err)
			continue
		}
		var b bytes.Buffer
		if err := json.Compact(&b, []byte(got)); err != nil || b.String() != tc.want {
			t.Errorf("%s: template %s (%v), want %s", tc.schema, b.String(), err, tc.want)
		}
	}
	if _, err := TemplateFromSchema([]byte(`{"allOf":[{"$ref":"#"},{"$ref":"#"}]}`)); err == nil {
		t.Error("an allOf that is only itself has a template; want an error")
	}
}
