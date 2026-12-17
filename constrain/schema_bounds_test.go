package constrain

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

// TestSchema_integerBounds: each bound keyword holds an integer to its range, at the edges and through the prefixes a
// digit-at-a-time walk passes on the way.
func TestSchema_integerBounds(t *testing.T) {
	for _, tc := range []struct {
		schema  string
		ok, bad []string
	}{
		{`{"type":"integer","minimum":10,"maximum":20}`, []string{"10", "15", "20"}, []string{"9", "1", "21", "100", "-10", "0", "010"}},
		{`{"type":"integer","exclusiveMinimum":-3,"exclusiveMaximum":3}`, []string{"-2", "0", "-0", "2"}, []string{"-3", "3", "-", "-20"}},
		{`{"type":"integer","minimum":-1000,"maximum":-100}`, []string{"-100", "-555", "-1000"}, []string{"-99", "-1001", "100", "-0", "0"}},
		{`{"type":"integer","minimum":7.5}`, []string{"8", "123456789012345678901234"}, []string{"7", "-8"}},
		{`{"type":"integer","maximum":-3}`, []string{"-3", "-123456789012345678901234"}, []string{"-2", "0", "3"}},
		{`{"type":"integer","minimum":0,"maximum":0}`, []string{"0"}, []string{"1", "-1", "00", "-0"}},
		{`{"type":"integer","minimum":-9223372036854775,"maximum":1000000000000000000}`, []string{"1000000000000000000", "-9223372036854775"}, []string{"1000000000000000001", "-9223372036854776"}},
	} {
		g := mustSchema(t, []byte(tc.schema))
		for _, doc := range tc.ok {
			if !accepts(g, doc) {
				t.Errorf("%s: refused %s", tc.schema, doc)
			}
		}
		for _, doc := range tc.bad {
			if accepts(g, doc) {
				t.Errorf("%s: accepted %s", tc.schema, doc)
			}
		}
	}
	for _, bad := range []string{
		`{"type":"integer","minimum":5,"maximum":4}`,
		`{"type":"integer","exclusiveMinimum":4,"exclusiveMaximum":5}`,
		`{"type":"integer","maximum":1e19}`,
		`{"type":"number","maximum":5}`,
		`{"type":"number","minimum":1}`,
		`{"type":"integer","minimum":"3"}`,
	} {
		if _, err := JSONSchema([]byte(bad)); err == nil {
			t.Errorf("%s compiled; want an error", bad)
		}
	}
}

// TestGrammarFromStruct_narrowIntCannotOverflow: every integer a constrained walk writes into a narrow integer field
// decodes into it, and the walk reaches both ends of each field's range when the grammar is asked for them.
func TestGrammarFromStruct_narrowIntCannotOverflow(t *testing.T) {
	type narrow struct {
		I8  int8   `json:"i8"`
		I16 int16  `json:"i16"`
		I32 int32  `json:"i32"`
		U8  uint8  `json:"u8"`
		U16 uint16 `json:"u16"`
		U32 uint32 `json:"u32"`
	}
	g, err := GrammarFromStruct(narrow{})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 200 {
		g.Reset()
		out := genConstrained(t, g, int64(i)+1, 0)
		dec := json.NewDecoder(bytes.NewReader(out))
		dec.DisallowUnknownFields()
		var v narrow
		if err := dec.Decode(&v); err != nil {
			t.Fatalf("seed %d: %q does not decode: %v", i, out, err)
		}
	}
	edges := map[string][2]string{
		"i8": {"-128", "127"}, "i16": {"-32768", "32767"}, "i32": {"-2147483648", "2147483647"},
		"u8": {"0", "255"}, "u16": {"0", "65535"}, "u32": {"0", "4294967295"},
	}
	doc := func(field, val string) string {
		var parts []string
		for _, f := range []string{"i8", "i16", "i32", "u8", "u16", "u32"} {
			v := "0"
			if f == field {
				v = val
			}
			parts = append(parts, fmt.Sprintf("%q:%s", f, v))
		}
		return "{" + strings.Join(parts, ",") + "}"
	}
	for field, e := range edges {
		for _, v := range e {
			if !accepts(g, doc(field, v)) {
				t.Errorf("%s = %s refused", field, v)
			}
		}
		for _, v := range []string{"-" + strings.TrimPrefix(e[0], "-") + "0", e[1] + "0", "-1"} {
			if v == "-1" && e[0] != "0" {
				continue
			}
			if accepts(g, doc(field, v)) {
				t.Errorf("%s = %s accepted: it overflows the field", field, v)
			}
		}
	}
}
