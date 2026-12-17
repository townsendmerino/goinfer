package constrain

import (
	"fmt"
	"strings"
	"testing"
)

// TestSchema_enumOver64: an enum of 1,024 entries, listed out of order, with literals that are prefixes of others and
// a repeat, accepts each literal and only those; 1,025 is refused.
func TestSchema_enumOver64(t *testing.T) {
	var lits []string
	for i := 1021; i >= 0; i-- {
		lits = append(lits, fmt.Sprintf(`"v%d"`, i))
	}
	lits[5] = `"v1"` // a repeat (v1016 is dropped from the list)
	g := mustSchema(t, []byte(`{"enum":[`+strings.Join(lits, ",")+`,1,12]}`))
	checkDocs(t, g, []docCase{
		{`"v1"`, true, "a literal that prefixes others"},
		{`"v10"`, true, "a literal between its prefix and its extensions"},
		{`"v1021"`, true, "the first listed"},
		{`"v0"`, true, "the last listed"},
		{`"v1016"`, false, "the literal the repeat replaced"},
		{`"v1022"`, false, "past the list"},
		{`"v"`, false, "a prefix of every literal"},
		{`1`, true, "a number literal that prefixes another"},
		{`12`, true, "its extension"},
		{`123`, false, "past it"},
	})
	over := strings.Repeat(`"x",`, 1024) + `"y"`
	if _, err := JSONSchema([]byte(`{"enum":[` + over + `]}`)); err == nil || !strings.Contains(err.Error(), "1024") {
		t.Errorf("an enum of 1,025 entries: err %v, want one naming 1024", err)
	}
}

// wideObjectSchema is an object of n properties p000..p{n-1}, integers, with the ones in required required.
func wideObjectSchema(n int, required ...int) string {
	var props, req []string
	for i := range n {
		props = append(props, fmt.Sprintf(`"p%03d":{"type":"integer"}`, i))
	}
	for _, i := range required {
		req = append(req, fmt.Sprintf(`"p%03d"`, i))
	}
	return `{"type":"object","properties":{` + strings.Join(props, ",") + `},"required":[` + strings.Join(req, ",") +
		`],"additionalProperties":false}`
}

// TestSchema_objectOver64: an object of 256 properties enforces a required property past the 64th and refuses a
// repeated key past it, nested inside another such object and under TryBytes' snapshot and restore; 257 is refused.
func TestSchema_objectOver64(t *testing.T) {
	g := mustSchema(t, []byte(wideObjectSchema(256, 3, 200)))
	checkDocs(t, g, []docCase{
		{`{"p003":1,"p200":2}`, true, "both required"},
		{`{"p200":2,"p255":0,"p003":1}`, true, "any order, an optional past 64"},
		{`{"p003":1}`, false, "required p200 missing"},
		{`{"p003":1,"p200":2,"p200":3}`, false, "a repeated key past 64"},
		{`{"p003":1,"p200":2,"p256":3}`, false, "an undeclared key"},
	})
	outer := `{"type":"object","properties":{"a":` + wideObjectSchema(100, 99) + `,"b":` + wideObjectSchema(70, 69) +
		`,"c":{"type":"array","items":` + wideObjectSchema(65, 64) + `}},"required":["a","b"],"additionalProperties":false}`
	g = mustSchema(t, []byte(outer))
	checkDocs(t, g, []docCase{
		{`{"a":{"p099":1},"b":{"p069":2},"c":[{"p064":1},{"p064":2,"p000":0}]}`, true, "nested wide objects"},
		{`{"a":{"p099":1},"b":{"p000":2}}`, false, "the second object's required key, which the first does not share"},
		{`{"a":{"p099":1},"b":{"p069":2},"c":[{"p064":1},{"p000":0}]}`, false, "the array's second item misses p064"},
	})
	// TryBytes restores the side masks with the stack: a refused trial leaves the committed state as it was.
	g.Reset()
	g.Commit([]byte(`{"a":{"p099":1,`))
	if !g.TryBytes([]byte(`"p000":1}`)) || g.TryBytes([]byte(`"p099"`)) || !g.TryBytes([]byte(`"p001":1}`)) {
		t.Error("TryBytes inside a wide object: a trial changed the committed masks")
	}
	c := g.Clone()
	g.Commit([]byte(`"p000":1}`))
	if !c.TryBytes([]byte(`"p000":1}`)) {
		t.Error("a Clone shares its wide masks with the grammar it was cloned from")
	}
	if _, err := JSONSchema([]byte(wideObjectSchema(257))); err == nil || !strings.Contains(err.Error(), "256") {
		t.Errorf("an object of 257 properties: err %v, want one naming 256", err)
	}
}
