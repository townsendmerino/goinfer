package constrain

import "testing"

// TestEnum_lineSeparatorsKeepTheirRawSpelling: an enum or const string holding U+2028 or U+2029 accepts the characters'
// raw UTF-8, not only the escapes encoding/json writes for them, and a literal backslash followed by the text u2028
// keeps its escaped backslash.
func TestEnum_lineSeparatorsKeepTheirRawSpelling(t *testing.T) {
	bs := string(rune(92)) // built at run time so no tool editing this file decodes the escapes
	for _, c := range []struct{ schema, doc string }{
		{"{\"enum\":[\"a b\",\"c \"]}", "\"a b\""},
		{"{\"enum\":[\"a b\",\"c \"]}", "\"c \""},
		{"{\"const\":\"x" + bs + "u2028y\"}", "\"x y\""},
		{"{\"const\":\"" + bs + bs + "u2028\"}", "\"" + bs + bs + "u2028\""},
	} {
		g, err := JSONSchema([]byte(c.schema))
		if err != nil {
			t.Fatalf("%s: %v", c.schema, err)
		}
		g.Reset()
		if !g.TryBytes([]byte(c.doc)) {
			t.Errorf("schema %q does not accept %q", c.schema, c.doc)
			continue
		}
		g.Commit([]byte(c.doc))
		if !g.CanEnd() {
			t.Errorf("schema %q: %q is not complete", c.schema, c.doc)
		}
	}
}
