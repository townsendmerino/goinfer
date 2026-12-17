package constrain

import (
	"strings"
	"testing"
	"time"
)

// TestSchema_stringRules: minLength and maxLength count runes, escapes decode before a pattern sees them, a pattern
// matches anywhere unless anchored, and a \u escape is refused in a held string.
func TestSchema_stringRules(t *testing.T) {
	for _, tc := range []struct {
		schema  string
		ok, bad []string
	}{
		{`{"type":"string","minLength":2,"maxLength":3}`,
			[]string{`"ab"`, `"abc"`, `"日本"`, `"a\n"`, `"é€😀"`},
			[]string{`""`, `"a"`, `"abcd"`, `"日本語x"`, `"\u0041b"`, "\"ab\x8a\"", "\"a\xc0\x80\"", "\"a\xed\xa0\x80\"", "\"a\xe6\""}},
		{`{"type":"string","pattern":"^[A-Z]{3}-[0-9]+$"}`,
			[]string{`"ABC-1"`, `"XYZ-0042"`},
			[]string{`"AB-1"`, `"ABC-"`, `"abc-1"`, `"ABC-1x"`, `" ABC-1"`}},
		{`{"type":"string","pattern":"cat"}`,
			[]string{`"cat"`, `"concatenate"`, `"a cat\tsat"`},
			[]string{`"ca"`, `"dog"`, `"c\u0061t"`}},
		{`{"type":"string","pattern":"^a\\\\b\"c\\/d$"}`, // the regex ^a\\b"c\/d$: a, backslash, b, quote, c, slash, d
			[]string{`"a\\b\"c\/d"`, `"a\\b\"c/d"`},
			[]string{`"ab\"c/d"`}},
		{`{"type":"string","pattern":"^\\d{2,4}$","minLength":3}`,
			[]string{`"123"`, `"1234"`},
			[]string{`"12"`, `"12345"`, `"1a3"`}},
		{`{"type":"string","pattern":"^(ab)*$","maxLength":5}`,
			[]string{`""`, `"ab"`, `"abab"`},
			[]string{`"a"`, `"ababab"`, `"aba"`}},
		{`{"type":"string","pattern":"^é+$"}`, []string{`"é"`, `"éé"`}, []string{`"e"`, `""`}},
		{`{"type":"string","pattern":"x*"}`, []string{`""`, `"anything"`}, nil},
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
	for _, bad := range []struct{ schema, want string }{
		{`{"type":"string","pattern":"(a)\\1"}`, "pattern"},
		{`{"type":"string","pattern":"(?=a)"}`, "pattern"},
		{`{"type":"string","pattern":"\\bword\\b"}`, "word boundaries"},
		{`{"type":"string","pattern":"^a{3}$","maxLength":2}`, "no string"},
		{`{"type":"string","minLength":3,"maxLength":2}`, "unsatisfiable"},
		{`{"type":"string","pattern":"^(a|b|c|d|e|f|g|h){1,9}[a-z]{900}$"}`, "DFA states"},
		{`{"type":"string","format":"date","maxLength":10}`, "format"},
		{`{"type":"string","pattern":5}`, "must be a string"},
	} {
		if _, err := JSONSchema([]byte(bad.schema)); err == nil || !strings.Contains(err.Error(), bad.want) {
			t.Errorf("%s: err %v, want one containing %q", bad.schema, err, bad.want)
		}
	}
}

// TestSchema_heldStringIsNotPlain: a held string never reports a plain-string state, so the masker's fast path,
// which takes any token without a quote, a backslash or a control byte, cannot bypass the rule.
func TestSchema_heldStringIsNotPlain(t *testing.T) {
	g := mustSchema(t, []byte(`{"type":"string","maxLength":2}`))
	g.Commit([]byte(`"`))
	if g.(*schemaGrammar).InPlainString() {
		t.Error("a string with maxLength reports a plain-string state")
	}
	if g.TryBytes([]byte(`abc`)) || !g.TryBytes([]byte(`ab"`)) {
		t.Error("maxLength 2 not held under TryBytes")
	}
}

// TestSchema_patternCompileIsBounded: a schema comes from a request body, so a pattern whose DFA would be large is
// refused quickly, not built slowly. The bound is loose; a pattern that blows past it takes seconds to minutes.
func TestSchema_patternCompileIsBounded(t *testing.T) {
	for _, p := range []string{`(\\p{L}|\\p{N}){20,200}`, `^.{0,1000}$`, `(?s).{0,1000}a`, `[a-q][^u-z]{13}x`, `^[a-z]{1000}$`} {
		start := time.Now()
		_, err := JSONSchema([]byte(`{"type":"string","pattern":"` + p + `","maxLength":1000}`))
		if d := time.Since(start); d > 2*time.Second {
			t.Errorf("%s: compile took %v (err %v)", p, d, err)
		}
	}
}
