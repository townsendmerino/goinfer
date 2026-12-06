package inkling2

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// bs is a backslash. The escapes below are built from it at run time so that no tool editing this file can decode them
// into the characters they stand for.
const bs = string(rune(92))

// TestPyJSON_writesStringsAsPython: an input's own escapes come out as the characters, as transformers' tojson
// (json.dumps with ensure_ascii=False) writes the value json.loads made of them, key order kept unless sorted.
func TestPyJSON_writesStringsAsPython(t *testing.T) {
	u := func(hex string) string { return bs + "u" + hex }
	for _, c := range []struct {
		raw  string
		sort bool
		want string
	}{
		{`"a` + u("003c") + `b` + u("003e") + `c` + u("0026") + `d"`, false, `"a<b>c&d"`},
		{`"caf` + u("00e9") + `"`, false, `"café"`},
		{`"line` + u("2028") + `sep"`, true, "\"line sep\""},
		{`"q` + bs + `"` + bs + bs + bs + `n` + bs + `t` + u("0001") + `"`, false, `"q` + bs + `"` + bs + bs + bs + `n` + bs + `t` + u("0001") + `"`},
		{`{"b": 1, "a": [1.50, true, null]}`, false, `{"b":1,"a":[1.50,true,null]}`},
		{`{"b": 1, "a": {"y": 2, "x": "` + u("003c") + `"}}`, true, `{"a":{"x":"<","y":2},"b":1}`},
		{`not json`, false, `not json`},
		{`1 2`, false, `1 2`},
	} {
		if got := pyJSON(json.RawMessage(c.raw), c.sort); got != c.want {
			t.Errorf("pyJSON(%s, sort=%v) = %s, want %s", c.raw, c.sort, got, c.want)
		}
	}
}

// TestCallJSON_unescapesClientArguments: a replayed call whose arguments a Go client encoded with its default HTML
// escaping renders the characters, as the template does.
func TestCallJSON_unescapesClientArguments(t *testing.T) {
	args, _ := json.Marshal(map[string]string{"q": "a<b"}) // encoding/json escapes '<'
	if !strings.Contains(string(args), bs+"u003c") {
		t.Fatalf("premise: json.Marshal no longer escapes '<': %s", args)
	}
	got := callJSON(chatcore.ToolCall{Name: "f<g", Arguments: args})
	if want := `{"name":"f<g","args":{"q":"a<b"}}`; got != want {
		t.Errorf("callJSON = %s, want %s", got, want)
	}
}
