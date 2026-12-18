package constrain

import (
	"math"
	"strings"
	"testing"
)

const bareKeyParams = `{"type":"object","properties":{
	"city":{"type":"string"},"days":{"type":"integer","minimum":0,"maximum":14},"unit":{"enum":["c","f<|","new\nline",3]},
	"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object"},
	"at":{"type":"object","properties":{"lat":{"type":"number"},"ok":{"type":["boolean","null"]}},"required":["lat"]},
	"code":{"type":"string","pattern":"^[a-z<]{2}$"}},"required":["city"]}`

func bareKeyCall(t testing.TB) Grammar {
	t.Helper()
	g, err := BareKeyToolCallsGrammar([]ToolSpec{{Name: "get", Parameters: []byte(bareKeyParams)}, {Name: "get_time"}}, `<|"|>`,
		func(name string) (string, string) { return "<|tool_call>call:" + name, "<tool_call|>" })
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// TestBareKeyToolCallsGrammar: the form Gemma 4 writes is held to the tool's name and schema, a string's content is taken
// as written (quotes, newlines, part of a marker), and nothing else the JSON grammar would allow gets in.
func TestBareKeyToolCallsGrammar(t *testing.T) {
	g := bareKeyCall(t)
	for body, want := range map[string]bool{
		`get{city:<|"|>Paris<|"|>}`:                                   true,
		`get{city:<|"|><|"|>}`:                                        true,
		`get{city:<|"|>a "b" \ {c:d},<| <<|"|>,days:14}`:              true,
		"get{city:<|\"|>two\nlines\t<|\"|>}":                          true,
		`get{city:<|"|>x<|"|>,tags:[<|"|>a<|"|>,<|"|>b<|"|>]}`:        true,
		`get{city:<|"|>x<|"|>,tags:[]}`:                               true,
		`get{city:<|"|>x<|"|>,at:{lat:-1.5,ok:null}}`:                 true,
		`get{city:<|"|>x<|"|>,opts:{a b:[1,{c:<|"|>y<|"|>}],n:true}}`: true,
		`get{unit:<|"|>f<|<|"|>,city:<|"|>x<|"|>}`:                    true,
		"get{unit:<|\"|>new\nline<|\"|>,city:<|\"|>x<|\"|>}":          true,
		`get{unit:3,city:<|"|>x<|"|>}`:                                true,
		`get{city:<|"|>x<|"|>,code:<|"|>a<<|"|>}`:                     true,
		`get_time{}`:                               true,
		`get{}`:                                    false, // required
		`get{city:Paris}`:                          false,
		`get{city:"Paris"}`:                        false,
		`get{"city":<|"|>x<|"|>}`:                  false,
		`get{city: <|"|>x<|"|>}`:                   false,
		`get{city:<|"|>x<|"|>,days:15}`:            false,
		`get{city:<|"|>x<|"|>,days:<|"|>3<|"|>}`:   false,
		`get{city:<|"|>x<|"|>,unit:<|"|>k<|"|>}`:   false,
		`get{city:<|"|>x<|"|>,town:<|"|>y<|"|>}`:   false,
		`get{city:<|"|>x<|"|>,city:<|"|>y<|"|>}`:   false,
		`get{city:<|"|>x<|"|>,}`:                   false,
		`get{city:<|"|>x<|"|>,code:<|"|>abc<|"|>}`: false,
		`get{city:<|"|>x`:                          false,
		`get_time{x:1}`:                            false,
		`rm{}`:                                     false,
	} {
		if got := accepts(g, "<|tool_call>call:"+body+"<tool_call|>"); got != want {
			t.Errorf("%q: accepted %v, want %v", body, got, want)
		}
	}
}

func TestBareKeyToolCallsGrammar_refusesWhatItCannotWrite(t *testing.T) {
	wrap := func(n string) (string, string) { return n, "" }
	for _, params := range []string{
		`{"type":"object","properties":{"a:b":{"type":"string"}}}`,
		`{"type":"object","properties":{"a ":{"type":"string"}}}`,
		`{"type":"object","properties":{"x":{"type":"array","items":{"type":"object","properties":{"p,q":{"type":"string"}}}}}}`,
		`{"type":"object","properties":{"x":{"enum":["a<|\"|>b"]}}}`,
	} {
		if _, err := BareKeyToolCallsGrammar([]ToolSpec{{Name: "f", Parameters: []byte(params)}}, `<|"|>`, wrap); err == nil {
			t.Errorf("%s compiled", params)
		}
	}
	for _, marker := range []string{"", "<>", `""`} {
		if _, err := BareKeyToolCallsGrammar([]ToolSpec{{Name: "f"}}, marker, wrap); err == nil {
			t.Errorf("marker %q accepted", marker)
		}
	}
	if _, err := BareKeyToolCallsGrammar(nil, `<|"|>`, wrap); err == nil {
		t.Error("no tools: no error")
	}
}

// TestBareKeyGrammar_maskIsExactAndNeverStuck: at every byte of a set of calls, the masker's two shortcuts (the first-byte
// table and the plain-string bitmap) agree with the full walk for every id, and at least one byte or the end is legal,
// with the bytes that may begin a closing marker included.
func TestBareKeyGrammar_maskIsExactAndNeverStuck(t *testing.T) {
	vocab := append(buildAdversarialVocab(), []byte(`<|"|>`), []byte(`<`), []byte(`<|`), []byte(`|>`), []byte(`"|>,`),
		[]byte(`<tool_call|>`), []byte(`}`), []byte("city"), []byte(`<<|"|>`), []byte("days:1"))
	engaged := false
	for _, doc := range []string{
		`<|tool_call>call:get{city:<|"|>a <| "q" <<|"|>,unit:<|"|>f<|<|"|>,code:<|"|><<<|"|>,opts:{k:[1,<|"|>z<|"|>]},days:1}<tool_call|>`,
		`<|tool_call>call:get_time{}<tool_call|>`,
	} {
		g := bareKeyCall(t)
		fast, slow := NewMasker(g.Clone(), vocab, []int{0}), NewMasker(g.Clone(), vocab, []int{0})
		slow.plainOK, slow.walkAll = newBitset(len(vocab)), true
		for i := 0; ; i++ {
			lf, ls := make([]float32, len(vocab)), make([]float32, len(vocab))
			fast.MaskAt(g, lf)
			slow.MaskAt(g, ls)
			engaged = engaged || inPlainString(g)
			for id := range vocab {
				if f, s := math.IsInf(float64(lf[id]), -1), math.IsInf(float64(ls[id]), -1); f != s {
					t.Fatalf("after %q: id %d (%q) masked %v, full walk %v", doc[:i], id, vocab[id], f, s)
				}
			}
			legal := g.CanEnd()
			for b := 0; b < 256 && !legal; b++ {
				legal = g.TryBytes([]byte{byte(b)})
			}
			if !legal {
				t.Fatalf("after %q nothing is legal", doc[:i])
			}
			if i == len(doc) {
				break
			}
			if !g.TryBytes([]byte{doc[i]}) {
				t.Fatalf("%q refused after %q", doc[i], doc[:i])
			}
			g.Commit([]byte{doc[i]})
		}
		if !g.CanEnd() {
			t.Errorf("%q is not complete", doc)
		}
	}
	if !engaged {
		t.Error("InPlainString never engaged")
	}
}

// TestBareKeyGrammar_heldMarkerIsNeverADeadEnd: where a held '<' cannot be content, only the closing marker follows, and
// where neither reading is open the '<' itself is refused.
func TestBareKeyGrammar_heldMarkerIsNeverADeadEnd(t *testing.T) {
	g := bareKeyCall(t)
	legalAfter := func(s string) string {
		g.Reset()
		g.Commit([]byte("<|tool_call>call:get{unit:" + s))
		var out strings.Builder
		for b := 0x20; b < 0x7f; b++ {
			if g.TryBytes([]byte{byte(b)}) {
				out.WriteByte(byte(b))
			}
		}
		return out.String()
	}
	for after, want := range map[string]string{
		`<|"|>`:     "cfn",
		`<|"|>c`:    "<",
		`<|"|>c<`:   "|",
		`<|"|>n`:    "e", // '<' can neither close "n" nor extend it
		`<|"|>f<|`:  "<",
		`<|"|>f<|<`: "|",
	} {
		if got := legalAfter(after); got != want {
			t.Errorf("after %s: legal %q, want %q", after, got, want)
		}
	}
	legalAfter(`<|"|>c<`)
	c := g.Clone()
	c.Commit([]byte(`|"|>`))
	if !g.TryBytes([]byte(`|"|>,`)) || !c.TryBytes([]byte(",")) {
		t.Error("a clone shares state with its original")
	}
}
