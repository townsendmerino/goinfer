package constrain

import (
	"encoding/json"
	"log/slog"
	"math/big"
	"net/netip"
	"reflect"
	"strings"
	"testing"
	"time"
)

// acceptsDocument reports whether g accepts doc as a complete document.
func acceptsDocument(g Grammar, doc string) bool {
	g.Reset()
	if !g.TryBytes([]byte(doc)) {
		return false
	}
	g.Commit([]byte(doc))
	return g.CanEnd()
}

type quotedFields struct {
	N int     `json:"n,string"`
	F float64 `json:"f,string"`
	B bool    `json:"b,string"`
	P *int    `json:"p,string,omitempty"`
}

type unexportedBase struct {
	X int `json:"x"`
}

type pointerToUnexportedEmbed struct {
	*unexportedBase
	Y int `json:"y"`
}

type textInt int

func (t *textInt) UnmarshalText(b []byte) error { *t = textInt(len(b)); return nil }

type textFields struct {
	T  textInt    `json:"t"`
	A  netip.Addr `json:"a"`
	At time.Time  `json:"at"`
}

// TestGrammarFromStruct_acceptedDocumentsDecode: every document the struct's grammar accepts decodes into the struct,
// and the documents encoding/json reads for these fields are accepted.
func TestGrammarFromStruct_acceptedDocumentsDecode(t *testing.T) {
	for _, c := range []struct {
		v        any
		accept   []string
		rejected []string
	}{
		{quotedFields{}, []string{`{"n":"5","f":"1.5","b":"true"}`, `{"n":"5","f":"1.5","b":"false","p":"7"}`},
			[]string{`{"n":5,"f":"1.5","b":"true"}`, `{"n":"5","f":"1.5","b":true}`, `{"n":"5","f":"1.5","b":"yes"}`}},
		{pointerToUnexportedEmbed{}, []string{`{"y":2}`}, []string{`{"x":1,"y":2}`}},
		{textFields{}, []string{`{"t":"abc","a":"10.0.0.1","at":"2024-01-02T03:04:05Z"}`}, []string{`{"t":3,"a":"10.0.0.1","at":"2024-01-02T03:04:05Z"}`}},
	} {
		g, err := GrammarFromStruct(c.v)
		if err != nil {
			t.Fatalf("%T: %v", c.v, err)
		}
		for _, doc := range c.accept {
			if !acceptsDocument(g, doc) {
				t.Errorf("%T: grammar refuses %s", c.v, doc)
				continue
			}
			if err := json.Unmarshal([]byte(doc), reflect.New(reflect.TypeOf(c.v)).Interface()); err != nil {
				t.Errorf("%T: grammar accepts %s, which json.Unmarshal refuses: %v", c.v, doc, err)
			}
		}
		for _, doc := range c.rejected {
			if acceptsDocument(g, doc) {
				t.Errorf("%T: grammar accepts %s", c.v, doc)
			}
		}
		if _, err := TemplateFromStruct(c.v); err != nil {
			t.Errorf("%T: TemplateFromStruct: %v", c.v, err)
		}
	}
}

// TestSchemaFromStruct_refusesWhatItCannotDescribe: a type with its own UnmarshalJSON, of any kind, and a string field
// tagged ,string are refused; time.Time and json.RawMessage keep their string mapping.
func TestSchemaFromStruct_refusesWhatItCannotDescribe(t *testing.T) {
	for _, v := range []any{
		struct {
			L slog.Level `json:"l"`
		}{},
		struct {
			N *big.Int `json:"n"`
		}{},
		struct {
			S string `json:"s,string"`
		}{},
	} {
		if _, err := SchemaFromStruct(v); err == nil {
			t.Errorf("%T: compiled, want an error", v)
		}
		if _, err := TemplateFromStruct(v); err == nil {
			t.Errorf("%T: TemplateFromStruct compiled, want an error", v)
		}
	}
	s, err := SchemaFromStruct(struct {
		At  time.Time       `json:"at"`
		Raw json.RawMessage `json:"raw"`
	}{})
	if err != nil || strings.Count(string(s), `"type":"string"`) != 2 {
		t.Errorf("time.Time and json.RawMessage: %s, %v; want two string properties", s, err)
	}
}

// TestTemplateFromStruct_quotedAndTextFieldsAreStrings: the template shows the same JSON kinds the grammar enforces.
func TestTemplateFromStruct_quotedAndTextFieldsAreStrings(t *testing.T) {
	got, err := TemplateFromStruct(struct {
		quotedFields
		T textInt `json:"t"`
		pointerToUnexportedEmbed
	}{})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"n": ""`, `"b": ""`, `"t": ""`, `"y": 0`} {
		if !strings.Contains(got, want) {
			t.Errorf("template lacks %s:\n%s", want, got)
		}
	}
	if strings.Contains(got, `"x"`) {
		t.Errorf("template names a field of a pointer to an unexported embed:\n%s", got)
	}
}
