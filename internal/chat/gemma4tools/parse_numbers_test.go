package gemma4tools

import (
	"encoding/json"
	"testing"
)

// TestBodyToJSON_numbers: a bare number that is a JSON literal keeps its text (an integer past 2^53 keeps its digits),
// other spellings ParseFloat reads become that number, and "inf"/"nan" stay strings instead of failing the marshal and
// taking every argument with them.
func TestBodyToJSON_numbers(t *testing.T) {
	for body, want := range map[string]string{
		"id:12345678901234567":              `{"id":12345678901234567}`,
		"x:-1.50e3":                         `{"x":-1.50e3}`,
		"n:7":                               `{"n":7}`,
		"n:007":                             `{"n":7}`,
		"n:+5":                              `{"n":5}`,
		"x:inf,y:NaN":                       `{"x":"inf","y":"NaN"}`,
		"a:[1,inf],o:{k:99999999999999999}": `{"a":[1,"inf"],"o":{"k":99999999999999999}}`,
	} {
		if got := string(BodyToJSON(body)); got != want {
			t.Errorf("BodyToJSON(%q) = %s, want %s", body, got, want)
		}
	}
}

// TestParseTools_infKeepsTheOtherArguments: a call whose body holds a bare inf still carries its other arguments.
func TestParseTools_infKeepsTheOtherArguments(t *testing.T) {
	calls, _ := ParseTools(`<|tool_call>call:f{q:<|"|>a<|"|>,x:inf}<tool_call|>`)
	if len(calls) != 1 {
		t.Fatalf("calls = %d, want 1", len(calls))
	}
	var m map[string]any
	if err := json.Unmarshal(calls[0].Arguments, &m); err != nil || m["q"] != "a" || m["x"] != "inf" {
		t.Errorf("arguments = %s (%v), want q \"a\" and x \"inf\"", calls[0].Arguments, err)
	}
}
