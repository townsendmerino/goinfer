package gemma4tools

import (
	"encoding/json"
	"testing"
)

// TestArgs_numbersPrintAsPython: replayed call arguments print numbers as the template's `{{ argument }}` prints what
// json.loads made of them: an integer literal as its exact digits, anything else as Python's float repr.
func TestArgs_numbersPrintAsPython(t *testing.T) {
	for raw, want := range map[string]string{
		`{"n":1000000}`:              "n:1000000",
		`{"id":12345678901234567}`:   "id:12345678901234567",
		`{"n":-0}`:                   "n:0",
		`{"x":1.5}`:                  "x:1.5",
		`{"x":1.50}`:                 "x:1.5",
		`{"x":1.0}`:                  "x:1.0",
		`{"x":1e3}`:                  "x:1000.0",
		`{"x":-0.0}`:                 "x:-0.0",
		`{"x":0.0001}`:               "x:0.0001",
		`{"x":1.5e-5}`:               "x:1.5e-05",
		`{"x":1e16}`:                 "x:1e+16",
		`{"x":123456789012345678.0}`: "x:1.2345678901234568e+17",
		`{"x":9999999999999998.0}`:   "x:9999999999999998.0",
		`{"a":[1,2.5],"o":{"k":7}}`:  "a:[1,2.5],o:{k:7}",
	} {
		if got := Args(json.RawMessage(raw)); got != want {
			t.Errorf("Args(%s) = %q, want %q", raw, got, want)
		}
	}
}
