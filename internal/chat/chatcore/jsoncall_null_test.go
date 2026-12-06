package chatcore

import (
	"encoding/json"
	"testing"
)

func TestTypedParam_nullForNumericTypesReturnsValidJSON(t *testing.T) {
	for _, typ := range []string{"integer", "number"} {
		got := TypedParam("null", typ)
		if !json.Valid(got) || string(got) != "null" {
			t.Errorf("TypedParam(\"null\", %q) = %q (valid=%v), want \"null\"", typ, got, json.Valid(got))
		}
	}
}
