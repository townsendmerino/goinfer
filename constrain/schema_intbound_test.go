package constrain

import (
	"strings"
	"testing"
)

// TestSchema_integerKeywordAtTwoToThe63IsRefused: 2^63-1 parses to the float 2^63, which no int holds; it is refused
// rather than converted to a negative bound (minItems below zero would accept an empty array, maxItems would be unbounded).
func TestSchema_integerKeywordAtTwoToThe63IsRefused(t *testing.T) {
	for _, kw := range []string{"minItems", "maxItems"} {
		for _, v := range []string{"9223372036854775807", "9223372036854775808"} {
			_, err := JSONSchema([]byte(`{"type":"array","items":{"type":"integer"},"` + kw + `":` + v + `}`))
			if err == nil || !strings.Contains(err.Error(), "too large") {
				t.Errorf("%s %s: err = %v, want too large", kw, v, err)
			}
		}
	}
	if _, err := JSONSchema([]byte(`{"type":"array","items":{"type":"integer"},"maxItems":4503599627370496}`)); err != nil {
		t.Errorf("maxItems 2^52: %v", err)
	}
}
