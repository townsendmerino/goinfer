package chatapp

import (
	"encoding/json"
	"testing"

	"github.com/townsendmerino/goinfer/internal/batchio"
)

func TestBatchTurnParse_acceptsEmptyAndNullTools(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{"empty_tools", `{"messages":[{"role":"user","content":"hi"}],"tools":[]}`},
		{"null_tools", `{"messages":[{"role":"user","content":"hi"}],"tools":null}`},
		{"empty_tool_calls", `{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","tool_calls":[]},{"role":"user","content":"next"}]}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var turn batchTurn
			res := turn.parse(batchDefaults{}, batchio.Line{Body: json.RawMessage(tc.body)})
			if res.status != 0 {
				t.Fatalf("parse(%s) returned status %d (%s), want 0", tc.name, res.status, res.errMsg)
			}
		})
	}
}
