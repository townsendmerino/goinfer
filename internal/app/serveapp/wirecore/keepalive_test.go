package wirecore

import (
	"encoding/json"
	"testing"
	"time"
)

// TestKeepAlive_json: keep_alive is a duration string or a number of seconds, a negative one is KeepNever, and anything else is
// refused; a request without it, or with null, has none.
func TestKeepAlive_json(t *testing.T) {
	for in, want := range map[string]time.Duration{
		`"5m"`: 5 * time.Minute, `90`: 90 * time.Second, `1.5`: 1500 * time.Millisecond, `0`: 0, `"0s"`: 0,
		`-1`: KeepNever, `"-1s"`: KeepNever, `-1e300`: KeepNever,
	} {
		var r ChatReq
		if err := json.Unmarshal([]byte(`{"keep_alive":`+in+`}`), &r); err != nil || r.KeepAlive == nil || r.KeepAlive.TTL != want {
			t.Errorf("%s: %+v, %v; want %v", in, r.KeepAlive, err, want)
		}
	}
	var r ChatReq
	if err := json.Unmarshal([]byte(`{"keep_alive":1e300}`), &r); err != nil || r.KeepAlive.TTL < time.Hour*24*365 {
		t.Errorf("1e300 seconds: %+v, %v", r.KeepAlive, err)
	}
	for _, in := range []string{`"soon"`, `"5"`, `true`, `[1]`, `{}`} {
		if err := json.Unmarshal([]byte(`{"keep_alive":`+in+`}`), new(ChatReq)); err == nil {
			t.Errorf("%s was accepted", in)
		}
	}
	for _, in := range []string{`{}`, `{"keep_alive":null}`} {
		var r ChatReq
		if err := json.Unmarshal([]byte(in), &r); err != nil || r.KeepAlive != nil {
			t.Errorf("%s: %+v, %v", in, r.KeepAlive, err)
		}
	}
}
