package wirecore

import (
	"encoding/json"
	"reflect"
	"time"
)

// KeepAlive is a request's keep_alive: a duration string ("5m"), or a number of seconds. 0 unloads the model as soon as it is
// idle, and a negative value keeps it loaded.
type KeepAlive struct {
	TTL time.Duration // KeepNever to stay loaded
}

// KeepNever is the idle time of a model that stays loaded.
const KeepNever time.Duration = -1

func (k *KeepAlive) UnmarshalJSON(b []byte) error {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	switch v := v.(type) {
	case float64:
		const century = 100 * 365 * 24 * 3600 // seconds: past it a Duration could overflow
		k.TTL = time.Duration(max(-1, min(v, century)) * float64(time.Second))
	case string:
		d, err := time.ParseDuration(v)
		if err != nil {
			return wrongKeepAlive(b)
		}
		k.TTL = d
	default:
		return wrongKeepAlive(b)
	}
	if k.TTL < 0 {
		k.TTL = KeepNever
	}
	return nil
}

// wrongKeepAlive is the error for a value that is neither, in the type the body decoder reports with the field's name.
func wrongKeepAlive(b []byte) error {
	return &json.UnmarshalTypeError{Value: string(b), Type: reflect.TypeFor[string](), Field: "keep_alive"}
}
