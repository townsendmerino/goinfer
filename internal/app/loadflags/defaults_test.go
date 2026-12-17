package loadflags

import (
	"reflect"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestDefaultOptions_matchesLoadflagsResolve: decoder.DefaultOptions is what goinfer-chat and goinfer-serve resolve with
// no flag given on a CPU machine, field for field, but for Backend, which it leaves at the flag's "auto" for Load to
// resolve, and MoEPager, which both leave to the platform default.
func TestDefaultOptions_matchesLoadflagsResolve(t *testing.T) {
	t.Setenv("GOINFER_GGUF_DIRECT", "")
	cpu := Machine{Auto: decoder.AutoChoice{Backend: "cpu", Reason: "auto: this binary has no GPU backend"}}
	for _, a := range []struct {
		name string
		app  App
	}{{"chat", Chat}, {"serve", Serve}} {
		got := decoder.DefaultOptions()
		if got.Backend != "auto" || got.BackendAuto {
			t.Errorf("DefaultOptions: Backend %q, BackendAuto %v; want \"auto\", unmarked", got.Backend, got.BackendAuto)
		}
		want := Resolve(*parsed(t, a.app, nil), cpu, Overrides{})
		want.Backend, want.BackendAuto, want.MoEPager = got.Backend, got.BackendAuto, got.MoEPager
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: DefaultOptions() =\n%+v\nwant what the flags resolve to:\n%+v", a.name, got, want)
		}
	}
	a, b := decoder.DefaultOptions(), decoder.DefaultOptions()
	(*a.Knobs)["GOINFER_CPU_FAST_ATTENTION"] = "0"
	if (*b.Knobs)["GOINFER_CPU_FAST_ATTENTION"] != "1" {
		t.Error("two DefaultOptions calls share one Knobs map")
	}
}
