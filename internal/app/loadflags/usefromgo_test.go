package loadflags

import (
	"os"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// useFromGoDefaults is the field → value table between the binary-defaults markers of docs/use-from-go.md, each cell
// with its backticks removed.
func useFromGoDefaults(t *testing.T, doc string) map[string]string {
	t.Helper()
	_, rest, ok := strings.Cut(doc, "<!-- binary-defaults:start -->")
	table, _, ok2 := strings.Cut(rest, "<!-- binary-defaults:end -->")
	if !ok || !ok2 {
		t.Fatal("docs/use-from-go.md has no binary-defaults table")
	}
	rows := map[string]string{}
	for line := range strings.SplitSeq(table, "\n") {
		cells := strings.Split(line, "|")
		if len(cells) < 4 || !strings.HasPrefix(strings.TrimSpace(cells[1]), "`") {
			continue
		}
		rows[strings.Trim(strings.TrimSpace(cells[1]), "`")] = strings.Trim(strings.TrimSpace(cells[2]), "`")
	}
	return rows
}

// renderDefault is v as the table writes it: a quoted string, a bool, or Knobs as sorted NAME=value pairs.
func renderDefault(t *testing.T, name string, v reflect.Value) string {
	t.Helper()
	switch x := v.Interface().(type) {
	case string:
		return strconv.Quote(x)
	case bool:
		return strconv.FormatBool(x)
	case *decoder.Knobs:
		var kv []string
		for k, val := range *x {
			kv = append(kv, k+"="+val)
		}
		slices.Sort(kv)
		return strings.Join(kv, ", ")
	}
	t.Fatalf("%s: a default of type %s has no table form", name, v.Type())
	return ""
}

// TestDefaults_matchUseFromGo: the table in docs/use-from-go.md § "Answering as the server does" names exactly the
// decoder.Options fields goinfer-chat and goinfer-serve set away from the zero value when no flag is given, each with
// its value, so a library user who copies it loads as the binaries do. Backend is the flag's "auto" (Load resolves it
// and sets BackendAuto itself); MoEPager is the platform default either way.
func TestDefaults_matchUseFromGo(t *testing.T) {
	t.Setenv("GOINFER_GGUF_DIRECT", "")
	raw, err := os.ReadFile("../../../docs/use-from-go.md")
	if err != nil {
		t.Fatal(err)
	}
	want := useFromGoDefaults(t, string(raw))
	cpu := Machine{Auto: decoder.AutoChoice{Backend: "cpu", Reason: "auto: this binary has no GPU backend"}}
	for _, a := range []struct {
		name string
		app  App
	}{{"chat", Chat}, {"serve", Serve}} {
		app, f := a.name, parsed(t, a.app, nil)
		o := Resolve(*f, cpu, Overrides{})
		if o.Backend != "cpu" || !o.BackendAuto {
			t.Errorf("%s: Backend %q, BackendAuto %v; want auto's cpu, marked", app, o.Backend, o.BackendAuto)
		}
		got := map[string]string{"Backend": strconv.Quote(f.Backend)}
		v := reflect.ValueOf(o)
		for i := range v.NumField() {
			fd := v.Type().Field(i)
			switch {
			case !fd.IsExported() || v.Field(i).IsZero():
			case fd.Name == "Backend" || fd.Name == "BackendAuto":
			case fd.Name == "MoEPager" && o.MoEPager == decoder.MoEPagerDefault(runtime.GOOS):
			default:
				got[fd.Name] = renderDefault(t, fd.Name, v.Field(i))
			}
		}
		for name, val := range got {
			if w, ok := want[name]; !ok {
				t.Errorf("%s sets %s = %s by default; docs/use-from-go.md's table does not list it", app, name, val)
			} else if w != val {
				t.Errorf("%s sets %s = %s by default; docs/use-from-go.md's table says %s", app, name, val, w)
			}
		}
		for name := range want {
			if _, ok := got[name]; !ok {
				t.Errorf("docs/use-from-go.md's table lists %s, which %s leaves at its zero value", name, app)
			}
		}
	}
	if len(want) < 10 {
		t.Fatalf("the table has %d rows; the parse lost some", len(want))
	}
}
