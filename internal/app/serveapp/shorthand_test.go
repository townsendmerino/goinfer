package serveapp

import (
	"flag"
	"testing"

	schema "github.com/townsendmerino/goinfer/internal/config"
)

// goinfer-serve's whole flag help names no task or finding id, commit id, phase or machine nickname (schema.Shorthand).
func TestHelp_carriesNoInternalShorthand(t *testing.T) {
	fs := flag.NewFlagSet("goinfer-serve", flag.ContinueOnError)
	registerFlags(fs)
	fs.VisitAll(func(f *flag.Flag) {
		if got := schema.Shorthand(f.Usage); len(got) > 0 {
			t.Errorf("goinfer-serve -%s help carries internal shorthand %q", f.Name, got)
		}
	})
}
