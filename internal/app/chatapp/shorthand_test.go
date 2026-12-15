package chatapp

import (
	"bytes"
	"flag"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/config"
)

// goinfer-chat's whole flag help and its `models` listing name no task or finding id, commit id, phase or machine
// nickname (config.Shorthand).
func TestHelpAndModels_carryNoInternalShorthand(t *testing.T) {
	fs := flag.NewFlagSet("goinfer-chat", flag.ContinueOnError)
	registerFlags(fs)
	fs.VisitAll(func(f *flag.Flag) {
		if got := config.Shorthand(f.Usage); len(got) > 0 {
			t.Errorf("goinfer-chat -%s help carries internal shorthand %q", f.Name, got)
		}
	})

	var buf bytes.Buffer
	writeModels(&buf, "goinfer-chat")
	for line := range strings.SplitSeq(buf.String(), "\n") {
		if got := config.Shorthand(line); len(got) > 0 {
			t.Errorf("`models` line carries internal shorthand %q:\n%s", got, line)
		}
	}
	if !strings.Contains(buf.String(), "tools:") {
		t.Fatalf("`models` listed no checkpoint:\n%s", buf.String())
	}
}
