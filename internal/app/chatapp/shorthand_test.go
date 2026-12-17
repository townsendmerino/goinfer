package chatapp

import (
	"bytes"
	"flag"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/config"
	"github.com/townsendmerino/goinfer/pull"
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

// Every demo tier the release binaries embed is listed by `models` with a tools line, its own or that of the registry
// entry it shares a file with: `-model demo:<tier>` is the checkpoint a first run uses.
func TestModels_listsEveryDemoTierWithTools(t *testing.T) {
	var buf bytes.Buffer
	writeModels(&buf, "goinfer-chat")
	out := buf.String()
	for _, tier := range pull.CuratedNames() {
		name := "demo:" + tier
		_, rest, ok := strings.Cut(out, name)
		if !ok {
			t.Errorf("`models` does not list %s:\n%s", name, out)
			continue
		}
		block, _, _ := strings.Cut(rest, "\n\n")
		if !strings.Contains(block, "tools: ") && !strings.Contains(block, "same file as ") {
			t.Errorf("`models` lists %s with no tools line and no registry entry that carries one:\n%s", name, block)
		}
	}
}
