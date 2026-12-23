package chatapp

import (
	"flag"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/config"
)

// chatFirstRunFlags are the flags goinfer-chat -h lists, and the only ones it names.
var chatFirstRunFlags = []string{"model", "p", "temp", "max", "backend", "quant", "ctx", "stream-weights", "weight-cache", "version"}

// flagToken finds a flag spelled on a help page: one or two dashes, then a flag name, at the start of a word.
var flagToken = regexp.MustCompile(`(?:^|[\s(\[` + "`" + `])--?([a-z][a-z0-9-]*)`)

// dumpEntry finds a flag's entry in flag.PrintDefaults' dump: two spaces, a dash and the name, then its value's type,
// the end of the line, or (for a one-letter bool) a tab before its usage.
var dumpEntry = regexp.MustCompile(`(?m)^  -([a-z][a-z0-9-]*)(?:[ \t]|$)`)

// goinfer-chat -h prints the short page and exits 0: shorter than --help, every first-run flag on it, the pointer to
// --help, no other flag and no internal shorthand. --help still prints every flag.
func TestShortHelp_chatPrintsTheFirstRunFlagsAndPointsAtHelp(t *testing.T) {
	code, short, stderr := runMain(t, "", "-h")
	if code != 0 || stderr != "" {
		t.Fatalf("-h: exit %d, stderr %q; want exit 0 and the page on stdout", code, stderr)
	}
	fcode, full, fstderr := runMain(t, "", "--help")
	if fcode != 0 || fstderr != "" {
		t.Fatalf("--help: exit %d, stderr %q; want exit 0 and the page on stdout", fcode, fstderr)
	}
	if len(short) >= len(full) {
		t.Errorf("-h is %d bytes, --help %d: the short form is not shorter", len(short), len(full))
	}
	if !strings.Contains(short, "goinfer-chat --help") {
		t.Errorf("-h does not point at --help:\n%s", short)
	}
	if got := config.Shorthand(short); len(got) > 0 {
		t.Errorf("-h carries internal shorthand %q", got)
	}

	fs := flag.NewFlagSet("goinfer-chat", flag.ContinueOnError)
	registerFlags(fs)
	named := map[string]bool{}
	for _, m := range flagToken.FindAllStringSubmatch(short, -1) {
		named[m[1]] = true
	}
	for _, name := range chatFirstRunFlags {
		if fs.Lookup(name) == nil {
			t.Errorf("first-run flag -%s is not a goinfer-chat flag", name)
		}
		if !named[name] {
			t.Errorf("-h does not list -%s:\n%s", name, short)
		}
	}
	for name := range named {
		if name != "help" && fs.Lookup(name) != nil && !slices.Contains(chatFirstRunFlags, name) {
			t.Errorf("-h names -%s, which is not a first-run flag", name)
		}
	}

	printed := map[string]bool{}
	for _, m := range dumpEntry.FindAllStringSubmatch(full, -1) {
		printed[m[1]] = true
	}
	fs.VisitAll(func(f *flag.Flag) {
		if !printed[f.Name] {
			t.Errorf("--help does not print -%s", f.Name)
		}
	})
	if !printed["h"] {
		t.Error("--help does not print -h, the way to the short form")
	}
}
