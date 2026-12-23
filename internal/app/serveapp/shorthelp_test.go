package serveapp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	schema "github.com/townsendmerino/goinfer/internal/config"
)

// mainArgsEnv, when set, makes the test binary run Main with these arguments (a JSON array) instead of the tests, so a
// test can drive the goinfer-serve command line in a child process: Main reads os.Args and may call os.Exit.
const mainArgsEnv = "SERVEAPP_TEST_MAIN_ARGS"

func TestMain(m *testing.M) {
	if raw, ok := os.LookupEnv(mainArgsEnv); ok {
		var args []string
		if err := json.Unmarshal([]byte(raw), &args); err != nil {
			fmt.Fprintf(os.Stderr, "%s: %v\n", mainArgsEnv, err)
			os.Exit(2)
		}
		os.Args = append([]string{"goinfer-serve"}, args...)
		Main()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// runMain runs goinfer-serve with args in a child process and returns its exit code and output. A child gets a minute.
func runMain(t *testing.T, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, os.Args[0])
	enc, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	cmd.Env = append(os.Environ(), mainArgsEnv+"="+string(enc))
	var o, e bytes.Buffer
	cmd.Stdout, cmd.Stderr = &o, &e
	if err := cmd.Run(); err != nil {
		exit, ok := errors.AsType[*exec.ExitError](err)
		if !ok {
			t.Fatalf("running goinfer-serve %q: %v\nstderr:\n%s", args, err, e.String())
		}
		code = exit.ExitCode()
	}
	if ctx.Err() != nil {
		t.Fatalf("goinfer-serve %q did not finish in a minute\nstderr:\n%s", args, e.String())
	}
	return code, o.String(), e.String()
}

// serveFirstRunFlags are the flags goinfer-serve -h lists, and the only ones it names.
var serveFirstRunFlags = []string{"model", "addr", "api-key", "web", "backend", "quant", "ctx", "stream-weights", "weight-cache", "log-requests", "version"}

// flagToken finds a flag spelled on a help page: one or two dashes, then a flag name, at the start of a word.
var flagToken = regexp.MustCompile(`(?:^|[\s(\[` + "`" + `])--?([a-z][a-z0-9-]*)`)

// dumpEntry finds a flag's entry in flag.PrintDefaults' dump: two spaces, a dash and the name, then its value's type,
// the end of the line, or (for a one-letter bool) a tab before its usage.
var dumpEntry = regexp.MustCompile(`(?m)^  -([a-z][a-z0-9-]*)(?:[ \t]|$)`)

// goinfer-serve -h prints the short page on stdout and exits 0: shorter than --help, every first-run flag on it, the
// pointer to --help, no other flag and no internal shorthand. --help prints every flag on stdout.
func TestShortHelp_servePrintsTheFirstRunFlagsAndPointsAtHelp(t *testing.T) {
	code, short, stderr := runMain(t, "-h")
	if code != 0 || stderr != "" {
		t.Fatalf("-h: exit %d, stderr %q; want exit 0 and the page on stdout", code, stderr)
	}
	fcode, full, fstderr := runMain(t, "--help")
	if fcode != 0 || fstderr != "" {
		t.Fatalf("--help: exit %d, stderr %q; want exit 0 and the page on stdout", fcode, fstderr)
	}
	if len(short) >= len(full) {
		t.Errorf("-h is %d bytes, --help %d: the short form is not shorter", len(short), len(full))
	}
	if !strings.Contains(short, "goinfer-serve --help") {
		t.Errorf("-h does not point at --help:\n%s", short)
	}
	if got := schema.Shorthand(short); len(got) > 0 {
		t.Errorf("-h carries internal shorthand %q", got)
	}

	fs := flag.NewFlagSet("goinfer-serve", flag.ContinueOnError)
	registerFlags(fs)
	named := map[string]bool{}
	for _, m := range flagToken.FindAllStringSubmatch(short, -1) {
		named[m[1]] = true
	}
	for _, name := range serveFirstRunFlags {
		if fs.Lookup(name) == nil {
			t.Errorf("first-run flag -%s is not a goinfer-serve flag", name)
		}
		if !named[name] {
			t.Errorf("-h does not list -%s:\n%s", name, short)
		}
	}
	for name := range named {
		if name != "help" && fs.Lookup(name) != nil && !slices.Contains(serveFirstRunFlags, name) {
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
