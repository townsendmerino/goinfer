package cliutil

import (
	"flag"
	"fmt"
	"io"
)

// ShortHelp is a binary's -h page: what the binary is, a few example invocations, the flags a first run needs with
// one line each, and a pointer to --help, which prints every flag with the trade-offs each one makes.
type ShortHelp struct {
	// Title is the first line, after the binary's name.
	Title string
	// Usage lines are example invocations, each an argument list and what it does; the binary's name is prepended.
	Usage []UsageLine
	// Flags are the first-run flags, in the order printed.
	Flags []FirstRunFlag
}

// UsageLine is one example invocation on the short help page.
type UsageLine struct{ Args, Does string }

// FirstRunFlag is one flag on the short help page: its name, the shape of its value ("" for a bool) and one line on
// what it does.
type FirstRunFlag struct{ Name, Arg, Summary string }

// RegisterShortHelp registers -h on fs and returns its value. The flag package otherwise treats -h and --help alike;
// with -h registered, --help alone reaches fs.Usage and a caller that sees -h set prints the short page and exits 0,
// as the flag package does for --help.
func RegisterShortHelp(fs *flag.FlagSet) *bool {
	return fs.Bool("h", false, "print the short help: the flags a first run needs (--help prints every flag)")
}

// Write writes the page for the binary invoked as self. Each section aligns its descriptions on its own longest entry.
func (h ShortHelp) Write(w io.Writer, self string) {
	col := 0
	for _, u := range h.Usage {
		col = max(col, len(self)+1+len(u.Args))
	}
	fmt.Fprintf(w, "%s — %s\n\nUsage:\n", self, h.Title)
	for _, u := range h.Usage {
		fmt.Fprintf(w, "  %-*s  %s\n", col, self+" "+u.Args, u.Does)
	}
	col = 0
	for _, f := range h.Flags {
		col = max(col, len(f.spelled()))
	}
	fmt.Fprint(w, "\nFlags for a first run:\n")
	for _, f := range h.Flags {
		fmt.Fprintf(w, "  %-*s  %s\n", col, f.spelled(), f.Summary)
	}
	fmt.Fprintf(w, "\nEvery flag, with the trade-off each one makes: %s --help\n", self)
}

// spelled is the flag as typed: one dash for a one-letter name, two otherwise, then its value's shape.
func (f FirstRunFlag) spelled() string {
	dash := "--"
	if len(f.Name) == 1 {
		dash = "-"
	}
	if f.Arg == "" {
		return dash + f.Name
	}
	return dash + f.Name + " " + f.Arg
}
