package cliutil

import (
	"bytes"
	"flag"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"
)

func captureStreams(t *testing.T, fn func()) (stdout, stderr string) {
	t.Helper()
	origOut, origErr := os.Stdout, os.Stderr
	rOut, wOut, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	rErr, wErr, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	var bOut, bErr bytes.Buffer
	doneOut, doneErr := make(chan struct{}), make(chan struct{})
	go func() { defer close(doneOut); _, _ = bOut.ReadFrom(rOut) }()
	go func() { defer close(doneErr); _, _ = bErr.ReadFrom(rErr) }()
	os.Stdout, os.Stderr = wOut, wErr
	defer func() { os.Stdout, os.Stderr = origOut, origErr }()
	fn()
	wOut.Close()
	wErr.Close()
	<-doneOut
	<-doneErr
	rOut.Close()
	rErr.Close()
	return bOut.String(), bErr.String()
}

func TestParseInterspersed_parsesFlagsBeforeAndAfterOperands(t *testing.T) {
	fs := flag.NewFlagSet("fit", flag.ContinueOnError)
	quant := fs.String("quant", "int4", "quant")
	ctx := fs.Int("ctx", 16384, "ctx")
	direct := fs.Bool("direct-load", false, "direct")

	ops, help, err := ParseInterspersed(fs, []string{"-quant", "int8int8", "m.gguf", "-ctx", "32768", "-direct-load"})
	if err != nil || help {
		t.Fatalf("ParseInterspersed: help=%v err=%v", help, err)
	}
	if !reflect.DeepEqual(ops, []string{"m.gguf"}) {
		t.Errorf("operands = %q, want [\"m.gguf\"]", ops)
	}
	if *quant != "int8int8" || *ctx != 32768 || !*direct {
		t.Errorf("flags: quant=%q ctx=%d direct=%v", *quant, *ctx, *direct)
	}
}

func TestParseInterspersed_dashOperandAndDoubleDashTerminator(t *testing.T) {
	fs := flag.NewFlagSet("decide", flag.ContinueOnError)
	model := fs.String("model", "", "model")
	out := fs.String("o", "", "output")

	ops, help, err := ParseInterspersed(fs, []string{"-", "--model", "m.gguf", "-o", "out.jsonl"})
	if err != nil || help {
		t.Fatalf("dash operand: help=%v err=%v", help, err)
	}
	if !reflect.DeepEqual(ops, []string{"-"}) || *model != "m.gguf" || *out != "out.jsonl" {
		t.Errorf("ops=%q model=%q out=%q", ops, *model, *out)
	}

	// Double-dash as a flag value must NOT terminate flag parsing.
	fs2 := flag.NewFlagSet("test", flag.ContinueOnError)
	sys := fs2.String("system", "", "sys")
	maxTok := fs2.Int("max", 1, "max")
	ops2, help2, err2 := ParseInterspersed(fs2, []string{"-system", "--", "operand1", "-max", "42"})
	if err2 != nil || help2 || *sys != "--" || *maxTok != 42 || !reflect.DeepEqual(ops2, []string{"operand1"}) {
		t.Errorf("flag value '--': ops=%q sys=%q max=%d help=%v err=%v", ops2, *sys, *maxTok, help2, err2)
	}

	// Standalone double-dash MUST terminate flag parsing, keeping trailing flag-like strings as operands.
	fs3 := flag.NewFlagSet("test", flag.ContinueOnError)
	n := fs3.Int("n", 0, "n")
	ops3, help3, err3 := ParseInterspersed(fs3, []string{"-n", "5", "--", "-not-a-flag", "-h"})
	if err3 != nil || help3 || *n != 5 || !reflect.DeepEqual(ops3, []string{"-not-a-flag", "-h"}) {
		t.Errorf("standalone '--': ops=%q n=%d help=%v err=%v", ops3, *n, help3, err3)
	}
}

func TestParseInterspersed_helpWritesToStdoutAndErrorsToStderr(t *testing.T) {
	for _, hflag := range []string{"-h", "--help"} {
		fs := flag.NewFlagSet("sub", flag.ContinueOnError)
		fs.Usage = func() {
			fmt.Fprintln(fs.Output(), "sub usage line")
			fs.PrintDefaults()
		}
		_ = fs.Int("ctx", 1024, "context size")
		var help bool
		var err error
		stdout, stderr := captureStreams(t, func() {
			_, help, err = ParseInterspersed(fs, []string{"operand", hflag})
		})
		if err != nil || !help {
			t.Errorf("%s: help=%v err=%v, want help=true err=nil", hflag, help, err)
		}
		if !strings.Contains(stdout, "sub usage line") || !strings.Contains(stdout, "-ctx") || stderr != "" {
			t.Errorf("%s: stdout=%q stderr=%q; want usage on stdout and empty stderr", hflag, stdout, stderr)
		}
	}

	fs := flag.NewFlagSet("sub", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintln(fs.Output(), "sub usage line") }
	var help bool
	var err error
	stdout, stderr := captureStreams(t, func() {
		_, help, err = ParseInterspersed(fs, []string{"-unknown"})
	})
	if err == nil || help {
		t.Errorf("-unknown: help=%v err=%v, want error", help, err)
	}
	if stdout != "" || !strings.Contains(stderr, "not defined") || !strings.Contains(stderr, "sub usage line") {
		t.Errorf("-unknown: stdout=%q stderr=%q", stdout, stderr)
	}
}
