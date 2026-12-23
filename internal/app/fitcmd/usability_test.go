package fitcmd

import (
	"regexp"
	"strings"
	"testing"
)

var fitInternalRef = regexp.MustCompile(`\b(?:[A-Z]\d+-\d+|[A-Z]-\d+|Phase-\d+)\b|task-[a-z0-9-]+\.md`)

func TestRun_interspersedFlagsAfterPath(t *testing.T) {
	var code int
	out := captureStdout(t, func() {
		code = Run([]string{"-quant", "int8int8", "../../../testdata/llama-tiny", "-ctx", "512"})
	})
	if code != 0 {
		t.Fatalf("Run = %d, want 0; out:\n%s", code, out)
	}
	if !strings.Contains(out, "ctx=512 (pinned") {
		t.Errorf("trailing -ctx 512 was dropped; output:\n%s", out)
	}
	if !strings.Contains(out, "@ int8int8") {
		t.Errorf("leading -quant int8int8 was not applied; output:\n%s", out)
	}
}

func TestRun_missingPathFailsFastWithoutFakeRows(t *testing.T) {
	var code int
	var stderr string
	stdout := captureStdout(t, func() {
		stderr = captureStderr(t, func() {
			code = Run([]string{"/no/such/local/model.gguf"})
		})
	})
	if code != 1 {
		t.Errorf("Run(missing) = %d, want 1", code)
	}
	if stdout != "" || strings.Contains(stdout, "NOT PLANNED") {
		t.Errorf("missing path printed fake backend rows to stdout:\n%s", stdout)
	}
	if !strings.Contains(stderr, "/no/such/local/model.gguf") {
		t.Errorf("stderr did not name the missing path:\n%s", stderr)
	}
}

func TestRun_kvFlag(t *testing.T) {
	for _, kv := range []string{"auto", "f32", "f16", "i8"} {
		var code int
		out := captureStdout(t, func() {
			code = Run([]string{"../../../testdata/llama-tiny", "-ctx", "64", "--kv", kv})
		})
		if code != 0 {
			t.Errorf("--kv %s: code = %d, want 0; out:\n%s", kv, code, out)
		}
	}
	var badCode int
	_ = captureStderr(t, func() {
		badCode = Run([]string{"../../../testdata/llama-tiny", "--kv", "fp9"})
	})
	if badCode != 2 {
		t.Errorf("--kv fp9: code = %d, want 2", badCode)
	}
}

func TestRun_helpExitsZeroOnStdoutWithNoInternalShorthand(t *testing.T) {
	var code int
	var stderr string
	stdout := captureStdout(t, func() {
		stderr = captureStderr(t, func() {
			code = Run([]string{"-h"})
		})
	})
	if code != 0 {
		t.Fatalf("fit -h = %d, want 0", code)
	}
	if stderr != "" || !strings.Contains(stdout, "fit <file.gguf|dir>") {
		t.Fatalf("fit -h stdout=%q stderr=%q", stdout, stderr)
	}
	if got := fitInternalRef.FindAllString(stdout, -1); len(got) > 0 {
		t.Errorf("fit -h carries internal shorthand %q:\n%s", got, stdout)
	}
	if strings.Contains(stdout, "task-fit-to-hardware.md") || strings.Contains(stdout, "M-32") {
		t.Errorf("fit -h still mentions task doc or tracker ID:\n%s", stdout)
	}
}
