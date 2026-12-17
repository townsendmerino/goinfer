package mem

import (
	"strings"
	"testing"
)

// The stream-weights remedy names the binary that is running when it is one of goinfer's, and the library option otherwise,
// never a binary the user did not start.
func TestStreamRemedy_namesTheRunningBinary(t *testing.T) {
	if got := streamRemedy("goinfer-chat"); !strings.Contains(got, "Re-run goinfer-chat with -stream-weights") || strings.Contains(got, "goinfer-serve") {
		t.Errorf("under goinfer-chat: %q", got)
	}
	got := streamRemedy("myapp")
	if !strings.Contains(got, "with -stream-weights") || !strings.Contains(got, "Options.StreamWeights") || strings.Contains(got, "myapp") {
		t.Errorf("under a library caller: %q", got)
	}
	if r := (HostCheck{HostLoad: HostLoad{GGUF: true, Quant: "int8"}}).Remedy(); r != streamRemedy(runningBinary()) {
		t.Errorf("Remedy() = %q, want the running binary's remedy", r)
	}
}

// The paged prediction is an I/O ceiling, and the refusal says so.
func TestMoEWorkingSetRefusal_saysCeiling(t *testing.T) {
	err := MoEWorkingSetRefusal("m.giw", 2, 5, false)
	if err == nil || !strings.Contains(err.Error(), "I/O ceiling") {
		t.Errorf("refusal %v does not call the prediction an I/O ceiling", err)
	}
}
