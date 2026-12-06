package decoder

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/townsendmerino/aikit/linalg"

	"github.com/townsendmerino/goinfer/internal/runtime/logs"
)

// Startup self-tests. goinfer is built and measured on two machines, and a wrong kernel on hardware nobody here owns does not crash: it
// returns slightly wrong numbers. A self-test runs the kernels this process is about to use against a reference on a small fixed input, judged by the agreement the parity suite already
// certified for them, and on a mismatch DECLINES (names the kernel and the numbers, falls back to the next path) instead of continuing silently. This file is the common record every backend
// reports into, and the CPU test: aikit's linalg.SelfCheck, run once per process before the first model load.

// Self-test outcomes.
const (
	SelfTestPass     = "pass"     // every check agreed with its reference
	SelfTestRepaired = "repaired" // a check disagreed and the process stepped down to the next kernel tier, which agrees (CPU)
	SelfTestDeclined = "declined" // a check disagreed and the backend is not used (GPU backends)
	SelfTestReported = "reported" // a check disagreed and the backend is still used (a report-only probe: q4k)
	SelfTestSkipped  = "skipped"  // not run: disabled by the operator, or not applicable
)

// SelfTestResult is one backend's startup self-test, at one weight quant for a probe that runs per quant.
type SelfTestResult struct {
	Backend    string
	Quant      string // the weight quant the GPU probe ran at, its skip when nothing went resident at it included; "" for the CPU test and a backend not probed (disabled, unmeasured, ineligible)
	Status     string
	Mismatches []string      // each disagreement, as kernel: observed against allowed (detail)
	Disabled   []string      // the kernel tiers stepped off, in order (CPU)
	Elapsed    time.Duration // the check's own cost
	Note       string        // why nothing was checked, for a skipped result
}

// OK reports a result that left the process on kernels that agree with their references.
func (r SelfTestResult) OK() bool {
	return r.Status == SelfTestPass || r.Status == SelfTestRepaired || r.Status == SelfTestSkipped
}

// Summary is the one line a log or a report shows.
func (r SelfTestResult) Summary() string {
	var s strings.Builder
	s.WriteString(fmt.Sprintf("%s (%.1f ms)", strings.TrimSuffix(r.Backend+" "+r.Status+" at "+r.Quant, " at "), float64(r.Elapsed.Microseconds())/1000))
	if len(r.Disabled) > 0 {
		s.WriteString(", stepped down: " + strings.Join(r.Disabled, ", "))
	}
	if r.Note != "" {
		s.WriteString(", " + r.Note)
	}
	for _, m := range r.Mismatches {
		s.WriteString("; " + m)
	}
	return s.String()
}

var (
	selfTestMu      sync.Mutex
	selfTestResults = map[string]SelfTestResult{}
	selfTestSkipped atomic.Bool
	cpuSelfTestOnce sync.Once
	// selfTestWarn, when set, takes a failing self-test's line in place of the log: a test's capture. RecordSelfTest calls logs
	// itself otherwise, so the record names it as the source.
	selfTestWarn func(msg string)
)

// RecordSelfTest stores a backend's result and, if it is not a clean pass, prints one WARN line naming what mismatched. Backends call it from their own startup self-test.
func RecordSelfTest(r SelfTestResult) {
	selfTestMu.Lock()
	selfTestResults[strings.TrimSuffix(r.Backend+"/"+r.Quant, "/")] = r // per backend and quant: a later probe at another quant must not hide a decline
	selfTestMu.Unlock()
	msg := ""
	switch {
	case r.Status == SelfTestRepaired || r.Status == SelfTestDeclined:
		msg = "WARN: self-test: " + r.Summary()
	case r.Status == SelfTestReported:
		msg = "WARN: self-test: " + r.Summary() + "; the backend is still used (this check only reports)"
	case r.Status == SelfTestSkipped && r.Quant != "": // a GPU probe that compared nothing: the load's kernels run unverified
		msg = "WARN: self-test: " + r.Summary() + "; nothing was checked, so this backend's kernels are unverified at this quant"
	}
	if msg == "" {
		return
	}
	if selfTestWarn != nil {
		selfTestWarn(msg)
	} else {
		logs.Warnf("%s", msg)
	}
}

// SelfTestResults returns every recorded result, one per backend and quant, sorted by backend name and then quant.
func SelfTestResults() []SelfTestResult {
	selfTestMu.Lock()
	defer selfTestMu.Unlock()
	out := make([]SelfTestResult, 0, len(selfTestResults))
	for _, r := range selfTestResults {
		out = append(out, r)
	}
	slices.SortFunc(out, func(a, b SelfTestResult) int {
		return cmp.Or(cmp.Compare(a.Backend, b.Backend), cmp.Compare(a.Quant, b.Quant))
	})
	return out
}

// SkipSelfTests turns the startup self-tests off for this process (serve's and chat's -no-selftest). Call it before the first Load. A skipped test is recorded as skipped, so a report
// says so.
func SkipSelfTests() { selfTestSkipped.Store(true) }

// SelfTestsSkipped reports whether SkipSelfTests was called, for a backend deciding whether to run its own.
func SelfTestsSkipped() bool { return selfTestSkipped.Load() }

// ensureCPUSelfTest runs aikit's linalg.SelfCheck once per process, with repair: a CPU kernel tier whose result disagrees with its reference is turned off and the next tier checked, so a bad
// ISA path degrades instead of producing wrong numbers. It must run before concurrent use of the kernels (the dispatch flags are plain variables), which is why it is the first thing Load does:
// the process's first Load has no other model running.
func ensureCPUSelfTest() { cpuSelfTestOnce.Do(runCPUSelfTest) }

// runCPUSelfTest is the once-guarded body, separate so a test can run it again without copying the sync.Once.
func runCPUSelfTest() {
	if selfTestSkipped.Load() {
		RecordSelfTest(SelfTestResult{Backend: "cpu", Status: SelfTestSkipped})
		return
	}
	RecordSelfTest(cpuResult(linalg.SelfCheck(true)))
}

// cpuResult maps a linalg.SelfCheckReport to the record. A clean first pass is pass. A first-pass mismatch that a stepped-down tier cured is repaired. Mismatches that remain after the last
// tier is off are declined: the scalar kernels themselves disagree with their references, so there is nothing left to fall back to.
func cpuResult(rep linalg.SelfCheckReport) SelfTestResult {
	res := SelfTestResult{Backend: "cpu", Status: SelfTestPass, Disabled: rep.Disabled, Elapsed: rep.Elapsed}
	list := rep.Mismatches
	switch {
	case len(rep.Remaining) > 0:
		res.Status = SelfTestDeclined
		list = rep.Remaining
	case !rep.OK():
		res.Status = SelfTestRepaired
	}
	for _, m := range list {
		res.Mismatches = append(res.Mismatches, m.String())
	}
	return res
}
