// Package swapguard is the load-time swap tripwire, shared by every
// entry point that loads a model: goinfer-serve (internal/serveapp, which also runs the SERVING half — the
// admission gate — on top of ThresholdBytes) and goinfer-chat (internal/chatapp, which has no admission gate,
// so it takes only this half; docs/completed/task-never-swap-2026-09.md, "Swap tripwire in the binary").
//
// The load-time half arms a watch around exactly one decoder.Load of a .gguf direct build; a trip closes the
// channel the build observes through Options.LoadAbort (checked between layers by parallelLayers) and
// WrapErr turns the resulting decoder.ErrLoadAborted into a message that names the swap growth and the fit
// guard's own priced terms (decoder.FitDescribe), plus caller-specific advice — the flag names differ per
// command, so the caller supplies them. StartBuild arms the same watch around the sidecar .giw build that precedes
// such a load.
package swapguard

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"sync"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// ThresholdBytes parses GOINFER_SWAP_GUARD once, shared by both halves of the guard so
// they cannot drift apart on what the same env var means. ok is false for "off" (the byte/MB
// values are meaningless then and must not be used). An unparseable non-"off" value falls back to
// the 512 MB default and says so, rather than silently guarding at 0 (which would trip on the
// first tick) or not guarding at all.
func ThresholdBytes() (thresholdBytes, thresholdMB int64, ok bool) {
	const defaultMB = 512
	mb := int64(defaultMB)
	switch v := os.Getenv("GOINFER_SWAP_GUARD"); v {
	case "":
		// default
	case "off":
		return 0, 0, false
	default:
		if parsed, err := strconv.ParseInt(v, 10, 64); err == nil && parsed > 0 {
			mb = parsed
		} else {
			logs.Warnf("swap guard: GOINFER_SWAP_GUARD=%q is neither \"off\" nor a positive integer (MB) — using the %d MB default", v, defaultMB)
		}
	}
	return mb * 1024 * 1024, mb, true
}

// explicitThresholdMB is GOINFER_SWAP_GUARD when it is set to a valid positive number of MB.
func explicitThresholdMB() (mb int64, set bool) {
	v, err := strconv.ParseInt(os.Getenv("GOINFER_SWAP_GUARD"), 10, 64)
	return v, err == nil && v > 0
}

// loadPressure is the load-time guard's reader and configuration on goos, over pressure and self (the per-process swap
// reader, nil where there is none), with the reader's first sample.
func loadPressure(goos string, pressure func() (probe.PressureSample, bool), self func() (int64, bool)) (read func() (probe.PressureSample, bool), cfg PressureConfig, first probe.PressureSample, ok bool) {
	read = pressure
	selfReadable := false
	if goos == "linux" && self != nil {
		if _, selfReadable = self(); selfReadable {
			read = func() (probe.PressureSample, bool) {
				s, ok := pressure()
				s.SelfSwapBytes, s.SelfSwapKnown = self()
				return s, ok
			}
		}
	}
	first, ok = read()
	return read, loadPressureConfig(goos, selfReadable), first, ok
}

// StartLoad is ArmLoad with the same `go test` suppression serveapp's startSwapGuard applies to its
// serving half: the real background watch is not started under `go test` unless a
// test explicitly opts in via GOINFER_SWAP_GUARD (model loads are exercised by many tests that
// have nothing to do with this guard). Call sites use this one; tests call ArmLoad directly with a
// scripted reader, bypassing the suppression as an explicit opt-in.
func StartLoad(loadPath string, opts decoder.Options, advice string) (abort <-chan struct{}, wrapErr func(error) error, stop func()) {
	if testing.Testing() && os.Getenv("GOINFER_SWAP_GUARD") == "" {
		return nil, func(err error) error { return err }, func() {}
	}
	if _, _, on := ThresholdBytes(); !on {
		return nil, func(err error) error { return err }, func() {}
	}
	own, why := probe.SelfSwapReader()
	if read, cfg, first, ok := loadPressure(runtime.GOOS, probe.ReadPressure, own); ok {
		return armPressureLoad(loadPath, opts, advice, read, cfg, first)
	}
	srcs, banner, on := Select(own, why, probe.SwapUsed)
	if !on {
		return nil, func(err error) error { return err }, func() {}
	}
	return armLoad(loadPath, opts, advice, srcs, banner)
}

// ArmLoad arms a watch scoped to exactly one decoder.Load call — the load-time half.
// Unlike serveapp's armSwapGuard (armed once for the process's life, after startup, so its baseline is
// "steady state"), a fresh baseline every load is correct here: the question is "did loading THIS
// model grow swap," not "is the machine's swap elevated in general." ResumeAfter is 0 (no
// OnResume) because a load either finishes or is aborted — there is no "resume mid-load"
// (SwapWatchOptions.ResumeAfter's own doc comment anticipates exactly this consumer).
//
// read is injectable so a test can drive this against a scripted reader instead of the real OS
// probe (decoder/swapwatch_test.go's own scriptedReader tests the watch's decision logic in
// isolation already; this is the integration seam one level up, same split as serveapp's
// armSwapGuard/startSwapGuard). Returns a nil abort channel — the documented Options.LoadAbort no-op — when
// the guard is off (GOINFER_SWAP_GUARD=off). The returned stop func must be called once the load
// call it guards has returned, by any outcome — it also drains the watch goroutine (SwapWatch.Stop
// blocks until it has exited), so there is never a watch left running past the load it was armed
// for.
//
// advice is what the abort message tells the user to do instead, in the calling command's own flag
// names (serve: "use -stream-weights or a smaller quant").
func ArmLoad(loadPath string, opts decoder.Options, advice string, read decoder.SwapReader) (abort <-chan struct{}, wrapErr func(error) error, stop func()) {
	threshold, thresholdMB, on := ThresholdBytes()
	if !on {
		return nil, func(err error) error { return err }, func() {}
	}
	return armLoad(loadPath, opts, advice, []Source{{Name: "swap", Read: read, Threshold: threshold}}, fmt.Sprintf("swap +%d MB over baseline", thresholdMB))
}

// armLoad is ArmLoad over the sources Select chose: any one of them passing its threshold closes the abort channel, and the abort message
// names it.
func armLoad(loadPath string, opts decoder.Options, advice string, srcs []Source, banner string) (abort <-chan struct{}, wrapErr func(error) error, stop func()) {
	t := armTrip("swap guard (load)", "the load of "+loadPath, loadPath, srcs, banner, nil)
	wrap := func(err error) error {
		if err == nil || !errors.Is(err, decoder.ErrLoadAborted) {
			return err
		}
		reason, _ := t.reason("load")
		if desc, derr := decoder.FitDescribe(loadPath, opts); derr == nil {
			return fmt.Errorf("load aborted: %s — %s; %s: %w", reason, desc, advice, err)
		}
		return fmt.Errorf("load aborted: %s; %s: %w", reason, advice, err)
	}
	return t.abort, wrap, t.watch.Stop
}

// trip is one armed watch and what tripped it first.
type trip struct {
	abort chan struct{} // closed by the first trip
	watch *Watch

	mu          sync.Mutex
	tripped     bool
	name        string
	used, delta int64
	whyText     string
}

// reason says what tripped the watch, as the growth during what it watched; tripped is false while nothing has.
func (t *trip) reason(during string) (text string, tripped bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.whyText != "" {
		return fmt.Sprintf("%s during %s", t.whyText, during), t.tripped
	}
	return fmt.Sprintf("%s grew %.2f GB over baseline during %s (%.2f GB now)", t.name, float64(t.delta)/1e9, during, float64(t.used)/1e9), t.tripped
}

func armPressureLoad(loadPath string, opts decoder.Options, advice string, read func() (probe.PressureSample, bool), cfg PressureConfig, first probe.PressureSample) (abort <-chan struct{}, wrapErr func(error) error, stop func()) {
	t := armPressureTrip("swap guard (load)", "the load of "+loadPath, loadPath, read, cfg, first, nil)
	wrap := func(err error) error {
		if err == nil || !errors.Is(err, decoder.ErrLoadAborted) {
			return err
		}
		reason, _ := t.reason("load")
		if desc, derr := decoder.FitDescribe(loadPath, opts); derr == nil {
			return fmt.Errorf("load aborted: %s — %s; %s: %w", reason, desc, advice, err)
		}
		return fmt.Errorf("load aborted: %s; %s: %w", reason, advice, err)
	}
	return t.abort, wrap, t.watch.Stop
}

func armPressureBuild(src string, cancel func(), read func() (probe.PressureSample, bool), cfg PressureConfig, first probe.PressureSample) (wrapErr func(error) error, stop func()) {
	t := armPressureTrip("swap guard (sidecar build)", "the sidecar .giw build of "+src, src, read, cfg, first, cancel)
	wrap := func(err error) error {
		reason, tripped := t.reason("the sidecar .giw build of " + src)
		if err == nil || !tripped {
			return err
		}
		return fmt.Errorf("sidecar build aborted: %s, and the partial file was removed; free memory or use a smaller model or quant: %w (the build stopped with: %w)", reason, decoder.ErrLoadAborted, err)
	}
	return wrap, t.watch.Stop
}

func armPressureTrip(label, what, path string, read func() (probe.PressureSample, bool), cfg PressureConfig, first probe.PressureSample, onTrip func()) *trip {
	t := &trip{abort: make(chan struct{})}
	logs.Infof("%s: armed for %s: %s", label, path, PressureBanner(cfg, first))
	t.watch = StartPressure(label, read, cfg, LoadPollInterval, func(why string) {
		t.mu.Lock()
		firstTrip := !t.tripped
		if firstTrip {
			t.tripped = true
			t.whyText = why
		}
		t.mu.Unlock()
		if firstTrip {
			close(t.abort)
			if onTrip != nil {
				onTrip()
			}
		}
		logs.Warnf("%s: TRIPPED — %s; aborting %s", label, why, what)
	}, nil)
	return t
}

// armTrip starts a watch over srcs under label, armed for path: the first source past its threshold is recorded, closes
// abort and calls onTrip (when non-nil), and each trip is logged as aborting what.
func armTrip(label, what, path string, srcs []Source, banner string, onTrip func()) *trip {
	t := &trip{abort: make(chan struct{})}
	logs.Infof("%s: armed for %s: %s", label, path, banner)
	t.watch = Start(label, srcs, 0, func(src Source, used, delta int64) {
		t.mu.Lock()
		first := !t.tripped
		if first {
			t.tripped, t.name, t.used, t.delta = true, src.Name, used, delta
		}
		t.mu.Unlock()
		if first {
			close(t.abort) // the signal parallelLayers' abort select observes
			if onTrip != nil {
				onTrip()
			}
		}
		logs.Warnf("%s: TRIPPED — %s grew %.2f GB over baseline (%.2f GB used now); aborting %s", label, src.Name, float64(delta)/1e9, float64(used)/1e9, what)
	}, nil)
	return t
}

// StartBuild is StartLoad for the sidecar .giw build that a load of src makes before it loads: the same sources and
// thresholds, with a baseline of its own, armed around the build alone. A trip calls cancel, which must cancel the context
// the build runs under (the transcode checks it at every write and removes what it wrote), and wrapErr turns the build's
// error after a trip into the abort message, an error satisfying both errors.Is(err, decoder.ErrLoadAborted) and errors.Is
// for the build's own error. stop is called
// once the build has returned.
func StartBuild(src string, cancel func()) (wrapErr func(error) error, stop func()) {
	if testing.Testing() && os.Getenv("GOINFER_SWAP_GUARD") == "" {
		return func(err error) error { return err }, func() {}
	}
	if _, _, on := ThresholdBytes(); !on {
		return func(err error) error { return err }, func() {}
	}
	own, why := probe.SelfSwapReader()
	if read, cfg, first, ok := loadPressure(runtime.GOOS, probe.ReadPressure, own); ok {
		return armPressureBuild(src, cancel, read, cfg, first)
	}
	srcs, banner, on := Select(own, why, probe.SwapUsed)
	if !on {
		return func(err error) error { return err }, func() {}
	}
	return armBuild(src, cancel, srcs, banner)
}

// ArmBuild is StartBuild over one injected reader at the GOINFER_SWAP_GUARD threshold, as ArmLoad is StartLoad's.
func ArmBuild(src string, cancel func(), read decoder.SwapReader) (wrapErr func(error) error, stop func()) {
	threshold, thresholdMB, on := ThresholdBytes()
	if !on {
		return func(err error) error { return err }, func() {}
	}
	return armBuild(src, cancel, []Source{{Name: "swap", Read: read, Threshold: threshold}}, fmt.Sprintf("swap +%d MB over baseline", thresholdMB))
}

func armBuild(src string, cancel func(), srcs []Source, banner string) (wrapErr func(error) error, stop func()) {
	t := armTrip("swap guard (sidecar build)", "the sidecar .giw build of "+src, src, srcs, banner, cancel)
	wrap := func(err error) error {
		reason, tripped := t.reason("the sidecar .giw build of " + src)
		if err == nil || !tripped {
			return err
		}
		return fmt.Errorf("sidecar build aborted: %s, and the partial file was removed; free memory or use a smaller model or quant: %w (the build stopped with: %w)", reason, decoder.ErrLoadAborted, err)
	}
	return wrap, t.watch.Stop
}
