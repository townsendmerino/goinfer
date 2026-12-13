//go:build goinfer_testhooks

package modelload

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/fit"
	"github.com/townsendmerino/goinfer/internal/guard/swapguard"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// loadEvent is one message the load logged and the sidecar files (finished or temporary) beside the source at that moment.
type loadEvent struct {
	msg  string
	giws []string
}

// loadEvents records every message library code logs while the test runs, each with the .giw files in dir when it was
// written, so a test can say what was on disk when a line was printed.
type loadEvents struct {
	dir string
	mu  sync.Mutex
	evs []loadEvent
}

func (r *loadEvents) Enabled(context.Context, slog.Level) bool { return true }
func (r *loadEvents) WithAttrs([]slog.Attr) slog.Handler       { return r }
func (r *loadEvents) WithGroup(string) slog.Handler            { return r }
func (r *loadEvents) Handle(_ context.Context, rec slog.Record) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.evs = append(r.evs, loadEvent{rec.Message, giwFiles(r.dir)})
	return nil
}

// index is the position of the first message containing every one of parts, -1 for none.
func (r *loadEvents) index(parts ...string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.IndexFunc(r.evs, func(e loadEvent) bool {
		for _, p := range parts {
			if !strings.Contains(e.msg, p) {
				return false
			}
		}
		return true
	})
}

// reset forgets the messages so far.
func (r *loadEvents) reset() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.evs = nil
}

func (r *loadEvents) String() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var b strings.Builder
	for i, e := range r.evs {
		fmt.Fprintf(&b, "  [%d] %s  (sidecar files: %v)\n", i, e.msg, e.giws)
	}
	return b.String()
}

// giwFiles lists every file in dir whose name contains ".giw": a sidecar, its temporary, or its marker.
func giwFiles(dir string) []string {
	ents, _ := os.ReadDir(dir)
	var out []string
	for _, e := range ents {
		if strings.Contains(e.Name(), ".giw") {
			out = append(out, e.Name())
		}
	}
	return out
}

// moeSource writes the in-test MoE .gguf (testassets.WriteMoETinyGGUF) into a fresh directory and records the load's log
// there. Its expert projections span whole pages at the host's page size, so the working-set prediction prices them.
func moeSource(t *testing.T) (src string, rec *loadEvents) {
	t.Helper()
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	dir := t.TempDir()
	src = filepath.Join(dir, "moe.gguf")
	if err := testassets.WriteMoETinyGGUF(src); err != nil {
		t.Fatal(err)
	}
	rec = &loadEvents{dir: dir}
	logs.Set(slog.New(rec))
	t.Cleanup(func() { logs.Set(nil) })
	return src, rec
}

// A default load of a MoE .gguf whose working-set prediction is under the floor is refused with that refusal, about the
// source file, before its sidecar build starts: no transcode line is printed and no sidecar file, temporary or finished,
// ever exists.
func TestLoad_slowMoEIsRefusedBeforeTheSidecarIsWritten(t *testing.T) {
	src, rec := moeSource(t)
	opts := decoder.Options{Backend: "cpu", Quant: "int4"}
	decoder.SetMoESlowFloorForTest(&opts, 1e18)
	res, err := Load(context.Background(), Request{Spec: src, Opts: opts})
	if err == nil {
		res.Model.Close()
		t.Fatalf("a load predicted under the floor succeeded; log:\n%s", rec)
	}
	msg := err.Error()
	if !strings.Contains(msg, "moe.gguf's paged-MoE working set predicts") || !strings.Contains(msg, "--accept-slow") {
		t.Errorf("the error is not the working-set refusal about the source file: %v", err)
	}
	for _, not := range []string{"sidecar cache (", "self-check", "-direct-load", ".tmp.giw"} {
		if strings.Contains(msg, not) {
			t.Errorf("the refusal reads as a failed sidecar build (%q): %v", not, err)
		}
	}
	if i := rec.index("sidecar: transcoding"); i >= 0 {
		t.Errorf("the sidecar build started before the refusal; log:\n%s", rec)
	}
	for _, e := range rec.evs {
		if len(e.giws) > 0 {
			t.Fatalf("a sidecar file existed during a load that was refused (%v at %q)", e.giws, e.msg)
		}
	}
	if left := giwFiles(filepath.Dir(src)); len(left) > 0 {
		t.Errorf("the refused load left %v beside the source", left)
	}
}

// With --accept-slow the same load is not refused before the write: it builds its sidecar and loads.
func TestLoad_acceptSlowBuildsTheSidecarOfASlowMoE(t *testing.T) {
	src, rec := moeSource(t)
	opts := decoder.Options{Backend: "cpu", Quant: "int4", AcceptSlowMoE: true}
	decoder.SetMoESlowFloorForTest(&opts, 1e18)
	res, err := Load(context.Background(), Request{Spec: src, Opts: opts})
	if err != nil {
		t.Fatalf("--accept-slow load: %v\nlog:\n%s", err, rec)
	}
	defer res.Model.Close()
	if !strings.HasSuffix(res.LoadPath, ".giw") {
		t.Errorf("loaded %s, want the sidecar", res.LoadPath)
	}
}

// A default CPU load whose mapped weights are larger than available memory says so, with both figures, before the build's
// first line and before any sidecar file exists, and then loads. The fit guard is off so that the tiny fixture's KV and
// scratch do not refuse the load at an available reading smaller than its weights; the figures' wording is
// TestMappedOverMemoryWarning_statesBothFigures' (package mem), since both round to 0.00 GiB here. With room for the
// weights the load says nothing.
func TestLoad_warnsBeforeTheSidecarIsWrittenWhenWeightsExceedMemory(t *testing.T) {
	t.Setenv("GOINFER_NO_FIT_GUARD", "1") // the build's self-check is a load of its own, with its own options
	opts := decoder.Options{Backend: "cpu", Quant: "int4"}
	warning := []string{"warning: moe.gguf", "sidecar .giw of ~", "of memory is available"}

	src, rec := moeSource(t)
	const avail = 64 << 10
	t.Cleanup(decoder.SetHostRAMAvailableForTest(avail))
	res, err := Load(context.Background(), Request{Spec: src, Opts: opts})
	if err != nil {
		t.Fatalf("the load must go on after the warning: %v\nlog:\n%s", err, rec)
	}
	defer res.Model.Close()
	if !strings.HasSuffix(res.LoadPath, ".giw") {
		t.Fatalf("loaded %s, want the sidecar", res.LoadPath)
	}
	if fi, err := os.Stat(res.LoadPath); err != nil || fi.Size() <= avail {
		t.Fatalf("the sidecar (%v, %v) is not larger than the %d bytes this test calls available", fi, err, avail)
	}
	warn, build := rec.index(warning...), rec.index("sidecar: transcoding")
	if warn < 0 || build < 0 {
		t.Fatalf("warning at %d, transcode line at %d: want both; log:\n%s", warn, build, rec)
	}
	if warn > build {
		t.Errorf("the warning (message %d) came after the build's first line (message %d); log:\n%s", warn, build, rec)
	}
	if on := rec.evs[warn].giws; len(on) > 0 {
		t.Errorf("sidecar files %v existed when the warning was printed", on)
	}
	if line := rec.evs[build].msg; !strings.Contains(line, "MB on disk") && !strings.Contains(line, "GB on disk") {
		t.Errorf("the transcode line does not state the projected size: %q", line)
	}
	if i := rec.index("stream-weights:"); i >= 0 {
		t.Errorf("a default load, which streams nothing, logged a line labelled stream-weights: %q", rec.evs[i].msg)
	}

	src, rec = moeSource(t)
	t.Cleanup(decoder.SetHostRAMAvailableForTest(64 << 30))
	roomy, err := Load(context.Background(), Request{Spec: src, Opts: opts})
	if err != nil {
		t.Fatalf("load with room: %v", err)
	}
	roomy.Model.Close()
	if i := rec.index(warning...); i >= 0 {
		t.Errorf("with 64 GiB available the load warned: %q", rec.evs[i].msg)
	}
}

// A load the .giw guard will refuse (KV and scratch against available memory) is refused with that refusal before the
// sidecar is written, not after.
func TestLoad_giwGuardRefusesBeforeTheSidecarIsWritten(t *testing.T) {
	src, rec := moeSource(t)
	t.Cleanup(decoder.SetHostRAMAvailableForTest(512 << 20)) // under the guard's margin: no context fits
	res, err := Load(context.Background(), Request{Spec: src, Opts: decoder.Options{Backend: "cpu", Quant: "int4"}})
	if err == nil {
		res.Model.Close()
		t.Fatalf("a load with 512 MiB available succeeded; log:\n%s", rec)
	}
	if !strings.Contains(err.Error(), "currently-available memory") || strings.Contains(err.Error(), "sidecar cache (") {
		t.Errorf("the error is not the .giw guard's refusal: %v", err)
	}
	if i := rec.index("sidecar: transcoding"); i >= 0 {
		t.Errorf("the sidecar build started before the refusal; log:\n%s", rec)
	}
	if left := giwFiles(filepath.Dir(src)); len(left) > 0 {
		t.Errorf("the refused load left %v beside the source", left)
	}
}

// A safetensors directory's load the .giw guard will refuse is refused with that refusal before its sidecar is written: it
// neither builds the sidecar nor falls back to the direct load.
func TestLoad_dirGIWGuardRefusesBeforeTheSidecarIsWritten(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	root := t.TempDir()
	src := filepath.Join(root, "llama-tiny")
	if err := os.CopyFS(src, os.DirFS("../../../testdata/llama-tiny")); err != nil {
		t.Fatal(err)
	}
	opts := decoder.Options{Backend: "cpu", Quant: "int8"}
	if route, err := routeFor(src, opts, false); err != nil || route != routeDirSidecar {
		t.Fatalf("VOID: %s routes %v (%v), want the directory's sidecar route", src, route, err)
	}
	rec := &loadEvents{dir: root}
	logs.Set(slog.New(rec))
	t.Cleanup(func() { logs.Set(nil) })
	origLoad, origTok := firstLoad, tokenizerFor
	t.Cleanup(func() { firstLoad, tokenizerFor = origLoad, origTok })
	tokenizerFor = func(string) (*tokenizer.Tokenizer, error) { return nil, nil } // the fixture carries no tokenizer.json
	loads := 0
	firstLoad = func(path string, o decoder.Options, advice string) (*decoder.Model, error) {
		loads++
		return origLoad(path, o, advice)
	}
	t.Cleanup(decoder.SetHostRAMAvailableForTest(512 << 20)) // under the guard's margin: no context fits
	res, err := Load(context.Background(), Request{Spec: src, Opts: opts})
	if err == nil {
		res.Model.Close()
		t.Fatalf("a load with 512 MiB available succeeded; log:\n%s", rec)
	}
	if !strings.Contains(err.Error(), "currently-available memory") || !strings.Contains(err.Error(), src) {
		t.Errorf("the error is not the .giw guard's refusal about the directory: %v", err)
	}
	if loads != 0 {
		t.Errorf("the refused directory was loaded directly %d time(s)", loads)
	}
	if i := rec.index("sidecar: transcoding"); i >= 0 {
		t.Errorf("the sidecar build started before the refusal; log:\n%s", rec)
	}
	if left := giwFiles(root); len(left) > 0 {
		t.Errorf("the refused load left %v beside the directory", left)
	}
}

// The swap tripwire is armed for the sidecar build before the build's first line and before any sidecar file exists; a
// trip after the build's first write cancels the build, the load returns the guard's abort without loading, and the
// temporary file that write made is removed. A second load builds the sidecar under a watch armed before the transcode
// line.
func TestLoad_swapGuardIsArmedBeforeTheSidecarBuild(t *testing.T) {
	src, rec := moeSource(t)
	opts := decoder.Options{Backend: "cpu", Quant: "int4"}
	var armedAt []int // the count of messages logged when the watch was armed
	var filesAtArm, filesAtTrip []string
	stopped := 0
	var tripNow func() // the armed watch's cancel, when the watch is one that trips
	// The build's first write goes through, then the watch trips: every later write meets a cancelled build.
	ctx := sidecar.WithTestHooks(context.Background(), sidecar.TestHooks{WrapSink: func(w io.Writer) io.Writer {
		return sinkFunc(func(p []byte) (int, error) {
			n, err := w.Write(p)
			if trip := tripNow; trip != nil {
				tripNow = nil
				filesAtTrip = giwFiles(filepath.Dir(src))
				trip()
			}
			return n, err
		})
	}})
	watch := func(trip bool) func(string, func()) (func(error) error, func()) {
		return func(path string, cancel func()) (func(error) error, func()) {
			if path != src {
				t.Errorf("the build watch was armed for %s, want the source %s", path, src)
			}
			rec.mu.Lock()
			armedAt = append(armedAt, len(rec.evs))
			rec.mu.Unlock()
			filesAtArm = giwFiles(filepath.Dir(src))
			if trip {
				tripNow = cancel
			}
			wrap := func(err error) error {
				if err != nil && trip {
					return fmt.Errorf("TRIPPED-BUILD: %w", decoder.ErrLoadAborted)
				}
				return err
			}
			return wrap, func() { stopped++ }
		}
	}

	origLoad := firstLoad
	t.Cleanup(func() { firstLoad = origLoad })
	loads := 0
	firstLoad = func(path string, o decoder.Options, advice string) (*decoder.Model, error) {
		loads++
		return origLoad(path, o, advice)
	}
	_, err := Load(ctx, Request{Spec: src, Opts: opts, startBuildGuard: watch(true)})
	if !errors.Is(err, decoder.ErrLoadAborted) || !strings.Contains(fmt.Sprint(err), "TRIPPED-BUILD") {
		t.Fatalf("a tripped build watch returned %v, want the guard's abort; log:\n%s", err, rec)
	}
	if len(armedAt) != 1 || stopped != 1 {
		t.Fatalf("the build watch was armed %d times and stopped %d, want once each", len(armedAt), stopped)
	}
	if loads != 0 {
		t.Errorf("the model was loaded %d times after its sidecar build was aborted", loads)
	}
	if len(filesAtArm) > 0 {
		t.Errorf("sidecar files %v existed when the build watch was armed", filesAtArm)
	}
	if !slices.ContainsFunc(filesAtTrip, func(name string) bool { return strings.HasSuffix(name, ".tmp.giw") }) {
		t.Errorf("at the trip the directory held %v: want the build's temporary sidecar, or the removal below shows nothing", filesAtTrip)
	}
	if left := giwFiles(filepath.Dir(src)); len(left) > 0 {
		t.Errorf("the aborted build left %v beside the source", left)
	}

	armedAt, stopped = nil, 0
	rec.reset()
	res, err := Load(ctx, Request{Spec: src, Opts: opts, startBuildGuard: watch(false)})
	if err != nil {
		t.Fatalf("load: %v\nlog:\n%s", err, rec)
	}
	res.Model.Close()
	build := rec.index("sidecar: transcoding")
	if len(armedAt) != 1 || stopped != 1 || build < 0 || armedAt[0] > build {
		t.Errorf("armed at message %v (stopped %d), transcode line at %d: want the watch armed once, before that line, and stopped; log:\n%s",
			armedAt, stopped, build, rec)
	}
	if len(filesAtArm) > 0 {
		t.Errorf("sidecar files %v existed when the build watch was armed", filesAtArm)
	}

	armedAt = nil
	res, err = Load(context.Background(), Request{Spec: src, Opts: opts, startBuildGuard: watch(false)})
	if err != nil {
		t.Fatalf("second load: %v", err)
	}
	res.Model.Close()
	if len(armedAt) != 0 {
		t.Errorf("a load that found its sidecar built armed the build watch %d times", len(armedAt))
	}
}

// sinkFunc is an io.Writer over a function.
type sinkFunc func([]byte) (int, error)

func (f sinkFunc) Write(p []byte) (int, error) { return f(p) }

// The build watch the load arms in production (swapguard.ArmBuild, here over a reader that reports swap growth once the
// build has written its first bytes) trips while the sidecar is half written: the temporary file that existed at the trip
// is removed, the load returns the guard's abort about the build, and nothing is loaded. It waits on the watch's own
// sampling period, a few seconds.
func TestLoad_swapGuardTripDuringTheBuildRemovesThePartialSidecar(t *testing.T) {
	src, rec := moeSource(t)
	t.Setenv("GOINFER_SWAP_GUARD", "500")
	var wrote atomic.Bool
	tripped := make(chan struct{})
	var atTrip []string
	read := func() (int64, bool) {
		if wrote.Load() {
			return 2 << 30, true
		}
		return 1 << 30, true
	}
	guard := func(path string, cancel func()) (func(error) error, func()) {
		return swapguard.ArmBuild(path, func() {
			atTrip = giwFiles(filepath.Dir(src))
			cancel()
			close(tripped)
		}, read)
	}
	// The build's first write goes through, then waits for the trip: every later write meets a cancelled build.
	ctx := sidecar.WithTestHooks(context.Background(), sidecar.TestHooks{WrapSink: func(w io.Writer) io.Writer {
		return sinkFunc(func(p []byte) (int, error) {
			n, err := w.Write(p)
			if wrote.CompareAndSwap(false, true) {
				select {
				case <-tripped:
				case <-time.After(30 * time.Second):
					t.Error("the build watch did not trip within 30 s of the build's first write")
				}
			}
			return n, err
		})
	}})
	origLoad := firstLoad
	t.Cleanup(func() { firstLoad = origLoad })
	loads := 0
	firstLoad = func(path string, o decoder.Options, advice string) (*decoder.Model, error) {
		loads++
		return origLoad(path, o, advice)
	}

	res, err := Load(ctx, Request{Spec: src, Opts: decoder.Options{Backend: "cpu", Quant: "int4"}, startBuildGuard: guard})
	if err == nil {
		res.Model.Close()
		t.Fatalf("a build whose watch tripped loaded; log:\n%s", rec)
	}
	if !errors.Is(err, decoder.ErrLoadAborted) {
		t.Errorf("the load returned %v, want an error satisfying errors.Is(decoder.ErrLoadAborted)", err)
	}
	for _, want := range []string{"sidecar build aborted", "swap grew 1.07 GB over baseline", "moe.gguf", "the partial file was removed"} {
		if !strings.Contains(fmt.Sprint(err), want) {
			t.Errorf("the abort %q does not state %q", err, want)
		}
	}
	if !slices.ContainsFunc(atTrip, func(name string) bool { return strings.HasSuffix(name, ".tmp.giw") }) {
		t.Errorf("at the trip the directory held %v: want the build's temporary sidecar, or the removal below shows nothing", atTrip)
	}
	if left := giwFiles(filepath.Dir(src)); len(left) > 0 {
		t.Errorf("the aborted build left %v beside the source", left)
	}
	if loads != 0 {
		t.Errorf("the model was loaded %d times after its sidecar build was aborted", loads)
	}
}

// A sidecar build stopped by the swap guard inside the automatic streaming retry is still the guard's abort to a caller
// that asks errors.Is(err, decoder.ErrLoadAborted), beside the fit decline that started the retry.
func TestLoad_streamingRetryKeepsTheBuildAbort(t *testing.T) {
	src, _ := moeSource(t)
	origLoad := firstLoad
	t.Cleanup(func() { firstLoad = origLoad })
	firstLoad = func(string, decoder.Options, string) (*decoder.Model, error) {
		return nil, fit.NewDeclineError("does not fit resident RAM", true)
	}
	guard := func(_ string, cancel func()) (func(error) error, func()) {
		cancel()
		return func(err error) error {
			if err != nil {
				return fmt.Errorf("TRIPPED-BUILD: %w", decoder.ErrLoadAborted)
			}
			return nil
		}, func() {}
	}
	_, err := Load(context.Background(), Request{Spec: src, Opts: decoder.Options{Backend: "cpu", Quant: "int4"}, DirectLoad: true, startBuildGuard: guard})
	if err == nil {
		t.Fatal("the load succeeded")
	}
	if !errors.Is(err, decoder.ErrLoadAborted) {
		t.Errorf("the retry's aborted build is lost to errors.Is(decoder.ErrLoadAborted): %v", err)
	}
	if _, ok := errors.AsType[*fit.FitDeclineError](err); !ok {
		t.Errorf("the fit decline that started the retry is lost: %v", err)
	}
	if left := giwFiles(filepath.Dir(src)); len(left) > 0 {
		t.Errorf("the aborted retry left %v beside the source", left)
	}
}
