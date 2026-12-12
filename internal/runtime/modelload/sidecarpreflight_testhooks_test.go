//go:build goinfer_testhooks

package modelload

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/internal/testassets"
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
	if i := rec.index("stream-weights: transcoding"); i >= 0 {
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
	warn, build := rec.index(warning...), rec.index("stream-weights: transcoding")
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
	if i := rec.index("stream-weights: transcoding"); i >= 0 {
		t.Errorf("the sidecar build started before the refusal; log:\n%s", rec)
	}
	if left := giwFiles(filepath.Dir(src)); len(left) > 0 {
		t.Errorf("the refused load left %v beside the source", left)
	}
}

// The swap tripwire is armed for the sidecar build before the build's first line and before any sidecar file exists; a
// trip cancels the build, the load returns the guard's abort without loading, and nothing is left on disk. A second load,
// which finds the sidecar built, arms no build watch.
func TestLoad_swapGuardIsArmedBeforeTheSidecarBuild(t *testing.T) {
	src, rec := moeSource(t)
	opts := decoder.Options{Backend: "cpu", Quant: "int4"}
	var armedAt []int // the count of messages logged when the watch was armed
	var filesAtArm []string
	stopped := 0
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
				cancel()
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
	_, err := Load(context.Background(), Request{Spec: src, Opts: opts, startBuildGuard: watch(true)})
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
	if left := giwFiles(filepath.Dir(src)); len(left) > 0 {
		t.Errorf("the aborted build left %v beside the source", left)
	}

	armedAt, stopped = nil, 0
	rec.reset()
	res, err := Load(context.Background(), Request{Spec: src, Opts: opts, startBuildGuard: watch(false)})
	if err != nil {
		t.Fatalf("load: %v\nlog:\n%s", err, rec)
	}
	res.Model.Close()
	build := rec.index("stream-weights: transcoding")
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
