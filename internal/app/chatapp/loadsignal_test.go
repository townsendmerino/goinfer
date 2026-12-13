//go:build unix

package chatapp

import (
	"context"
	"errors"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

type writeFunc func([]byte) (int, error)

func (f writeFunc) Write(p []byte) (int, error) { return f(p) }

// A SIGTERM while chat's load writes the sidecar of a .gguf ends the load with an error and leaves no sidecar file, temporary
// or finished, beside the source; the signal's default action would end the process with the temporary file left behind.
// The signal is sent from the build's first write, once the temporary file exists, and that write returns only after the
// signal has been delivered, so the writes after it meet the cancelled load.
func TestLoadFromPath_aSignalDuringTheSidecarBuildLeavesNoTemporaryFile(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "moe.gguf")
	if err := testassets.WriteMoETinyGGUF(src); err != nil {
		t.Fatal(err)
	}
	var atSignal []string
	ctx := sidecar.WithTestHooks(context.Background(), sidecar.TestHooks{WrapSink: signalOnFirstWrite(t, func() {
		atSignal, _ = filepath.Glob(filepath.Join(dir, "*.tmp.giw"))
	})})
	s, err := loadFromPath(ctx, src, decoder.Options{Backend: "cpu", Quant: "int4"}, false, "")
	if err == nil {
		s.model.Close()
		t.Fatal("the load went on after SIGTERM")
	}
	if len(atSignal) == 0 {
		t.Error("VOID: no temporary sidecar existed when the signal was sent, so its removal shows nothing")
	}
	if left, _ := filepath.Glob(filepath.Join(dir, "*.giw*")); len(left) > 0 {
		t.Errorf("the interrupted load left %v beside the source (error: %v)", left, err)
	}
	if !errors.Is(err, context.Canceled) {
		t.Errorf("the load's error %v does not satisfy errors.Is(context.Canceled)", err)
	}
}

// signalOnFirstWrite is a sidecar.TestHooks.WrapSink whose first write calls before, sends SIGTERM to this process and
// returns once the signal has been delivered. The test's own subscription keeps the default action (ending the test
// binary) away whatever the code under test does, so a load that ignores the signal fails the test instead of killing it.
func signalOnFirstWrite(t *testing.T, before func()) func(io.Writer) io.Writer {
	t.Helper()
	got := make(chan os.Signal, 1)
	signal.Notify(got, syscall.SIGTERM)
	t.Cleanup(func() { signal.Stop(got) })
	var sent atomic.Bool
	return func(w io.Writer) io.Writer {
		return writeFunc(func(p []byte) (int, error) {
			n, err := w.Write(p)
			if sent.CompareAndSwap(false, true) {
				before()
				if kerr := syscall.Kill(os.Getpid(), syscall.SIGTERM); kerr != nil {
					t.Error(kerr)
				}
				select {
				case <-got:
				case <-time.After(10 * time.Second):
					t.Error("SIGTERM was not delivered within 10 s")
				}
				time.Sleep(100 * time.Millisecond) // the load's own subscription is served beside the test's
			}
			return n, err
		})
	}
}
