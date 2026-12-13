package cliutil

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"sync"
	"syscall"
)

// LoadContext is parent, cancelled at the first SIGINT or SIGTERM, for a binary's startup load. Without it the signal's
// default action ends the process in the middle of a sidecar build, and its model-sized temporary file stays on disk until
// the same load runs again; with it the build sees the cancelled context at its next write and removes that file (the
// transcode's error path). The first signal also writes a line to out and gives both signals their default action back, so
// a second one ends the process at once. stop releases the signals; call it once the load has returned.
func LoadContext(parent context.Context, out io.Writer) (ctx context.Context, stop func()) {
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
	ctx, cancel := context.WithCancel(parent)
	done := make(chan struct{})
	go func() {
		select {
		case <-sig: // only a signal reaches here, so only a signal prints
			signal.Stop(sig)
			fmt.Fprintln(out, "interrupted: stopping the load and removing what it wrote (interrupt again to exit at once)")
			cancel()
		case <-done:
		}
	}()
	var once sync.Once
	return ctx, func() {
		once.Do(func() {
			signal.Stop(sig)
			close(done)
			cancel()
		})
	}
}
