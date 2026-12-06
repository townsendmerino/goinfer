//go:build unix

package serveapp

import (
	"context"
	"flag"
	"net/http"
	"os"
	"syscall"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// TestWatchShutdown_wideCPUBatchCheckpoints: SIGINT on a server running more generations at once than the batch
// histogram has sizes (-cpu-batch on -max-concurrent 20) prints its stats and still writes the session checkpoint.
// Needs a small model: GOINFER_SERVE_MODEL=<.gguf>.
func TestWatchShutdown_wideCPUBatchCheckpoints(t *testing.T) {
	path := os.Getenv("GOINFER_SERVE_MODEL")
	if path == "" {
		t.Skip("set GOINFER_SERVE_MODEL=<.gguf> for the shutdown test")
	}
	dir := t.TempDir()
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	sf := registerFlags(fs)
	if err := fs.Parse([]string{"-cpu-batch", "on"}); err != nil {
		t.Fatal(err)
	}
	cfg := config{models: modelFlag{{name: "m", path: path}}, load: loadflags.Flags{Backend: "cpu", Quant: "int8int8"},
		cpuBatch: sf.cfg.cpuBatch, maxConcurrent: 20, kvSessions: 20, sessionDir: dir}
	srv, err := newServer(cfg)
	if err != nil {
		t.Fatalf("newServer: %v", err)
	}
	lm := srv.models["m"]
	if lm.concurrent <= 16 || !lm.model.CPUBatchActive() {
		t.Skipf("the model did not run batched at concurrency 20 (concurrent=%d, batched=%v)", lm.concurrent, lm.model.CPUBatchActive())
	}
	_, cancel := context.WithCancelCause(context.Background())
	_, done := watchShutdown(srv, cfg, &http.Server{}, cancel, func() {})
	_ = syscall.Kill(os.Getpid(), syscall.SIGINT)
	select {
	case <-done:
	case <-time.After(60 * time.Second):
		t.Fatal("shutdown did not finish")
	}
	if _, err := os.Stat(sessionSubdir(dir, lm.fp, lm.name)); err != nil {
		t.Fatalf("the session checkpoint was not written: %v", err)
	}
}
