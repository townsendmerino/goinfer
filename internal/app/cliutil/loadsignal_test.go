//go:build unix

package cliutil

import (
	"bytes"
	"context"
	"errors"
	"os"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// A SIGTERM to the process cancels the load's context, which the load's sidecar build observes, and says so.
func TestLoadContext_aSignalCancelsTheLoad(t *testing.T) {
	var out syncBuffer
	ctx, stop := LoadContext(context.Background(), &out)
	defer stop()
	if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case <-ctx.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("SIGTERM did not cancel the load's context")
	}
	if !errors.Is(ctx.Err(), context.Canceled) {
		t.Errorf("ctx.Err() = %v, want context.Canceled", ctx.Err())
	}
	deadline := time.Now().Add(10 * time.Second)
	for !strings.Contains(out.String(), "interrupted: stopping the load") && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if !strings.Contains(out.String(), "interrupted: stopping the load") {
		t.Errorf("the interrupt was not reported; wrote %q", out.String())
	}
}

// Neither stop with no signal nor a parent cancelled first reports an interrupt.
func TestLoadContext_stopAndParentCancelAreQuiet(t *testing.T) {
	var out syncBuffer
	_, stop := LoadContext(context.Background(), &out)
	stop()
	stop()
	parent, cancel := context.WithCancel(context.Background())
	ctx, stop2 := LoadContext(parent, &out)
	defer stop2()
	cancel()
	<-ctx.Done()
	time.Sleep(20 * time.Millisecond)
	if out.String() != "" {
		t.Errorf("no signal arrived, yet LoadContext wrote %q", out.String())
	}
}
