//go:build goinfer_testhooks

package modelload

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// A safetensors directory whose sidecar build is cancelled (an interrupted load) ends the load with the cancellation: it
// does not fall back to the direct load, as a build that failed for any other reason does, and leaves no sidecar file.
func TestLoad_aCancelledDirSidecarBuildDoesNotFallBackToTheDirectLoad(t *testing.T) {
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
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	wrote := false
	ctx = sidecar.WithTestHooks(ctx, sidecar.TestHooks{WrapSink: func(w io.Writer) io.Writer {
		return sinkFunc(func(p []byte) (int, error) {
			n, err := w.Write(p)
			if !wrote {
				wrote = true
				cancel()
			}
			return n, err
		})
	}})
	origLoad, origTok := firstLoad, tokenizerFor
	t.Cleanup(func() { firstLoad, tokenizerFor = origLoad, origTok })
	tokenizerFor = func(string) (*tokenizer.Tokenizer, error) { return nil, nil } // the fixture carries no tokenizer.json
	loads := 0
	firstLoad = func(path string, o decoder.Options, advice string) (*decoder.Model, error) {
		loads++
		return origLoad(path, o, advice)
	}
	res, err := Load(ctx, Request{Spec: src, Opts: opts})
	if err == nil {
		res.Model.Close()
	}
	if !wrote {
		t.Fatal("VOID: the sidecar build never wrote, so nothing was cancelled mid-build")
	}
	if !errors.Is(err, context.Canceled) || loads != 0 {
		t.Errorf("a cancelled sidecar build returned %v after %d direct load(s), want the cancellation and none", err, loads)
	}
	if left := append(giwFiles(root), giwFiles(src)...); len(left) > 0 {
		t.Errorf("the cancelled build left %v", left)
	}
}

// A load whose context is cancelled while the model loads (a direct build observes no context) is closed and returns the
// cancellation, so an interrupted chat or serve does not go on to run it.
func TestLoad_aCancelDuringTheLoadReturnsTheCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	origLoad, origTok := firstLoad, tokenizerFor
	t.Cleanup(func() { firstLoad, tokenizerFor = origLoad, origTok })
	tokenizerFor = func(string) (*tokenizer.Tokenizer, error) { return nil, nil } // the fixture carries no tokenizer.json
	firstLoad = func(path string, o decoder.Options, advice string) (*decoder.Model, error) {
		cancel()
		return origLoad(path, o, advice)
	}
	res, err := Load(ctx, Request{Spec: "../../../testdata/llama-tiny", Opts: decoder.Options{Backend: "cpu", Quant: "int8"}, DirectLoad: true})
	if err == nil {
		res.Model.Close()
		t.Fatal("a load cancelled while it loaded returned a model")
	}
	if !errors.Is(err, context.Canceled) {
		t.Errorf("the load returned %v, want an error satisfying errors.Is(context.Canceled)", err)
	}
}
