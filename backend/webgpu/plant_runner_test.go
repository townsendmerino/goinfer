//go:build gpu && goinfer_testhooks

package webgpu

import (
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
)

// plantRunner replaces rd's decode runner with one built over a copy of rd.rm that mod changes, so a parity test can plant
// a wiring defect without a package-global hook. The copy shares rd.rm's weights and KV; rd.rm itself is left as loaded,
// and later verify runners (ForwardN) are built over the copy too. Single-slot models only.
func plantRunner(t *testing.T, rd *residentDecoder, mod func(*kernels.RunModel)) {
	t.Helper()
	if len(rd.slots) > 1 {
		t.Fatal("plantRunner: a model on more than one KV slot")
	}
	rm := rd.rm
	rm.Layers = slices.Clone(rm.Layers)
	mod(&rm)
	r, err := rd.runnerFor(rm)
	if err != nil {
		t.Fatalf("plantRunner: build the planted runner: %v", err)
	}
	for i := 1; i < len(rd.batch); i++ {
		rd.batch[i].Release()
	}
	rd.runner.Release()
	rd.runner, rd.batch = r, nil
	rd.newRunner = func() (*DecodeRunner, error) { return rd.runnerFor(rm) }
	rd.Reset()
}
