//go:build gpu && goinfer_testhooks

package webgpu

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
)

// A model whose prompts may carry image or audio rows never runs the block kernel, for its text prompts either; a text model
// with the same head width does. Both have it switched on.
func TestAttnRowBlock_mediaModelsKeepTheRowKernel(t *testing.T) {
	if _, err := New(); err != nil {
		t.Skipf("no WebGPU adapter: %v", err)
	}
	for _, f := range []struct {
		dir   string
		block bool
	}{{"llama-tiny", true}, {"qwen25vl-tiny", false}, {"voxtral-tiny", false}} {
		t.Run(f.dir, func(t *testing.T) {
			m, err := decoder.Load(filepath.Join("..", "..", "testdata", f.dir), decoder.Options{Backend: "webgpu", Quant: "int4", ResidentContext: 96})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			rd, ok := m.ResidentForwardForTest().(*residentDecoder)
			if !ok {
				t.Fatalf("the resident is a %T", m.ResidentForwardForTest())
			}
			*kernels.ContextW4InOrder(rd.c), *kernels.ContextAttnRowBlock(rd.c) = true, true
			rows, mrope := make([][]float32, 40), make([][3]int, 40)
			for i := range rows {
				rows[i], mrope[i] = m.EmbedResidentForTest(i+1), [3]int{i, i, i}
			}
			if _, err := rd.PrefillLast(context.Background(), rows, 0); err != nil {
				t.Fatal(err)
			}
			if rd.mropeAxis(1) != nil && mropePrefillBackends[rd.c.Backend()] {
				if _, err := rd.PrefillMRoPELast(context.Background(), rows, 0, mrope); err != nil {
					t.Fatal(err)
				}
			}
			if ran := kernels.ContextAttnRowBlockRan(rd.c); ran != f.block {
				t.Errorf("the block kernel ran: %v, want %v", ran, f.block)
			}
		})
	}
}
