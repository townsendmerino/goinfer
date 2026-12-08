package qwen4

import (
	"path/filepath"
	"testing"

	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

func TestGatherNgramRow_diskPagedMatchesInMemory(t *testing.T) {
	stPath := filepath.Join("..", "..", "..", "decoder", "testdata", "qwen4-moe-tiny", "model.safetensors")
	st, err := safetensors.OpenSafetensors(stPath)
	if err != nil {
		t.Fatalf("open safetensors: %v", err)
	}
	defer st.Close()

	const tensorName = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
	ten, err := st.Tensor(tensorName)
	if err != nil {
		t.Fatalf("tensor %s: %v", tensorName, err)
	}
	if len(ten.Shape) != 2 {
		t.Fatalf("unexpected shape %v", ten.Shape)
	}
	rows, cols := int(ten.Shape[0]), int(ten.Shape[1])
	full, err := st.TensorF32(tensorName)
	if err != nil {
		t.Fatalf("read f32: %v", err)
	}

	inMem := &archparts.Qwen4PLEWeights{
		HeadDim:    cols,
		NgramRows:  rows,
		NgramTable: full,
	}
	// Single-shard disk-paged lookup.
	singleDisk := &archparts.Qwen4PLEWeights{
		HeadDim:   cols,
		NgramRows: rows,
		DiskShards: []archparts.Qwen4NgramShard{
			{Tensor: ten, RowStart: 0, Rows: int64(rows), Cols: cols},
		},
	}

	want := make([]float32, cols)
	got := make([]float32, cols)
	for _, row := range []int64{0, 1, int64(rows / 2), int64(rows - 1)} {
		gatherNgramRow(want, inMem, row)
		gatherNgramRow(got, singleDisk, row)
		for i := range cols {
			if got[i] != want[i] {
				t.Fatalf("row %d col %d: disk=%g want=%g", row, i, got[i], want[i])
			}
		}
	}
}
