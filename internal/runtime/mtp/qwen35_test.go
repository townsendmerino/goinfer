package mtp

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

func TestLoadQwen35Safetensors_errNoMTP(t *testing.T) {
	dir := t.TempDir()
	// Write a valid safetensors file with no mtp.* tensors.
	header := map[string]any{
		"model.norm.weight": map[string]any{
			"dtype":        "F32",
			"shape":        []int{4},
			"data_offsets": [2]int{0, 16},
		},
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	buf := make([]byte, 8+len(hdrBytes)+16)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}

	arch := &darch.Architecture{Qwen35: &archparts.Qwen35Params{}, HiddenDim: 4}
	_, err = LoadQwen35Safetensors(dir, arch)
	if !errors.Is(err, ErrNoMTP) {
		t.Fatalf("LoadQwen35Safetensors = %v, want ErrNoMTP", err)
	}
}

func TestRunSpecLoop_validation(t *testing.T) {
	ctx := context.Background()
	if _, err := RunSpecLoop(ctx, nil, nil, []int{1}, 4, 1, nil, nil); err == nil {
		t.Fatal("expected error for nil weights")
	}
	w := &Qwen35Weights{Hidden: 4, NumH: 1, NumKV: 1, HeadDim: 4, Inter: 4}
	if _, err := RunSpecLoop(ctx, nil, w, nil, 4, 1, nil, nil); err == nil {
		t.Fatal("expected error for empty prompt")
	}
	stats, err := RunSpecLoop(ctx, nil, w, []int{1}, 0, 1, nil, nil)
	if err != nil || stats != (SpecStats{}) {
		t.Fatalf("maxTokens=0: stats=%+v err=%v, want zero/nil", stats, err)
	}
}

func TestQwen35State_truncate(t *testing.T) {
	w := &Qwen35Weights{Hidden: 8, NumH: 2, NumKV: 1, HeadDim: 4, Inter: 16}
	st := NewQwen35State(w)
	st.Pos = 5
	st.Truncate(3)
	if st.Pos != 3 {
		t.Fatalf("Pos = %d, want 3", st.Pos)
	}
	st.Truncate(10) // never advances past current Pos
	if st.Pos != 3 {
		t.Fatalf("Pos = %d, want 3", st.Pos)
	}
	st.Truncate(-1)
	if st.Pos != 0 {
		t.Fatalf("Pos = %d, want 0", st.Pos)
	}
}
