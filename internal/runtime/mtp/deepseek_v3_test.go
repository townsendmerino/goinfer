package mtp

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

func TestLoadDeepSeekV3Safetensors_errNoMTP(t *testing.T) {
	dir := t.TempDir()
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

	arch := &darch.Architecture{MLA: &archparts.MLAParams{}, HiddenDim: 4, NumLayers: 4}
	_, err = LoadDeepSeekV3Safetensors(dir, arch)
	if !errors.Is(err, ErrNoMTP) {
		t.Fatalf("LoadDeepSeekV3Safetensors = %v, want ErrNoMTP", err)
	}
}

func TestDeepSeekV3State_truncate(t *testing.T) {
	w := &DeepSeekV3Weights{Hidden: 8, NumH: 2, KVLoRARank: 4, QKNope: 4, QKRope: 2, VHead: 4, DenseInter: 8}
	st := NewDeepSeekV3State(w)
	st.Pos = 6
	st.Truncate(2)
	if st.Pos != 2 {
		t.Fatalf("Pos = %d, want 2", st.Pos)
	}
	st.Truncate(10)
	if st.Pos != 2 {
		t.Fatalf("Pos = %d, want 2", st.Pos)
	}
	st.Truncate(-3)
	if st.Pos != 0 {
		t.Fatalf("Pos = %d, want 0", st.Pos)
	}
}

func TestRouteDeepSeekExperts_groupLimitedSigmoid(t *testing.T) {
	// 4 experts in 2 groups of 2: group 0 = [0.1, 0.2], group 1 = [2.0, -1.0].
	// With topk_group=1 and sum-of-top-2, group 1 has higher sum (sig(2)+sig(-1) > sig(0.1)+sig(0.2)).
	// Bias shifts expert 0 up by +5 so group 0 wins selection, while weights still come from unbiased sigmoids.
	logits := []float32{0.1, 0.2, 2.0, -1.0}
	bias := []float32{5.0, 0.0, 0.0, 0.0}
	moe := &darch.MoEConfig{
		NumExperts:    4,
		TopK:          2,
		RouterSigmoid: true,
		NormTopKProb:  true,
		RoutedScale:   2.5,
		NGroup:        2,
		TopkGroup:     1,
	}
	idx, wts := routeDeepSeekExperts(logits, bias, moe)
	if !slices.Equal(idx, []int{0, 1}) {
		t.Fatalf("idx = %v, want [0 1]", idx)
	}
	sum := wts[0] + wts[1]
	if math.Abs(float64(sum-2.5)) > 1e-5 {
		t.Fatalf("sum(wts) = %v, want 2.5 (NormTopKProb * RoutedScale)", sum)
	}
}

func TestRunDeepSeekV3SpecLoop_validation(t *testing.T) {
	ctx := context.Background()
	if _, err := RunDeepSeekV3SpecLoop(ctx, nil, nil, []int{1}, 4, 1, nil, nil); err == nil {
		t.Fatal("expected error for nil weights")
	}
	w := &DeepSeekV3Weights{Hidden: 8, NumH: 2, KVLoRARank: 4, QKNope: 4, QKRope: 2, VHead: 4, DenseInter: 8}
	if _, err := RunDeepSeekV3SpecLoop(ctx, nil, w, nil, 4, 1, nil, nil); err == nil {
		t.Fatal("expected error for empty prompt")
	}
	stats, err := RunDeepSeekV3SpecLoop(ctx, nil, w, []int{1}, 0, 1, nil, nil)
	if err != nil || stats != (SpecStats{}) {
		t.Fatalf("maxTokens=0: stats=%+v err=%v, want zero/nil", stats, err)
	}
}
