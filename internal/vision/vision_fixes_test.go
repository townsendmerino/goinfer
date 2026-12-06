package vision

import (
	"errors"
	"testing"
)

func TestVisionTowers_closedRejectsFinishHiddenAndWeights(t *testing.T) {
	t.Run("gemma4", func(t *testing.T) {
		enc, err := LoadGemma4Encoder("../../testdata/gemma4-vision-tiny", false)
		if err != nil {
			t.Fatalf("load gemma4-vision-tiny: %v", err)
		}
		k := enc.Cfg.PoolingKernelSize
		pos := make([][2]int, k*k)
		for y := range k {
			for x := range k {
				pos[y*k+x] = [2]int{x, y}
			}
		}
		h := make([]float32, len(pos)*enc.Cfg.HiddenSize)
		enc.Close()

		if _, err := enc.Weights(); !errors.Is(err, errTowerClosed) {
			t.Errorf("Weights after Close: got %v, want errTowerClosed", err)
		}
		if _, err := enc.FinishHidden(h, pos); !errors.Is(err, errTowerClosed) {
			t.Errorf("FinishHidden after Close: got %v, want errTowerClosed", err)
		}
	})

	t.Run("gemma4_releaseThenClose", func(t *testing.T) {
		enc, err := LoadGemma4Encoder("../../testdata/gemma4-vision-tiny", false)
		if err != nil {
			t.Fatalf("load gemma4-vision-tiny: %v", err)
		}
		enc.ReleaseBlocks()
		enc.Close()
		if _, err := enc.Weights(); !errors.Is(err, errTowerClosed) {
			t.Errorf("Weights after ReleaseBlocks+Close: got %v, want errTowerClosed", err)
		}
	})

	t.Run("qwen3", func(t *testing.T) {
		enc, err := LoadQwen3VisionEncoder("../../testdata/qwen3vl-vision-tiny", false)
		if err != nil {
			t.Fatalf("load qwen3vl-vision-tiny: %v", err)
		}
		m := enc.Cfg.SpatialMergeSize
		grid := [][3]int{{1, m, m}}
		h := make([]float32, m*m*enc.Cfg.HiddenSize)
		enc.Close()

		if _, err := enc.Weights(); !errors.Is(err, errTowerClosed) {
			t.Errorf("Weights after Close: got %v, want errTowerClosed", err)
		}
		if _, err := enc.FinishHidden(h, grid); !errors.Is(err, errTowerClosed) {
			t.Errorf("FinishHidden after Close: got %v, want errTowerClosed", err)
		}
	})

	t.Run("glmocr", func(t *testing.T) {
		enc, err := LoadGlmOcrVisionEncoder("../../testdata/glm-ocr-vision-tiny", false)
		if err != nil {
			t.Fatalf("load glm-ocr-vision-tiny: %v", err)
		}
		m := enc.Cfg.SpatialMergeSize
		grid := [][3]int{{1, m, m}}
		h := make([]float32, m*m*enc.Cfg.HiddenSize)
		enc.Close()

		if _, err := enc.Weights(); !errors.Is(err, errTowerClosed) {
			t.Errorf("Weights after Close: got %v, want errTowerClosed", err)
		}
		if _, err := enc.FinishHidden(h, grid); !errors.Is(err, errTowerClosed) {
			t.Errorf("FinishHidden after Close: got %v, want errTowerClosed", err)
		}
	})
}

func TestGemma4FinishHidden_negativePositionIDsReturnsError(t *testing.T) {
	enc, err := LoadGemma4Encoder("../../testdata/gemma4-vision-tiny", false)
	if err != nil {
		t.Fatalf("load gemma4-vision-tiny: %v", err)
	}
	defer enc.Close()

	k := enc.Cfg.PoolingKernelSize
	pos := [][2]int{{-k, 0}, {k - 1, k - 1}}
	h := make([]float32, len(pos)*enc.Cfg.HiddenSize)
	if _, err := enc.FinishHidden(h, pos); err == nil {
		t.Fatal("expected error for negative positionIDs, got nil")
	}
}

func TestPixtralPatchify_nonPositiveArgsReturnsError(t *testing.T) {
	if _, _, err := PixtralPatchify(nil, 3, 14, 14, 0); err == nil {
		t.Fatal("expected error for patch=0")
	}
	if _, _, err := PixtralPatchify(make([]float32, 3*14*14), 3, -14, -14, 14); err == nil {
		t.Fatal("expected error for negative h, w")
	}
}

func TestSiglip2NaFlex_negativeGridReturnsError(t *testing.T) {
	enc := &Siglip2NaFlexEncoder{
		Cfg: EncoderConfig{HiddenSize: 8, NumChannels: 3, PatchSize: 2},
		enc: &Encoder{},
	}
	cpp := enc.Cfg.NumChannels * enc.Cfg.PatchSize * enc.Cfg.PatchSize
	if _, err := enc.Forward(make([]float32, 4*cpp), [2]int{-2, -2}); err == nil {
		t.Fatal("expected error for negative grid [-2 -2]")
	}
}
