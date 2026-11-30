package multimodal

import (
	"fmt"

	"github.com/townsendmerino/goinfer/internal/vision"
)

// QwenVision is a Qwen3.5+ vision tower loaded from a llama.cpp GGUF mmproj (projector type qwen3vl_merger), for a program
// outside this module that serves Qwen image turns through decoder.Model.GenerateQwenVLDeepstackSpans: it cannot import
// internal/vision, where the encoder lives. The tower runs in float32 on the CPU, or on a device tower when one is named.
//
// An image takes three steps: Preprocess (pixels and its m-RoPE grid), QwenMergedTokens(grid, MergeSize()) image tokens in the
// prompt (QwenImageBlock), and Features over the pixels when the decoder asks for them. A QwenVision is not safe for concurrent
// use.
type QwenVision struct {
	enc *vision.Qwen3VisionEncoder
	acc GridTowerAccelerator
	pp  QwenPreprocessConfig
}

// LoadQwenVisionMMProj loads the tower in the mmproj at path. device is "" for the CPU, or the name of a registered Qwen3 device
// tower (Qwen3Towers) to run the blocks on; a device tower that will not start is an error, not a silent fallback. The
// preprocessing is the Qwen3.5 family's (Qwen35FamilyPreprocessConfig): an mmproj carries none of its own.
func LoadQwenVisionMMProj(path, device string) (*QwenVision, error) {
	enc, err := vision.LoadQwen3VisionEncoderMMProj(path, false)
	if err != nil {
		return nil, fmt.Errorf("multimodal: load the Qwen vision tower from %s: %w", path, err)
	}
	v := &QwenVision{enc: enc, pp: Qwen35FamilyPreprocessConfig()}
	if device != "" {
		if v.acc, err = NewQwen3Tower(device, enc); err != nil {
			return nil, fmt.Errorf("multimodal: the %s Qwen vision tower: %w", device, err)
		}
	}
	return v, nil
}

// Preprocess resizes and normalizes an encoded image (PNG, JPEG, ...) as the tower expects it: the flattened patch pixels and its
// (t, h, w) grid in patch units.
func (v *QwenVision) Preprocess(image []byte) ([]float32, [3]int, error) {
	return QwenPreprocess(image, v.pp)
}

// SetMaxPixels caps the area an image is resized to before the tower (the family's own budget is far larger than most callers
// want: a phone photo at full size is thousands of image tokens). n above the family's budget, or below its minimum, is an error
// and leaves the cap as it was; the budget itself is allowed, as is the minimum.
func (v *QwenVision) SetMaxPixels(n int) error {
	if n < v.pp.MinPixels {
		return fmt.Errorf("multimodal: a pixel cap of %d is below the family's minimum of %d", n, v.pp.MinPixels)
	}
	if n > Qwen35FamilyPreprocessConfig().MaxPixels {
		return fmt.Errorf("multimodal: a pixel cap of %d is above the family's budget of %d", n, Qwen35FamilyPreprocessConfig().MaxPixels)
	}
	v.pp.MaxPixels = n
	return nil
}

// MergeSize is the spatial merge: an image's grid yields QwenMergedTokens(grid, MergeSize()) decoder image tokens.
func (v *QwenVision) MergeSize() int { return v.pp.MergeSize }

// Features runs the tower and its merger over one preprocessed image: QwenMergedTokens(grid, MergeSize()) rows of the decoder's
// hidden size, concatenated.
func (v *QwenVision) Features(pixels []float32, grid [3]int) ([]float32, error) {
	return Qwen3TowerFeatures(v.enc, v.acc, pixels, [][3]int{grid})
}

// Close releases a device tower; the CPU tower holds nothing to release.
func (v *QwenVision) Close() error {
	if v.acc == nil {
		return nil
	}
	err := v.acc.Close()
	v.acc = nil
	return err
}
