package multimodal

import (
	"fmt"
	"image"

	"github.com/townsendmerino/goinfer/internal/vision/imgdecode"
)

// Video limits, checked from the frame headers before any pixel is decoded. A frame's own size is bounded like an
// image's (qwenMaxInputPixels); the clip's resized total bounds pixel_values (MaxVideoPixels × 3 float32 values) and,
// through it, the tower's work.
const (
	// MaxVideoFrames is the most frames one video part or animated GIF may carry after sampling.
	MaxVideoFrames = 64
	// MaxVideoPixels is the most pixels a clip's frames may hold together after the family's resize.
	MaxVideoPixels = 1 << 25
)

// VideoFrameHeaders reads every frame's header and checks the limits a video shares across families: at least one
// frame, at most MaxVideoFrames, each within the image input limit, and all the same size. It returns that size.
func VideoFrameHeaders(frames [][]byte) (w, h int, err error) {
	if len(frames) == 0 {
		return 0, 0, fmt.Errorf("multimodal(video): no frames")
	}
	if len(frames) > MaxVideoFrames {
		return 0, 0, fmt.Errorf("multimodal(video): %d frames, at most %d are taken", len(frames), MaxVideoFrames)
	}
	for i, data := range frames {
		ic, _, err := imgdecode.Config(data)
		if err != nil {
			return 0, 0, fmt.Errorf("multimodal(video): frame %d: decode image header: %w", i, err)
		}
		if ic.Width <= 0 || ic.Height <= 0 || int64(ic.Width)*int64(ic.Height) > qwenMaxInputPixels {
			return 0, 0, fmt.Errorf("multimodal(video): frame %d is %dx%d; a frame must be non-empty and at most %d pixels", i, ic.Width, ic.Height, qwenMaxInputPixels)
		}
		if i == 0 {
			w, h = ic.Width, ic.Height
		} else if ic.Width != w || ic.Height != h {
			return 0, 0, fmt.Errorf("multimodal(video): frame %d is %dx%d and frame 0 is %dx%d; a video's frames must share one size", i, ic.Width, ic.Height, w, h)
		}
	}
	return w, h, nil
}

// QwenVideoPreprocess turns a clip's encoded frames (PNG, JPEG, WebP or GIF, one image each, all the same size) into
// Qwen2.5-VL's pixel_values_videos and video_grid_thw, as transformers' Qwen2VLVideoProcessor does with
// do_sample_frames=False: every frame given is used, each resized to the per-frame budget of cfg, and an odd count is
// padded with the last frame repeated. The caller samples frames first.
func QwenVideoPreprocess(frames [][]byte, cfg QwenPreprocessConfig) ([]float32, [3]int, error) {
	w, h, err := VideoFrameHeaders(frames)
	if err != nil {
		return nil, [3]int{}, err
	}
	if _, _, err := qwenVideoGrid(len(frames), h, w, cfg); err != nil {
		return nil, [3]int{}, err
	}
	imgs := make([]image.Image, len(frames))
	for i, data := range frames {
		ic, _, _ := imgdecode.Config(data)
		if imgs[i], err = imgdecode.Decode(data, ic); err != nil {
			return nil, [3]int{}, fmt.Errorf("multimodal(video): frame %d: %w", i, err)
		}
		if b := imgs[i].Bounds(); b.Dx() != w || b.Dy() != h {
			return nil, [3]int{}, fmt.Errorf("multimodal(video): frame %d decoded to %dx%d, its header says %dx%d", i, b.Dx(), b.Dy(), w, h)
		}
	}
	return QwenVideoPreprocessImages(imgs, cfg)
}

// qwenVideoGrid is the per-frame resized size of an n-frame h x w clip under cfg, refused past MaxVideoPixels.
func qwenVideoGrid(n, h, w int, cfg QwenPreprocessConfig) (hb, wb int, err error) {
	if cfg.FramesInBudget {
		hb, wb, err = qwen3VideoResize(n, h, w, cfg)
	} else {
		hb, wb, err = qwenResizeGrid(h, w, cfg)
	}
	if err != nil {
		return 0, 0, err
	}
	if total := int64(n) * int64(hb) * int64(wb); total > MaxVideoPixels {
		return 0, 0, fmt.Errorf("multimodal(video): %d frames resized to %dx%d are %d pixels, past the %d-pixel limit for a clip", n, wb, hb, total, MaxVideoPixels)
	}
	return hb, wb, nil
}

// QwenVideoPreprocessImages is QwenVideoPreprocess on decoded frames (an animated GIF's composited frames, say). The
// frames must share one size.
func QwenVideoPreprocessImages(frames []image.Image, cfg QwenPreprocessConfig) ([]float32, [3]int, error) {
	if len(frames) == 0 || len(frames) > MaxVideoFrames {
		return nil, [3]int{}, fmt.Errorf("multimodal(video): %d frames; want 1 to %d", len(frames), MaxVideoFrames)
	}
	b := frames[0].Bounds()
	h, w := b.Dy(), b.Dx()
	for i, f := range frames {
		if fb := f.Bounds(); fb.Dx() != w || fb.Dy() != h {
			return nil, [3]int{}, fmt.Errorf("multimodal(video): frame %d is %dx%d and frame 0 is %dx%d", i, fb.Dx(), fb.Dy(), w, h)
		}
	}
	hb, wb, err := qwenVideoGrid(len(frames), h, w, cfg)
	if err != nil {
		return nil, [3]int{}, err
	}
	tp := cfg.TemporalPatchSize
	norm := make([][]float32, 0, len(frames)+tp)
	for _, f := range frames {
		norm = append(norm, qwenVideoResizeNormalize(f, h, w, hb, wb, cfg))
	}
	for len(norm)%tp != 0 { // transformers pads with the last frame repeated, never zeros
		norm = append(norm, norm[len(norm)-1])
	}
	return qwenPatchifyVideo(norm, hb, wb, cfg), [3]int{len(norm) / tp, hb / cfg.PatchSize, wb / cfg.PatchSize}, nil
}

// qwenPatchifyVideo lays out resized, normalised HWC frames as transformers' patchify does: patches in (temporal
// group, block row, block column, merge row, merge column) order, each patch's values in (channel, frame within the
// group, patch row, patch column) order. A single image is the same layout with its frame repeated.
func qwenPatchifyVideo(norm [][]float32, hb, wb int, cfg QwenPreprocessConfig) []float32 {
	patch, merge, tp := cfg.PatchSize, cfg.MergeSize, cfg.TemporalPatchSize
	gridH, gridW := hb/patch, wb/patch
	patchDim := 3 * tp * patch * patch
	out := make([]float32, len(norm)/tp*gridH*gridW*patchDim)
	di := 0
	for gt := range len(norm) / tp {
		for bh := range gridH / merge {
			for bw := range gridW / merge {
				for mh := range merge {
					for mw := range merge {
						gh, gw := bh*merge+mh, bw*merge+mw
						for c := range 3 {
							for t := range tp {
								src := norm[gt*tp+t]
								for ph := range patch {
									row := ((gh*patch + ph) * wb) * 3
									for pw := range patch {
										out[di] = src[row+(gw*patch+pw)*3+c]
										di++
									}
								}
							}
						}
					}
				}
			}
		}
	}
	return out
}
