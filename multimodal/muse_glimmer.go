package multimodal

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/townsendmerino/goinfer/internal/vision/imgdecode"
	"github.com/townsendmerino/goinfer/internal/vision/imgproc"
)

// Muse Glimmer 1.5 image special tokens (HF MuseGlimmerProcessor).
const (
	MuseGlimmerImageToken = "<|patch|>"
	MuseGlimmerImageStart = "<|image_start|>"
	MuseGlimmerImageEnd   = "<|image_end|>"
)

// MuseGlimmerPreprocessConfig holds HF MuseGlimmerImageProcessor settings.
type MuseGlimmerPreprocessConfig struct {
	PatchSize         int       `json:"patch_size"`
	TemporalPatchSize int       `json:"temporal_patch_size"`
	MergeSize         int       `json:"merge_size"`
	MaxImageTokens    int       `json:"max_image_tokens"`
	Mean              []float32 `json:"image_mean"`
	Std               []float32 `json:"image_std"`
}

// MuseGlimmerDefaultPreprocess returns MuseGlimmerImageProcessor's defaults.
func MuseGlimmerDefaultPreprocess() MuseGlimmerPreprocessConfig {
	return MuseGlimmerPreprocessConfig{
		PatchSize:         14,
		TemporalPatchSize: 2,
		MergeSize:         2,
		MaxImageTokens:    4096,
		Mean:              []float32{0.5, 0.5, 0.5},
		Std:               []float32{0.5, 0.5, 0.5},
	}
}

// LoadMuseGlimmerPreprocessConfig reads processor_config.json or preprocessor_config.json
// from dir, falling back to MuseGlimmerDefaultPreprocess when absent.
func LoadMuseGlimmerPreprocessConfig(dir string) (MuseGlimmerPreprocessConfig, error) {
	c := MuseGlimmerDefaultPreprocess()
	for _, name := range []string{"processor_config.json", "preprocessor_config.json"} {
		raw, found, err := readOptionalConfig(dir, name)
		if err != nil {
			return c, fmt.Errorf("muse_glimmer: %w", err)
		}
		if !found {
			continue
		}
		var w struct {
			ImageProcessor json.RawMessage `json:"image_processor"`
		}
		if err := json.Unmarshal(raw, &w); err != nil {
			return c, fmt.Errorf("muse_glimmer: parse %s: %w", name, err)
		}
		src := raw
		if len(w.ImageProcessor) > 0 && string(w.ImageProcessor) != "null" {
			src = w.ImageProcessor
		}
		if err := json.Unmarshal(src, &c); err != nil {
			return c, fmt.Errorf("muse_glimmer: parse %s image_processor: %w", name, err)
		}
		break
	}
	if c.PatchSize <= 0 || c.TemporalPatchSize <= 0 || c.MergeSize <= 0 || c.MaxImageTokens <= 0 ||
		len(c.Mean) != 3 || len(c.Std) != 3 || slices.Contains(c.Std, 0) {
		return c, fmt.Errorf("muse_glimmer: unusable image processor settings %+v", c)
	}
	return c, nil
}

// MuseGlimmerSmartResize picks the (targetH, targetW) in pixels closest to the input aspect ratio
// while keeping merged tokens (targetH/unit)*(targetW/unit) <= maxTokens, where unit = patch*merge.
func MuseGlimmerSmartResize(height, width, unit, maxTokens int) (int, int) {
	idealH := float64(height) / float64(unit)
	idealW := float64(width) / float64(unit)
	ratio := 1.0
	if idealH > 0 {
		ratio = idealW / idealH
	}
	if idealH*idealW > float64(maxTokens) {
		idealH = math.Sqrt(float64(maxTokens) / ratio)
		idealW = idealH * ratio
	}
	hs := []int{int(math.Floor(idealH)), int(math.Ceil(idealH))}
	ws := []int{int(math.Floor(idealW)), int(math.Ceil(idealW))}
	bestH, bestW := 0, 0
	bestErr := math.Inf(1)
	targetAspect := float64(height) / float64(width)
	for _, ph := range hs {
		for _, pw := range ws {
			if ph < 1 || pw < 1 || ph*pw > maxTokens {
				continue
			}
			err := math.Abs(float64(ph)/float64(pw) - targetAspect)
			if err < bestErr {
				bestErr, bestH, bestW = err, ph, pw
			}
		}
	}
	if bestH == 0 {
		bestH = max(1, int(math.Round(idealH)))
		bestW = max(1, int(math.Round(idealW)))
	}
	return bestH * unit, bestW * unit
}

// MuseGlimmerPreprocess decodes imgBytes, resizes to the aspect-preserving patch grid, normalizes,
// and patchifies into [gridH*gridW, temporal*3*patch*patch] (temporal-major, matching
// MuseGlimmerImageProcessor.patchify) along with grid [3]int{1, gridH, gridW}.
func MuseGlimmerPreprocess(data []byte, c MuseGlimmerPreprocessConfig) ([]float32, [3]int, error) {
	ic, _, err := imgdecode.Config(data)
	if err != nil {
		return nil, [3]int{}, fmt.Errorf("muse_glimmer: decode image config: %w", err)
	}
	img, err := imgdecode.Decode(data, ic)
	if err != nil {
		return nil, [3]int{}, fmt.Errorf("muse_glimmer: decode image: %w", err)
	}
	th, tw := MuseGlimmerSmartResize(ic.Height, ic.Width, c.PatchSize*c.MergeSize, c.MaxImageTokens)
	nr := imgproc.ToNRGBA(img)
	srcRGB := make([]uint8, ic.Height*ic.Width*3)
	for y := range ic.Height {
		for x := range ic.Width {
			si := y*nr.Stride + x*4
			di := (y*ic.Width + x) * 3
			srcRGB[di], srcRGB[di+1], srcRGB[di+2] = nr.Pix[si], nr.Pix[si+1], nr.Pix[si+2]
		}
	}
	resized := imgproc.ResizeBicubicAA(srcRGB, ic.Height, ic.Width, th, tw)
	// Normalize into CHW [3, th, tw].
	plane := th * tw
	chw := make([]float32, 3*plane)
	inv255 := float32(1.0 / 255.0)
	for y := range th {
		for x := range tw {
			si := (y*tw + x) * 3
			pi := y*tw + x
			for ch := range 3 {
				chw[ch*plane+pi] = (float32(resized[si+ch])*inv255 - c.Mean[ch]) / c.Std[ch]
			}
		}
	}
	// Patchify: [gridH, gridW, temporal, 3, patch, patch] with temporal frames duplicated.
	p := c.PatchSize
	tPatch := c.TemporalPatchSize
	gridH, gridW := th/p, tw/p
	frameDim := 3 * p * p
	patchDim := tPatch * frameDim
	out := make([]float32, gridH*gridW*patchDim)
	for gh := range gridH {
		for gw := range gridW {
			base := (gh*gridW + gw) * patchDim
			for ch := range 3 {
				for py := range p {
					srcRow := ch*plane + (gh*p+py)*tw + gw*p
					dstOff := ch*p*p + py*p
					for px := range p {
						out[base+dstOff+px] = chw[srcRow+px]
					}
				}
			}
			for t := 1; t < tPatch; t++ {
				copy(out[base+t*frameDim:base+(t+1)*frameDim], out[base:base+frameDim])
			}
		}
	}
	return out, [3]int{1, gridH, gridW}, nil
}

// MuseGlimmerImageBlock builds the prompt token block for one Muse Glimmer image:
// <|image_start|> + <|patch|>*nTokens + <|image_end|>.
func MuseGlimmerImageBlock(nTokens int) string {
	var b strings.Builder
	b.WriteString(MuseGlimmerImageStart)
	for range nTokens {
		b.WriteString(MuseGlimmerImageToken)
	}
	b.WriteString(MuseGlimmerImageEnd)
	return b.String()
}
