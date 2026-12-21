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

// Llama 4 vision special tokens (HF Llama4Processor).
const (
	Llama4ImageToken  = "<|patch|>"
	Llama4ImageMarker = "<|image|>"
	Llama4ImageStart  = "<|image_start|>"
	Llama4ImageEnd    = "<|image_end|>"
	Llama4TileXSep    = "<|tile_x_separator|>"
	Llama4TileYSep    = "<|tile_y_separator|>"
)

// Llama4PreprocessConfig holds HF Llama4ImageProcessor settings plus patch/shuffle geometry.
type Llama4PreprocessConfig struct {
	TileSize          int
	PatchSize         int
	PixelShuffleRatio float64
	MaxPatches        int
	ResizeToMaxCanvas bool
	Mean, Std         [3]float32
}

// Llama4DefaultPreprocess returns Llama4ImageProcessor's defaults.
func Llama4DefaultPreprocess() Llama4PreprocessConfig {
	return Llama4PreprocessConfig{
		TileSize:          336,
		PatchSize:         14,
		PixelShuffleRatio: 0.5,
		MaxPatches:        16,
		ResizeToMaxCanvas: false,
		Mean:              [3]float32{0.5, 0.5, 0.5},
		Std:               [3]float32{0.5, 0.5, 0.5},
	}
}

// LoadLlama4PreprocessConfig reads config.json's vision_config and processor_config.json /
// preprocessor_config.json from dir, overlaying defaults.
func LoadLlama4PreprocessConfig(dir string) (Llama4PreprocessConfig, error) {
	c := Llama4DefaultPreprocess()
	if raw, found, err := readOptionalConfig(dir, "config.json"); err != nil {
		return c, fmt.Errorf("llama4: %w", err)
	} else if found {
		var top struct {
			Vision *struct {
				ImageSize         int     `json:"image_size"`
				PatchSize         int     `json:"patch_size"`
				PixelShuffleRatio float64 `json:"pixel_shuffle_ratio"`
			} `json:"vision_config"`
		}
		if err := json.Unmarshal(raw, &top); err != nil {
			return c, fmt.Errorf("llama4: parse config.json: %w", err)
		}
		if top.Vision != nil {
			if top.Vision.ImageSize > 0 {
				c.TileSize = top.Vision.ImageSize
			}
			if top.Vision.PatchSize > 0 {
				c.PatchSize = top.Vision.PatchSize
			}
			if top.Vision.PixelShuffleRatio > 0 {
				c.PixelShuffleRatio = top.Vision.PixelShuffleRatio
			}
		}
	}
	type ip struct {
		Size struct {
			Height int `json:"height"`
			Width  int `json:"width"`
		} `json:"size"`
		MaxPatches        int       `json:"max_patches"`
		ResizeToMaxCanvas *bool     `json:"resize_to_max_canvas"`
		Mean              []float32 `json:"image_mean"`
		Std               []float32 `json:"image_std"`
	}
	for _, name := range []string{"processor_config.json", "preprocessor_config.json"} {
		raw, found, err := readOptionalConfig(dir, name)
		if err != nil {
			return c, fmt.Errorf("llama4: %w", err)
		}
		if !found {
			continue
		}
		var w struct {
			ImageProcessor *ip `json:"image_processor"`
			ip
		}
		if err := json.Unmarshal(raw, &w); err != nil {
			return c, fmt.Errorf("llama4: parse %s: %w", name, err)
		}
		p := w.ip
		if w.ImageProcessor != nil {
			p = *w.ImageProcessor
		}
		if p.Size.Height > 0 {
			c.TileSize = p.Size.Height
		}
		if p.MaxPatches > 0 {
			c.MaxPatches = p.MaxPatches
		}
		if p.ResizeToMaxCanvas != nil {
			c.ResizeToMaxCanvas = *p.ResizeToMaxCanvas
		}
		if len(p.Mean) == 3 && len(p.Std) == 3 {
			copy(c.Mean[:], p.Mean)
			copy(c.Std[:], p.Std)
		}
		break
	}
	if c.TileSize <= 0 || c.PatchSize <= 0 || c.TileSize%c.PatchSize != 0 ||
		c.PixelShuffleRatio <= 0 || c.MaxPatches <= 0 || slices.Contains(c.Std[:], 0) {
		return c, fmt.Errorf("llama4: unusable image processor settings %+v", c)
	}
	return c, nil
}

// PatchesPerTile returns the number of <|patch|> tokens emitted per vision tile.
func (c Llama4PreprocessConfig) PatchesPerTile() int {
	g := c.TileSize / c.PatchSize
	ds := int(math.Round(1.0 / (c.PixelShuffleRatio * c.PixelShuffleRatio)))
	return (g * g) / ds
}

// Llama4Layout holds the preprocessed CHW tile stack for one image.
type Llama4Layout struct {
	Pixels         []float32 // flat [NumTiles, 3, TileSize, TileSize]
	NumTiles       int
	RatioH, RatioW int
	PatchesPerTile int
}

// llama4SupportedResolutions mirrors HF find_supported_resolutions.
func llama4SupportedResolutions(maxChunks, tileSize int) [][2]int {
	var res [][2]int
	seen := map[[2]int]bool{}
	for chunks := maxChunks; chunks >= 1; chunks-- {
		for f := 1; f*f <= chunks; f++ {
			if chunks%f != 0 {
				continue
			}
			for _, pair := range [][2]int{{f, chunks / f}, {chunks / f, f}} {
				cand := [2]int{pair[0] * tileSize, pair[1] * tileSize}
				if !seen[cand] {
					seen[cand] = true
					res = append(res, cand)
				}
			}
		}
	}
	return res
}

// Llama4BestFit mirrors HF get_best_fit(image_size, possible_resolutions, resize_to_max_canvas).
func Llama4BestFit(origH, origW, tileSize, maxChunks int, resizeToMax bool) (int, int) {
	cands := llama4SupportedResolutions(maxChunks, tileSize)
	scales := make([]float64, len(cands))
	hasUp := false
	bestScale := 0.0
	for i, c := range cands {
		sw := float64(c[1]) / float64(origW)
		sh := float64(c[0]) / float64(origH)
		sc := min(sw, sh)
		scales[i] = sc
		if sc >= 1 {
			if !hasUp {
				hasUp, bestScale = true, sc
			} else if resizeToMax && sc > bestScale {
				bestScale = sc
			} else if !resizeToMax && sc < bestScale {
				bestScale = sc
			}
		}
	}
	if !hasUp {
		bestScale = -1
		for _, sc := range scales {
			if sc < 1 && sc > bestScale {
				bestScale = sc
			}
		}
	}
	bestH, bestW, bestArea := cands[0][0], cands[0][1], math.MaxInt
	for i, c := range cands {
		if math.Abs(scales[i]-bestScale) <= 1e-12 {
			if area := c[0] * c[1]; area < bestArea {
				bestH, bestW, bestArea = c[0], c[1], area
			}
		}
	}
	return bestH, bestW
}

func llama4MaxResWithoutDistortion(origH, origW, targetH, targetW int) (int, int) {
	sw := float64(targetW) / float64(origW)
	sh := float64(targetH) / float64(origH)
	if sw < sh {
		return max(1, min(int(math.Floor(float64(origH)*sw)), targetH)), targetW
	}
	return targetH, max(1, min(int(math.Floor(float64(origW)*sh)), targetW))
}

// Llama4Preprocess decodes an image and tiles it into [NumTiles, 3, TileSize, TileSize]
// matching HF Llama4ImageProcessor (local tiles in row-major order, plus a global tile when >1 tile).
func Llama4Preprocess(data []byte, c Llama4PreprocessConfig) (Llama4Layout, error) {
	ic, _, err := imgdecode.Config(data)
	if err != nil {
		return Llama4Layout{}, fmt.Errorf("llama4: decode image config: %w", err)
	}
	img, err := imgdecode.Decode(data, ic)
	if err != nil {
		return Llama4Layout{}, fmt.Errorf("llama4: decode image: %w", err)
	}
	targetH, targetW := Llama4BestFit(ic.Height, ic.Width, c.TileSize, c.MaxPatches, c.ResizeToMaxCanvas)
	noDistH, noDistW := targetH, targetW
	if !c.ResizeToMaxCanvas {
		noDistH = min(max(ic.Height, c.TileSize), targetH)
		noDistW = min(max(ic.Width, c.TileSize), targetW)
	}
	fitH, fitW := llama4MaxResWithoutDistortion(ic.Height, ic.Width, noDistH, noDistW)

	nr := imgproc.ToNRGBA(img)
	srcRGB := make([]uint8, ic.Height*ic.Width*3)
	for y := range ic.Height {
		for x := range ic.Width {
			si := y*nr.Stride + x*4
			di := (y*ic.Width + x) * 3
			srcRGB[di], srcRGB[di+1], srcRGB[di+2] = nr.Pix[si], nr.Pix[si+1], nr.Pix[si+2]
		}
	}
	resized := imgproc.ResizeBilinearAA(srcRGB, ic.Height, ic.Width, fitH, fitW)

	// Pad bottom/right with zero pixels to (targetH, targetW) and normalize into CHW.
	plane := targetH * targetW
	canvas := make([]float32, 3*plane)
	inv255 := float32(1.0 / 255.0)
	for ch := range 3 {
		zeroNorm := -c.Mean[ch] / c.Std[ch]
		for i := range plane {
			canvas[ch*plane+i] = zeroNorm
		}
	}
	for y := range fitH {
		for x := range fitW {
			si := (y*fitW + x) * 3
			pi := y*targetW + x
			for ch := range 3 {
				canvas[ch*plane+pi] = (float32(resized[si+ch])*inv255 - c.Mean[ch]) / c.Std[ch]
			}
		}
	}

	ratioH, ratioW := targetH/c.TileSize, targetW/c.TileSize
	localTiles := ratioH * ratioW
	numTiles := localTiles
	if localTiles > 1 {
		numTiles++ // global thumbnail appended last
	}
	tilePlane := c.TileSize * c.TileSize
	tileFloats := 3 * tilePlane
	pixels := make([]float32, numTiles*tileFloats)
	for ty := range ratioH {
		for tx := range ratioW {
			dst := pixels[(ty*ratioW+tx)*tileFloats:]
			for ch := range 3 {
				for y := range c.TileSize {
					srcOff := ch*plane + (ty*c.TileSize+y)*targetW + tx*c.TileSize
					copy(dst[ch*tilePlane+y*c.TileSize:ch*tilePlane+(y+1)*c.TileSize], canvas[srcOff:srcOff+c.TileSize])
				}
			}
		}
	}
	if localTiles > 1 {
		globalRGB := imgproc.ResizeBilinearAA(srcRGB, ic.Height, ic.Width, c.TileSize, c.TileSize)
		dst := pixels[localTiles*tileFloats:]
		for y := range c.TileSize {
			for x := range c.TileSize {
				si := (y*c.TileSize + x) * 3
				pi := y*c.TileSize + x
				for ch := range 3 {
					dst[ch*tilePlane+pi] = (float32(globalRGB[si+ch])*inv255 - c.Mean[ch]) / c.Std[ch]
				}
			}
		}
	}
	return Llama4Layout{
		Pixels:         pixels,
		NumTiles:       numTiles,
		RatioH:         ratioH,
		RatioW:         ratioW,
		PatchesPerTile: c.PatchesPerTile(),
	}, nil
}

// Llama4RunLens returns the length of each <|patch|> placeholder run in Llama4ImageBlock.
func Llama4RunLens(ratioH, ratioW, patchesPerTile int) []int {
	n := 1
	if ratioH*ratioW > 1 {
		n = ratioH*ratioW + 1
	}
	runs := make([]int, n)
	for i := range runs {
		runs[i] = patchesPerTile
	}
	return runs
}

// Llama4ImageBlock builds the prompt token block matching HF Llama4Processor._prompt_split_image.
func Llama4ImageBlock(ratioH, ratioW, patchesPerTile int) string {
	var b strings.Builder
	b.WriteString(Llama4ImageStart)
	if ratioH*ratioW > 1 {
		for range ratioH {
			for xx := range ratioW {
				for range patchesPerTile {
					b.WriteString(Llama4ImageToken)
				}
				if xx < ratioW-1 {
					b.WriteString(Llama4TileXSep)
				}
			}
			b.WriteString(Llama4TileYSep)
		}
	}
	b.WriteString(Llama4ImageMarker)
	for range patchesPerTile {
		b.WriteString(Llama4ImageToken)
	}
	b.WriteString(Llama4ImageEnd)
	return b.String()
}
