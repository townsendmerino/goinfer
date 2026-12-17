package multimodal

import (
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/goinfer/internal/vision/imgdecode"
	"github.com/townsendmerino/goinfer/internal/vision/imgproc"
)

// Qwen2.5-VL image preprocessing: image bytes -> pre-flattened pixel_values [n_patches, channels*temporal*patch*patch] + grid_thw
// (t,h,w in patch units), matching HF Qwen2VLImageProcessor. The aikit Qwen vision encoder consumes this directly (it does no
// preprocessing).
//
// Three stages: smart_resize (round H,W to a multiple of patch*merge within the pixel budget), resize+rescale+CLIP-normalize, and the
// spatial-merge patchify rearrange. The patchify order is HF-exact: patches sequence (block-row, block-col, merge-row, merge-col),
// each patch's values (channel, temporal, patch-row, patch-col). The resize is BICUBIC (qwenBicubicU8, called at the resize site) and
// is a no-op when the image is already grid-aligned, so a pre-sized image preprocesses bit-exactly (TestQwenPreprocess_exact). It is
// tolerance-matched to PIL rather than bit-exact, because the coefficients here are float where PIL's are fixed-point.

// QwenPreprocessConfig holds the Qwen2.5-VL image-processor parameters.
type QwenPreprocessConfig struct {
	PatchSize, MergeSize, TemporalPatchSize int
	MinPixels, MaxPixels                    int
	Mean, Std                               [3]float32
	// FusedNormalize selects HF's torchvision-backend arithmetic, (x - mean*255)/(std*255) on the 0..255 value, instead of
	// (x/255 - mean)/std. The two differ in the last bit for many byte values at mean = std = 0.5, so a "bit-exact vs HF" claim needs
	// the fused form. Set by LoadQwen3PreprocessConfig; the Qwen2.5-VL loader leaves it false, so that path's pixel_values are unchanged.
	FusedNormalize bool
	// FramesInBudget marks a Qwen3-VL video config (LoadQwen3VideoPreprocessConfig): MinPixels and MaxPixels bound a
	// clip's frames x height x width, not one frame's area.
	FramesInBudget bool
}

// QwenDefaultPreprocess returns the standard Qwen2.5-VL processor config (patch 14,
// merge 2, temporal 2, OpenAI-CLIP normalization).
func QwenDefaultPreprocess() QwenPreprocessConfig {
	return QwenPreprocessConfig{
		PatchSize: 14, MergeSize: 2, TemporalPatchSize: 2,
		MinPixels: 4 * 28 * 28, MaxPixels: 16384 * 28 * 28,
		Mean: [3]float32{0.48145466, 0.4578275, 0.40821073},
		Std:  [3]float32{0.26862954, 0.26130258, 0.27577711},
	}
}

// LoadQwenPreprocessConfig reads dir/preprocessor_config.json into a
// QwenPreprocessConfig, falling back to QwenDefaultPreprocess for an absent file or
// field — so a model dir with a tuned min/max or non-CLIP normalization is honored,
// while a stripped checkpoint still works on the standard defaults.
func LoadQwenPreprocessConfig(dir string) (QwenPreprocessConfig, error) {
	cfg := QwenDefaultPreprocess()
	raw, found, err := readOptionalConfig(dir, "preprocessor_config.json")
	if err != nil {
		return cfg, fmt.Errorf("multimodal(qwen): %w", err)
	}
	if !found {
		return cfg, nil // no file: standard Qwen2.5-VL defaults
	}
	var pc struct { // a size the file sets is taken as it is, for checkLimits to judge; one it leaves out keeps the default
		MinPixels         *int      `json:"min_pixels"`
		MaxPixels         *int      `json:"max_pixels"`
		PatchSize         *int      `json:"patch_size"`
		MergeSize         *int      `json:"merge_size"`
		TemporalPatchSize *int      `json:"temporal_patch_size"`
		ImageMean         []float32 `json:"image_mean"`
		ImageStd          []float32 `json:"image_std"`
	}
	if err := json.Unmarshal(raw, &pc); err != nil {
		return cfg, fmt.Errorf("multimodal(qwen): parse preprocessor_config: %w", err)
	}
	for _, f := range []struct {
		from *int
		to   *int
	}{{pc.MinPixels, &cfg.MinPixels}, {pc.MaxPixels, &cfg.MaxPixels}, {pc.PatchSize, &cfg.PatchSize}, {pc.MergeSize, &cfg.MergeSize},
		{pc.TemporalPatchSize, &cfg.TemporalPatchSize}} {
		if f.from != nil {
			*f.to = *f.from
		}
	}
	if len(pc.ImageMean) == 3 {
		cfg.Mean = [3]float32{pc.ImageMean[0], pc.ImageMean[1], pc.ImageMean[2]}
	}
	if len(pc.ImageStd) == 3 {
		cfg.Std = [3]float32{pc.ImageStd[0], pc.ImageStd[1], pc.ImageStd[2]}
	}
	if err := cfg.checkLimits(); err != nil {
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen): %w", err)
	}
	return cfg, nil
}

// LoadQwen3PreprocessConfig reads a Qwen3.5+ checkpoint's preprocessor_config.json. Unlike the
// Qwen2.5-VL file, its pixel budget lives under size.shortest_edge / size.longest_edge (they are
// MIN and MAX PIXELS, despite the names) and there are NO min_pixels/max_pixels keys, so
// LoadQwenPreprocessConfig on one silently keeps the Qwen2.5-VL defaults (4·28² / 16384·28²) and
// gets the budget wrong with no error. This loader requires the size keys and every geometry field
// and refuses a file that lacks them rather than defaulting; a missing file is an error too.
func LoadQwen3PreprocessConfig(dir string) (QwenPreprocessConfig, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "preprocessor_config.json"))
	if err != nil {
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen3): read preprocessor_config: %w", err)
	}
	return ParseQwen3PreprocessConfig(raw)
}

// qwen35FamilyPreprocessorJSON is the preprocessor_config.json every Qwen3.5/3.6 checkpoint ships, byte for byte (the same MD5 on
// Qwen3.5-0.8B, Qwen3.5-9B and Qwen3.6-35B-A3B). A GGUF mmproj carries no pixel budget (docs/multimodal.md, the GGUF `mmproj` entry), so a tower loaded
// from one takes the family's own processor config from here.
const qwen35FamilyPreprocessorJSON = `{
    "size": {
        "longest_edge": 16777216,
        "shortest_edge": 65536
    },
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [
        0.5,
        0.5,
        0.5
    ],
    "image_std": [
        0.5,
        0.5,
        0.5
    ],
    "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast"
}`

// Qwen35FamilyPreprocessConfig is the Qwen3.5/3.6 checkpoints' own preprocessor config (qwen35FamilyPreprocessorJSON),
// for a tower that came without one (a GGUF mmproj).
func Qwen35FamilyPreprocessConfig() QwenPreprocessConfig {
	cfg, err := ParseQwen3PreprocessConfig([]byte(qwen35FamilyPreprocessorJSON))
	if err != nil {
		panic(err) // a constant
	}
	return cfg
}

// ParseQwen3PreprocessConfig is LoadQwen3PreprocessConfig on the file's bytes.
func ParseQwen3PreprocessConfig(raw []byte) (QwenPreprocessConfig, error) {
	return parseQwen3Preprocess(raw, false)
}

func parseQwen3Preprocess(raw []byte, framesInBudget bool) (QwenPreprocessConfig, error) {
	var pc struct {
		Size struct {
			Shortest int `json:"shortest_edge"`
			Longest  int `json:"longest_edge"`
		} `json:"size"`
		PatchSize         int       `json:"patch_size"`
		MergeSize         int       `json:"merge_size"`
		TemporalPatchSize int       `json:"temporal_patch_size"`
		ImageMean         []float32 `json:"image_mean"`
		ImageStd          []float32 `json:"image_std"`
	}
	if err := json.Unmarshal(raw, &pc); err != nil {
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen3): parse preprocessor_config: %w", err)
	}
	switch {
	case pc.Size.Shortest <= 0 || pc.Size.Longest <= 0:
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen3): preprocessor_config has no size.shortest_edge/longest_edge (min/max pixels); refusing to default to Qwen2.5-VL's")
	case pc.PatchSize <= 0 || pc.MergeSize <= 0 || pc.TemporalPatchSize <= 0:
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen3): preprocessor_config is missing patch_size/merge_size/temporal_patch_size")
	case len(pc.ImageMean) != 3 || len(pc.ImageStd) != 3:
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen3): preprocessor_config is missing image_mean/image_std")
	}
	cfg := QwenPreprocessConfig{
		PatchSize: pc.PatchSize, MergeSize: pc.MergeSize, TemporalPatchSize: pc.TemporalPatchSize,
		MinPixels: pc.Size.Shortest, MaxPixels: pc.Size.Longest,
		Mean:           [3]float32{pc.ImageMean[0], pc.ImageMean[1], pc.ImageMean[2]},
		Std:            [3]float32{pc.ImageStd[0], pc.ImageStd[1], pc.ImageStd[2]},
		FusedNormalize: true,
		FramesInBudget: framesInBudget,
	}
	if err := cfg.checkLimits(); err != nil {
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen3): %w", err)
	}
	return cfg, nil
}

// qwenMaxInputPixels bounds the raw (pre-resize) image area QwenPreprocess will allocate for, independent of cfg.MaxPixels (which
// caps only the resized output). ~33.5 MP: above any real camera image, below the memory a decompression bomb would demand.
const qwenMaxInputPixels = 32 * 1024 * 1024

// visionMaxInputPixels is the shared raw-pixel decompression-bomb cap enforced before imgdecode.Decode across Qwen, LFM2-VL, and Pixtral.
const visionMaxInputPixels = qwenMaxInputPixels

// The largest values a released Qwen VL processor config sets: patch_size*merge_size 32, temporal_patch_size 2, and a 2^24-pixel
// budget (Qwen3-VL's and Qwen3.5's longest_edge). With checkLimits and qwenResizeGrid, one image's pixel_values are never larger
// than under the Qwen3.5 config's own budget.
const (
	qwenMaxPatchFactor   = 1 << 10
	qwenMaxTemporalPatch = 2
	qwenMaxPixelBudget   = 1 << 24
)

// checkLimits refuses a config whose sizes no released model has, or whose image_std has a zero (normalization divides by it), so a
// hostile or corrupt preprocessor_config.json is an error at load, not a crash or an unbounded allocation on the first image.
func (c QwenPreprocessConfig) checkLimits() error {
	switch {
	case slices.Contains(c.Std[:], 0):
		return fmt.Errorf("preprocessor_config image_std %v has a zero", c.Std)
	case c.PatchSize <= 0 || c.MergeSize <= 0 || c.TemporalPatchSize <= 0 || c.MinPixels <= 0:
		return fmt.Errorf("preprocessor_config patch_size %d, merge_size %d, temporal_patch_size %d and min pixels %d must be positive",
			c.PatchSize, c.MergeSize, c.TemporalPatchSize, c.MinPixels)
	case c.PatchSize > qwenMaxPatchFactor || c.MergeSize > qwenMaxPatchFactor || c.PatchSize*c.MergeSize > qwenMaxPatchFactor || c.TemporalPatchSize > qwenMaxTemporalPatch:
		return fmt.Errorf("preprocessor_config patch_size %d, merge_size %d, temporal_patch_size %d: patch_size*merge_size may be at most %d and temporal_patch_size at most %d",
			c.PatchSize, c.MergeSize, c.TemporalPatchSize, qwenMaxPatchFactor, qwenMaxTemporalPatch)
	case c.MaxPixels > c.maxBudget() || c.MinPixels > c.MaxPixels:
		return fmt.Errorf("preprocessor_config pixel budget %d to %d: want the minimum at most the maximum, and the maximum at most %d",
			c.MinPixels, c.MaxPixels, c.maxBudget())
	}
	return nil
}

// maxBudget is the largest MaxPixels c may declare: one image's limit, or a clip's for a video config.
func (c QwenPreprocessConfig) maxBudget() int {
	if c.FramesInBudget {
		return MaxVideoPixels
	}
	return qwenMaxPixelBudget
}

// qwenMaxAspect is the aspect ratio past which HF's smart_resize raises instead of returning a size.
const qwenMaxAspect = 200

// qwenResizeGrid is the size an h x w image resizes to under cfg, and refuses an empty size. Like HF's smart_resize it refuses an aspect ratio past
// qwenMaxAspect: smart_resize floors a short side to one cell without shrinking the long side to match, so a thinner image would
// resize to many times the config's budget. It also refuses a grid past qwenMaxPixelBudget, which a config whose cell is large
// against its budget can still reach.
func qwenResizeGrid(h, w int, cfg QwenPreprocessConfig) (hb, wb int, err error) {
	if err := cfg.checkLimits(); err != nil {
		return 0, 0, fmt.Errorf("multimodal(qwen): %w", err)
	}
	if h <= 0 || w <= 0 {
		return 0, 0, fmt.Errorf("multimodal(qwen): a %dx%d image is empty", w, h)
	}
	if max(h, w) > qwenMaxAspect*min(h, w) {
		return 0, 0, fmt.Errorf("multimodal(qwen): a %dx%d image has an aspect ratio past %d", w, h, qwenMaxAspect)
	}
	hb, wb = qwenSmartResize(h, w, cfg.PatchSize*cfg.MergeSize, cfg.MinPixels, cfg.MaxPixels)
	if int64(hb)*int64(wb) > qwenMaxPixelBudget {
		return 0, 0, fmt.Errorf("multimodal(qwen): a %dx%d image resizes to %dx%d, past the %d-pixel limit", w, h, wb, hb, qwenMaxPixelBudget)
	}
	return hb, wb, nil
}

// QwenPreprocess turns image bytes into the Qwen2.5-VL vision input. Returns the
// flattened pixel_values and grid_thw = (1, grid_h, grid_w) for a single image.
func QwenPreprocess(data []byte, cfg QwenPreprocessConfig) ([]float32, [3]int, error) {
	// Peek the declared dimensions from the header BEFORE decoding pixels. imgdecode.Config only parses the header (PNG's IHDR chunk,
	// JPEG's SOF marker, WebP's VP8X/VP8/VP8L header, GIF's logical screen); imgdecode.Decode allocates the full pixel buffer (~1.2 GB for a 10000×10000 PNG) before any check on
	// img.Bounds() could run. A decompression bomb (a few KB of highly-compressible data declaring a huge canvas) must be rejected here.
	ic, _, err := imgdecode.Config(data)
	if err != nil {
		return nil, [3]int{}, fmt.Errorf("multimodal(qwen): decode image header: %w", err)
	}
	if ic.Width <= 0 || ic.Height <= 0 {
		return nil, [3]int{}, fmt.Errorf("multimodal(qwen): empty image")
	}
	if int64(ic.Height)*int64(ic.Width) > qwenMaxInputPixels {
		return nil, [3]int{}, fmt.Errorf("multimodal(qwen): image %dx%d exceeds %d-pixel input limit", ic.Width, ic.Height, qwenMaxInputPixels)
	}

	img, err := imgdecode.Decode(data, ic)
	if err != nil {
		return nil, [3]int{}, fmt.Errorf("multimodal(qwen): decode image: %w", err)
	}
	b := img.Bounds()
	h, w := b.Dy(), b.Dx()
	if h == 0 || w == 0 {
		return nil, [3]int{}, fmt.Errorf("multimodal(qwen): empty image")
	}
	// Re-check the decoded bounds too: cheap, and guards against a decoder whose
	// DecodeConfig and Decode paths ever disagree.
	if int64(h)*int64(w) > qwenMaxInputPixels {
		return nil, [3]int{}, fmt.Errorf("multimodal(qwen): image %dx%d exceeds %d-pixel input limit", w, h, qwenMaxInputPixels)
	}
	hb, wb, err := qwenResizeGrid(h, w, cfg)
	if err != nil {
		return nil, [3]int{}, err
	}

	// norm[(y*wb+x)*3+c] = resized, rescaled, CLIP-normalized channel value.
	norm := qwenResizeNormalize(img, h, w, hb, wb, cfg)

	patch, merge, tp := cfg.PatchSize, cfg.MergeSize, cfg.TemporalPatchSize
	gridH, gridW := hb/patch, wb/patch
	bH, bW := gridH/merge, gridW/merge
	patchDim := 3 * tp * patch * patch
	out := make([]float32, gridH*gridW*patchDim)
	pi := 0
	for bh := range bH {
		for bw := range bW {
			for mh := range merge {
				for mw := range merge {
					gh, gw := bh*merge+mh, bw*merge+mw
					di := pi * patchDim
					for c := range 3 {
						for t := range tp { // single image: every temporal frame identical
							_ = t
							for ph := range patch {
								row := ((gh*patch + ph) * wb) * 3
								for pw := range patch {
									out[di] = norm[row+(gw*patch+pw)*3+c]
									di++
								}
							}
						}
					}
					pi++
				}
			}
		}
	}
	return out, [3]int{1, gridH, gridW}, nil
}

// qwenSmartResize rounds (h,w) to multiples of factor within [minPixels,maxPixels],
// preserving aspect ratio — the HF smart_resize. Uses round-half-to-even
// (math.RoundToEven) to match Python's round(), so the chosen grid is identical
// (half-away-from-zero would pick a different size at x.5/factor).
func qwenSmartResize(h, w, factor, minPixels, maxPixels int) (int, int) {
	roundF := func(x int) int { return int(math.RoundToEven(float64(x)/float64(factor))) * factor }
	hb := max(factor, roundF(h))
	wb := max(factor, roundF(w))
	if hb*wb > maxPixels {
		beta := math.Sqrt(float64(h*w) / float64(maxPixels))
		// HF's smart_resize raises ValueError past aspect ratio 200; qwenResizeGrid makes that refusal before calling this. max(factor, …)
		// keeps a side that would floor to 0, which gives empty pixel_values with no error, at one cell.
		hb = max(factor, int(math.Floor(float64(h)/beta/float64(factor)))*factor)
		wb = max(factor, int(math.Floor(float64(w)/beta/float64(factor)))*factor)
	} else if hb*wb < minPixels {
		beta := math.Sqrt(float64(minPixels) / float64(h*w))
		hb = int(math.Ceil(float64(h)*beta/float64(factor))) * factor
		wb = int(math.Ceil(float64(w)*beta/float64(factor))) * factor
	}
	return hb, wb
}

// qwenResizeNormalize resizes the image to (hb,wb) — identity when already that
// size, else PIL bicubic — then rescales /255 and CLIP-normalizes, returning HWC
// float [hb*wb*3]. Grid-aligned inputs skip the resize for bit-exact output.
func qwenResizeNormalize(img image.Image, h, w, hb, wb int, cfg QwenPreprocessConfig) []float32 {
	src := qwenExtractRGB(img, h, w) // [h*w*3], 0..255
	resized := src
	if hb != h || wb != w {
		resized = qwenBicubicU8(src, h, w, hb, wb)
	}
	return qwenNormalize(resized, cfg)
}

// qwenVideoResizeNormalize is qwenResizeNormalize for a video frame: transformers' video processors resize with
// torchvision's antialiased bicubic (imgproc.ResizeBicubicAA, bit-identical to it), not PIL's.
func qwenVideoResizeNormalize(img image.Image, h, w, hb, wb int, cfg QwenPreprocessConfig) []float32 {
	src := extractRGB[uint8](img, h, w)
	if hb != h || wb != w {
		src = imgproc.ResizeBicubicAA(src, h, w, hb, wb)
	}
	resized := make([]float32, len(src))
	for i, v := range src {
		resized[i] = float32(v)
	}
	return qwenNormalize(resized, cfg)
}

// qwenNormalize rescales a 0..255 HWC buffer and normalises it with cfg's mean and std.
func qwenNormalize(resized []float32, cfg QwenPreprocessConfig) []float32 {
	out := make([]float32, len(resized))
	if cfg.FusedNormalize {
		// HF torchvision backend: mean/std are pre-multiplied by 255 in f32, then (x - m)/s.
		var m, sd [3]float32
		for c := range 3 {
			m[c], sd[c] = cfg.Mean[c]*255, cfg.Std[c]*255
		}
		for i := range out {
			c := i % 3
			out[i] = (resized[i] - m[c]) / sd[c]
		}
		return out
	}
	for i := range out {
		c := i % 3
		out[i] = (resized[i]/255 - cfg.Mean[c]) / cfg.Std[c]
	}
	return out
}

// qwenExtractRGB reads img into a [h*w*3] 0..255 channel-last float buffer.
func qwenExtractRGB(img image.Image, h, w int) []float32 {
	return extractRGB[float32](img, h, w)
}

// extractRGB reads img into a [h*w*3] 0..255 channel-last buffer of T (uint8 or float32). The >>8 recovers the 8-bit channel value
// exactly for an 8-bit (PNG/JPEG) source.
//
// *image.YCbCr (a decoded JPEG, the common case) and *image.RGBA read the backing buffer directly instead of dispatching through the
// image.Image and color.Color interfaces per pixel. Both are PROVABLY bit-identical to the generic path, not just close:
// image.RGBA.At() computes uint32(pix)*0x101, and (pix*0x101)>>8 == pix exactly for any pix in [0,255], so reading Pix directly and
// skipping the >>8 round-trip gives the same result; image.YCbCr.At() calls color.YCbCrToRGB then wraps it in color.RGBA, so calling
// color.YCbCrToRGB directly is the same identity. NRGBA is deliberately NOT fast-pathed (its alpha premultiplication makes a naive
// buffer read WRONG for a transparent pixel); every other concrete type falls through to the generic loop unchanged.
func extractRGB[T uint8 | float32](img image.Image, h, w int) []T {
	b := img.Bounds()
	out := make([]T, h*w*3)
	switch src := img.(type) {
	case *image.YCbCr:
		for y := range h {
			for x := range w {
				yi := src.YOffset(b.Min.X+x, b.Min.Y+y)
				ci := src.COffset(b.Min.X+x, b.Min.Y+y)
				r, g, bl := color.YCbCrToRGB(src.Y[yi], src.Cb[ci], src.Cr[ci])
				i := (y*w + x) * 3
				out[i+0], out[i+1], out[i+2] = T(r), T(g), T(bl)
			}
		}
		return out
	case *image.RGBA:
		for y := range h {
			for x := range w {
				pi := src.PixOffset(b.Min.X+x, b.Min.Y+y)
				i := (y*w + x) * 3
				out[i+0], out[i+1], out[i+2] = T(src.Pix[pi+0]), T(src.Pix[pi+1]), T(src.Pix[pi+2])
			}
		}
		return out
	}
	for y := range h {
		for x := range w {
			cr, cg, cb, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			i := (y*w + x) * 3
			out[i+0], out[i+1], out[i+2] = T(cr>>8), T(cg>>8), T(cb>>8)
		}
	}
	return out
}

// qwenBicubicU8 resizes src ([h*w*3] 0..255 channel-last) to [hb*wb*3] with PIL's
// bicubic filter (Keys cubic a=-0.5, antialiased on downscale), separable
// horizontal then vertical with a uint8 clamp+round between/after passes (matching
// PIL's uint8 intermediates). Tolerance-matched to PIL — float coefficients, not
// PIL's fixed-point, so not bit-exact.
func qwenBicubicU8(src []float32, h, w, hb, wb int) []float32 {
	hxmin, hk := qwenCubicCoeffs(w, wb) // horizontal: w -> wb
	tmp := make([]float32, h*wb*3)
	for y := range h {
		for xx := range wb {
			k := hk[xx]
			var s [3]float64
			for x := range k {
				si := (y*w + hxmin[xx] + x) * 3
				s[0] += k[x] * float64(src[si])
				s[1] += k[x] * float64(src[si+1])
				s[2] += k[x] * float64(src[si+2])
			}
			di := (y*wb + xx) * 3
			tmp[di], tmp[di+1], tmp[di+2] = qwenClip8(s[0]), qwenClip8(s[1]), qwenClip8(s[2])
		}
	}
	vymin, vk := qwenCubicCoeffs(h, hb) // vertical: h -> hb
	dst := make([]float32, hb*wb*3)
	for yy := range hb {
		k := vk[yy]
		for x := range wb {
			var s [3]float64
			for y := range k {
				si := ((vymin[yy]+y)*wb + x) * 3
				s[0] += k[y] * float64(tmp[si])
				s[1] += k[y] * float64(tmp[si+1])
				s[2] += k[y] * float64(tmp[si+2])
			}
			di := (yy*wb + x) * 3
			dst[di], dst[di+1], dst[di+2] = qwenClip8(s[0]), qwenClip8(s[1]), qwenClip8(s[2])
		}
	}
	return dst
}

func qwenClip8(v float64) float32 {
	v = math.Round(v) // PIL: (int)(v+0.5) — round-half-up for the non-negative resampled range
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return float32(v)
}

// qwenCubicCoeffs precomputes PIL's per-output-pixel sample start (xmin) and
// normalized cubic weights for a 1-D resize inSize->outSize (precompute_coeffs).
func qwenCubicCoeffs(inSize, outSize int) (xmins []int, kk [][]float64) {
	scale := float64(inSize) / float64(outSize)
	filterscale := scale
	if filterscale < 1 {
		filterscale = 1
	}
	support := 2.0 * filterscale // cubic support = 2.0
	xmins = make([]int, outSize)
	kk = make([][]float64, outSize)
	for xx := range outSize {
		center := (float64(xx) + 0.5) * scale
		ss := 1.0 / filterscale
		xmin := max(int(center-support+0.5), 0)
		xmax := min(int(center+support+0.5), inSize)
		n := xmax - xmin
		k := make([]float64, n)
		var ww float64
		for x := range n {
			w := qwenCubicFilter((float64(x+xmin) - center + 0.5) * ss)
			k[x] = w
			ww += w
		}
		if ww != 0 {
			for x := range k {
				k[x] /= ww
			}
		}
		xmins[xx], kk[xx] = xmin, k
	}
	return
}

func qwenCubicFilter(x float64) float64 {
	const a = -0.5
	if x < 0 {
		x = -x
	}
	switch {
	case x < 1:
		return ((a+2)*x-(a+3))*x*x + 1
	case x < 2:
		return (((x-5)*x+8)*x - 4) * a
	default:
		return 0
	}
}
