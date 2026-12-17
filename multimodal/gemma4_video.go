package multimodal

import (
	"fmt"
	"image"
	"math"
	"strings"

	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/internal/vision/imgdecode"
)

const (
	// Gemma4VideoSoftToken is the token a video frame's features take, inside the image block's start and end markers.
	Gemma4VideoSoftToken = "<|video|>"
	// Gemma4VideoMaxSoft is Gemma4VideoProcessor's max_soft_tokens, the budget of each frame.
	Gemma4VideoMaxSoft = 70
)

// Gemma4VideoFrames is a clip preprocessed as Gemma4VideoProcessor does: each frame its own unpadded patches and
// positions, as Gemma4Preprocess gives them for an image at Gemma4VideoMaxSoft. Every frame has Soft soft tokens.
type Gemma4VideoFrames struct {
	Patches   [][]float32
	Positions [][][2]int
	Soft      int
}

// Gemma4VideoPreprocess preprocesses a clip's encoded frames (one size, within VideoFrameHeaders' limits) as
// transformers' Gemma4VideoProcessor does with do_sample_frames=False: every frame used, each resized on its own.
func Gemma4VideoPreprocess(frames [][]byte) (Gemma4VideoFrames, error) {
	if _, _, err := VideoFrameHeaders(frames); err != nil {
		return Gemma4VideoFrames{}, err
	}
	imgs := make([]image.Image, len(frames))
	for i, data := range frames {
		ic, _, err := imgdecode.Config(data)
		if err != nil {
			return Gemma4VideoFrames{}, err
		}
		if imgs[i], err = imgdecode.Decode(data, ic); err != nil {
			return Gemma4VideoFrames{}, fmt.Errorf("multimodal(video): frame %d: %w", i, err)
		}
	}
	return Gemma4VideoPreprocessImages(imgs)
}

// Gemma4VideoPreprocessImages is Gemma4VideoPreprocess on decoded frames, which must share one size.
func Gemma4VideoPreprocessImages(frames []image.Image) (Gemma4VideoFrames, error) {
	if len(frames) == 0 || len(frames) > MaxVideoFrames {
		return Gemma4VideoFrames{}, fmt.Errorf("multimodal(video): %d frames; want 1 to %d", len(frames), MaxVideoFrames)
	}
	b := frames[0].Bounds()
	v := Gemma4VideoFrames{Patches: make([][]float32, len(frames)), Positions: make([][][2]int, len(frames))}
	for i, f := range frames {
		if fb := f.Bounds(); fb.Dx() != b.Dx() || fb.Dy() != b.Dy() {
			return Gemma4VideoFrames{}, fmt.Errorf("multimodal(video): frame %d is %dx%d and frame 0 is %dx%d", i, fb.Dx(), fb.Dy(), b.Dx(), b.Dy())
		}
		p, pos, err := vision.Gemma4PreprocessImage(f, Gemma4VideoMaxSoft)
		if err != nil {
			return Gemma4VideoFrames{}, fmt.Errorf("multimodal(video): frame %d: %w", i, err)
		}
		v.Patches[i], v.Positions[i] = p, pos
	}
	v.Soft = Gemma4PooledTokens(v.Positions[0], 3)
	return v, nil
}

// Gemma4VideoTimestamp is a frame time as Gemma4Processor writes it: "MM:SS", whole minutes and whole seconds, the
// minutes not wrapped into hours.
func Gemma4VideoTimestamp(sec float64) string {
	return fmt.Sprintf("%02d:%02d", int(math.Floor(sec/60)), int(math.Mod(sec, 60)))
}

// Gemma4VideoBlock is the prompt text of a clip whose frames are at times (seconds), each frame n soft tokens:
// Gemma4Processor's expansion of <|video|>, one "MM:SS <|image>…<image|>" per frame joined by spaces.
func Gemma4VideoBlock(n int, times []float64) string {
	parts := make([]string, len(times))
	for i, t := range times {
		parts[i] = Gemma4VideoTimestamp(t) + " " + Gemma4ImageBlockStart + strings.Repeat(Gemma4VideoSoftToken, n) + Gemma4ImageBlockEnd
	}
	return strings.Join(parts, " ")
}
