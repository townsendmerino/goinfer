package towers

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/multimodal"
)

// VideoTower is a VisionTower that also takes video: a clip's frames become one placeholder run of VideoTok. A
// VideoTok of 0 or less means this instance takes none.
type VideoTower interface {
	VideoTok() int
	PrepVideo(hiddenDim int, v media.Video) (ImagePrep, error)
}

// qwenGIFSampleFPS is the rate an animated GIF is sampled at for Qwen2.5-VL: qwen-vl-utils' FPS and the Qwen API's
// default. The other sampling bounds are Qwen2VLVideoProcessor's (at least 4 frames, an even count), capped at
// multimodal.MaxVideoFrames.
const qwenGIFSampleFPS = 2.0

// PrepVideo preprocesses a client's frames as Qwen2VLVideoProcessor does with do_sample_frames=False (every frame
// used) at the clip's own rate.
func (q *Qwen25Vision) PrepVideo(hiddenDim int, v media.Video) (ImagePrep, error) {
	pv, grid, err := multimodal.QwenVideoPreprocess(v.Frames, q.PP)
	if err != nil {
		return ImagePrep{}, err
	}
	return q.videoPrep(hiddenDim, pv, grid, v.FPS, v.Key()), nil
}

// VideoTok is the <|video_pad|> id.
func (q *Qwen25Vision) VideoTok() int { return q.VideoPad }

// gifVideo is an animated GIF as a video prep, sampled at qwenGIFSampleFPS; ok is false for any other image.
func (q *Qwen25Vision) gifVideo(hiddenDim int, img media.ImageRef) (p ImagePrep, ok bool, err error) {
	a, err := multimodal.DecodeAnimatedGIF(img.Data)
	if a == nil || err != nil {
		return ImagePrep{}, false, err
	}
	idx, fps := a.SampleIndices(qwenGIFSampleFPS, 4, multimodal.MaxVideoFrames, q.PP.TemporalPatchSize)
	pv, grid, err := multimodal.QwenVideoPreprocessImages(a.Composite(idx), q.PP)
	if err != nil {
		return ImagePrep{}, false, err
	}
	return q.videoPrep(hiddenDim, pv, grid, fps, img.Data), true, nil
}

func (q *Qwen25Vision) videoPrep(hiddenDim int, pv []float32, grid [3]int, fps float64, key []byte) ImagePrep {
	n := multimodal.QwenMergedTokens(grid, q.Merge)
	p := ImagePrep{
		N: n, Grid: grid, Hash: multimodal.HashImageBytes(key), Video: true,
		TimeStep: multimodal.QwenVideoTimeStep(q.TokensPerSecond, q.PP.TemporalPatchSize, fps),
		Block:    multimodal.QwenVideoBlock(n),
	}
	p.Features = func() ([]float32, error) {
		feats, err := q.Features(pv, grid)
		if err != nil {
			return nil, fmt.Errorf("qwen vision encoder (video): %w", err)
		}
		if len(feats) != n*hiddenDim {
			return nil, fmt.Errorf("qwen encoder emitted %d features for a video, want %d (%d rows x %d)", len(feats), n*hiddenDim, n, hiddenDim)
		}
		return feats, nil
	}
	return p
}

// mediaRuns is the placeholder runs of the image token and, for a tower that takes video, of the video token, in
// prompt order.
func mediaRuns(ids []int, v VisionTower) [][2]int {
	runs := multimodal.FindImageRuns(ids, v.ImageTok())
	if vt, ok := v.(VideoTower); ok && vt.VideoTok() > 0 {
		runs = append(runs, multimodal.FindImageRuns(ids, vt.VideoTok())...)
		slices.SortFunc(runs, func(a, b [2]int) int { return a[0] - b[0] })
	}
	return runs
}
