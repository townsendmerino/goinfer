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

// VideoTok is the <|video_pad|> id.
func (q *Qwen3Vision) VideoTok() int { return q.VideoPad }

// PrepVideo preprocesses a client's frames as Qwen3VLVideoProcessor does with do_sample_frames=False (every frame
// used), each frame at index/fps seconds.
func (q *Qwen3Vision) PrepVideo(hiddenDim int, v media.Video) (ImagePrep, error) {
	pv, grid, err := multimodal.QwenVideoPreprocess(v.Frames, q.VideoPP)
	if err != nil {
		return ImagePrep{}, err
	}
	times := make([]float64, len(v.Frames))
	for i := range times {
		times[i] = float64(i) / v.FPS
	}
	return q.videoPrep(hiddenDim, pv, grid, times, v.Key()), nil
}

// gifVideo is an animated GIF as a video prep, sampled as Qwen25Vision's is, each frame at its start time; ok is
// false for any other image.
func (q *Qwen3Vision) gifVideo(hiddenDim int, img media.ImageRef) (p ImagePrep, ok bool, err error) {
	a, err := multimodal.DecodeAnimatedGIF(img.Data)
	if a == nil || err != nil {
		return ImagePrep{}, false, err
	}
	idx, _ := a.SampleIndices(qwenGIFSampleFPS, 4, multimodal.MaxVideoFrames, q.VideoPP.TemporalPatchSize)
	pv, grid, err := multimodal.QwenVideoPreprocessImages(a.Composite(idx), q.VideoPP)
	if err != nil {
		return ImagePrep{}, false, err
	}
	times := make([]float64, len(idx))
	for i, k := range idx {
		times[i] = a.Starts[k]
	}
	return q.videoPrep(hiddenDim, pv, grid, times, img.Data), true, nil
}

// videoPrep is one video's prep: one placeholder run per frame group, each a t = 1 grid after its "<t seconds>" text,
// and the tower run once over the whole clip (its rows, then each DeepStack set, in group order).
func (q *Qwen3Vision) videoPrep(hiddenDim int, pv []float32, grid [3]int, times []float64, key []byte) ImagePrep {
	tp := q.VideoPP.TemporalPatchSize
	perGroup := multimodal.QwenMergedTokens([3]int{1, grid[1], grid[2]}, q.Merge)
	n := perGroup * grid[0]
	deepSets := q.DeepSets()
	runs := make([]int, grid[0])
	for i := range runs {
		runs[i] = perGroup
	}
	p := ImagePrep{
		N: n, RunLens: runs, Grid: grid, Hash: multimodal.HashImageBytes(key), DeepSets: deepSets, Video: true,
		Block: multimodal.Qwen3VideoBlock(perGroup, multimodal.Qwen3VideoPairTimes(times, tp)),
	}
	p.Features = func() ([]float32, error) {
		feats, err := q.Features(pv, grid)
		if err != nil {
			return nil, fmt.Errorf("qwen3 vision encoder (video): %w", err)
		}
		if len(feats) != n*hiddenDim*(1+deepSets) {
			return nil, fmt.Errorf("qwen3 encoder emitted %d features for a video, want %d (%d rows x %d, %d DeepStack sets)", len(feats), n*hiddenDim*(1+deepSets), n, hiddenDim, deepSets)
		}
		return feats, nil
	}
	return p
}

// gemma4GIFSampleFPS is the rate an animated GIF is sampled at for Gemma 4, as for the Qwen families: Gemma4VideoProcessor
// samples a fixed 32 frames, which a short GIF does not hold.
const gemma4GIFSampleFPS = 2.0

// VideoTok is the <|video|> id.
func (g *Gemma4Vision) VideoTok() int { return g.VideoSoft }

// PrepVideo preprocesses a client's frames as Gemma4VideoProcessor does with do_sample_frames=False (every frame used),
// each frame at index/fps seconds.
func (g *Gemma4Vision) PrepVideo(hiddenDim int, v media.Video) (ImagePrep, error) {
	fr, err := multimodal.Gemma4VideoPreprocess(v.Frames)
	if err != nil {
		return ImagePrep{}, err
	}
	times := make([]float64, len(v.Frames))
	for i := range times {
		times[i] = float64(i) / v.FPS
	}
	return g.videoPrep(hiddenDim, fr, times, v.Key()), nil
}

// gifVideo is an animated GIF as a video prep, sampled at gemma4GIFSampleFPS, each frame at its start time; ok is false
// for any other image.
func (g *Gemma4Vision) gifVideo(hiddenDim int, img media.ImageRef) (p ImagePrep, ok bool, err error) {
	a, err := multimodal.DecodeAnimatedGIF(img.Data)
	if a == nil || err != nil {
		return ImagePrep{}, false, err
	}
	idx, _ := a.SampleIndices(gemma4GIFSampleFPS, 4, multimodal.MaxVideoFrames, 1)
	fr, err := multimodal.Gemma4VideoPreprocessImages(a.Composite(idx))
	if err != nil {
		return ImagePrep{}, false, err
	}
	times := make([]float64, len(idx))
	for i, k := range idx {
		times[i] = a.Starts[k]
	}
	return g.videoPrep(hiddenDim, fr, times, img.Data), true, nil
}

// videoPrep is one video's prep: one placeholder run per frame inside its "MM:SS <|image>…<image|>" text, each frame
// through the image tower on its own, the rows in frame order.
func (g *Gemma4Vision) videoPrep(hiddenDim int, fr multimodal.Gemma4VideoFrames, times []float64, key []byte) ImagePrep {
	runs := make([]int, len(fr.Patches))
	for i := range runs {
		runs[i] = fr.Soft
	}
	n := fr.Soft * len(runs)
	p := ImagePrep{N: n, RunLens: runs, Hash: multimodal.HashImageBytes(key), Block: multimodal.Gemma4VideoBlock(fr.Soft, times)}
	p.Features = func() ([]float32, error) {
		out := make([]float32, 0, n*hiddenDim)
		for f := range fr.Patches {
			feats, err := g.features(fr.Patches[f], fr.Positions[f])
			if err != nil {
				return nil, fmt.Errorf("gemma4 vision encoder (video frame %d): %w", f, err)
			}
			out = append(out, feats...)
		}
		if len(out) != n*hiddenDim {
			return nil, fmt.Errorf("gemma4 encoder emitted %d features for a video, want %d (%d rows x %d)", len(out), n*hiddenDim, n, hiddenDim)
		}
		return out, nil
	}
	return p
}
