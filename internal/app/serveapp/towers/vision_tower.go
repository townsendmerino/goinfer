package towers

import (
	"fmt"
	"sync"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towerfit"
	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
)

// Gemma3Vision holds Gemma 3's SigLIP encoder and projector.
type Gemma3Vision struct {
	Enc    *vision.Encoder
	Proj   *multimodal.Projector
	Cfg    vision.Config
	ImgTok int
}

func (g *Gemma3Vision) Family() string { return "Gemma 3 SigLIP" }
func (g *Gemma3Vision) Kind() string   { return "gemma3" }
func (g *Gemma3Vision) ImageTok() int  { return g.ImgTok }
func (g *Gemma3Vision) Close()         { g.Enc.Close() }

func (g *Gemma3Vision) Prep(hiddenDim int, img media.ImageRef) (ImagePrep, error) {
	p := ImagePrep{Hash: multimodal.HashImageBytes(img.Data)}
	pv, err := vision.Preprocess(img.Data, g.Cfg)
	if err != nil {
		return p, err
	}
	n := g.Proj.MMTokens()
	p.N = n
	p.Features = func() ([]float32, error) {
		hidden, err := g.Enc.Forward(pv.Data)
		if err != nil {
			return nil, fmt.Errorf("vision encoder: %w", err)
		}
		feats, err := g.Proj.Forward(hidden)
		if err != nil {
			return nil, fmt.Errorf("vision projector: %w", err)
		}
		if len(feats) != n*hiddenDim {
			return nil, fmt.Errorf("projector emitted %d features, want %d", len(feats), n*hiddenDim)
		}
		return feats, nil
	}
	p.Block = multimodal.Gemma3PromptBlock(n)
	return p, nil
}

// Qwen25Vision holds Qwen2.5-VL's ViT encoder and preprocessing grid. It takes video (VideoTower): VideoPad is the
// <|video_pad|> id (0 when the tokenizer has none, and then no video) and TokensPerSecond the vision config's
// tokens_per_second, which scales a video's m-RoPE time step.
type Qwen25Vision struct {
	QwenGrid
	Enc             *vision.QwenVisionEncoder
	devMu           sync.Mutex
	Require         bool
	VideoPad        int
	TokensPerSecond int
}

func (q *Qwen25Vision) Family() string  { return "Qwen2.5-VL" }
func (q *Qwen25Vision) Kind() string    { return "qwen" }
func (q *Qwen25Vision) ImageTok() int   { return q.ImgTok }
func (q *Qwen25Vision) Grid() *QwenGrid { return &q.QwenGrid }
func (q *Qwen25Vision) DeepSets() int   { return 0 }
func (q *Qwen25Vision) Close()          { q.Enc.Close() }

// Prep preprocesses one image; an animated GIF becomes a video (gifVideo) when the tokenizer has the video token.
func (q *Qwen25Vision) Prep(hiddenDim int, img media.ImageRef) (ImagePrep, error) {
	if q.VideoPad > 0 {
		if p, ok, err := q.gifVideo(hiddenDim, img); ok || err != nil {
			return p, err
		}
	}
	return qwenPrep(hiddenDim, q, img)
}

func (q *Qwen25Vision) Features(pv []float32, grid [3]int) ([]float32, error) {
	q.devMu.Lock()
	defer q.devMu.Unlock()
	return QwenDeviceForward(q.Enc, q.Require, func() ([]float32, error) { return q.Enc.Forward(pv, [][3]int{grid}) })
}

// Qwen3Vision binds a lazy Qwen3Tower to one model entry's preprocessing grid and placeholder token. It takes video
// (VideoTower) when VideoPad is the tokenizer's <|video_pad|> id (0: none) and VideoPP the video processor's config.
type Qwen3Vision struct {
	QwenGrid
	*Qwen3Tower
	VideoPad int
	VideoPP  multimodal.QwenPreprocessConfig
}

func (q *Qwen3Vision) Family() string  { return "Qwen3.5+ vision" }
func (q *Qwen3Vision) Kind() string    { return "qwen" }
func (q *Qwen3Vision) ImageTok() int   { return q.ImgTok }
func (q *Qwen3Vision) Grid() *QwenGrid { return &q.QwenGrid }
func (q *Qwen3Vision) DeepSets() int   { return q.Deep }

// Prep preprocesses one image; an animated GIF becomes a video (gifVideo) when the tokenizer has the video token.
func (q *Qwen3Vision) Prep(hiddenDim int, img media.ImageRef) (ImagePrep, error) {
	if q.VideoPad > 0 {
		if p, ok, err := q.gifVideo(hiddenDim, img); ok || err != nil {
			return p, err
		}
	}
	return qwenPrep(hiddenDim, q, img)
}

func (q *Qwen3Vision) Close() {
	if q.Acc != nil {
		_ = q.Acc.Close()
	}
	if q.Enc != nil {
		q.Enc.Close()
	}
}

// GlmVision binds a lazy GlmOcrTower to one model entry's preprocessing grid and placeholder token.
type GlmVision struct {
	QwenGrid
	*GlmOcrTower
}

func (g *GlmVision) Family() string  { return "GLM-OCR" }
func (g *GlmVision) Kind() string    { return "qwen" }
func (g *GlmVision) ImageTok() int   { return g.ImgTok }
func (g *GlmVision) Grid() *QwenGrid { return &g.QwenGrid }
func (g *GlmVision) DeepSets() int   { return 0 }

func (g *GlmVision) Prep(hiddenDim int, img media.ImageRef) (ImagePrep, error) {
	return qwenPrep(hiddenDim, g, img)
}

func (g *GlmVision) Close() {
	if g.Acc != nil {
		_ = g.Acc.Close()
	}
	if g.Enc != nil {
		g.Enc.Close()
	}
}

func qwenPrep(hiddenDim int, t QwenGridTower, img media.ImageRef) (ImagePrep, error) {
	p := ImagePrep{Hash: multimodal.HashImageBytes(img.Data)}
	g := t.Grid()
	pv, grid, err := multimodal.QwenPreprocess(img.Data, g.PP)
	if err != nil {
		return p, err
	}
	n := multimodal.QwenMergedTokens(grid, g.Merge)
	deepSets := t.DeepSets()
	p.N, p.Grid, p.DeepSets = n, grid, deepSets
	p.Features = func() ([]float32, error) {
		feats, err := t.Features(pv, grid)
		if err != nil {
			return nil, fmt.Errorf("qwen vision encoder: %w", err)
		}
		if len(feats) != n*hiddenDim*(1+deepSets) {
			return nil, fmt.Errorf("qwen encoder emitted %d features, want %d (%d rows x %d, %d DeepStack sets)", len(feats), n*hiddenDim*(1+deepSets), n, hiddenDim, deepSets)
		}
		return feats, nil
	}
	p.Block = multimodal.QwenImageBlock(n)
	return p, nil
}

// Gemma4Vision holds Gemma 4's vision encoder and optional device accelerator or swapper. VideoSoft is the <|video|>
// id, or 0 when the tokenizer has none: then the tower takes no video, and an animated GIF is its first frame.
type Gemma4Vision struct {
	Enc       *vision.Gemma4Encoder
	Tower     multimodal.Gemma4TowerAccelerator
	Swap      *towerfit.TowerSwap
	MaxSoft   int
	ImgTok    int
	VideoSoft int
}

func (g *Gemma4Vision) Family() string { return "Gemma 4 vision" }
func (g *Gemma4Vision) Kind() string   { return "gemma4" }
func (g *Gemma4Vision) ImageTok() int  { return g.ImgTok }

func (g *Gemma4Vision) Close() {
	if g.Tower != nil {
		_ = g.Tower.Close()
	}
	if g.Enc != nil {
		g.Enc.Close()
	}
}

func (g *Gemma4Vision) Prep(hiddenDim int, img media.ImageRef) (ImagePrep, error) {
	if g.VideoSoft > 0 {
		if p, ok, err := g.gifVideo(hiddenDim, img); ok || err != nil {
			return p, err
		}
	}
	p := ImagePrep{Hash: multimodal.HashImageBytes(img.Data)}
	patches, positionIDs, err := vision.Gemma4Preprocess(img.Data, g.MaxSoft)
	if err != nil {
		return p, err
	}
	n := multimodal.Gemma4PooledTokens(positionIDs, g.Enc.Cfg.PoolingKernelSize)
	p.N = n
	p.Features = func() ([]float32, error) {
		feats, err := g.features(patches, positionIDs)
		if err != nil {
			return nil, fmt.Errorf("gemma4 vision encoder: %w", err)
		}
		if len(feats) != n*hiddenDim {
			return nil, fmt.Errorf("gemma4 encoder emitted %d features, want %d", len(feats), n*hiddenDim)
		}
		return feats, nil
	}
	p.Block = multimodal.Gemma4ImageBlock(n)
	return p, nil
}

// features runs one image's patches through the swapper, else the encoder and its accelerator.
func (g *Gemma4Vision) features(patches []float32, positionIDs [][2]int) ([]float32, error) {
	if g.Swap != nil {
		return g.Swap.Features(patches, positionIDs)
	}
	return multimodal.Gemma4TowerFeatures(g.Enc, g.Tower, patches, positionIDs)
}
