package towers

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
)

// Lfm2VLTower holds LFM2-VL's SigLIP2 NaFlex encoder, projector, and preprocessing config.
type Lfm2VLTower struct {
	Enc    *vision.Siglip2NaFlexEncoder
	Proj   *multimodal.Lfm2VLProjector
	PP     multimodal.Lfm2VLPreprocessConfig
	ImgTok int
}

func (t *Lfm2VLTower) Family() string { return "LFM2-VL" }
func (t *Lfm2VLTower) Kind() string   { return "lfm2vl" }
func (t *Lfm2VLTower) ImageTok() int  { return t.ImgTok }

func (t *Lfm2VLTower) Close() {
	if t.Enc != nil {
		t.Enc.Close()
	}
}

func (t *Lfm2VLTower) Prep(hidden int, img media.ImageRef) (ImagePrep, error) {
	layout, err := multimodal.Lfm2VLPreprocess(img.Data, t.PP)
	if err != nil {
		return ImagePrep{}, err
	}
	runLens := layout.Tokens(t.PP)
	n := 0
	for _, k := range runLens {
		n += k
	}
	p := ImagePrep{N: n, RunLens: runLens, Hash: multimodal.HashImageBytes(img.Data), Block: multimodal.Lfm2VLImageBlock(layout, t.PP)}
	p.Features = func() ([]float32, error) {
		out := make([]float32, 0, n*hidden)
		for i, tile := range layout.Tiles {
			patches, grid, err := vision.PatchifyNaFlex(tile.CHW, 3, tile.H, tile.W, t.PP.PatchSize)
			if err != nil {
				return nil, err
			}
			hid, err := t.Enc.Forward(patches, grid)
			if err != nil {
				return nil, fmt.Errorf("LFM2-VL vision tower, tile %d of %d: %w", i+1, len(layout.Tiles), err)
			}
			f, err := t.Proj.Forward(hid, grid)
			if err != nil {
				return nil, err
			}
			if len(f) != runLens[i]*hidden {
				return nil, fmt.Errorf("LFM2-VL tile %d: the projector emitted %d values, want %d", i+1, len(f), runLens[i]*hidden)
			}
			out = append(out, f...)
		}
		return out, nil
	}
	return p, nil
}

// LoadLfm2VL loads LFM2-VL's encoder, projector, and preprocessing config from dir.
func LoadLfm2VL(dir string) (*vision.Siglip2NaFlexEncoder, *multimodal.Lfm2VLProjector, multimodal.Lfm2VLPreprocessConfig, error) {
	enc, err := vision.LoadSiglip2NaFlexEncoder(dir, false)
	if err != nil {
		return nil, nil, multimodal.Lfm2VLPreprocessConfig{}, fmt.Errorf("load LFM2-VL vision tower (%s): %w", dir, err)
	}
	proj, err := multimodal.LoadLfm2VLProjector(dir)
	if err != nil {
		enc.Close()
		return nil, nil, multimodal.Lfm2VLPreprocessConfig{}, fmt.Errorf("load LFM2-VL projector (%s): %w", dir, err)
	}
	pp, err := multimodal.LoadLfm2VLPreprocessConfig(dir)
	if err != nil {
		enc.Close()
		return nil, nil, pp, err
	}
	if pp.PatchSize != enc.Cfg.PatchSize {
		enc.Close()
		return nil, nil, pp, fmt.Errorf("lfm2-vl: the processor's patch %d is not the tower's %d", pp.PatchSize, enc.Cfg.PatchSize)
	}
	return enc, proj, pp, nil
}

// PixtralTower holds Ministral 3's Pixtral encoder, projector, and preprocessing config.
type PixtralTower struct {
	Enc    *vision.PixtralVisionEncoder
	Proj   *multimodal.PixtralProjector
	PP     multimodal.PixtralPreprocessConfig
	ImgTok int
}

func (px *PixtralTower) Family() string { return "Pixtral" }
func (px *PixtralTower) Kind() string   { return "pixtral" }
func (px *PixtralTower) ImageTok() int  { return px.ImgTok }

func (px *PixtralTower) Close() {
	if px.Enc != nil {
		px.Enc.Close()
	}
}

func (px *PixtralTower) Prep(hidden int, img media.ImageRef) (ImagePrep, error) {
	chw, h, w, err := multimodal.PixtralPreprocess(img.Data, px.PP)
	if err != nil {
		return ImagePrep{}, err
	}
	patch := px.PP.PatchSize
	grid := [2]int{h / patch, w / patch}
	rows, cols := grid[0]/px.PP.MergeSize, grid[1]/px.PP.MergeSize
	runLens := make([]int, rows)
	for i := range runLens {
		runLens[i] = cols
	}
	p := ImagePrep{N: rows * cols, RunLens: runLens, Hash: multimodal.HashImageBytes(img.Data), Block: multimodal.PixtralImageBlock(rows, cols)}
	p.Features = func() ([]float32, error) {
		patches, g, err := vision.PixtralPatchify(chw, 3, h, w, patch)
		if err != nil {
			return nil, err
		}
		hid, err := px.Enc.Forward(patches, [][2]int{g})
		if err != nil {
			return nil, fmt.Errorf("pixtral vision tower: %w", err)
		}
		f, err := px.Proj.Forward(hid, [][2]int{g})
		if err != nil {
			return nil, err
		}
		if len(f) != rows*cols*hidden {
			return nil, fmt.Errorf("pixtral projector emitted %d values, want %d", len(f), rows*cols*hidden)
		}
		return f, nil
	}
	return p, nil
}

// LoadPixtral loads Ministral 3's Pixtral encoder, projector, and preprocessing config from dir.
func LoadPixtral(dir string) (*vision.PixtralVisionEncoder, *multimodal.PixtralProjector, multimodal.PixtralPreprocessConfig, error) {
	enc, err := vision.LoadPixtralVisionEncoder(dir, false)
	if err != nil {
		return nil, nil, multimodal.PixtralPreprocessConfig{}, fmt.Errorf("load pixtral vision tower (%s): %w", dir, err)
	}
	proj, err := multimodal.LoadPixtralProjector(dir)
	if err != nil {
		enc.Close()
		return nil, nil, multimodal.PixtralPreprocessConfig{}, fmt.Errorf("load mistral3 projector (%s): %w", dir, err)
	}
	pp, err := multimodal.LoadPixtralPreprocessConfig(dir)
	if err != nil {
		enc.Close()
		return nil, nil, pp, err
	}
	if pp.PatchSize != enc.Cfg.PatchSize {
		enc.Close()
		return nil, nil, pp, fmt.Errorf("pixtral: the processor's patch %d is not the tower's %d", pp.PatchSize, enc.Cfg.PatchSize)
	}
	return enc, proj, pp, nil
}

// HasVisionConfig reports whether dir/config.json defines a non-null vision_config object.
func HasVisionConfig(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return false
	}
	var c struct {
		Vision json.RawMessage `json:"vision_config"`
	}
	return json.Unmarshal(raw, &c) == nil && len(c.Vision) > 0 && string(c.Vision) != "null"
}

// MuseGlimmerTower holds Muse Glimmer 1.5's vision encoder (including adapter, projection,
// and perception_emb_norm) and preprocessing config.
type MuseGlimmerTower struct {
	Enc    *vision.MuseGlimmerVisionEncoder
	PP     multimodal.MuseGlimmerPreprocessConfig
	ImgTok int
}

func (m *MuseGlimmerTower) Family() string { return "Muse Glimmer" }
func (m *MuseGlimmerTower) Kind() string   { return "muse_glimmer" }
func (m *MuseGlimmerTower) ImageTok() int  { return m.ImgTok }

func (m *MuseGlimmerTower) Close() {
	if m.Enc != nil {
		_ = m.Enc.Close()
	}
}

func (m *MuseGlimmerTower) Prep(hidden int, img media.ImageRef) (ImagePrep, error) {
	patches, grid, err := multimodal.MuseGlimmerPreprocess(img.Data, m.PP)
	if err != nil {
		return ImagePrep{}, err
	}
	merge := m.Enc.Cfg.MergeSize
	n := (grid[0] * grid[1] * grid[2]) / (merge * merge)
	p := ImagePrep{
		N:     n,
		Hash:  multimodal.HashImageBytes(img.Data),
		Grid:  grid,
		Block: multimodal.MuseGlimmerImageBlock(n),
	}
	p.Features = func() ([]float32, error) {
		f, err := m.Enc.Forward(patches, [][3]int{grid})
		if err != nil {
			return nil, fmt.Errorf("muse_glimmer vision tower: %w", err)
		}
		if len(f) != n*hidden {
			return nil, fmt.Errorf("muse_glimmer vision tower emitted %d values, want %d", len(f), n*hidden)
		}
		return f, nil
	}
	return p, nil
}

// LoadMuseGlimmer loads Muse Glimmer's vision encoder and preprocessing config from dir.
func LoadMuseGlimmer(dir string) (*vision.MuseGlimmerVisionEncoder, multimodal.MuseGlimmerPreprocessConfig, error) {
	enc, err := vision.LoadMuseGlimmerVisionEncoder(dir)
	if err != nil {
		return nil, multimodal.MuseGlimmerPreprocessConfig{}, fmt.Errorf("load muse_glimmer vision tower (%s): %w", dir, err)
	}
	pp, err := multimodal.LoadMuseGlimmerPreprocessConfig(dir)
	if err != nil {
		_ = enc.Close()
		return nil, pp, err
	}
	if pp.PatchSize != enc.Cfg.PatchSize {
		_ = enc.Close()
		return nil, pp, fmt.Errorf("muse_glimmer: processor patch %d != tower patch %d", pp.PatchSize, enc.Cfg.PatchSize)
	}
	return enc, pp, nil
}

// Llama4Tower holds Llama 4's vision encoder (with adapter and optional multi_modal_projector)
// and preprocessing config.
type Llama4Tower struct {
	Enc    *vision.Llama4VisionEncoder
	PP     multimodal.Llama4PreprocessConfig
	ImgTok int
}

func (l *Llama4Tower) Family() string { return "Llama 4" }
func (l *Llama4Tower) Kind() string   { return "llama4" }
func (l *Llama4Tower) ImageTok() int  { return l.ImgTok }

func (l *Llama4Tower) Close() {
	if l.Enc != nil {
		_ = l.Enc.Close()
	}
}

func (l *Llama4Tower) Prep(hidden int, img media.ImageRef) (ImagePrep, error) {
	lay, err := multimodal.Llama4Preprocess(img.Data, l.PP)
	if err != nil {
		return ImagePrep{}, err
	}
	runs := multimodal.Llama4RunLens(lay.RatioH, lay.RatioW, lay.PatchesPerTile)
	n := lay.NumTiles * lay.PatchesPerTile
	p := ImagePrep{
		N:       n,
		RunLens: runs,
		Hash:    multimodal.HashImageBytes(img.Data),
		Block:   multimodal.Llama4ImageBlock(lay.RatioH, lay.RatioW, lay.PatchesPerTile),
	}
	p.Features = func() ([]float32, error) {
		f, err := l.Enc.Forward(lay.Pixels, lay.NumTiles)
		if err != nil {
			return nil, fmt.Errorf("llama4 vision tower: %w", err)
		}
		if len(f) != n*hidden {
			return nil, fmt.Errorf("llama4 vision tower emitted %d values, want %d", len(f), n*hidden)
		}
		return f, nil
	}
	return p, nil
}

// LoadLlama4 loads Llama 4's vision encoder and preprocessing config from dir.
func LoadLlama4(dir string) (*vision.Llama4VisionEncoder, multimodal.Llama4PreprocessConfig, error) {
	enc, err := vision.LoadLlama4VisionEncoder(dir)
	if err != nil {
		return nil, multimodal.Llama4PreprocessConfig{}, fmt.Errorf("load llama4 vision tower (%s): %w", dir, err)
	}
	pp, err := multimodal.LoadLlama4PreprocessConfig(dir)
	if err != nil {
		_ = enc.Close()
		return nil, pp, err
	}
	if pp.PatchSize != enc.Cfg.PatchSize || pp.TileSize != enc.Cfg.ImageSize {
		_ = enc.Close()
		return nil, pp, fmt.Errorf("llama4: processor tile/patch %d/%d != tower %d/%d", pp.TileSize, pp.PatchSize, enc.Cfg.ImageSize, enc.Cfg.PatchSize)
	}
	return enc, pp, nil
}
