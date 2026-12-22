// Package towerload attaches a checkpoint's vision or audio tower to the models that take its input: it reads the
// family from the checkpoint's config, places the tower on a device, and gives each model its own handle (the image or
// audio placeholder token is looked up in that model's tokenizer). goinfer-serve and goinfer-chat both load towers
// through Attach, so a family added here is added to both.
package towerload

import (
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towerfit"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Target is a loaded model a tower attaches to. TowerModel may be nil only where no family check needs the decoder's
// config (a test that attaches nothing).
type Target interface {
	TowerName() string
	TowerTokenizer() *tokenizer.Tokenizer
	TowerModel() *decoder.Model
	SetVision(towers.VisionTower)
	SetAudio(towers.AudioTower)
}

// Options are the serving flags that place a tower. Require is -require-backend: a device tower that cannot start is
// an error instead of a CPU fallback.
type Options struct {
	Tower   towerfit.Config
	Require bool
}

// Discover reports whether the checkpoint directory cand carries a tower Attach can load, returning cand when it does
// and "" otherwise. It reads config files only.
func Discover(cand string) string {
	fi, err := os.Stat(cand)
	if err != nil || !fi.IsDir() {
		return ""
	}
	switch towerfit.VisionModelType(cand) {
	case "qwen2_5_vl", "gemma4", "qwen3_asr", "voxtral", "mistral3", "lfm2_vl":
		return cand
	case "muse_glimmer", "llama4":
		if towers.HasVisionConfig(cand) {
			return cand
		}
		return ""
	}
	if towers.IsQwen35VisionDir(cand) || towers.IsGlmOcrVisionDir(cand) {
		return cand
	}
	if _, err := multimodal.LoadProjector(cand); err == nil {
		return cand
	}
	return ""
}

// Modalities reports which inputs a checkpoint directory Discover accepts takes: images, audio, or both (a Gemma 4
// checkpoint with an audio_config). It reads config files only, so a caller can refuse a flag before the model loads.
func Modalities(dir string) (image, audio bool) {
	if Discover(dir) == "" {
		return false, false
	}
	switch towerfit.VisionModelType(dir) {
	case "qwen3_asr", "voxtral":
		return false, true
	case "gemma4":
		return true, towers.HasAudioConfig(dir)
	}
	return true, false
}

// Attach loads the tower at dir (a checkpoint directory, or a Qwen3.5+ GGUF mmproj file) and gives every target its
// handle. Load lines and placement notes go to stderr.
func Attach(dir string, o Options, targets []Target) error {
	if err := towerfit.WebGPUTowerFits(o.Tower, dir); err != nil {
		return err
	}
	if fi, err := os.Stat(dir); err == nil && !fi.IsDir() && strings.HasSuffix(strings.ToLower(dir), ".gguf") {
		route := o.Tower.RouteVisionTower("qwen3_5", true)
		be := route.Backend
		if route.Note != "" {
			fmt.Fprintln(os.Stderr, route.Note)
		}
		return loadQwen35MMProj(targets, dir, towerfit.TowerInt8("qwen3_5", o.Tower.VisionQuant, be), be, o.Require)
	}
	mt := towerfit.VisionModelType(dir)
	route := o.Tower.RouteVisionTower(mt, false)
	vbe := route.Backend
	if route.Note != "" {
		fmt.Fprintln(os.Stderr, route.Note)
	}
	int8Tower := towerfit.TowerInt8(mt, o.Tower.VisionQuant, vbe)
	switch mt {
	case "qwen2_5_vl":
		return LoadQwen25Vision(targets, dir, int8Tower, vbe, o.Require)
	case "qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen3_vl_moe", "qwen4_moe":
		return loadQwen35VisionTower(targets, dir, int8Tower, vbe, o.Require)
	case "qwen3_asr":
		return loadQwenASR(targets, dir, o.Tower.TowerBackend())
	case "voxtral":
		return LoadVoxtral(targets, dir, o.Tower.TowerBackend())
	case "glm_ocr":
		return loadGlmOcrVisionTower(targets, dir, int8Tower, o.Tower.VisionMaxPixels, vbe, o.Require)
	case "gemma4":
		return LoadGemma4Vision(targets, dir, int8Tower, vbe, o.Require)
	case "mistral3":
		return loadPixtralVisionTower(targets, dir)
	case "lfm2_vl":
		return loadLfm2VLVisionTower(targets, dir)
	case "muse_glimmer":
		return loadMuseGlimmerVisionTower(targets, dir)
	case "llama4":
		return loadLlama4VisionTower(targets, dir)
	}
	tb := o.Tower.TowerBackend()
	floatDefault := o.Tower.VisionQuant == "" && (tb == "cuda" || tb == "metal") && !int8Tower
	enc, int8Tower, residentOK, err := towers.AttachGemma3Tower(towers.SiglipLoader(dir, vbe == "metal"), int8Tower, floatDefault, vbe, o.Require, os.Stderr)
	if err != nil {
		return err
	}
	proj, err := multimodal.LoadProjector(dir)
	if err != nil {
		return fmt.Errorf("load vision projector (%s): %w", dir, err)
	}
	for _, t := range targets {
		g := &towers.Gemma3Vision{Enc: enc, Proj: proj, Cfg: vision.Gemma3(), ImgTok: -1}
		t.SetVision(g)
		if id, ok := t.TowerTokenizer().TokenID(multimodal.ImageSoftToken); ok {
			g.ImgTok = id
		}
		if g.ImgTok < 0 {
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.ImageSoftToken)
		}
		vq := "f32"
		if int8Tower {
			vq = "int8"
		}
		if residentOK {
			vq += "/" + vbe + "-resident"
		}
		fmt.Fprintf(os.Stderr, "loaded vision tower for %q (%d image tokens/image, soft-token id %d, encoder %s) from %s\n", t.TowerName(), proj.MMTokens(), g.ImgTok, vq, dir)
	}
	return nil
}

// LoadQwen25Vision attaches a Qwen2.5-VL checkpoint's vision tower on backend (Attach picks the backend by route).
func LoadQwen25Vision(targets []Target, dir string, int8Tower bool, backend string, require bool) error {
	enc, err := vision.LoadQwenVisionEncoder(dir, int8Tower)
	if err != nil {
		return fmt.Errorf("load qwen2.5-vl vision encoder (%s): %w", dir, err)
	}
	where := "CPU"
	if backend == "metal" {
		ok, err := towerfit.AttachResidentTower("Qwen2.5-VL", enc, backend, require, os.Stderr)
		if err != nil {
			return err
		}
		if ok {
			where = "Metal"
		}
	} else if where, err = towers.QwenTowerPlacement(backend, int8Tower, require, enc.EnableResident, os.Stderr); err != nil {
		return err
	}
	if !strings.HasPrefix(where, "CPU") {
		towers.ReleaseTowerBlocks("Qwen2.5-VL", enc)
	}
	pp, err := multimodal.LoadQwenPreprocessConfig(dir)
	if err != nil {
		return fmt.Errorf("qwen2.5-vl preprocessor config (%s): %w", dir, err)
	}
	for _, t := range targets {
		q := &towers.Qwen25Vision{QwenGrid: towers.QwenGrid{PP: pp, Merge: enc.Cfg.SpatialMergeSize, ImgTok: -1}, Enc: enc, Require: require}
		t.SetVision(q)
		if id, ok := t.TowerTokenizer().TokenID(multimodal.QwenImagePad); ok {
			q.ImgTok = id
		}
		if q.ImgTok < 0 {
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.QwenImagePad)
		}
		if id, ok := t.TowerTokenizer().TokenID(multimodal.QwenVideoPad); ok && id > 0 {
			q.VideoPad = id
		}
		q.TokensPerSecond = enc.Cfg.TokensPerSecond
		if q.TokensPerSecond <= 0 {
			q.TokensPerSecond = 4 // Qwen2_5_VLVisionConfig's default
		}
		fmt.Fprintf(os.Stderr, "loaded Qwen2.5-VL vision tower for %q (merge %d, image-pad id %d, video-pad id %d, tower on %s) from %s\n", t.TowerName(), q.Merge, q.ImgTok, q.VideoPad, where, dir)
	}
	return nil
}

// LoadGemma4Vision attaches a Gemma 4 checkpoint's vision tower on backend, and its audio tower when it has one.
func LoadGemma4Vision(targets []Target, dir string, int8Tower bool, backend string, require bool) error {
	for _, t := range targets {
		if bd := t.TowerModel().Config().UseBidirectionalAttention; bd != "" && bd != "vision" {
			return fmt.Errorf("gemma4 vision: %q sets use_bidirectional_attention=%q, not the supported %q value; GenerateGemma4VL only implements the E2B/E4B-class causal case (unset) and the 26B-A4B/31B-class %q blockwise case", t.TowerName(), bd, "vision", "vision")
		}
	}
	enc, err := vision.LoadGemma4Encoder(dir, int8Tower)
	if err != nil {
		return fmt.Errorf("load gemma4 vision encoder (%s): %w", dir, err)
	}
	pp, err := multimodal.LoadGemma4PreprocessConfig(dir)
	if err != nil {
		return fmt.Errorf("gemma4 vision preprocessor config (%s): %w", dir, err)
	}
	tower, where, err := towers.ChooseGemma4Tower(enc, int8Tower, backend, require)
	if err != nil {
		return err
	}
	swap := gemma4TowerSwap(targets, enc, tower, backend, dir)
	if swap != nil {
		tower = nil
		where += ", loaded for each encode and released after it"
	} else if tower != nil {
		towers.ReleaseTowerBlocks("Gemma 4", enc)
	}
	for _, t := range targets {
		g := &towers.Gemma4Vision{Enc: enc, Tower: tower, Swap: swap, MaxSoft: pp.MaxSoftTokens, ImgTok: -1}
		t.SetVision(g)
		tk := t.TowerTokenizer()
		if id, ok := tk.TokenID(multimodal.Gemma4ImageSoftToken); ok {
			g.ImgTok = id
		}
		if id, ok := tk.TokenID(multimodal.Gemma4VideoSoftToken); ok && id > 0 {
			g.VideoSoft = id
		}
		if g.ImgTok < 0 {
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.Gemma4ImageSoftToken)
		}
		fmt.Fprintf(os.Stderr, "loaded Gemma 4 vision tower for %q (max %d soft tokens/image, soft-token id %d, tower on %s) from %s\n", t.TowerName(), g.MaxSoft, g.ImgTok, where, dir)
		if towers.HasAudioConfig(dir) {
			id, ok := tk.TokenID(multimodal.Gemma4AudioSoftToken)
			if !ok {
				return fmt.Errorf("audio: %s has an audio tower but its tokenizer has no %q token", dir, multimodal.Gemma4AudioSoftToken)
			}
			at := &towers.Gemma4Audio{Dir: dir, Tok: id}
			t.SetAudio(at)
			var where string
			at.Device, where = gemma4AudioDevice(backend)
			fmt.Fprintf(os.Stderr, "Gemma 4 audio input on for %q (audio-token id %d; the tower loads on the first clip, %s) from %s\n", t.TowerName(), id, where, dir)
		}
	}
	return nil
}

// gemma4AudioDevice is the audio accelerator Gemma 4's conformer blocks run on for a vision tower on backend, and how serve
// names the placement: the backend's own when this binary registers one for it (Metal, CUDA), else the CPU ("").
func gemma4AudioDevice(backend string) (device, where string) {
	names := map[string]string{"metal": "Metal", "cuda": "CUDA"}
	if n, ok := names[backend]; ok && slices.Contains(embeddinggemma2.AudioAccelerators(), backend) {
		return backend, n + " (the conformer blocks; subsample and tail on the CPU)"
	}
	return "", "CPU"
}

func loadQwenASR(targets []Target, dir, backend string) error {
	for _, t := range targets {
		id, ok := t.TowerTokenizer().TokenID("<|audio_pad|>")
		if !ok {
			return fmt.Errorf("audio: %s is a Qwen3-ASR checkpoint but its tokenizer has no <|audio_pad|> token", dir)
		}
		t.SetAudio(&towers.QwenASRAudio{Dir: dir, Backend: backend})
		fmt.Fprintf(os.Stderr, "Qwen3-ASR audio input on for %q (audio-pad id %d; the encoder loads on the first clip, float32, its layers on %s when this binary has a device encoder for it, else the CPU) from %s\n", t.TowerName(), id, backend, dir)
	}
	return nil
}

// LoadVoxtral attaches a Voxtral checkpoint's audio encoder, run on backend when this binary has a device encoder.
func LoadVoxtral(targets []Target, dir, backend string) error {
	for _, t := range targets {
		if _, ok := t.TowerTokenizer().TokenID("[AUDIO]"); !ok {
			return fmt.Errorf("audio: %s is a Voxtral checkpoint but its tokenizer has no [AUDIO] token (a Tekken tokenizer is needed: tekken.json beside the weights)", dir)
		}
		t.SetAudio(&towers.VoxtralAudio{Dir: dir, Backend: backend})
		fmt.Fprintf(os.Stderr, "Voxtral audio input on for %q (the encoder loads on the first clip, float32, on %s when this binary has a device encoder for it, else the CPU; a clip over %d s is refused) from %s\n", t.TowerName(), backend, towers.VoxtralMaxSeconds, dir)
	}
	return nil
}

// gemma4TowerSwap is the CUDA expert-cache swap for a lone MoE Gemma 4 target: the device tower loads for each encode
// and the expert cache takes its VRAM between images. nil when it does not apply.
func gemma4TowerSwap(targets []Target, enc *vision.Gemma4Encoder, tower multimodal.Gemma4TowerAccelerator, backend, dir string) *towerfit.TowerSwap {
	if tower == nil || backend != "cuda" || len(targets) != 1 {
		return nil
	}
	m := targets[0].TowerModel()
	if m == nil {
		return nil
	}
	before, ok := m.ExpertCacheStats()
	if !ok {
		return nil
	}
	d, ok := towerfit.ReadTowerDims(dir)
	if !ok {
		return nil
	}
	_ = tower.Close()
	if after, err := m.ResizeExpertCache(0); err != nil {
		fmt.Fprintf(os.Stderr, "vision: the expert cache stays at %d slots/layer between images: %v\n", before.Slots, err)
	} else {
		fmt.Fprintf(os.Stderr, "vision: the expert cache grows from %d to %d slots/layer between images; the Gemma 4 tower loads for each encode\n", before.Slots, after)
	}
	return towerfit.NewTowerSwap(enc, backend, m, towerfit.TowerVRAMEstimate("gemma4", d, 0))
}

func loadQwen35VisionTower(targets []Target, dir string, int8Tower bool, backend string, require bool) error {
	tower, pp, err := towers.SetupQwen35Vision(dir, int8Tower)
	if err != nil {
		return err
	}
	if tower.Plan, err = towers.PlanGridTower("Qwen3.5", multimodal.Qwen3Towers(), int8Tower, backend, require); err != nil {
		return err
	}
	return attachQwen35Tower(targets, tower, pp, dir)
}

func loadQwen35MMProj(targets []Target, path string, int8Tower bool, backend string, require bool) error {
	if len(targets) == 0 {
		return fmt.Errorf("-vision %s: no model is loaded", path)
	}
	c := targets[0].TowerModel().Config()
	tower, pp, err := towers.SetupQwen35MMProj(path, c.ModelType, c.HiddenDim, int8Tower)
	if err != nil {
		return err
	}
	if tower.Plan, err = towers.PlanGridTower("Qwen3.5", multimodal.Qwen3Towers(), int8Tower, backend, require); err != nil {
		return err
	}
	return attachQwen35Tower(targets, tower, pp, path)
}

func attachQwen35Tower(targets []Target, tower *towers.Qwen3Tower, pp multimodal.QwenPreprocessConfig, dir string) error {
	for _, t := range targets {
		q := &towers.Qwen3Vision{QwenGrid: towers.QwenGrid{PP: pp, Merge: pp.MergeSize, ImgTok: -1}, Qwen3Tower: tower}
		t.SetVision(q)
		if id, ok := t.TowerTokenizer().TokenID(multimodal.QwenImagePad); ok {
			q.ImgTok = id
		}
		if q.ImgTok < 0 {
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.QwenImagePad)
		}
		if id, ok := t.TowerTokenizer().TokenID(multimodal.QwenVideoPad); ok && id > 0 {
			vpp, err := multimodal.LoadQwen3VideoPreprocessConfig(dir)
			if err != nil {
				return err
			}
			q.VideoPad, q.VideoPP = id, vpp
		}
		family := "Qwen3.5"
		if tower.Deep > 0 {
			family = "Qwen3-VL"
		}
		fmt.Fprintf(os.Stderr, "%s vision for %q: tower (%s) loads on first image (merge %d, image-pad id %d, <= %d tokens/image) from %s\n",
			family, t.TowerName(), tower.Plan.Where, q.Merge, q.ImgTok, towerfit.Qwen3MaxImageTokens, dir)
	}
	return nil
}

func loadGlmOcrVisionTower(targets []Target, dir string, int8Tower bool, maxPixels int, backend string, require bool) error {
	tower, pp, err := towers.SetupGlmOcrVision(dir, int8Tower, maxPixels)
	if err != nil {
		return err
	}
	if tower.Plan, err = towers.PlanGridTower("GLM-OCR", multimodal.GlmOcrTowers(), int8Tower, backend, require); err != nil {
		return err
	}
	for _, t := range targets {
		g := &towers.GlmVision{QwenGrid: towers.QwenGrid{PP: pp, Merge: pp.MergeSize, ImgTok: -1}, GlmOcrTower: tower}
		t.SetVision(g)
		if id, ok := t.TowerTokenizer().TokenID(multimodal.GlmOcrImagePad); ok {
			g.ImgTok = id
		}
		if g.ImgTok < 0 {
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.GlmOcrImagePad)
		}
		q := "f32"
		if int8Tower {
			q = "int8"
		}
		fmt.Fprintf(os.Stderr, "GLM-OCR vision for %q: tower (%s, %s) loads on first image (merge %d, image id %d, pixel budget %d..%d px = at most %d image tokens) from %s\n",
			t.TowerName(), q, tower.Plan.Where, g.Merge, g.ImgTok, pp.MinPixels, pp.MaxPixels, pp.MaxPixels/(pp.PatchSize*pp.PatchSize*pp.MergeSize*pp.MergeSize), dir)
	}
	return nil
}

func loadPixtralVisionTower(targets []Target, dir string) error {
	enc, proj, pp, err := towers.LoadPixtral(dir)
	if err != nil {
		return err
	}
	for _, t := range targets {
		if h := t.TowerModel().Config().HiddenDim; h != proj.TextHidden() {
			enc.Close()
			return fmt.Errorf("pixtral: the projector emits %d-wide rows and %q's decoder takes %d", proj.TextHidden(), t.TowerName(), h)
		}
		tk := t.TowerTokenizer()
		id, ok := tk.TokenID(multimodal.PixtralImageToken)
		if !ok {
			enc.Close()
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.PixtralImageToken)
		}
		for _, s := range []string{multimodal.PixtralImageBreak, multimodal.PixtralImageEnd} {
			if _, ok := tk.TokenID(s); !ok {
				enc.Close()
				return fmt.Errorf("vision: tokenizer has no %q token", s)
			}
		}
		t.SetVision(&towers.PixtralTower{Enc: enc, Proj: proj, PP: pp, ImgTok: id})
		fmt.Fprintf(os.Stderr, "loaded Pixtral vision tower for %q (%d layers, image token id %d, tower on CPU, float32) from %s\n", t.TowerName(), enc.Cfg.NumHiddenLayers, id, dir)
	}
	return nil
}

func loadLfm2VLVisionTower(targets []Target, dir string) error {
	enc, proj, pp, err := towers.LoadLfm2VL(dir)
	if err != nil {
		return err
	}
	for _, t := range targets {
		if h := t.TowerModel().Config().HiddenDim; h != proj.TextHidden() {
			enc.Close()
			return fmt.Errorf("lfm2-vl: the projector emits %d-wide rows and %q's decoder takes %d", proj.TextHidden(), t.TowerName(), h)
		}
		tk := t.TowerTokenizer()
		id, ok := tk.TokenID(multimodal.Lfm2VLImageToken)
		if !ok {
			enc.Close()
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.Lfm2VLImageToken)
		}
		for _, s := range []string{multimodal.Lfm2VLImageStart, multimodal.Lfm2VLImageEnd, multimodal.Lfm2VLThumbnail, multimodal.Lfm2VLRowColToken(0, 0)} {
			if _, ok := tk.TokenID(s); !ok {
				enc.Close()
				return fmt.Errorf("vision: tokenizer has no %q token", s)
			}
		}
		t.SetVision(&towers.Lfm2VLTower{Enc: enc, Proj: proj, PP: pp, ImgTok: id})
		fmt.Fprintf(os.Stderr, "loaded LFM2-VL vision tower for %q (SigLIP2 NaFlex, %d layers, image token id %d, tower on CPU, float32) from %s\n", t.TowerName(), enc.Cfg.NumHiddenLayers, id, dir)
	}
	return nil
}

func loadMuseGlimmerVisionTower(targets []Target, dir string) error {
	enc, pp, err := towers.LoadMuseGlimmer(dir)
	if err != nil {
		return err
	}
	for _, t := range targets {
		if h := t.TowerModel().Config().HiddenDim; enc.Cfg.TextHiddenSize > 0 && h != enc.Cfg.TextHiddenSize {
			_ = enc.Close()
			return fmt.Errorf("muse_glimmer: the vision projector emits %d-wide rows and %q's decoder takes %d", enc.Cfg.TextHiddenSize, t.TowerName(), h)
		}
		tk := t.TowerTokenizer()
		id, ok := tk.TokenID(multimodal.MuseGlimmerImageToken)
		if !ok {
			_ = enc.Close()
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.MuseGlimmerImageToken)
		}
		for _, s := range []string{multimodal.MuseGlimmerImageStart, multimodal.MuseGlimmerImageEnd} {
			if _, ok := tk.TokenID(s); !ok {
				_ = enc.Close()
				return fmt.Errorf("vision: tokenizer has no %q token", s)
			}
		}
		t.SetVision(&towers.MuseGlimmerTower{Enc: enc, PP: pp, ImgTok: id})
		fmt.Fprintf(os.Stderr, "loaded Muse Glimmer vision tower for %q (%d layers, image patch token id %d, tower on CPU, float32) from %s\n", t.TowerName(), enc.Cfg.NumHiddenLayers, id, dir)
	}
	return nil
}

func loadLlama4VisionTower(targets []Target, dir string) error {
	enc, pp, err := towers.LoadLlama4(dir)
	if err != nil {
		return err
	}
	for _, t := range targets {
		if h := t.TowerModel().Config().HiddenDim; enc.Cfg.TextHiddenSize > 0 && h != enc.Cfg.TextHiddenSize {
			_ = enc.Close()
			return fmt.Errorf("llama4: the vision projector emits %d-wide rows and %q's decoder takes %d", enc.Cfg.TextHiddenSize, t.TowerName(), h)
		}
		tk := t.TowerTokenizer()
		id, ok := tk.TokenID(multimodal.Llama4ImageToken)
		if !ok {
			_ = enc.Close()
			return fmt.Errorf("vision: tokenizer has no %q token (needed to place image embeddings)", multimodal.Llama4ImageToken)
		}
		for _, s := range []string{multimodal.Llama4ImageStart, multimodal.Llama4ImageEnd, multimodal.Llama4ImageMarker} {
			if _, ok := tk.TokenID(s); !ok {
				_ = enc.Close()
				return fmt.Errorf("vision: tokenizer has no %q token", s)
			}
		}
		t.SetVision(&towers.Llama4Tower{Enc: enc, PP: pp, ImgTok: id})
		fmt.Fprintf(os.Stderr, "loaded Llama 4 vision tower for %q (%d layers, tile %d, patch token id %d, tower on CPU, float32) from %s\n", t.TowerName(), enc.Cfg.NumHiddenLayers, enc.Cfg.ImageSize, id, dir)
	}
	return nil
}
