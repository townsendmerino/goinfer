package chatapp

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/engine"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towerfit"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towerload"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/pull"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// --image on a family other than GLM-OCR, and --audio: one file, one answer, through goinfer-serve's media path. The
// tower is loaded by towerload.Attach (serve's loader), the prompt is assembled by towers (serve's assembly), and the
// generation is engine.GenerateMedia (the generator serve's engine takes for a media turn). GLM-OCR keeps its own path
// (image.go) for its OCR prompt and --schema extraction.

// mediaKind is the path a --image or --audio run takes.
type mediaKind int

const (
	mediaNone   mediaKind = iota
	mediaGlmOcr           // GLM-OCR's one-image OCR path (image.go)
	mediaImage            // any other vision family, through serve's media path
	mediaAudio            // an audio-in family, through serve's media path
)

const (
	imageFamilies = "Gemma 3, Gemma 4, Qwen2.5-VL, Qwen3.5/3.6, Qwen3-VL, GLM-OCR, Pixtral (Mistral 3) or LFM2-VL"
	audioFamilies = "Gemma 4 E2B/E4B, Qwen3-ASR or Voxtral"
	// mediaDefaultImagePrompt and mediaDefaultAudioPrompt are the user turn of a --image or --audio run with no -p.
	mediaDefaultImagePrompt = "Describe this image."
	mediaDefaultAudioPrompt = "Transcribe this audio."
)

// planMedia is the flag-level check of --image and --audio, made before the model loads: it resolves any hf:/demo:
// reference or curated short name and inspects the checkpoint's config files only.
func planMedia(model, image, audio, batch string) (mediaKind, error) {
	kind, _, err := planMediaCtx(context.Background(), model, image, audio, batch)
	return kind, err
}

// planMediaCtx is planMedia under ctx, also returning the resolved local checkpoint directory path so the caller does
// not need to resolve --model a second time.
func planMediaCtx(ctx context.Context, model, image, audio, batch string) (mediaKind, string, error) {
	if image == "" && audio == "" {
		return mediaNone, model, nil
	}
	if image != "" && audio != "" {
		return mediaNone, "", fmt.Errorf("--image and --audio cannot be combined: a run takes one image or one audio clip")
	}
	name := "--image"
	if audio != "" {
		name = "--audio"
	}
	if batch != "" {
		return mediaNone, "", fmt.Errorf("%s attaches one file to one answer; it cannot be combined with --batch (put media parts in a batch line's own messages through goinfer-serve)", name)
	}
	if model == "" {
		return mediaNone, "", fmt.Errorf("%s needs --model <a checkpoint directory with the tower>", name)
	}
	origSpec := model
	resolved, rerr := modelload.Resolve(ctx, model)
	if rerr != nil {
		return mediaNone, "", fmt.Errorf("%s: %w", name, rerr)
	}
	model = resolved
	fi, err := os.Stat(model)
	if errors.Is(err, os.ErrNotExist) && pull.LooksLikeBareRef(origSpec) {
		return mediaNone, "", fmt.Errorf("%s: %q does not exist on disk (did you mean hf:%s?)", name, origSpec, origSpec)
	}
	if err != nil || !fi.IsDir() {
		return mediaNone, "", fmt.Errorf("%s needs --model to be a checkpoint directory (the tower is read from it); %q is not one", name, origSpec)
	}
	if image != "" && isGlmOcrDir(model) {
		return mediaGlmOcr, model, nil
	}
	hasImage, hasAudio := towerload.Modalities(model)
	switch {
	case image != "" && hasImage:
		return mediaImage, model, nil
	case audio != "" && hasAudio:
		return mediaAudio, model, nil
	case image != "":
		return mediaNone, "", fmt.Errorf("--image: %q has no vision tower goinfer can load; --image takes a %s checkpoint directory", model, imageFamilies)
	}
	return mediaNone, "", fmt.Errorf("--audio: %q has no audio tower; --audio takes a %s checkpoint directory", model, audioFamilies)
}

// mediaInput is the image or clip a --image or --audio run attaches, read at startup so a missing file fails before the
// model loads. dir is the checkpoint directory the tower loads from.
type mediaInput struct {
	dir     string
	raw     []byte
	audio   bool
	vision  towers.VisionTower
	audioTw towers.AudioTower
}

// loadMediaInput reads the file a --image or --audio run attaches.
func loadMediaInput(dir, path string, audio bool) (*mediaInput, error) {
	name := "--image"
	if audio {
		name = "--audio"
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return &mediaInput{dir: dir, raw: raw, audio: audio}, nil
}

// mediaTarget is the session as towerload sees it: the one model the tower attaches to.
type mediaTarget struct{ s *session }

func (t mediaTarget) TowerName() string                    { return modelNameOf(t.s.media.dir) }
func (t mediaTarget) TowerTokenizer() *tokenizer.Tokenizer { return t.s.tk }
func (t mediaTarget) TowerModel() *decoder.Model           { return t.s.model }
func (t mediaTarget) SetVision(v towers.VisionTower)       { t.s.media.vision = v }
func (t mediaTarget) SetAudio(a towers.AudioTower)         { t.s.media.audioTw = a }

// attachMediaTower loads the session's tower with serve's loader, on the backend the model loaded on, and refuses a
// checkpoint whose tower did not attach for the run's input.
func (s *session) attachMediaTower(backend string, maxPixels int) error {
	m := s.media
	if err := towerload.Attach(m.dir, towerload.Options{Tower: towerfit.Config{Backend: backend, VisionPath: m.dir, VisionMaxPixels: maxPixels}}, []towerload.Target{mediaTarget{s}}); err != nil {
		return err
	}
	switch {
	case m.audio && m.audioTw == nil:
		return fmt.Errorf("--audio: %s has no audio tower; --audio takes a %s checkpoint directory", m.dir, audioFamilies)
	case !m.audio && m.vision == nil:
		return fmt.Errorf("--image: %s has no vision tower; --image takes a %s checkpoint directory", m.dir, imageFamilies)
	}
	return nil
}

// mediaTurns is the history a media run sends: an empty last user turn becomes the default prompt for its input.
func mediaTurns(turns []chat.Turn, audio bool) []chat.Turn {
	out := slices.Clone(turns)
	idx := towers.LastUserTurn(out)
	if idx < 0 {
		out = append(out, chat.Turn{Role: "user"})
		idx = len(out) - 1
	}
	if strings.TrimSpace(out[idx].Content) == "" {
		out[idx].Content = mediaDefaultImagePrompt
		if audio {
			out[idx].Content = mediaDefaultAudioPrompt
		}
	}
	return out
}

// mediaPrompt assembles the prompt of a media run as serve does for one image or one clip on tm.
func (s *session) mediaPrompt(tm *chat.Template, turns []chat.Turn) (towers.VisionInput, error) {
	m := s.media
	hidden := s.model.Config().HiddenDim
	turns = mediaTurns(turns, m.audio)
	ref := media.ImageRef{MediaType: http.DetectContentType(m.raw), Data: m.raw, Audio: m.audio}
	if m.audio {
		ref.MediaType = "audio/wav"
		return m.audioTw.Prompt(towers.AudioModel{Name: modelNameOf(m.dir), HiddenDim: hidden, HasTemplate: tm != nil, TK: s.tk}, tm, s.imageSystem(), turns, ref)
	}
	if tm == nil {
		return towers.VisionInput{}, fmt.Errorf("--image: this model has no chat template for vision")
	}
	return towers.AssembleImagesPrompt(towers.ImagesPromptArgs{
		Vision: m.vision, TK: s.tk, HiddenDim: hidden, TM: tm, System: s.imageSystem(),
		Turns: turns, Idx: towers.LastUserTurn(turns), Imgs: []media.ImageRef{ref},
	})
}

// startMediaGen builds the media prompt and starts its generation. The reply prefix a family's prompt ends on (Qwen3-ASR's
// language tag) is returned so the caller prints it before the streamed reply, as serve sends it first.
func (s *session) startMediaGen(ctx context.Context, tm *chat.Template, turns []chat.Turn, maxTok int, sp decoder.SamplingParams) (<-chan int, *decoder.Generation, string, error) {
	vi, err := s.mediaPrompt(tm, turns)
	if err != nil {
		return nil, nil, "", err
	}
	if mp := s.model.Config().MaxPositions; mp > 0 && len(vi.IDs)+1 >= mp {
		return nil, nil, "", fmt.Errorf("the prompt is %d tokens and the model's context is %d; use a smaller image or a shorter clip", len(vi.IDs), mp)
	}
	family, what := "", "image"
	if s.media.audio {
		family, what = s.media.audioTw.Family(), "clip"
	} else {
		family = s.media.vision.Family()
	}
	tower := vi.Features
	vi.Features = func() ([]float32, error) { return towerfit.RecoverDeviceTower(family, tower) }
	progress(fmt.Sprintf("reading the %s through the %s tower…", what, family))
	stream, gen := engine.GenerateMedia(ctx, s.model, engine.Request{
		PromptIDs: vi.IDs, MaxTokens: maxTok, Sampling: sp, Media: towerload.Media(vi, s.media.vision),
	})
	return stream, gen, vi.ReplyPrefix, nil
}
