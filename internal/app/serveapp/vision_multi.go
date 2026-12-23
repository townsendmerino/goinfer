package serveapp

import (
	"encoding/json"
	"fmt"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/anthropicapi"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
)

func (lm *loadedModel) imagesPrompt(tm *chat.Template, system string, turns []chat.Turn, idx int, imgs []imageRef, ordered bool, msgText string, cache bool) (visionInput, error) {
	var wrapCache func(func() ([]float32, error), []byte) func() ([]float32, error)
	if cache {
		family := lm.towerFamily(false)
		wrapCache = func(tower func() ([]float32, error), raw []byte) func() ([]float32, error) {
			return lm.cachedFeatures(tower, raw, family)
		}
	}
	return towers.AssembleImagesPrompt(towers.ImagesPromptArgs{
		Vision:    lm.vision,
		TK:        lm.tk,
		HiddenDim: lm.hiddenDim(),
		TM:        tm,
		System:    system,
		Turns:     turns,
		Idx:       idx,
		Imgs:      imgs,
		Ordered:   ordered,
		MsgText:   msgText,
		WrapCache: wrapCache,
	})
}

func (lm *loadedModel) cachedFeatures(tower func() ([]float32, error), raw []byte, family string) func() ([]float32, error) {
	return lm.visionFeatureCache().Wrap(raw, func() ([]float32, error) { return recoverDeviceTower(family, tower) })
}

func (lm *loadedModel) visionPromptN(tm *chat.Template, system string, turns []chat.Turn, imgs []imageRef, ordered bool, msgText string, mediaTurn ...int) (visionInput, error) {
	mediaIdx := -1
	if len(mediaTurn) > 0 {
		mediaIdx = mediaTurn[0]
	}
	for _, img := range imgs {
		if img.Audio && len(imgs) > 1 {
			return visionInput{}, fmt.Errorf("an audio clip must be the only media in a request (got %d media parts); send several images, or one clip", len(imgs))
		}
	}
	for _, img := range imgs {
		if img.Video != nil && (lm.glmOcr() != nil || lm.tmpl == nil) {
			return visionInput{}, fmt.Errorf("this model does not take video (it needs a chat template and a family that reads video, such as Qwen2.5-VL)")
		}
	}
	if len(imgs) == 1 && (imgs[0].Audio || lm.glmOcr() != nil || lm.tmpl == nil) {
		return lm.visionPromptAt(tm, system, turns, mediaIdx, imgs[0])
	}
	if lm.glmOcr() != nil {
		return visionInput{}, fmt.Errorf("GLM-OCR takes one image per request (its task prompts are written for one page); got %d", len(imgs))
	}
	if lm.tmpl == nil {
		return visionInput{}, fmt.Errorf("this model has no chat template for vision")
	}
	idx := resolveMediaTurn(turns, mediaIdx)
	if idx < 0 {
		return visionInput{}, fmt.Errorf("no user turn to attach the image to")
	}
	return lm.imagesPrompt(tm, system, turns, idx, imgs, ordered, msgText, true)
}

func resolveMediaTurn(turns []chat.Turn, mediaIdx int) int {
	if mediaIdx >= 0 && mediaIdx < len(turns) && turns[mediaIdx].Role == "user" {
		return mediaIdx
	}
	return lastUserTurn(turns)
}

func tooManyImages(n int) string {
	return fmt.Sprintf("at most %d images per request (each runs the vision tower), got %d", maxImagesPerTurn, n)
}

func chatMediaText(msgs []chatMessage) (string, bool) {
	media, lastUser := -1, -1
	for i, m := range msgs {
		switch m.Role {
		case "system", "developer", "tool", "assistant":
		default:
			lastUser = i
		}
		if contentHasMedia(m.Content) {
			media = i
		}
	}
	if media < 0 {
		return "", false
	}
	return msgs[media].Text(), media == lastUser
}

func contentHasMedia(raw json.RawMessage) bool {
	var parts []contentPart
	if len(raw) == 0 || json.Unmarshal(raw, &parts) != nil {
		return false
	}
	for _, p := range parts {
		if (p.Type == "image_url" && p.ImageURL != nil) || p.Type == "input_audio" || p.Type == "video" || p.Type == "video_url" {
			return true
		}
	}
	return false
}

// chatMediaTurn locates the turn index in messagesToTurnsFor(tm, msgs) corresponding to the retained media-bearing
// message, returning its joined text, whether in-turn part ordering applies, and its user turn index (-1 if none).
func chatMediaTurn(tm *chat.Template, msgs []chatMessage) (string, bool, int) {
	systemInPlace := tm.SystemTurnsInPlace()
	mediaMsg, mediaTurn, nTurns := -1, -1, 0
	for i, m := range msgs {
		curUserTurn := -1
		switch m.Role {
		case "system", "developer":
			text := m.Text()
			switch {
			case systemInPlace:
				nTurns++
			case text == "":
			case nTurns > 0:
				curUserTurn = nTurns
				nTurns++
			}
		case "tool", "assistant":
			nTurns++
		default:
			curUserTurn = nTurns
			nTurns++
		}
		if contentHasMedia(m.Content) {
			mediaMsg = i
			mediaTurn = curUserTurn
		}
	}
	if mediaMsg < 0 {
		return "", false, -1
	}
	return msgs[mediaMsg].Text(), mediaTurn >= 0, mediaTurn
}

var (
	anthropicMediaText = anthropicapi.MediaText
	anthropicMediaTurn = anthropicapi.MediaTurn
)
