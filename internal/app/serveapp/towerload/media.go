package towerload

import (
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/engine"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
)

// Media is the engine request media for an assembled prompt vi on a model whose vision tower is v (nil for an audio
// clip on a model without one). A multi-image prompt takes every span in vi.Spans; a one-media prompt (GLM-OCR, audio)
// sets only vi.ImgPos and vi.ImgLen, which become the one span.
func Media(vi towers.VisionInput, v towers.VisionTower) *engine.Media {
	spans, grids := make([]decoder.ImageSpan, len(vi.Spans)), vi.Grids
	for i, s := range vi.Spans {
		spans[i] = decoder.ImageSpan(s)
	}
	if len(spans) == 0 {
		spans, grids = []decoder.ImageSpan{{Pos: vi.ImgPos, Len: vi.ImgLen, Hash: vi.ImgHash}}, [][3]int{vi.Grid}
	}
	md := &engine.Media{Kind: engine.MediaImage, Spans: spans, Features: vi.Features}
	switch {
	case vi.ASR:
		md.Kind = engine.MediaAudio
	case vi.Qwen:
		var g towers.QwenGrid
		if t, ok := v.(towers.QwenGridTower); ok {
			g = *t.Grid()
		}
		md.Kind, md.Grids, md.Merge, md.ImageToken, md.DeepSets = engine.MediaQwen, grids, g.Merge, g.ImgTok, vi.DeepSets
	case vi.Gemma4:
		md.Kind = engine.MediaGemma4
	case vi.Causal:
		md.Kind = engine.MediaImageCausal
	}
	return md
}
