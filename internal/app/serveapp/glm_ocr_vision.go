package serveapp

import (
	"fmt"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/multimodal"
)

func (lm *loadedModel) imageFitsContext(n int, grid [3]int) error {
	if lm.model == nil {
		return nil
	}
	ctx := lm.contextWindow(false)
	g := lm.qwenGrid()
	if ctx > 0 && n+24 >= ctx {
		return fmt.Errorf("image_too_large_for_context: this image is %d image tokens (a %dx%d-patch grid) but the context window is %d tokens; "+
			"send a smaller image (the model's own ceiling is %d tokens, 4.8 MP) or raise the context", n, grid[2], grid[1], ctx,
			g.PP.MaxPixels/(g.PP.PatchSize*g.PP.PatchSize*g.Merge*g.Merge))
	}
	return nil
}

func (lm *loadedModel) glmOcrExtractionTurn(rf *respFormat, turns []chat.Turn) error {
	if lm.glmOcr() == nil || rf == nil || rf.Type != "json_schema" || rf.JSONSchema == nil || len(rf.JSONSchema.Schema) == 0 {
		return nil
	}
	idx := lastUserTurn(turns)
	if idx < 0 {
		return nil
	}
	tmpl, err := constrain.TemplateFromSchema(rf.JSONSchema.Schema)
	if err != nil {
		return fmt.Errorf("response_format json_schema: cannot build the extraction template: %w", err)
	}
	turns[idx].Content, _ = multimodal.GlmOcrExtractionText(turns[idx].Content, tmpl)
	return nil
}
