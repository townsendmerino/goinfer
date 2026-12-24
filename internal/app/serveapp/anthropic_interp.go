package serveapp

import (
	"context"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/anthropicapi"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/carriedids"
)

const defaultInterpMaxAttnLayers = 4

// filterExcludedTools returns tools with any names in ir.ExcludeTools removed for grammar compilation,
// leaving prompt rendering and call parsing untouched so the KV prefix stays warm. If filtering would
// leave zero tools or would remove an explicitly forced tool, tools is returned unchanged.
func filterExcludedTools(tools []chat.Tool, mode, forcedName string, ir *anthropicapi.InterpReq) []chat.Tool {
	if ir == nil || len(ir.ExcludeTools) == 0 || len(tools) == 0 {
		return tools
	}
	banned := make(map[string]bool, len(ir.ExcludeTools))
	for _, n := range ir.ExcludeTools {
		banned[n] = true
	}
	if mode == "tool" && forcedName != "" && banned[forcedName] {
		return tools
	}
	kept := make([]chat.Tool, 0, len(tools))
	for _, tl := range tools {
		if !banned[tl.Name] {
			kept = append(kept, tl)
		}
	}
	if len(kept) == 0 {
		return tools
	}
	return kept
}

type interpState struct {
	cfg    *anthropicapi.InterpReq
	req    *anthropicReq
	tm     *chat.Template
	system string
	turns  []chat.Turn
	tools  []chat.Tool
	enc    *carriedids.PromptEncoding
	votes  []constrain.ToolVote
}

func (is *interpState) recordVotes(masker *constrain.Masker, lazy *constrain.LazyMasker, ids []int) {
	if is == nil || is.cfg == nil || !is.cfg.ToolVote {
		return
	}
	switch {
	case masker != nil:
		is.votes, _ = masker.ToolVotes(ids)
	case lazy != nil:
		is.votes, _ = lazy.ToolVotes(ids)
	}
}

func applyAnthropicInterp(lm *loadedModel, req *anthropicReq, gr *genRequest, tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, enc *carriedids.PromptEncoding) *anthropicapi.APIErr {
	if req == nil || req.GoinferInterp == nil {
		return nil
	}
	if aerr := req.GoinferInterp.Validate(); aerr != nil {
		return aerr
	}
	ir := req.GoinferInterp
	if len(ir.ExcludeToolCalls) > 0 {
		excluded := make([]constrain.ExcludedToolCall, len(ir.ExcludeToolCalls))
		for i, c := range ir.ExcludeToolCalls {
			excluded[i] = constrain.ExcludedToolCall{Name: c.Name, Input: c.Input}
		}
		argsKey := "arguments"
		if tm != nil {
			if _, _, ak, _, ok := tm.ToolCallWrapper(); ok && ak != "" {
				argsKey = ak
			}
		}
		if gr.masker != nil {
			gr.masker.ExcludeToolCalls(argsKey, excluded)
			gr.sp.LogitProcessor = gr.masker.Process
		} else if gr.toolLazy != nil {
			gr.toolLazy.ExcludeToolCalls(argsKey, excluded)
			// Ensure non-speculative LogitProcessor/Gate is wired when armLazy parked lazy on gr.lazy.
			gr.lazy = nil
			gr.sp.LogitProcessor = gr.toolLazy.Process
			gr.sp.LogitProcessorGate = gr.toolLazy.Gate
		}
	}
	if ir.ToolVote {
		if gr.masker != nil {
			gr.masker.CaptureConfidence(constrain.ConfidenceOptions{})
		} else if gr.toolLazy != nil {
			gr.toolLazy.CaptureConfidence(constrain.ConfidenceOptions{})
			gr.lazy = nil
			gr.sp.LogitProcessor = gr.toolLazy.Process
			gr.sp.LogitProcessorGate = gr.toolLazy.Gate
		}
	}
	gr.interp = &interpState{
		cfg:    ir,
		req:    req,
		tm:     tm,
		system: system,
		turns:  turns,
		tools:  tools,
		enc:    enc,
	}
	return nil
}

func (is *interpState) buildOut(ctx context.Context, lm *loadedModel, promptIDs []int) *anthropicapi.InterpOut {
	if is == nil || is.cfg == nil {
		return nil
	}
	var fullAttn, totalLayers int
	if lm.fakeSalience != nil {
		_, fullAttn, totalLayers = lm.fakeSalience(nil, 0)
	} else if lm.model != nil {
		fullAttn, totalLayers = decoder.AttnLayerCounts(lm.model)
	}
	var votes []anthropicapi.ToolVoteOut
	if len(is.votes) > 0 {
		votes = make([]anthropicapi.ToolVoteOut, len(is.votes))
		for i, v := range is.votes {
			votes[i] = anthropicapi.ToolVoteOut{
				Tool:         v.Tool,
				Confidence:   v.Confidence,
				Distribution: v.Distribution,
				Undecided:    v.Undecided,
			}
		}
	}
	out := &anthropicapi.InterpOut{
		ToolVote:          votes,
		AttnLayersCovered: fullAttn,
		TotalLayers:       totalLayers,
	}
	if !is.cfg.BlockSalience || lm.tk == nil || is.tm == nil || len(promptIDs) == 0 || (lm.model == nil && lm.fakeSalience == nil) {
		return out
	}
	maxLayers := is.cfg.MaxAttnLayers
	if maxLayers <= 0 {
		maxLayers = defaultInterpMaxAttnLayers
	}
	var (
		sal     []float32
		sampled int
		err     error
	)
	if lm.fakeSalience != nil {
		sal, sampled, _ = lm.fakeSalience(promptIDs, maxLayers)
	} else {
		sal, _, sampled, _, err = decoder.PromptSalienceAndResiduals(ctx, lm.model, promptIDs, maxLayers, nil)
	}
	if err != nil || len(sal) < len(promptIDs) {
		return out
	}
	out.AttnLayersCovered = sampled
	if is.enc == nil {
		return out
	}
	tokOffsets, _, err := is.enc.TokenOffsets(lm.tk, is.tm, is.system, is.turns, is.tools)
	if err != nil || len(tokOffsets) != len(promptIDs) {
		return out
	}
	blocks := anthropicapi.LocateRequestBlocks(is.req, is.tm, is.system, is.turns, is.tools)
	out.BlockSalience, out.TopSpans = anthropicapi.AggregateBlockSalience(blocks, tokOffsets, sal, is.cfg.TopSpans)
	return out
}
