package serveapp

import (
	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/carriedids"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/wirecore"
)

func (lm *loadedModel) prefixBoundary(tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, ids []int) int {
	if lm.model == nil || !lm.model.KVSnapshotsSupported() {
		return 0
	}
	return lm.prefixBoundaryOf(tm, system, turns, tools, ids)
}

func (lm *loadedModel) recurrentKeep(tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, ids []int, ck *idsCheck, ns string) int {
	if !lm.keepsRecurrentSnapshots() {
		return 0
	}
	if ck == nil && lm.replyCache().Empty() {
		return wirecore.RecurrentKeep(lm.tk, tm, system, turns, tools, ids)
	}
	return wirecore.RecurrentKeepWith(func(next []chat.Turn) ([]int, error) {
		enc, err := lm.encodePromptIn(tm, system, next, tools, ck, ns)
		if err != nil {
			return nil, err
		}
		return enc.IDs, nil
	}, turns, ids)
}

func (lm *loadedModel) recurrentMsgBoundary(tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, enc *carriedids.PromptEncoding) int {
	if !lm.keepsRecurrentSnapshots() {
		return 0
	}
	return wirecore.RecurrentMsgBoundaryWith(lm.tk, tm, system, turns, tools, enc.IDs, enc.Prefix)
}

func (lm *loadedModel) keepsRecurrentSnapshots() bool {
	if lm.scripted != nil {
		return lm.scriptedRecurrent
	}
	return lm.model != nil && lm.model.KeepsRecurrentSnapshots()
}

func (lm *loadedModel) prefixBoundaryOf(tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, ids []int) int {
	return wirecore.PrefixBoundary(lm.tk, tm, system, turns, tools, ids)
}

func (lm *loadedModel) prepareTurn(sm sampling, tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, enc *carriedids.PromptEncoding, ck *idsCheck, ns string) (genRequest, error) {
	sm.FixedTokens = func() int { return lm.fixedPromptTokens(tm, system, tools) }
	gr, err := lm.prepare(sm, enc.IDs, lm.residentPath())
	if err != nil {
		return gr, err
	}
	gr.namespace = ns
	gr.boundary = lm.prefixBoundary(tm, system, turns, tools, enc.IDs)
	gr.keep = lm.recurrentKeep(tm, system, turns, tools, enc.IDs, ck, ns)
	gr.msgBoundary = lm.recurrentMsgBoundary(tm, system, turns, tools, enc)
	return gr, nil
}
