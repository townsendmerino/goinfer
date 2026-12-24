package serveapp

import (
	"context"
	"errors"
	"net/http"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/anthropicapi"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/streamframe"
)

type anthropicThink = streamframe.AnthropicThink

var (
	anthropicSSEStart         = anthropicapi.SSEStart
	anthropicMessageEnd       = anthropicapi.MessageEnd
	anthropicMessageEndInterp = anthropicapi.MessageEndWithInterp
	anthropicEvent            = streamframe.SendEvent
	anthropicStreamErr        = streamframe.SendAnthropicError
	streamTextBlock           = streamframe.StreamTextBlock
)

func (s *server) streamMessages(w http.ResponseWriter, r *http.Request, lm *loadedModel, gr genRequest, toolsActive bool, tools []chat.Tool, tm *chat.Template, turns []chat.Turn, ts thinkSettings, wantThinking bool, mint *carriedMint) {
	if gr.kvScopeFor(r.Context()).NoEvict {
		s.streamMessagesNoEvict(w, r, lm, gr, toolsActive, tools, tm, turns, ts, wantThinking, mint)
		return
	}
	ss, ok := anthropicSSEStart(w)
	if !ok {
		return
	}
	streamCtx, cancelStream := ss.CancelOnFail(r.Context())
	defer cancelStream()
	id := "msg_" + reqID()
	gr.id = id
	anthropicapi.SendMessageStart(ss, id, lm.name, len(gr.promptIDs))

	var mintBlob func(string) string
	if mint != nil {
		mintBlob = mint.blob
	}
	th := streamframe.NewAnthropicThink(ss, wantThinking, mintBlob)
	s.routeThink(lm, &gr, tm, turns, ts, th.Push)

	if toolsActive {
		s.streamMessagesTools(streamCtx, w, ss, lm, gr, tools, th, mint)
		return
	}

	if wantThinking {
		streamMessagesThinking(streamCtx, ss, th, lm, gr, lm.kvPrecision(), func(onText func(string)) (turnResult, error) {
			return lm.drive(streamCtx, gr, s.gens, s.jobs, onText)
		})
		return
	}

	anthropicEvent(ss, "content_block_start", map[string]any{
		"type": "content_block_start", "index": 0,
		"content_block": map[string]any{"type": "text", "text": ""},
	})
	stopBeat := sseHeartbeat(ss)
	defer stopBeat()
	res, gerr := lm.drive(streamCtx, gr, s.gens, s.jobs, func(t string) {
		anthropicEvent(ss, "content_block_delta", map[string]any{
			"type": "content_block_delta", "index": 0,
			"delta": map[string]any{"type": "text_delta", "text": t},
		})
	})
	stopBeat()
	if gerr != nil {
		anthropicEvent(ss, "content_block_stop", map[string]any{"type": "content_block_stop", "index": 0})
		anthropicStreamErr(ss, "generation failed: "+gerr.Error())
		return
	}
	anthropicEvent(ss, "content_block_stop", map[string]any{"type": "content_block_stop", "index": 0})
	reason, seq := anthropicStopReason(res.finish, res.stopHit)
	anthropicMessageEndInterp(ss, gr.clock, reason, seq, anthropicUsage(len(gr.promptIDs), res.reused.Tokens, res.nComp), res.reused.KV(lm.kvPrecision()), res.cancelReason, emptyAnswerOf(gr, res.finish, res.stopHit, 0, res.nComp), false, gr.interp.buildOut(streamCtx, lm, gr.promptIDs))
}

// streamMessagesNoEvict delays committing SSE 200 headers until the first emitted delta (or successful completion) so
// a NoEvict slot refusal can answer HTTP 529 + Retry-After + X-Goinfer-KV-Declined before any stream frame leaves.
func (s *server) streamMessagesNoEvict(w http.ResponseWriter, r *http.Request, lm *loadedModel, gr genRequest, toolsActive bool, tools []chat.Tool, tm *chat.Template, turns []chat.Turn, ts thinkSettings, wantThinking bool, mint *carriedMint) {
	if _, ok := w.(http.Flusher); !ok {
		writeAnthropicErr(w, http.StatusInternalServerError, "api_error", "streaming unsupported")
		return
	}
	streamCtx, cancelStream := context.WithCancel(r.Context())
	defer cancelStream()
	id := "msg_" + reqID()
	gr.id = id
	var mintBlob func(string) string
	if mint != nil {
		mintBlob = mint.blob
	}
	var (
		ss *sseWriter
		th *anthropicThink
	)
	ensureSSE := func() {
		if ss != nil {
			return
		}
		ss, _ = anthropicSSEStart(w)
		anthropicapi.SendMessageStart(ss, id, lm.name, len(gr.promptIDs))
		th = streamframe.NewAnthropicThink(ss, wantThinking, mintBlob)
	}
	s.routeThink(lm, &gr, tm, turns, ts, func(t string) {
		ensureSSE()
		th.Push(t)
		if ss.Err() != nil {
			cancelStream()
		}
	})
	if toolsActive {
		var tsStream *streamframe.AnthropicTextStream
		ensureTS := func() {
			ensureSSE()
			if tsStream == nil {
				tsStream = streamframe.NewAnthropicTextStream(ss, th)
			}
		}
		t, gerr := s.runToolTurn(streamCtx, lm, gr, tools, nil, func(out string) {
			ensureTS()
			tsStream.Push(out)
			if ss.Err() != nil {
				cancelStream()
			}
		})
		if ss == nil && isKVNoEvictDeclined(gerr) {
			writeAnthropicNoEvictDeclined(w)
			return
		}
		ensureTS()
		s.finishAnthropicToolsStream(streamCtx, ss, lm, gr, th, tsStream, mint, t, gerr)
		return
	}
	if wantThinking {
		s.streamMessagesThinkingNoEvict(streamCtx, w, ensureSSE, func() *sseWriter { return ss }, func() *anthropicThink { return th }, cancelStream, lm, gr, lm.kvPrecision(), func(onText func(string)) (turnResult, error) {
			return lm.drive(streamCtx, gr, s.gens, s.jobs, onText)
		})
		return
	}
	blockOpen := false
	openText := func() {
		ensureSSE()
		if !blockOpen {
			anthropicEvent(ss, "content_block_start", map[string]any{
				"type": "content_block_start", "index": 0,
				"content_block": map[string]any{"type": "text", "text": ""},
			})
			blockOpen = true
		}
	}
	res, gerr := lm.drive(streamCtx, gr, s.gens, s.jobs, func(t string) {
		openText()
		anthropicEvent(ss, "content_block_delta", map[string]any{
			"type": "content_block_delta", "index": 0,
			"delta": map[string]any{"type": "text_delta", "text": t},
		})
		if ss.Err() != nil {
			cancelStream()
		}
	})
	if ss == nil && isKVNoEvictDeclined(gerr) {
		writeAnthropicNoEvictDeclined(w)
		return
	}
	openText()
	if gerr != nil {
		anthropicEvent(ss, "content_block_stop", map[string]any{"type": "content_block_stop", "index": 0})
		anthropicStreamErr(ss, "generation failed: "+gerr.Error())
		return
	}
	anthropicEvent(ss, "content_block_stop", map[string]any{"type": "content_block_stop", "index": 0})
	reason, seq := anthropicStopReason(res.finish, res.stopHit)
	anthropicMessageEndInterp(ss, gr.clock, reason, seq, anthropicUsage(len(gr.promptIDs), res.reused.Tokens, res.nComp), res.reused.KV(lm.kvPrecision()), res.cancelReason, emptyAnswerOf(gr, res.finish, res.stopHit, 0, res.nComp), false, gr.interp.buildOut(streamCtx, lm, gr.promptIDs))
}

func (s *server) streamMessagesTools(ctx context.Context, _ http.ResponseWriter, ss *sseWriter, lm *loadedModel, gr genRequest, tools []chat.Tool, th *anthropicThink, mint *carriedMint) {
	ts := streamframe.NewAnthropicTextStream(ss, th)
	t, gerr := s.runToolTurn(ctx, lm, gr, tools, ss, ts.Push)
	s.finishAnthropicToolsStream(ctx, ss, lm, gr, th, ts, mint, t, gerr)
}

func (s *server) finishAnthropicToolsStream(ctx context.Context, ss *sseWriter, lm *loadedModel, gr genRequest, th *anthropicThink, ts *streamframe.AnthropicTextStream, mint *carriedMint, t toolTurn, gerr error) {
	th.Close()
	if !ts.Open() {
		th.CarrierOnly(redactedCarrierBlock(mint))
	}
	if gerr != nil && !errors.Is(gerr, errProseDiverged) {
		anthropicStreamErr(ss, "generation failed: "+gerr.Error())
		return
	}
	if gerr != nil {
		anthropicStreamErr(ss, gerr.Error())
		return
	}
	if t.cancelReason != "" {
		ts.Close()
		reason, seq := anthropicStopReason(t.finish, t.stopHit)
		anthropicMessageEndInterp(ss, gr.clock, reason, seq, anthropicUsage(len(gr.promptIDs), t.reused.Tokens, t.nComp), t.reused.KV(lm.kvPrecision()), t.cancelReason, nil, false, gr.interp.buildOut(ctx, lm, gr.promptIDs))
		return
	}

	if len(t.calls) == 0 {
		ts.Finish(t.rest, true)
		reason, seq := anthropicStopReason(t.finish, t.stopHit)
		anthropicMessageEndInterp(ss, gr.clock, reason, seq, anthropicUsage(len(gr.promptIDs), t.reused.Tokens, t.nComp), t.reused.KV(lm.kvPrecision()), "", emptyAnswerOf(gr, t.finish, t.stopHit, 0, t.nComp), false, gr.interp.buildOut(ctx, lm, gr.promptIDs))
		return
	}

	idx := ts.Finish(t.rest, false)
	anthropicapi.EmitStreamedToolCalls(ss, idx, t.calls)
	anthropicMessageEndInterp(ss, gr.clock, "tool_use", nil, anthropicUsage(len(gr.promptIDs), t.reused.Tokens, t.nComp), t.reused.KV(lm.kvPrecision()), "", nil, t.fromReasoning, gr.interp.buildOut(ctx, lm, gr.promptIDs))
}

func streamMessagesThinking(ctx context.Context, ss *sseWriter, th *anthropicThink, lm *loadedModel, gr genRequest, kvPrecision string, run func(onText func(string)) (turnResult, error)) {
	text := streamframe.NewAnthropicTextStream(ss, th)
	stopBeat := sseHeartbeat(ss)
	defer stopBeat()
	res, gerr := run(text.PushPlain)
	stopBeat()
	th.Close()
	if gerr != nil {
		text.Close()
		anthropicStreamErr(ss, "generation failed: "+gerr.Error())
		return
	}
	text.Close()
	if !th.Used() && !text.EverOpen() {
		streamTextBlock(ss, 0, "")
	}
	reason, seq := anthropicStopReason(res.finish, res.stopHit)
	anthropicMessageEndInterp(ss, gr.clock, reason, seq, anthropicUsage(len(gr.promptIDs), res.reused.Tokens, res.nComp), res.reused.KV(kvPrecision), res.cancelReason, emptyAnswerOf(gr, res.finish, res.stopHit, 0, res.nComp), false, gr.interp.buildOut(ctx, lm, gr.promptIDs))
}

func (s *server) streamMessagesThinkingNoEvict(ctx context.Context, w http.ResponseWriter, ensureSSE func(), getSS func() *sseWriter, getTh func() *anthropicThink, cancelStream context.CancelFunc, lm *loadedModel, gr genRequest, kvPrecision string, run func(onText func(string)) (turnResult, error)) {
	var text *streamframe.AnthropicTextStream
	ensureText := func() {
		ensureSSE()
		if text == nil {
			text = streamframe.NewAnthropicTextStream(getSS(), getTh())
		}
	}
	res, gerr := run(func(t string) {
		ensureText()
		text.PushPlain(t)
		if getSS().Err() != nil {
			cancelStream()
		}
	})
	if getSS() == nil && isKVNoEvictDeclined(gerr) {
		writeAnthropicNoEvictDeclined(w)
		return
	}
	ensureText()
	ss, th := getSS(), getTh()
	th.Close()
	if gerr != nil {
		text.Close()
		anthropicStreamErr(ss, "generation failed: "+gerr.Error())
		return
	}
	text.Close()
	if !th.Used() && !text.EverOpen() {
		streamTextBlock(ss, 0, "")
	}
	reason, seq := anthropicStopReason(res.finish, res.stopHit)
	anthropicMessageEndInterp(ss, gr.clock, reason, seq, anthropicUsage(len(gr.promptIDs), res.reused.Tokens, res.nComp), res.reused.KV(kvPrecision), res.cancelReason, emptyAnswerOf(gr, res.finish, res.stopHit, 0, res.nComp), false, gr.interp.buildOut(ctx, lm, gr.promptIDs))
}
