package serveapp

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/responsesapi"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/streamframe"
)

type responseReq = responsesapi.Req

var (
	newResponseStore        = responsesapi.NewStore
	responseMessagesBytes   = responsesapi.MessagesBytes
	responseInputToMessages = responsesapi.InputToMessages
	toolOutputText          = responsesapi.ToolOutputText
	contentText             = responsesapi.ContentText
	responseObject          = responsesapi.Object
	responseObjectTurn      = responsesapi.ObjectTurn
	withCachedTokens        = responsesapi.WithCachedTokens
	respStatus              = responsesapi.Status
	sseEvent                = streamframe.SendEvent
)

func (s *server) handleResponses(w http.ResponseWriter, r *http.Request) {
	var req responseReq
	if !decodeJSON(w, r, &req) {
		return
	}
	fast := s.fastRoute(r, &req.Model)
	if fast {
		req.ApplyFast()
	}
	r = routeKVReadOnly(r, fast)
	req.Tools = dropUnrunnableTools(w, req.Tools)
	s.withModel(w, req.Model, func(lm *loadedModel) { s.serveResponsesWith(w, r, req, lm) })
}

// serveResponsesWith runs a /v1/responses generation. Reached ONLY through withModel (liveness RLock held).
func (s *server) serveResponsesWith(w http.ResponseWriter, r *http.Request, req responseReq, lm *loadedModel) {
	if err := lm.rerankerOnlyErr(); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	// The request's own instructions lead the prompt, continuation or not; a stored response never holds them
	// (responseHistory), so a previous response's instructions are not carried over, as OpenAI documents.
	var messages []chatMessage
	if req.Instructions != "" {
		messages = append(messages, chatMessage{Role: "system", Content: rawStr(req.Instructions)})
	}
	if req.PreviousResponseID != "" {
		prior := s.responses.Get(req.PreviousResponseID)
		if prior == nil {
			writeErr(w, http.StatusNotFound, fmt.Sprintf("previous_response_id %q not found", req.PreviousResponseID))
			return
		}
		messages = append(messages, prior.Messages...)
	}
	inputMsgs, err := responseInputToMessages(req.Input)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	messages = append(messages, inputMsgs...)

	if err := lm.promptTooLargeForContext(chatInputBytes(messages) + toolSchemaBytes(req.Tools)); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}

	noteOmittedImages(w.Header(), omitChatHistoryImages(messages))
	imgs, ierr := chatImages(messages)
	if ierr != nil {
		writeErr(w, http.StatusBadRequest, ierr.Error())
		return
	}

	sm := req.SamplingSettings()
	id := "resp_" + reqID()
	created := time.Now().Unix()
	store := req.ShouldStore()

	toolsActive := len(req.Tools) > 0 && toolChoiceMode(req.ToolChoice) != "none"
	if len(imgs) > 0 {
		if toolsActive {
			writeErr(w, http.StatusBadRequest, "tools are not supported together with image inputs; send images or tools, not both")
			return
		}
		s.serveVisionResponses(w, r, lm, req, messages, imgs, sm, id, created, store)
		return
	}
	if toolsActive {
		if lm.tmpl == nil || !lm.tmpl.SupportsTools() {
			writeErr(w, http.StatusBadRequest, "this model has no tool-calling template")
			return
		}
		s.respondTools(w, r, lm, req, messages, sm, id, created, store)
		return
	}

	ts, terr := s.resolveThinkFor(lm, req.ThinkRequest())
	if terr != nil {
		writeErr(w, http.StatusBadRequest, terr.Error())
		return
	}
	tm := lm.templateFor(ts)
	if sm.ConstrainsOutput() {
		tm = lm.constrainedTemplate(ts)
	}
	system, turns, carriers := carriedTurnsFor(lm.tmpl, messages)
	ns := requestNamespace(r)
	ck := s.idsCheckFor(lm, r, carriers)
	enc, err := lm.encodePromptIn(tm, system, turns, nil, ck, ns)
	if err != nil {
		writeEncodeErr(w, err)
		return
	}
	s.noteIDs(r, enc.Outcome)
	gr, err := lm.prepareTurn(sm, tm, system, turns, nil, enc, ck, ns)
	if err != nil {
		writeResponsesPrepareErr(w, err, req.Stream, id, lm.name, created)
		return
	}
	gr.id = id
	s.routeThink(lm, &gr, tm, turns, ts, nil)
	mint := s.mintFor(lm, r, gr)
	if !lm.enter(w, r, admissionRecord{promptIDs: gr.promptIDs, clock: gr.clock}, s.haltState) {
		return
	}
	defer lm.exit()
	inTok := len(gr.promptIDs)

	if req.Stream {
		noEvict := gr.kvScopeFor(r.Context()).NoEvict
		var (
			ss           *sseWriter
			rs           *respStream
			streamCtx    context.Context
			cancelStream context.CancelFunc
			stopBeat     = func() {}
		)
		ensureSSE := func() {
			if ss != nil {
				return
			}
			ss, _ = sseStart(w)
			rs = newRespStream(ss, id)
			if mint != nil {
				rs.SetMintBlob(mint.blob)
			}
			rs.Emit("response.created", map[string]any{"response": responseObject(id, lm.name, created, "in_progress", []any{}, inTok, 0)})
		}
		if noEvict {
			if _, ok := w.(http.Flusher); !ok {
				writeErr(w, http.StatusInternalServerError, "streaming unsupported")
				return
			}
			streamCtx, cancelStream = context.WithCancel(r.Context())
			defer cancelStream()
		} else {
			var ok bool
			ss, ok = sseStart(w)
			if !ok {
				return
			}
			streamCtx, cancelStream = ss.CancelOnFail(r.Context())
			defer cancelStream()
			rs = newRespStream(ss, id)
			if mint != nil {
				rs.SetMintBlob(mint.blob)
			}
			rs.Emit("response.created", map[string]any{"response": responseObject(id, lm.name, created, "in_progress", []any{}, inTok, 0)})
			stopBeat = sseHeartbeat(ss)
			defer stopBeat()
		}
		if gr.think != nil {
			gr.think.SetOnReasoning(func(t string) {
				ensureSSE()
				rs.ReasoningDelta(t)
				if noEvict && ss.Err() != nil {
					cancelStream()
				}
			})
		}
		var sb strings.Builder
		res, gerr := lm.drive(streamCtx, gr, s.gens, s.jobs, func(t string) {
			sb.WriteString(t)
			ensureSSE()
			rs.Delta(t)
			if noEvict && ss.Err() != nil {
				cancelStream()
			}
		})
		stopBeat()
		if ss == nil && isKVNoEvictDeclined(gerr) {
			writeOpenAINoEvictDeclined(w)
			return
		}
		ensureSSE()
		if gerr != nil {
			sseEvent(ss, "error", map[string]any{"type": "error", "message": "generation failed: " + gerr.Error()})
			sseDone(ss)
			return
		}
		out := withCarrier(rs, mint, req.Include, id, withReasoning(rs, gr.think, id, mint, []any{rs.CloseMessage(sb.String())}))
		rs.Emit("response.completed", map[string]any{"response": withCachedTokens(markEmptyResponse(responseObjectTurn(gr.clock, id, lm.name, created, respStatus(res.finish), out, inTok, res.nComp), emptyAnswerOf(gr, res.finish, res.stopHit, 0, res.nComp)), res.reused.Tokens)})
		if res.cancelReason != "" {
			rs.Emit("response.cancelled", map[string]any{"reason": res.cancelReason})
		}
		sseDone(ss)
		s.maybeStore(store, id, lm.name, responseHistory(req, messages), sb.String(), gr.think.ReasoningText(), nil)
		return
	}

	var sb strings.Builder
	res, gerr := lm.drive(r.Context(), gr, s.gens, s.jobs, func(t string) { sb.WriteString(t) })
	if gerr != nil {
		if isKVNoEvictDeclined(gerr) {
			writeOpenAINoEvictDeclined(w)
			return
		}
		writeServerErr(w, "generation failed: "+gerr.Error())
		return
	}
	if res.cancelReason != "" {
		writeErr(w, statusCancelled, "generation cancelled: "+res.cancelReason)
		return
	}
	out := withCarrier(nil, mint, req.Include, id, withReasoning(nil, gr.think, id, mint, []any{outputMessage(id+"-msg", sb.String())}))
	writeJSON(w, http.StatusOK, withCachedTokens(markEmptyResponse(responseObjectTurn(gr.clock, id, lm.name, created, respStatus(res.finish), out, inTok, res.nComp), emptyAnswerOf(gr, res.finish, res.stopHit, 0, res.nComp)), res.reused.Tokens))
	s.maybeStore(store, id, lm.name, responseHistory(req, messages), sb.String(), gr.think.ReasoningText(), nil)
}

// serveVisionResponses runs a /v1/responses request carrying image or audio inputs.
func (s *server) serveVisionResponses(w http.ResponseWriter, r *http.Request, lm *loadedModel, req responseReq, messages []chatMessage, imgs []imageRef, sm sampling, id string, created int64, store bool) {
	var hasAudio, hasImage bool
	for _, im := range imgs {
		if im.Audio {
			hasAudio = true
		} else {
			hasImage = true
		}
	}
	if hasAudio && !lm.audioCapable() {
		writeErr(w, http.StatusBadRequest, "this model has no audio tower (audio input needs a Gemma 4 checkpoint with an audio_config, e.g. E2B or E4B)")
		return
	}
	if hasImage && !lm.visionCapable() {
		writeErr(w, http.StatusBadRequest, "this model has no vision tower (start with --vision <dir> to enable image input)")
		return
	}
	if len(imgs) > maxImagesPerTurn {
		writeErr(w, http.StatusBadRequest, tooManyImages(len(imgs)))
		return
	}
	ts, terr := s.resolveThinkFor(lm, req.ThinkRequest())
	if terr != nil {
		writeErr(w, http.StatusBadRequest, terr.Error())
		return
	}
	tm := lm.templateFor(ts)
	if sm.ConstrainsOutput() {
		tm = lm.constrainedTemplate(ts)
	}
	system, turns := messagesToTurnsFor(lm.tmpl, messages)
	msgText, ordered, mediaIdx := chatMediaTurn(lm.tmpl, messages)
	vi, err := lm.visionPromptN(tm, system, turns, imgs, ordered, msgText, mediaIdx)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	sm.ExtraStopIDs = lm.extraStopIDs(tm)
	gr, err := lm.prepare(sm, vi.IDs, false)
	if err != nil {
		writeResponsesPrepareErr(w, err, req.Stream, id, lm.name, created)
		return
	}
	gr.id = id
	s.routeThink(lm, &gr, tm, turns, ts, nil)
	if !lm.enter(w, r, admissionRecord{promptIDs: gr.promptIDs, clock: gr.clock}, s.haltState) {
		return
	}
	defer lm.exit()
	inTok := len(gr.promptIDs)
	if req.Stream {
		noEvict := gr.kvScopeFor(r.Context()).NoEvict
		var (
			ss           *sseWriter
			rs           *respStream
			streamCtx    context.Context
			cancelStream context.CancelFunc
			stopBeat     = func() {}
		)
		ensureSSE := func() {
			if ss != nil {
				return
			}
			ss, _ = sseStart(w)
			rs = newRespStream(ss, id)
			rs.Emit("response.created", map[string]any{"response": responseObject(id, lm.name, created, "in_progress", []any{}, inTok, 0)})
		}
		if noEvict {
			if _, ok := w.(http.Flusher); !ok {
				writeErr(w, http.StatusInternalServerError, "streaming unsupported")
				return
			}
			streamCtx, cancelStream = context.WithCancel(r.Context())
			defer cancelStream()
		} else {
			var ok bool
			ss, ok = sseStart(w)
			if !ok {
				return
			}
			streamCtx, cancelStream = ss.CancelOnFail(r.Context())
			defer cancelStream()
			rs = newRespStream(ss, id)
			rs.Emit("response.created", map[string]any{"response": responseObject(id, lm.name, created, "in_progress", []any{}, inTok, 0)})
			stopBeat = sseHeartbeat(ss)
			defer stopBeat()
		}
		if gr.think != nil {
			gr.think.SetOnReasoning(func(t string) {
				ensureSSE()
				rs.ReasoningDelta(t)
				if noEvict && ss.Err() != nil {
					cancelStream()
				}
			})
		}
		var sb strings.Builder
		res, gerr := lm.driveVL(streamCtx, gr, vi, s.gens, s.jobs, func(t string) {
			sb.WriteString(t)
			ensureSSE()
			rs.Delta(t)
			if noEvict && ss.Err() != nil {
				cancelStream()
			}
		})
		stopBeat()
		if ss == nil && isKVNoEvictDeclined(gerr) {
			writeOpenAINoEvictDeclined(w)
			return
		}
		ensureSSE()
		if gerr != nil {
			sseEvent(ss, "error", map[string]any{"type": "error", "message": "generation failed: " + gerr.Error()})
			sseDone(ss)
			return
		}
		out := withReasoning(rs, gr.think, id, nil, []any{rs.CloseMessage(sb.String())})
		rs.Emit("response.completed", map[string]any{"response": withCachedTokens(markEmptyResponse(responseObjectTurn(gr.clock, id, lm.name, created, respStatus(res.finish), out, inTok, res.nComp), emptyAnswerOf(gr, res.finish, res.stopHit, 0, res.nComp)), res.reused.Tokens)})
		if res.cancelReason != "" {
			rs.Emit("response.cancelled", map[string]any{"reason": res.cancelReason})
		}
		sseDone(ss)
		s.maybeStore(store, id, lm.name, responseHistory(req, messages), sb.String(), gr.think.ReasoningText(), nil)
		return
	}
	var sb strings.Builder
	res, gerr := lm.driveVL(r.Context(), gr, vi, s.gens, s.jobs, func(t string) { sb.WriteString(t) })
	if gerr != nil {
		if isKVNoEvictDeclined(gerr) {
			writeOpenAINoEvictDeclined(w)
			return
		}
		writeServerErr(w, "generation failed: "+gerr.Error())
		return
	}
	if res.cancelReason != "" {
		writeErr(w, statusCancelled, "generation cancelled: "+res.cancelReason)
		return
	}
	out := withReasoning(nil, gr.think, id, nil, []any{outputMessage(id+"-msg", sb.String())})
	writeJSON(w, http.StatusOK, withCachedTokens(markEmptyResponse(responseObjectTurn(gr.clock, id, lm.name, created, respStatus(res.finish), out, inTok, res.nComp), emptyAnswerOf(gr, res.finish, res.stopHit, 0, res.nComp)), res.reused.Tokens))
	s.maybeStore(store, id, lm.name, responseHistory(req, messages), sb.String(), gr.think.ReasoningText(), nil)
}

// respondTools generates a buffered tool-calling response and emits function_call output items.
func (s *server) respondTools(w http.ResponseWriter, r *http.Request, lm *loadedModel, req responseReq, messages []chatMessage, sm sampling, id string, created int64, store bool) {
	if err := checkToolCount(len(req.Tools)); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	tools := make([]chat.Tool, len(req.Tools))
	for i, t := range req.Tools {
		tools[i] = t.ChatTool()
	}
	system, turns, carriers := carriedTurnsFor(lm.tmpl, messages)
	ts, terr := s.resolveThinkFor(lm, req.ThinkRequest())
	if terr != nil {
		writeErr(w, http.StatusBadRequest, terr.Error())
		return
	}
	tm := lm.templateFor(ts)
	if toolsConstrainedFromStart(forcedTool(req.ToolChoice, tools, endsWithToolResult(turns)), toolChoiceMode(req.ToolChoice) == "function", openAIUnionMode(req.ToolChoice), tools) {
		tm = lm.constrainedToolTemplate(ts)
	}
	ns := requestNamespace(r)
	ck := s.idsCheckFor(lm, r, carriers)
	enc, err := lm.encodePromptIn(tm, system, turns, tools, ck, ns)
	if err != nil {
		writeEncodeErr(w, err)
		return
	}
	s.noteIDs(r, enc.Outcome)
	gr, err := lm.prepareTurn(sm, tm, system, turns, tools, enc, ck, ns)
	if err != nil {
		writeResponsesPrepareErr(w, err, req.Stream, id, lm.name, created)
		return
	}
	gr.id = id
	forced := forcedTool(req.ToolChoice, tools, endsWithToolResult(turns))
	namedForce := toolChoiceMode(req.ToolChoice) == "function"
	if cerr := constrainForcedTool(lm, &gr, forced, namedForce, openAIUnionMode(req.ToolChoice), tools); cerr != nil {
		writeErr(w, http.StatusBadRequest, cerr.Error())
		return
	}
	s.routeThink(lm, &gr, tm, turns, ts, nil)
	mint := s.mintFor(lm, r, gr)
	if !lm.enter(w, r, admissionRecord{promptIDs: gr.promptIDs, clock: gr.clock}, s.haltState) {
		return
	}
	defer lm.exit()
	inTok := len(gr.promptIDs)
	noEvict := gr.kvScopeFor(r.Context()).NoEvict
	var ss *sseWriter
	var rs *respStream
	turnCtx := r.Context()
	var cancelTurn context.CancelFunc
	ensureSSE := func() {
		if ss != nil || !req.Stream {
			return
		}
		ss, _ = sseStart(w)
		rs = newRespStream(ss, id)
		if mint != nil {
			rs.SetMintBlob(mint.blob)
		}
		rs.Emit("response.created", map[string]any{"response": responseObject(id, lm.name, created, "in_progress", []any{}, inTok, 0)})
	}
	if req.Stream {
		if noEvict {
			if _, ok := w.(http.Flusher); !ok {
				writeErr(w, http.StatusInternalServerError, "streaming unsupported")
				return
			}
			turnCtx, cancelTurn = context.WithCancel(r.Context())
			defer cancelTurn()
		} else {
			var ok bool
			if ss, ok = sseStart(w); !ok {
				return
			}
			rs = newRespStream(ss, id)
			if mint != nil {
				rs.SetMintBlob(mint.blob)
			}
			rs.Emit("response.created", map[string]any{"response": responseObject(id, lm.name, created, "in_progress", []any{}, inTok, 0)})
		}
	}
	var onProse func(string)
	if req.Stream {
		onProse = func(t string) {
			ensureSSE()
			rs.Delta(t)
			if noEvict && ss.Err() != nil {
				cancelTurn()
			}
		}
		if gr.think != nil {
			gr.think.SetOnReasoning(func(t string) {
				ensureSSE()
				rs.ReasoningDelta(t)
				if noEvict && ss.Err() != nil {
					cancelTurn()
				}
			})
		}
	}
	t, gerr := s.runToolTurn(turnCtx, lm, gr, tools, ss, onProse)
	if ss == nil && isKVNoEvictDeclined(gerr) {
		writeOpenAINoEvictDeclined(w)
		return
	}
	ensureSSE()
	if gerr != nil {
		if ss != nil {
			msg := gerr.Error()
			if !errors.Is(gerr, errProseDiverged) {
				msg = "generation failed: " + msg
			}
			sseEvent(ss, "error", map[string]any{"type": "error", "message": msg})
			sseDone(ss)
			return
		}
		writeServerErr(w, "generation failed: "+gerr.Error())
		return
	}
	finish, nComp := t.finish, t.nComp
	if t.cancelReason != "" {
		if ss != nil {
			resp := responseObjectTurn(gr.clock, id, lm.name, created, respStatus(finish), withReasoning(rs, gr.think, id, mint, []any{rs.CloseMessage(t.raw)}), inTok, nComp)
			rs.Emit("response.completed", map[string]any{"response": resp})
			rs.Emit("response.cancelled", map[string]any{"reason": t.cancelReason})
			sseDone(ss)
			return
		}
		writeErr(w, statusCancelled, "generation cancelled: "+t.cancelReason)
		return
	}
	// lead is the prose before the calls; with no call the reply is all prose, and assistant is what the client got.
	calls, lead, assistant := t.calls, "", t.raw
	if len(calls) > 0 {
		lead, assistant = t.lead, t.lead
	}
	if rs != nil && wantsCarrier(req.Include) {
		if enc := mint.blob(""); enc != "" {
			rs.CarrierOnly(enc)
		}
	}
	if ss != nil && t.rest != "" {
		onProse(t.rest)
	}

	out, toolCalls := responsesapi.BuildToolOutputs(id, calls, t.raw, lead, rs, reqID)
	out = withReasoning(rs, gr.think, id, mint, out)
	if rs == nil {
		out = withCarrier(nil, mint, req.Include, id, out)
	}
	resp := withCachedTokens(markEmptyResponse(responseObjectTurn(gr.clock, id, lm.name, created, respStatus(finish), out, inTok, nComp), emptyAnswerOf(gr, finish, t.stopHit, len(calls), nComp)), t.reused.Tokens)
	if t.fromReasoning && len(calls) > 0 {
		resp[fromReasoningField] = true
	}
	if req.Stream {
		rs.Emit("response.completed", map[string]any{"response": resp})
		sseDone(ss)
	} else {
		writeJSON(w, http.StatusOK, resp)
	}
	s.maybeStore(store, id, lm.name, responseHistory(req, messages), assistant, gr.think.ReasoningText(), toolCalls)
}

// responseHistory is messages less the request's instructions, which lead them when set: what a response stores for a
// previous_response_id continuation is the conversation only, and the continuation applies its own instructions.
func responseHistory(req responseReq, messages []chatMessage) []chatMessage {
	if req.Instructions != "" && len(messages) > 0 {
		return messages[1:]
	}
	return messages
}

// maybeStore records this turn's assistant output for a later previous_response_id continuation.
func (s *server) maybeStore(store bool, id, model string, messages []chatMessage, assistant, reasoning string, toolCalls []apiToolCall) {
	if !store || s.responses == nil {
		return
	}
	s.responses.Put(id, model, responsesapi.AppendTurn(messages, assistant, reasoning, toolCalls))
}
