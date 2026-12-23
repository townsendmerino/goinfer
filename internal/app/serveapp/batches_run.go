package serveapp

import (
	"context"
	"net/http"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/batchapi"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/jobs"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/stores"
	"github.com/townsendmerino/goinfer/internal/runtime/scheduler"
)

const batchLineWorkers = batchapi.LineWorkers

var runBatchPool = batchapi.RunPool

func runBatchChatLine(s *server, batch *stores.BatchRecord, i int, req chatReq) {
	customID := batch.CustomIDs[i]
	defer batch.DoneLine()
	defer batch.LineFinished()
	defer recoverBatchLine(batch, i)

	if errRes, ok := batchapi.ValidateChatLine(customID, req, statusCancelled, batch.IsCancelling()); !ok {
		batch.SetResult(i, errRes)
		return
	}

	lm, release, err := s.resolveModel(req.Model, nil)
	if err != nil {
		batch.SetResult(i, stores.LineError(customID, http.StatusServiceUnavailable, "server_error", err.Error()))
		return
	}
	if lm == nil {
		batch.SetResult(i, stores.LineError(customID, 404, "invalid_request_error",
			s.generativeModelNotFoundMsg(req.Model)))
		return
	}
	defer release()
	if err := lm.rerankerOnlyErr(); err != nil {
		batch.SetResult(i, stores.LineError(customID, 400, "invalid_request_error", err.Error()))
		return
	}

	if err := lm.promptTooLargeForContext(chatInputBytes(req.Messages)); err != nil {
		batch.SetResult(i, stores.LineError(customID, 400, "invalid_request_error", err.Error()))
		return
	}
	ts, terr := s.resolveThinkFor(lm, req.Think())
	if terr != nil {
		batch.SetResult(i, stores.LineError(customID, 400, "invalid_request_error", terr.Error()))
		return
	}
	tm := lm.templateFor(ts)
	if req.Sampling.ConstrainsOutput() {
		tm = lm.constrainedTemplate(ts)
	}
	bsys, bturns := messagesToTurnsFor(lm.tmpl, req.Messages)
	ids, err := lm.promptForT(tm, bsys, bturns)
	if err != nil {
		batch.SetResult(i, encodeLineError(customID, err))
		return
	}
	req.Sampling.ExtraStopIDs = lm.extraStopIDs(tm)
	gr, err := lm.prepare(req.Sampling, ids, lm.residentPath())
	if err != nil {
		batch.SetResult(i, stores.LineError(customID, prepareErrStatus(err), "invalid_request_error", err.Error()))
		return
	}

	jobID := "batch_req_" + reqID()
	gr.id = jobID
	s.jobs.CreatePending(jobID, lm.name, gr.promptIDs)

	bgCtx, bgCancel := context.WithCancel(s.lifeContext())
	defer bgCancel()
	if !batch.RegisterJob(i, jobID, s.jobs, bgCancel) {
		s.jobs.Finish(s.jobs.Get(jobID), jobs.Cancelled, nil, "batch cancelled", nil)
		batch.SetResult(i, stores.LineError(customID, statusCancelled, "cancelled", "batch cancelled"))
		return
	}

	ok, haltReason, expired := s.enterBatchLine(bgCtx, lm, admissionRecord{promptIDs: gr.promptIDs, id: jobID, clock: gr.clock}, batch.Deadline())
	if !ok {
		why := notAdmitted(bgCtx, haltReason, lm)
		if expired {
			why = lineExpired
		}
		s.jobs.Finish(s.jobs.Get(jobID), why.state, nil, why.reason, nil)
		batch.SetResult(i, stores.LineError(customID, why.status, why.errType, why.reason))
		return
	}
	defer lm.exit()

	var sb, rb strings.Builder
	s.routeThink(lm, &gr, tm, bturns, ts, func(t string) { rb.WriteString(t) })
	res, gerr := lm.drive(
		bgCtx, gr, s.gens, s.jobs, func(t string) { sb.WriteString(t) })
	if r, failed := driveLineError(bgCtx, customID, gerr, res.cancelReason); failed {
		batch.SetResult(i, r)
		return
	}

	body := batchapi.ChatCompletionBody(jobID, lm.name, sb.String(), rb.String(), res.finish, len(gr.promptIDs), res.nComp, res.reused)
	batch.SetResult(i, stores.BatchLineResult{CustomID: customID, StatusCode: 200, Body: gr.clock.AddTurn(body)})
}

func runBatchMessageLine(s *server, batch *stores.BatchRecord, i int, req anthropicReq) {
	customID := batch.CustomIDs[i]
	defer batch.DoneLine()
	defer batch.LineFinished()
	defer recoverBatchLine(batch, i)

	if errRes, ok := batchapi.ValidateMessageLine(customID, &req, statusCancelled, batch.IsCancelling()); !ok {
		batch.SetResult(i, errRes)
		return
	}

	lm, release, err := s.resolveModel(req.Model, nil)
	if err != nil {
		batch.SetResult(i, stores.LineError(customID, http.StatusServiceUnavailable, "api_error", err.Error()))
		return
	}
	if lm == nil {
		batch.SetResult(i, stores.LineError(customID, 404, "not_found_error",
			s.generativeModelNotFoundMsg(req.Model)))
		return
	}
	defer release()
	if err := lm.rerankerOnlyErr(); err != nil {
		batch.SetResult(i, stores.LineError(customID, 400, "invalid_request_error", err.Error()))
		return
	}

	system, turns, aerr := anthropicTurns(&req)
	if aerr != nil {
		batch.SetResult(i, stores.LineError(customID, aerr.Code, aerr.Kind, aerr.Msg))
		return
	}
	if err := lm.promptTooLargeForContext(anthropicInputBytes(&req)); err != nil {
		batch.SetResult(i, stores.LineError(customID, 400, "invalid_request_error", err.Error()))
		return
	}
	ts, terr := s.resolveThinkFor(lm, req.ThinkRequest())
	if terr != nil {
		batch.SetResult(i, stores.LineError(customID, 400, "invalid_request_error", terr.Error()))
		return
	}
	sm, serr := req.ToSampling()
	if serr != nil {
		batch.SetResult(i, stores.LineError(customID, serr.Code, serr.Kind, serr.Msg))
		return
	}
	tm := lm.templateFor(ts)
	if sm.ConstrainsOutput() {
		tm = lm.constrainedTemplate(ts)
	}
	ids, err := lm.promptForT(tm, system, turns)
	if err != nil {
		batch.SetResult(i, encodeLineError(customID, err))
		return
	}
	sm.ExtraStopIDs = lm.extraStopIDs(tm)
	gr, err := lm.prepare(sm, ids, lm.residentPath())
	if err != nil {
		batch.SetResult(i, stores.LineError(customID, prepareErrStatus(err), "invalid_request_error", err.Error()))
		return
	}

	jobID := "batch_req_" + reqID()
	gr.id = jobID
	s.jobs.CreatePending(jobID, lm.name, gr.promptIDs)

	bgCtx, bgCancel := context.WithCancel(s.lifeContext())
	defer bgCancel()
	if !batch.RegisterJob(i, jobID, s.jobs, bgCancel) {
		s.jobs.Finish(s.jobs.Get(jobID), jobs.Cancelled, nil, "batch cancelled", nil)
		batch.SetResult(i, stores.LineError(customID, statusCancelled, "cancelled", "batch cancelled"))
		return
	}

	ok, haltReason, expired := s.enterBatchLine(bgCtx, lm, admissionRecord{promptIDs: gr.promptIDs, id: jobID, clock: gr.clock}, batch.Deadline())
	if !ok {
		why := notAdmitted(bgCtx, haltReason, lm)
		if expired {
			why = lineExpired
		}
		s.jobs.Finish(s.jobs.Get(jobID), why.state, nil, why.reason, nil)
		batch.SetResult(i, stores.LineError(customID, why.status, why.errType, why.reason))
		return
	}
	defer lm.exit()

	var sb, rb strings.Builder
	s.routeThink(lm, &gr, tm, turns, ts, func(t string) { rb.WriteString(t) })
	res, gerr := lm.drive(
		bgCtx, gr, s.gens, s.jobs, func(t string) { sb.WriteString(t) })
	if r, failed := driveLineError(bgCtx, customID, gerr, res.cancelReason); failed {
		batch.SetResult(i, r)
		return
	}

	body := batchapi.MessageBody(jobID, lm.name, sb.String(), rb.String(), res.finish, res.stopHit, req.WantsThinking(), len(gr.promptIDs), res.reused.Tokens, res.nComp)
	batch.SetResult(i, stores.BatchLineResult{CustomID: customID, StatusCode: 200, Body: gr.clock.AddTurn(body)})
}

// lineExpired is a batch line still waiting for a place when its batch's completion window ended: the line result
// OpenAI writes to the error file (code stores.ErrTypeExpired) and Anthropic reports as a result of type "expired".
var lineExpired = refusal{jobs.Failed, http.StatusRequestTimeout, stores.ErrTypeExpired,
	"This request could not be executed before the completion window expired."}

// enterBatchLine admits one batch line, waiting while the model's queue is full instead of failing the line with a
// 429: a batch is the asynchronous path. Lines waiting on one model take freed places oldest first (batchLineQueue); an
// interactive request that finds a free place still takes it ahead of them. The wait ends with the line not admitted
// when ctx ends (the batch cancelled, the server shutting down), the server halts, or deadline passes while the line
// waits (expired, which also covers waiting for the turn); notAdmitted reports the first two. A waiting line holds the
// model's liveness read lock, so the deadline also bounds how long it can hold up an unload's drain.
func (s *server) enterBatchLine(ctx context.Context, lm *loadedModel, rec admissionRecord, deadline time.Time) (ok bool, haltReason string, expired bool) {
	rec.clock.Queue()
	wctx, cancel := context.WithDeadline(ctx, deadline)
	defer cancel()
	w := lm.batchWait.join()
	defer lm.batchWait.leave(w)
	backoff := 10 * time.Millisecond
	for {
		if wctx.Err() != nil {
			return false, "", ctx.Err() == nil
		}
		if hi := s.haltState(); hi != nil {
			return false, hi.reason, false
		}
		if lm.batchWait.atFront(w) && scheduler.TryClaim(lm.queue) {
			lm.batchWait.leave(w) // the next line may claim the next place while this one waits for the turn
			ok, haltReason = lm.admitClaimed(wctx, rec, s.haltState)
			return ok, haltReason, !ok && haltReason == "" && ctx.Err() == nil && wctx.Err() != nil
		}
		select {
		case <-wctx.Done():
		case <-w.wake:
		case <-time.After(backoff):
		}
		backoff = min(2*backoff, 250*time.Millisecond)
	}
}

func driveLineError(bgCtx context.Context, customID string, gerr error, cancelReason string) (r stores.BatchLineResult, failed bool) {
	return batchapi.ClassifyDriveError(bgCtx, errServerShutdown, statusCancelled, customID, gerr, cancelReason)
}

// encodeLineError is a batch line's prompt-encoding failure, with encodeErrStatus.
func encodeLineError(customID string, err error) stores.BatchLineResult {
	if encodeErrStatus(err) == http.StatusBadRequest {
		return stores.LineError(customID, http.StatusBadRequest, "invalid_request_error", "encode: "+err.Error())
	}
	return stores.LineError(customID, http.StatusInternalServerError, "api_error", "encode: "+err.Error())
}
