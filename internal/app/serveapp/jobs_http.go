package serveapp

import (
	"github.com/townsendmerino/goinfer/internal/app/serveapp/jobs"
	"net/http"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/scheduler"
)

// POST /v1/jobs submits a generation and returns its id immediately; GET /v1/jobs/{id} polls state and result; GET
// /v1/jobs/{id}/events re-attaches to its output (replay, then live); DELETE /v1/jobs/{id} cancels it. The body is a
// text-only chat body: images and tools are refused, and jobs_run.go says what else is
// scoped out.

// handleCreateJob is POST /v1/jobs. It is deliberately not routed through withModel/handleChat: those hold the model
// for exactly one synchronous handler's lifetime, which is wrong here. resolveAndLock is called directly so the
// returned release can be handed to the background goroutine instead of deferred in this handler.
func (s *server) handleCreateJob(w http.ResponseWriter, r *http.Request) {
	var req chatReq
	if !decodeJSON(w, r, &req) {
		return
	}
	if len(req.Messages) == 0 {
		writeErr(w, http.StatusBadRequest, "messages is required and must contain at least one message")
		return
	}
	if imgs, ierr := chatImages(req.Messages); ierr != nil {
		writeErr(w, http.StatusBadRequest, ierr.Error())
		return
	} else if len(imgs) > 0 {
		writeErr(w, http.StatusBadRequest, "POST /v1/jobs does not support image inputs yet; use /v1/chat/completions")
		return
	}
	if len(req.Tools) > 0 && toolChoiceMode(req.ToolChoice) != "none" {
		writeErr(w, http.StatusBadRequest, "POST /v1/jobs does not support tools yet; use /v1/chat/completions")
		return
	}

	fast := s.fastRoute(r, &req.Model)
	if fast {
		req.ApplyFast()
	}
	noEvict := kvNoEvictHeader(r)
	readOnly := fast || kvReadOnlyHeader(r) || noEvict
	lm, release, err := s.resolveModel(req.Model, req.KeepAlive)
	if err != nil {
		writeErr(w, http.StatusServiceUnavailable, err.Error())
		return
	}
	if lm == nil {
		s.modelNotFound(w, req.Model)
		return
	}
	// From here, release() is EITHER called by this handler (every early-return path below) OR
	// handed to runJob to call once the job is fully finished — never both, never neither.
	if err := lm.promptTooLargeForContext(chatInputBytes(req.Messages)); err != nil {
		release()
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	ts, terr := s.resolveThinkFor(lm, req.Think())
	if terr != nil {
		release()
		writeErr(w, http.StatusBadRequest, terr.Error())
		return
	}
	tm := lm.templateFor(ts)
	if req.Sampling.ConstrainsOutput() {
		tm = lm.constrainedTemplate(ts)
	}
	jsys, jturns := messagesToTurnsFor(lm.tmpl, req.Messages)
	ids, err := lm.promptForT(tm, jsys, jturns)
	if err != nil {
		release()
		writeEncodeErr(w, err)
		return
	}
	req.Sampling.ExtraStopIDs = lm.extraStopIDs(tm)
	gr, err := lm.prepare(req.Sampling, ids, lm.residentPath())
	if err != nil {
		release()
		writeErr(w, prepareErrStatus(err), err.Error())
		return
	}
	gr.readOnly = readOnly
	gr.noEvict = noEvict
	s.routeThink(lm, &gr, tm, jturns, ts, nil) // runJob streams the reasoning into the job's event log
	if hi := s.haltState(); hi != nil {
		release()
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": "halted", "reason": hi.reason})
		return
	}
	// A queue that is already full refuses NOW, with the chat route's 429, rather than accepting a job
	// that can only fail. Racy by nature (the slot is claimed later, in runJob's tryEnter), so runJob still
	// handles losing that race — as a failed job saying "queue full", not a mislabelled cancellation.
	if scheduler.QueueFull(lm.queue) {
		release()
		w.Header().Set("Retry-After", "1")
		writeErr(w, http.StatusTooManyRequests, lm.queueFullMsg())
		return
	}

	id := "job_" + reqID()
	gr.id = id
	s.jobs.CreatePending(id, lm.name, gr.promptIDs)
	go runJob(s, lm, release, gr, admissionRecord{promptIDs: gr.promptIDs, clock: gr.clock}, time.Now().Unix())

	writeJSON(w, http.StatusAccepted, map[string]any{"id": id, "status": string(jobs.Pending)})
}

// handleGetJob is GET /v1/jobs/{id}: state and result, a plain JSON projection of a job snapshot. It uses snapshot(),
// not get(): this goroutine is a concurrent reader against whichever goroutine (runJob, or a synchronous handler) is
// still mutating the job via markRunning/Finish (see jobs.Store.Snapshot).
func (s *server) handleGetJob(w http.ResponseWriter, r *http.Request) {
	j, ok := s.jobs.Snapshot(r.PathValue("id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "job not found")
		return
	}
	out := map[string]any{
		"id": j.ID, "model": j.Model, "status": string(j.State), "created": j.Created,
	}
	if j.Started != nil {
		out["started"] = *j.Started
	}
	if j.Finished != nil {
		out["finished"] = *j.Finished
	}
	if j.Usage != nil {
		out["usage"] = j.Usage
	}
	if j.Timings != nil {
		out["timings"] = j.Timings
	}
	if j.Cost != nil {
		out["cost"] = j.Cost
	}
	if j.Error != "" {
		out["error"] = j.Error
	}
	if j.Result != nil {
		out["result"] = j.Result
	}
	// A waiting job's place in line: its own request's state, the only queue information the page may see.
	// Absent once it runs, and briefly before it joins the line.
	if j.State == jobs.Pending {
		if lm := s.modelByName(j.Model); lm != nil {
			if place, waiting, running, ok := lm.turns.position(j.ID); ok {
				out["queue"] = map[string]any{"position": place, "waiting": waiting, "running": running}
			}
		}
	}
	writeJSON(w, http.StatusOK, out)
}

// handleCancelJob is DELETE /v1/jobs/{id}: the cancel, addressed by job id (the job and generation registries are
// joined, not parallel). 200 either way (found or not), mirroring handleAdminGenerationCancel's idempotent shape: a
// caller cancelling an id that already finished, or never existed, is not an error, since the job is stopped either
// way.
func (s *server) handleCancelJob(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	found := s.jobs.Cancel(id)
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "cancelled": found})
}

// handleJobEvents is GET /v1/jobs/{id}/events — replay everything already emitted, then continue
// live until the job reaches a terminal state or the client disconnects. A reconnect is a NEW
// call to this handler (a new Snapshot(0)), not a resumed one — see jobs/jobeventlog.go's own doc
// comment for why that needs no per-reader bookkeeping.
func (s *server) handleJobEvents(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if s.jobs.Get(id) == nil {
		writeErr(w, http.StatusNotFound, "job not found")
		return
	}
	log := s.jobs.EventLog(id)
	if log == nil {
		// A job restored from the journal on restart (or otherwise never attach()'d) has no live
		// output to replay — its own GET /v1/jobs/{id} still answers state+result.
		writeErr(w, http.StatusGone, "no live event stream for this job (server restarted, or it predates this process)")
		return
	}
	ss, ok := sseStart(w)
	if !ok {
		return
	}
	pos := 0
	for {
		events, wait, done := log.Snapshot(pos)
		for _, e := range events {
			_ = ss.Frame("data: %s\n\n", e)
		}
		pos += len(events)
		if done {
			sseDone(ss)
			return
		}
		select {
		case <-wait:
		case <-r.Context().Done():
			return
		}
	}
}
