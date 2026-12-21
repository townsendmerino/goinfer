package serveapp

import (
	"errors"
	"net/http"

	"github.com/townsendmerino/goinfer/internal/clairic"
)

const routeClairic = "clairic"

func (s *server) isClairicModel(name string) bool {
	lm, release, err := s.resolveModel(name, nil)
	if err != nil || lm == nil {
		return false
	}
	defer release()
	return lm.decisions.clairic != nil
}

func (s *server) serveClairic(w http.ResponseWriter, r *http.Request, lm *loadedModel, body []byte) {
	if lm.decisions.clairic == nil {
		writeErr(w, http.StatusConflict, "this model is not a Clairic model; the entry changed while the request was admitted")
		return
	}
	if lm.adapter != "" {
		writeErr(w, http.StatusBadRequest, "extraction is not supported on a compute-time adapter entry; ask the base model")
		return
	}
	req, err := clairic.ParseRequestJSON(body)
	if err != nil {
		writeErr(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	if !lm.enter(w, r, admissionRecord{}, s.haltState) {
		return
	}
	defer lm.exit()
	res, err := lm.decisions.clairic.Extract(r.Context(), req)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		if _, ok := errors.AsType[*clairic.RequestError](err); ok {
			writeErr(w, http.StatusUnprocessableEntity, err.Error())
			return
		}
		writeServerErr(w, err.Error())
		return
	}
	payload := map[string]any{
		"model":     lm.name,
		"answers":   res.Answers,
		"truncated": res.Truncated,
		"usage":     res.Usage,
	}
	if req.Options.ReturnStateText {
		payload["state_text"] = res.StateText
	}
	writeJSON(w, http.StatusOK, payload)
}
