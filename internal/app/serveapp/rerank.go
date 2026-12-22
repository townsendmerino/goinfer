package serveapp

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/townsendmerino/goinfer/internal/decide"
)

// maxRerankDocuments bounds one request: each document is a prefill of its own.
const maxRerankDocuments = 1000

// rerankDocument is a document as clients send it: a string, or an object with a "text".
type rerankDocument struct{ Text string }

func (d *rerankDocument) UnmarshalJSON(b []byte) error {
	if json.Unmarshal(b, &d.Text) == nil && string(b) != "null" {
		return nil
	}
	var o struct {
		Text *string `json:"text"`
	}
	if json.Unmarshal(b, &o) != nil || o.Text == nil {
		return errRerankDocument
	}
	d.Text = *o.Text
	return nil
}

var errRerankDocument = errors.New(`each of documents must be a string or an object with a "text" string`)

type rerankRequest struct {
	Model           string           `json:"model"`
	Query           string           `json:"query"`
	Documents       []rerankDocument `json:"documents"`
	TopN            *int             `json:"top_n"`
	ReturnDocuments bool             `json:"return_documents"`
}

// check reports what is wrong with the request, if anything.
func (q rerankRequest) check() error {
	switch {
	case strings.TrimSpace(q.Query) == "":
		return errors.New("query is required")
	case len(q.Documents) == 0:
		return errors.New("documents is required and must not be empty")
	case len(q.Documents) > maxRerankDocuments:
		return fmt.Errorf("%d documents; a request takes at most %d", len(q.Documents), maxRerankDocuments)
	case q.TopN != nil && *q.TopN < 1:
		return fmt.Errorf("top_n must be at least 1 (got %d)", *q.TopN)
	}
	return nil
}

// handleRerank is POST /v1/rerank, the request and reply shape Cohere, Jina and vLLM share: documents ordered by how well each
// answers the query.
func (s *server) handleRerank(w http.ResponseWriter, r *http.Request) {
	var q rerankRequest
	if err := json.NewDecoder(r.Body).Decode(&q); errors.Is(err, errRerankDocument) {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	} else if err != nil {
		msg, tooLarge := jsonDecodeMessage(err)
		writeErr(w, map[bool]int{true: http.StatusRequestEntityTooLarge, false: http.StatusBadRequest}[tooLarge], msg)
		return
	}
	if err := q.check(); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	s.withModel(w, q.Model, func(lm *loadedModel) { s.serveRerank(w, r, lm, q) })
}

func (s *server) serveRerank(w http.ResponseWriter, r *http.Request, lm *loadedModel, q rerankRequest) {
	if lm.adapter != "" {
		writeErr(w, http.StatusBadRequest, "reranking is not supported on a compute-time adapter entry; ask the base model")
		return
	}
	if lm.decisions.modernbert != nil {
		s.serveCrossEncoderRerank(w, r, lm, q, lm.decisions.modernbert.Rerank, "modernbert-cross-encoder")
		return
	}
	if lm.decisions.deberta != nil {
		s.serveCrossEncoderRerank(w, r, lm, q, lm.decisions.deberta.Rerank, "deberta-cross-encoder")
		return
	}
	rr, err := lm.getReranker()
	if err != nil {
		writeErr(w, http.StatusBadRequest, "this model cannot rerank: "+err.Error())
		return
	}
	prompts, total, err := lm.rerankPrompts(rr, q)
	if err != nil {
		writePrepareErr(w, err)
		return
	}
	if !lm.enter(w, r, admissionRecord{}, s.haltState) {
		return
	}
	defer lm.exit()
	odds, err := rr.LogOdds(r.Context(), prompts)
	if err != nil {
		if r.Context().Err() == nil {
			writeServerErr(w, err.Error())
		}
		return
	}

	order := decide.Rank(odds)
	if q.TopN != nil {
		order = order[:min(*q.TopN, len(order))]
	}
	results := make([]map[string]any, len(order))
	for k, i := range order {
		results[k] = map[string]any{"index": i, "relevance_score": decide.Relevance(odds[i])}
		if q.ReturnDocuments {
			results[k]["document"] = map[string]any{"text": q.Documents[i].Text}
		}
	}
	yes, no := rr.Answers()
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      "rerank-" + reqID(),
		"model":   lm.name,
		"results": results,
		"usage":   map[string]any{"prompt_tokens": total, "total_tokens": total},
		"goinfer": map[string]any{"route": decide.RouteLabel, "template": decide.RerankTemplate, "labels": []string{yes, no}, "calibrated": false},
	})
}

// rerankPrompts renders each document's prompt and counts their tokens, or reports, as prepare does, the first that does not fit
// the context or the memory a prefill has.
func (lm *loadedModel) rerankPrompts(rr *decide.Reranker, q rerankRequest) (prompts [][]int, total int, err error) {
	resident := lm.residentPath()
	ctx, longest := lm.contextWindow(resident), 0
	prompts = make([][]int, len(q.Documents))
	for i, d := range q.Documents {
		if err := lm.promptTooLargeForContext(len(q.Query) + len(d.Text)); err != nil {
			return nil, 0, fmt.Errorf("document %d: %w", i, err)
		}
		ids, err := rr.Prompt(q.Query, d.Text)
		if err != nil {
			return nil, 0, fmt.Errorf("document %d: %w", i, err)
		}
		if ctx > 0 && len(ids) >= ctx {
			return nil, 0, fmt.Errorf("document %d: its prompt, the query included, is %d tokens and the context is %d (context_length_exceeded)", i, len(ids), ctx)
		}
		prompts[i] = ids
		total += len(ids)
		longest = max(longest, len(ids))
	}
	if err := lm.model.AdmitPrefillMemoryShare(longest, 1, resident, lm.prefillShare(resident)); err != nil {
		return nil, 0, &prefillMemoryError{err}
	}
	return prompts, total, nil
}

// getReranker builds this model's reranker once.
func (lm *loadedModel) getReranker() (*decide.Reranker, error) {
	lm.decisions.rerankOnce.Do(func() {
		if lm.model == nil || lm.tk == nil {
			lm.decisions.rerankErr = errors.New("not a generative model")
			return
		}
		lm.decisions.reranker, lm.decisions.rerankErr = decide.NewReranker(decide.NewPlainTokenizer(lm.tk), decide.ModelScoreEach(lm.model))
	})
	return lm.decisions.reranker, lm.decisions.rerankErr
}

// serveCrossEncoderRerank scores documents with a dedicated cross-encoder (ModernBERT or DeBERTa-v2).
func (s *server) serveCrossEncoderRerank(w http.ResponseWriter, r *http.Request, lm *loadedModel, q rerankRequest, rerank func(string, []string) ([]float64, int, error), route string) {
	if !lm.enter(w, r, admissionRecord{}, s.haltState) {
		return
	}
	defer lm.exit()
	docs := make([]string, len(q.Documents))
	for i, d := range q.Documents {
		docs[i] = d.Text
	}
	scores, total, err := rerank(q.Query, docs)
	if err != nil {
		if r.Context().Err() == nil {
			writeServerErr(w, err.Error())
		}
		return
	}
	order := decide.Rank(scores)
	if q.TopN != nil {
		order = order[:min(*q.TopN, len(order))]
	}
	results := make([]map[string]any, len(order))
	for k, i := range order {
		results[k] = map[string]any{"index": i, "relevance_score": decide.Relevance(scores[i])}
		if q.ReturnDocuments {
			results[k]["document"] = map[string]any{"text": q.Documents[i].Text}
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      "rerank-" + reqID(),
		"model":   lm.name,
		"results": results,
		"usage":   map[string]any{"prompt_tokens": total, "total_tokens": total},
		"goinfer": map[string]any{"route": route, "calibrated": false},
	})
}
