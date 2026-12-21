package serveapp

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"

	"os"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/systemone"
	"github.com/townsendmerino/goinfer/internal/clairic"
	"github.com/townsendmerino/goinfer/internal/clef"
	"github.com/townsendmerino/goinfer/internal/decide"
	"github.com/townsendmerino/goinfer/internal/nemotrondecision"
	"github.com/townsendmerino/goinfer/tokenizer"
)

const routeNemotronDecision = "nemotron-decision"

var isNemotronDecisionDir = nemotrondecision.IsDecisionDir

type decisionSidecars struct {
	clef     *clef.Head
	nemotron *nemotrondecision.Config
	clairic  *clairic.Head
}

func loadDecisionSidecars(spec modelSpec, quant string) (decisionSidecars, error) {
	var out decisionSidecars
	var err error
	if isClefDir(spec.path) {
		if spec.head != nil {
			return out, fmt.Errorf("--model %q carries joint_head.safetensors (a Clef model) and also head=%s (a JEV head): an entry is one or the other", spec.path, *spec.head)
		}
		if err := clefQuantRefusal(quant); err != nil {
			return out, fmt.Errorf("--model %q: %w", spec.path, err)
		}
		if out.clef, err = clef.LoadHead(spec.path); err != nil {
			return out, fmt.Errorf("--model %q: %w", spec.path, err)
		}
	}
	if isNemotronDecisionDir(spec.path) {
		if spec.head != nil || out.clef != nil {
			return out, fmt.Errorf("--model %q carries decision.json (a Nemotron Decision model) and another decision head: an entry is one or the other", spec.path)
		}
		if out.nemotron, err = nemotrondecision.LoadConfig(spec.path); err != nil {
			return out, fmt.Errorf("--model %q: %w", spec.path, err)
		}
	}
	if clairic.IsClairicDir(spec.path) {
		if spec.head != nil || out.clef != nil || out.nemotron != nil {
			return out, fmt.Errorf("--model %q carries clair_head.safetensors (a Clairic model) and another decision head: an entry is one or the other", spec.path)
		}
		if out.clairic, err = clairic.LoadHead(spec.path); err != nil {
			return out, fmt.Errorf("--model %q: %w", spec.path, err)
		}
	}
	return out, nil
}

func attachDecisionSidecars(lm *loadedModel, sidecars decisionSidecars, model *decoder.Model, tk *tokenizer.Tokenizer, path string) error {
	var err error
	if sidecars.clef != nil {
		if tk == nil {
			return fmt.Errorf("--model %q is a Clef model but has no tokenizer.json: its record encoder tokenizes the schema fragment by fragment", path)
		}
		if lm.decisions.clef, err = clef.NewModel(model, sidecars.clef, clef.TokenizerFunc(tk), 0); err != nil {
			return fmt.Errorf("--model %q: %w", path, err)
		}
	}
	if sidecars.nemotron != nil {
		if tk == nil {
			return fmt.Errorf("--model %q is a Nemotron Decision model but has no tokenizer.json", path)
		}
		if lm.decisions.nemotron, err = nemotrondecision.NewModel(model, sidecars.nemotron, nemotrondecision.TokenizerFunc(tk)); err != nil {
			return fmt.Errorf("--model %q: %w", path, err)
		}
	}
	if sidecars.clairic != nil {
		if tk == nil {
			return fmt.Errorf("--model %q is a Clairic model but has no tokenizer.json", path)
		}
		if lm.decisions.clairic, err = clairic.NewModel(model, sidecars.clairic, tk, 0); err != nil {
			return fmt.Errorf("--model %q: %w", path, err)
		}
		lm.decisions.clairic.SetVLHooks(clairicVLHooks(lm))
	}
	return nil
}

func logDecisionSidecars(lm *loadedModel, sidecars decisionSidecars) {
	if lm.decisions.clef != nil {
		fmt.Fprintf(os.Stderr, "  decisions: route C (clef), joint head %d-wide (CPU, f32), backbone through PromptHiddenAll: on the device when the model is resident on a backend that implements it (CUDA), the CPU otherwise, POST /v1/systemone\n", sidecars.clef.Cfg.Width)
	}
	if lm.decisions.nemotron != nil {
		fmt.Fprintf(os.Stderr, "  decisions: nemotron-decision (bidirectional ministral3, max %d questions, readout token %d), POST /v1/systemone\n", sidecars.nemotron.MaxQuestions, sidecars.nemotron.ReadoutTokenID)
	}
	if lm.decisions.clairic != nil {
		fmt.Fprintf(os.Stderr, "  decisions: clairic (%s readout, hidden %d, route %d x %dL), POST /v1/systemone\n", sidecars.clairic.Cfg.Readout, sidecars.clairic.Cfg.HiddenSize, sidecars.clairic.Cfg.RouteWidth, sidecars.clairic.Cfg.RouteLayers)
	}
}

func (s *server) isNemotronDecisionModel(name string) bool {
	lm, release, err := s.resolveModel(name, nil)
	if err != nil || lm == nil {
		return false
	}
	defer release()
	return lm.decisions.nemotron != nil
}

func (s *server) serveNemotronDecision(w http.ResponseWriter, r *http.Request, lm *loadedModel, body []byte, rawQuestions json.RawMessage) {
	if lm.decisions.nemotron == nil {
		writeErr(w, http.StatusConflict, "this model is not a Nemotron Decision model; the entry changed while the request was admitted")
		return
	}
	if lm.adapter != "" {
		writeErr(w, http.StatusBadRequest, "decisions are not supported on a compute-time adapter entry; ask the base model")
		return
	}
	qs, err := systemone.ParseClefQuestions(rawQuestions)
	if err != nil {
		writeErr(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	if !lm.enter(w, r, admissionRecord{}, s.haltState) {
		return
	}
	defer lm.exit()
	res, err := lm.decisions.nemotron.Decide(r.Context(), body)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		if _, ok := errors.AsType[*nemotrondecision.RequestError](err); ok {
			writeErr(w, http.StatusUnprocessableEntity, err.Error())
			return
		}
		writeServerErr(w, err.Error())
		return
	}
	payload, err := formatNemotronDecisionResponse(lm.name, qs, res)
	if err != nil {
		writeServerErr(w, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, payload)
}

func formatNemotronDecisionResponse(model string, qs []clefQuestion, res *nemotrondecision.Result) (map[string]any, error) {
	if len(res.Answers) != len(qs) {
		return nil, fmt.Errorf("the model answered %d questions for %d asked", len(res.Answers), len(qs))
	}
	var answers systemone.OrderedJSON
	for i, q := range qs {
		a, err := nemotronDecisionAnswer(q, res.Answers[i])
		if err != nil {
			return nil, fmt.Errorf("question %q: %w", q.Name, err)
		}
		answers = append(answers, systemone.OrderedField{Key: q.Name, Val: a})
	}
	gi := map[string]any{
		"route":      routeNemotronDecision,
		"calibrated": false,
		"confidence": clefConfidence,
		"note":       "NVIDIA Nemotron 3.5 Decision (bidirectional ministral3): one non-causal pass per question scores every option via lm_head without text generation.",
	}
	return map[string]any{
		"model":   model,
		"answers": answers,
		"usage":   map[string]int{"input_tokens": res.InputTokens, "output_tokens": 0},
		"goinfer": gi,
	}, nil
}

func nemotronDecisionAnswer(q clefQuestion, a nemotrondecision.Answer) (any, error) {
	if len(a.Options) != len(a.Probs) || len(a.Options) == 0 {
		return nil, fmt.Errorf("empty or mismatched option probabilities (%d options, %d probs)", len(a.Options), len(a.Probs))
	}
	probOf := make(map[string]float64, len(a.Options))
	for i, opt := range a.Options {
		probOf[opt] = a.Probs[i]
	}
	switch q.Typ {
	case decide.KindNoul:
		pTrue, ok := probOf["true"]
		if !ok {
			return nil, fmt.Errorf("noul answer missing \"true\" option")
		}
		return map[string]any{"type": decide.KindNoul, "noul": round4(pTrue)}, nil
	case decide.KindChoice:
		bestOpt := q.Keys[0]
		bestP := probOf[bestOpt]
		var probs systemone.OrderedJSON
		for _, k := range q.Keys {
			p := probOf[k]
			if p > bestP {
				bestP, bestOpt = p, k
			}
			probs = append(probs, systemone.OrderedField{Key: k, Val: round4(p)})
		}
		return map[string]any{
			"type":          decide.KindChoice,
			"choice":        bestOpt,
			"confidence":    round4(bestP),
			"probabilities": probs,
		}, nil
	case decide.KindScore:
		var expected, bestP float64
		var legend, probs systemone.OrderedJSON
		for i, lvl := range q.Levels {
			k := fmt.Sprintf("%d", i)
			p := probOf[k]
			expected += float64(i) * p
			if p > bestP {
				bestP = p
			}
			legend = append(legend, systemone.OrderedField{Key: k, Val: lvl})
			probs = append(probs, systemone.OrderedField{Key: k, Val: round4(p)})
		}
		return map[string]any{
			"type":          decide.KindScore,
			"score":         round4(expected),
			"confidence":    round4(bestP),
			"legend":        legend,
			"probabilities": probs,
		}, nil
	default:
		return nil, fmt.Errorf("unknown question type %q", q.Typ)
	}
}
