package serveapp

import (
	"maps"
	"net/http"
	"slices"

	"github.com/townsendmerino/goinfer/decoder"
)

// GET /health is goinfer's operator surface, deliberately not an OpenAI-compatible one.
//
// It exists apart from /v1/models because the resolved decode and prefill paths are also attached to each /v1/models
// entry as a vendor extension: extra keys on a schema somebody else owns. The Go, Python and JS OpenAI clients ignore
// unknown keys, but a strictly typed decoder in another language may reject the whole response, and goinfer must not
// break a client to report a diagnostic. /health carries the same fields on a payload with no compatibility contract,
// so an operator or a batch job never has to choose between reading the resolved path and holding to the OpenAI
// schema.
//
// The fields come from server.pathFields, the same function /v1/models uses, so the two surfaces cannot drift apart.
//
// It answers 200 in every state, a halt included, so an operator can always read why the server refuses work.
func (s *server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	models := []map[string]any{}
	for _, name := range s.servedNames() {
		e := map[string]any{"id": name}
		maps.Copy(e, s.pathFields(name))
		models = append(models, e)
	}
	// draining: models unpublished by an unload but whose native memory is not yet freed (the
	// detached drain is still waiting out in-flight requests). An operator who got a 202 from unload
	// polls here and reloads once their model no longer appears — the signal that memory is reclaimed.
	s.regMu.RLock()
	draining := make([]string, 0, len(s.draining))
	for name := range s.draining {
		draining = append(draining, name)
	}
	s.regMu.RUnlock()
	slices.Sort(draining)

	// The halt fields and swap_guard_tripped are always present so a client's shape does not change between states;
	// reason and at are null when not halted, not omitted, for the same reason.
	// They follow the halt gate: halted, with the gate's reason and since when, while the generation routes answer 503,
	// for an admin halt or a tripped swap guard; swap_guard_tripped says which.
	hi, guardTripped := s.refusal()
	haltedFields := map[string]any{"halted": false, "halt_reason": nil, "halt_at": nil, "swap_guard_tripped": guardTripped}
	status := "ok"
	if hi != nil {
		haltedFields["halted"], haltedFields["halt_reason"], haltedFields["halt_at"] = true, hi.reason, hi.at
		status = "halted"
	}
	resp := map[string]any{
		"status":   status,
		"backend":  s.cfg.load.Backend,
		"models":   models,
		"draining": draining,
		// each backend's startup self-test, so an operator can see that a kernel tier was stepped down or a backend
		// declined without reading a log.
		"selftest": selfTestFields(),
	}
	maps.Copy(resp, haltedFields)
	writeJSON(w, http.StatusOK, resp)
}

// selfTestFields renders decoder.SelfTestResults for /health: one entry per backend that ran a self-test (per backend and quant for a GPU probe, which carries "quant"), always an array so a client's shape does not change when one fails.
func selfTestFields() []map[string]any {
	out := []map[string]any{}
	for _, r := range decoder.SelfTestResults() {
		e := map[string]any{"backend": r.Backend, "status": r.Status, "elapsed_ms": float64(r.Elapsed.Microseconds()) / 1000}
		if r.Quant != "" {
			e["quant"] = r.Quant
		}
		if len(r.Mismatches) > 0 {
			e["mismatches"] = r.Mismatches
		}
		if len(r.Disabled) > 0 {
			e["stepped_down"] = r.Disabled
		}
		out = append(out, e)
	}
	return out
}
