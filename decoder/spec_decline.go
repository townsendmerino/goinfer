package decoder

// NgramSpecDecline reports in a few words why this loaded model serves every n-gram speculative request as plain decode, or ""
// when it can speculate. It asks the checks the n-gram entry points themselves run, so what a caller prints at load is what a
// request then does. "" does not promise that a given request speculates: the sampler and the prompt decide that per request.
func (m *Model) NgramSpecDecline() string {
	if why := m.DraftSpecDecline(); why != "" {
		return why
	}
	if verifyNeverPays(m.verifyTheta()) {
		return "checking a draft costs as much as decoding it on this backend"
	}
	return ""
}

// DraftSpecDecline is NgramSpecDecline for GenerateSpeculative with this model as the target. It does not look at the draft model.
func (m *Model) DraftSpecDecline() string {
	if !m.specRollbackSafe() {
		if m.hasRecurrentState() {
			return "recurrent state cannot be rolled back"
		}
		return "a sliding attention window cannot be rolled back"
	}
	if m.SpecDecodeConflict() != nil {
		return "decoding and checking a draft run different kernels on this backend"
	}
	return ""
}

// verifyNeverPays reports whether a marginal verify cost of theta plain steps makes every draft a loss, so the adaptive entry points
// run plain decode instead.
func verifyNeverPays(theta float64) bool { return theta >= 1 }
