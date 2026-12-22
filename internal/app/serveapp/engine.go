package serveapp

import (
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/engine"
)

// genReport is a generation's account as the shell reads it.
type genReport = engine.Report

// reportNow is report's account now, or nil when there is no report function.
func reportNow(report func() *genReport) *genReport {
	if report == nil {
		return nil
	}
	return report()
}

// genEngine is the model's engine: a test's fake engine when one is set, else the decoder.
func (lm *loadedModel) genEngine() engine.Engine {
	if lm.fakeEngine != nil {
		return lm.fakeEngine
	}
	return engine.Local{Model: lm.model, Pool: sessionPool{lm}, Drafter: asBlockSpec(lm.blockSpec), MTPSpec: lm.mtpSpec, MTP: lm.mtpHead, Speculative: lm.spec, GrammarSpeculative: lm.grammarSpec, AdapterBound: lm.adapter != "",
		Encode: func(s string) []int { ids, _ := lm.tk.Encode(s, false); return ids }}
}

// sessionPool is lm's session LRU as an engine.SessionPool, each operation under sessMu (which covers the LRU
// operation only, never the generation: a session in use is checked out).
type sessionPool struct{ lm *loadedModel }

func (p sessionPool) Acquire(prompt []int) *decoder.Session {
	return p.AcquireScope(prompt, false)
}

func (p sessionPool) AcquireScope(prompt []int, readOnly bool) *decoder.Session {
	p.lm.sessMu.Lock()
	defer p.lm.sessMu.Unlock()
	return p.lm.sessions.AcquireScope(prompt, readOnly)
}

func (p sessionPool) AcquireNoEvict(prompt []int) (*decoder.Session, error) {
	p.lm.sessMu.Lock()
	defer p.lm.sessMu.Unlock()
	return p.lm.sessions.AcquireNoEvict(prompt)
}

func (p sessionPool) Checkin(s *decoder.Session) {
	p.lm.sessMu.Lock()
	defer p.lm.sessMu.Unlock()
	p.lm.sessions.Checkin(s)
}
