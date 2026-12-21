package serveapp

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"sync"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/wirecore"
)

// -keep-alive: a model no request has held for that long is drained and unloaded, its name stays served as a dormant entry, and
// the next request that names it loads it again and is then served. The flag's default, 0, unloads nothing.
//
// The idle test is the liveness lock every request holds from resolution to completion (liveness.go), tried under regMu, so a
// model is unpublished only when no request holds it and none can be resolving it.

// keepNever is the idle time of a model that stays loaded.
const keepNever = wirecore.KeepNever

// modelResidence is what a loaded model needs to be unloaded when idle and loaded again.
type modelResidence struct {
	reload func(context.Context) (*loadedModel, error) // loads the model as it was first loaded; nil keeps it loaded
	late   bool                                        // loaded while the server ran, so a request's keep_alive is honored without -keep-alive
	idle   idleClock
}

// idleClock is one loaded model's idle deadline. The last request to finish sets it.
type idleClock struct {
	mu    sync.Mutex
	timer *time.Timer
	due   time.Time // zero: no deadline
}

// arm sets the deadline ttl from now, running expire then, or clears it for keepNever.
func (c *idleClock) arm(ttl time.Duration, expire func()) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.timer != nil {
		c.timer.Stop()
		c.timer = nil
	}
	if ttl < 0 {
		c.due = time.Time{}
		return
	}
	c.due = time.Now().Add(ttl)
	c.timer = time.AfterFunc(ttl, expire)
}

// expired reports whether the deadline has passed. A timer that had already fired when a later request moved it sees false.
func (c *idleClock) expired() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return !c.due.IsZero() && !time.Now().Before(c.due)
}

// dormantModel is a model unloaded for idleness: what its listings show and how to load it again.
type dormantModel struct {
	reload    func(context.Context) (*loadedModel, error)
	fields    map[string]any // pathFields as it was loaded, with no resident bytes
	decisions map[string]any
	source    string
	hasTmpl   bool
	late      bool          // modelResidence.late
	drained   chan struct{} // closed when the unload has freed its memory
	loading   *reloadCall   // the reload in progress, nil for none
}

// reloadCall is one reload; every request that arrives during it waits for done and then reads err.
type reloadCall struct {
	done chan struct{}
	err  error
}

// errReload answers a request whose dormant model could not be loaded again. The model stays dormant, so a later request tries
// again. The load's own error names files on this machine, so only the log has it.
var errReload = errors.New("the model was unloaded while idle and could not be loaded again (the server's log says why)")

// keepAliveFor is the idle time lm gets when a request that asked for asked (nil: nothing) finishes: the request's own value
// where it is honored, a server with -keep-alive or a model loaded while it runs, else the flag's.
func (s *server) keepAliveFor(lm *loadedModel, asked *wirecore.KeepAlive) time.Duration {
	if asked != nil && (s.cfg.keepAlive > 0 || lm.residence.late) {
		return asked.TTL
	}
	if s.cfg.keepAlive > 0 {
		return s.cfg.keepAlive
	}
	return keepNever
}

// armIdle starts lm's idle time. A model that cannot be loaded again gets none.
func (s *server) armIdle(lm *loadedModel, ttl time.Duration) {
	if lm.residence.reload == nil {
		return
	}
	lm.residence.idle.arm(ttl, func() { s.unloadIdle(lm) })
}

// unloadIdle makes lm dormant and frees its memory, if it is still published, idle and the only entry on its weights (a base
// model with a compute-time adapter stays loaded, and so does the adapter). It returns when the memory is free.
func (s *server) unloadIdle(lm *loadedModel) {
	d := &dormantModel{
		reload: lm.residence.reload, late: lm.residence.late, fields: s.pathFields(lm.name), decisions: s.decisionsField(lm.name),
		source: lm.source, hasTmpl: lm.tmpl != nil, drained: make(chan struct{}),
	}
	if d.fields == nil {
		d.fields = map[string]any{}
	}
	d.fields["dormant"] = true
	if _, ok := d.fields["resident_bytes"]; ok {
		d.fields["resident_bytes"] = 0
	}

	s.regMu.Lock()
	ml := s.liveness[lm.livenessKey()]
	if s.lifeContext().Err() != nil || s.models[lm.name] != lm || ml == nil || ml.refs != 1 || !lm.residence.idle.expired() || !ml.rw.TryLock() {
		s.regMu.Unlock()
		return
	}
	ml.rw.Unlock()
	delete(s.models, lm.name)
	ml, last := s.releaseLocked(lm.livenessKey())
	if s.dormant == nil {
		s.dormant = map[string]*dormantModel{}
	}
	s.dormant[lm.name] = d
	s.regMu.Unlock()

	name := lm.name
	defer close(d.drained)
	<-s.startDrain(lm, ml, last)
	fmt.Fprintf(os.Stderr, "keep-alive: unloaded idle model %q; the next request for it loads it again\n", name)
}

// dormantLocked resolves a request's model name to a dormant entry by lookupLocked's rule. CALLER HOLDS regMu.
func (s *server) dormantLocked(name string) (string, *dormantModel) {
	if d, ok := s.dormant[name]; ok {
		return name, d
	}
	if name == "" && len(s.models) == 0 && len(s.dormant) == 1 {
		for n, d := range s.dormant {
			return n, d
		}
	}
	return "", nil
}

// servedLocked reports whether name is a generative model this server serves, loaded or dormant. CALLER HOLDS regMu.
func (s *server) servedLocked(name string) bool {
	return s.models[name] != nil || s.dormant[name] != nil
}

// wake loads the dormant model name names and publishes it, or waits for the reload another request started. found is false
// when no dormant model has the name. Reloads run one at a time, so each one's fit check sees the memory the last one took.
func (s *server) wake(name string) (found bool, err error) {
	s.regMu.Lock()
	name, d := s.dormantLocked(name)
	if d == nil {
		s.regMu.Unlock()
		return false, nil
	}
	if call := d.loading; call != nil {
		s.regMu.Unlock()
		<-call.done
		return true, call.err
	}
	call := &reloadCall{done: make(chan struct{}), err: errReload} // err stands if the load panics
	d.loading = call
	s.regMu.Unlock()
	defer func() {
		s.regMu.Lock()
		d.loading = nil
		s.regMu.Unlock()
		close(call.done)
	}()

	<-d.drained
	s.reloadMu.Lock()
	defer s.reloadMu.Unlock()
	start := time.Now()
	lm, err := d.reload(s.lifeContext())
	if err != nil {
		fmt.Fprintf(os.Stderr, "keep-alive: could not load %q again: %v\n", name, err)
		return true, errReload
	}
	call.err = nil
	lm.residence.reload, lm.residence.late = d.reload, d.late
	if s.publish(lm, d) { // false: it was unloaded by name, or the server closed, while it loaded
		fmt.Fprintf(os.Stderr, "keep-alive: loaded %q again in %s\n", name, time.Since(start).Round(time.Millisecond))
	}
	return true, nil
}

// resolveModel is resolveAndLock for a request: a dormant model is loaded first, which the request waits for. lm is nil for a
// name that is not served, with a nil error, and for a dormant model that could not be loaded, with the reason. release hands the
// model back and starts its idle time.
func (s *server) resolveModel(name string, asked *wirecore.KeepAlive) (lm *loadedModel, release func(), err error) {
	for {
		lm, unlock := s.resolveAndLock(name)
		if lm != nil {
			return lm, func() {
				unlock()
				s.armIdle(lm, s.keepAliveFor(lm, asked))
			}, nil
		}
		if found, err := s.wake(name); !found || err != nil {
			return nil, nil, err
		}
	}
}

// stopKeepAlive forgets every dormant model and waits, up to wait, for the unloads and reloads still running. The server's life
// context must already be cancelled: no idle unload or publish starts after that.
func (s *server) stopKeepAlive(wait time.Duration) {
	s.regMu.Lock()
	pending := make([]chan struct{}, 0, 2*len(s.dormant))
	for _, d := range s.dormant {
		pending = append(pending, d.drained)
		if d.loading != nil {
			pending = append(pending, d.loading.done)
		}
	}
	s.dormant = nil
	s.regMu.Unlock()
	timeout := time.After(wait)
	for _, done := range pending {
		select {
		case <-done:
		case <-timeout:
			return
		}
	}
}

// startKeepAlive starts every loaded model's idle time, so a model no request ever names is unloaded too.
func (s *server) startKeepAlive() {
	for _, lm := range s.modelList() {
		s.armIdle(lm, s.keepAliveFor(lm, nil))
	}
}

// dormantListing is a dormant model's copy of what pathFields and decisionsField said while it was loaded, nil for any other name.
func (s *server) dormantListing(name string) (fields, decisions map[string]any) {
	s.regMu.RLock()
	defer s.regMu.RUnlock()
	if d := s.dormant[name]; d != nil {
		return maps.Clone(d.fields), d.decisions
	}
	return nil, nil
}
