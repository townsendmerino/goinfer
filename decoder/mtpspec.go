package decoder

import (
	"context"
	"fmt"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/internal/runtime/specdecode"
)

// MTPSpecOptions tunes GPU-resident k=1 (M=2) MTP speculative decoding.
type MTPSpecOptions struct {
	MaxTokens int
	StopIDs   []int
	OnRound   func(accepted int)
	scope     KVScope
}

// MTPSpecStats reports per-generation counters for MTPSpec.Generate.
type MTPSpecStats = specdecode.MTPSpecStats

// MTPSpec is a built-in MTP draft head attached to a resident GPU target, ready to serve
// lossless greedy k=1 (M=2) batched-verify generations.
type MTPSpec struct {
	m    *Model
	host ResidentDrafterHost
	rd   ResidentMTPDrafter
}

// MTPSpecCapable reports whether m's resident backend can host a GPU-resident MTP head and
// verify M=2 batches losslessly (including SP2 recurrent fold support on Gated DeltaNet).
func MTPSpecCapable(m *Model) bool {
	if m == nil || m.resident == nil || m.w.Arch.SlidingWindow > 0 {
		return false
	}
	rt := m.resRuntime()
	if !rt.MTPHostAvailable() || !rt.DrafterHostAvailable() {
		return false
	}
	if m.hasRecurrentState() {
		return rt.RecurrentSpecAvailable() && RecurrentSpecArenaBytes(m.w.Arch, 2) > 0
	}
	return true
}

// NewMTPSpec attaches a built-in MTP head to m's resident GPU target, preparing the resident's
// deferred-fold verify arena for M=2 rows on Gated-DeltaNet hybrids before uploading weights.
func NewMTPSpec(m *Model, w ResidentMTPWeights) (*MTPSpec, error) {
	_, done, err := m.enterCall(context.Background())
	if err != nil {
		return nil, err
	}
	defer done()
	out, err := attachMTPSpec(m, w)
	return out, m.closeErr(context.Background(), err)
}

func attachMTPSpec(m *Model, w ResidentMTPWeights) (*MTPSpec, error) {
	if err := m.SpecDecodeConflict(); err != nil {
		return nil, err
	}
	if w == nil {
		return nil, fmt.Errorf("decoder: nil MTP weights")
	}
	rt := m.resRuntime()
	host, ok := drafterHostOf(m.resident)
	if !ok || !rt.MTPHostAvailable() || !rt.DrafterHostAvailable() {
		return nil, errBlockSpecUnsupported
	}
	if m.w.Arch.SlidingWindow > 0 {
		return nil, fmt.Errorf("decoder: GPU MTP does not support sliding-window models")
	}
	if m.hasRecurrentState() {
		if !rt.RecurrentSpecAvailable() || RecurrentSpecArenaBytes(m.w.Arch, 2) == 0 {
			return nil, fmt.Errorf("decoder: recurrent fold path does not serve this model")
		}
		if err := rt.PrepareRecurrentSpec(2); err != nil {
			return nil, fmt.Errorf("decoder: prepare recurrent verify arena for MTP: %w", err)
		}
		if !m.specRollbackSafeVia(rt, 2) {
			return nil, fmt.Errorf("decoder: resident fold path holds %d rows, need 2 for MTP verify", rt.RecurrentSpecRows())
		}
	}
	rd, err := rt.AttachMTPDrafter(w)
	if err != nil {
		return nil, err
	}
	return &MTPSpec{m: m, host: host, rd: rd}, nil
}

// DeviceBytes reports device memory allocated by the attached MTP head plus any M=2 fold arena.
func (s *MTPSpec) DeviceBytes() int64 {
	if s == nil || s.rd == nil {
		return 0
	}
	total := s.rd.DeviceBytes()
	if s.m != nil && s.m.hasRecurrentState() {
		total += RecurrentSpecArenaBytes(s.m.w.Arch, 2)
	}
	return total
}

func (s *MTPSpec) recurrentFold() ResidentRuntimeSubsystem {
	if !s.m.hasRecurrentState() {
		return nil
	}
	rt := SubsystemsOf(s.host).Runtime
	if !rt.RecurrentSpecAvailable() || !s.m.specRollbackSafeVia(rt, 2) {
		return nil
	}
	return rt
}

func (s *MTPSpec) seedAnchor(embs [][]float32, pos int) (int, error) {
	if canStep(s.host, stepBatch{Pass: passRows, Emb: stepProbe, Out: outArgmax}) {
		sr, err := stepOn(s.host, stepBatch{Pass: passRows, Emb: embs, Pos: pos, Out: outArgmax})
		return sr.ID, err
	}
	ids, err := s.host.PrefillLastNArgmax(embs, pos)
	if err != nil {
		return 0, err
	}
	return ids[len(ids)-1], nil
}

// Generate runs lossless greedy k=1 (M=2) MTP speculative decoding on the resident GPU target.
func (s *MTPSpec) Generate(ctx context.Context, prompt []int, opt MTPSpecOptions) ([]int, MTPSpecStats, error) {
	return s.generate(ctx, prompt, opt, nil)
}

func (s *MTPSpec) generate(ctx context.Context, prompt []int, opt MTPSpecOptions, emit func([]int) bool) (out []int, stats MTPSpecStats, err error) {
	if len(prompt) == 0 {
		return nil, stats, fmt.Errorf("decoder.MTPSpec: empty prompt")
	}
	m, host, rd := s.m, s.host, s.rd
	if ctxCap := m.ResidentContextCap(); ctxCap > 0 {
		switch left := ctxCap - len(prompt); {
		case left <= 0:
			return nil, stats, nil
		case opt.MaxTokens <= 0 || opt.MaxTokens > left:
			opt.MaxTokens = left
		}
	}
	fold := s.recurrentFold()
	if m.hasRecurrentState() && fold == nil {
		return nil, stats, fmt.Errorf("decoder.MTPSpec: recurrent model needs RecurrentSpecAvailable (at least 2 rows)")
	}
	if m.resident != nil {
		if !m.tryClaimResident() {
			return nil, stats, errBlockSpecResidentBusy
		}
		defer atomic.StoreInt32(&m.resBusy, 0)
		m.resHost().ForgetIDs()
	}
	defer m.enterExactAttention()()
	if fold != nil {
		defer fold.DropFold()
	}
	if err := host.SetBatchedCapture([]int{m.w.Arch.NumLayers - 1}); err != nil {
		return nil, stats, err
	}
	defer func() { _ = host.SetBatchedCapture(nil) }()
	rd.Reset()

	var fallbackRow [1][]float32
	env := specdecode.MTPSpecEnv{
		Host: host, RD: rd, Fold: fold, HiddenDim: m.w.Arch.HiddenDim, MaxTokens: opt.MaxTokens,
		EOS: blockSpecStopSet(m, BlockSpecOptions{StopIDs: opt.StopIDs}), Embed: m.embedResident,
		FinalNorm: m.finalNorm, SeedAnchor: s.seedAnchor, CanFastGreedy: m.canDecode(outArgmax),
		FastGreedy: func(emb []float32, pos int) (int, error) {
			fallbackRow[0] = emb
			sr, e := m.step(stepBatch{Pass: passToken, Emb: fallbackRow[:], Pos: pos, Out: outArgmax})
			return sr.ID, e
		},
		CtxCap: m.ResidentContextCap, OnRound: opt.OnRound, Emit: emit,
	}
	out, stats, pos, completed, err := specdecode.RunMTPSpec(ctx, env, prompt)
	if err != nil || !completed {
		return out, stats, err
	}
	if fold != nil {
		if err := fold.FlushFold(); err != nil {
			return out, stats, err
		}
	}
	_ = host.SetBatchedCapture(nil)
	if m.resident != nil {
		keep := specdecode.FinishMTPSpecTrailing(env, prompt, out, pos)
		m.resHost().CommitIDs(prompt, out[:keep], nil, 0)
		m.resDrafterSynced = nil
	}
	return out, stats, nil
}

// GenerateStream is the serving entry point for greedy GPU-resident MTP speculation.
// Non-greedy or history-dependent samplers return an error before touching resident state.
func (s *MTPSpec) GenerateStream(ctx context.Context, prompt []int, maxTokens int,
	sp SamplingParams) (<-chan int, *Generation, error) {
	if sp.Temperature != 0 || sp.LogitProcessor != nil || sp.HistoryDependent() {
		return nil, nil, fmt.Errorf("decoder.MTPSpec.GenerateStream: greedy unconstrained only")
	}
	if !s.m.specRollbackSafeVia(s.recurrentFold(), 2) || len(prompt) == 0 {
		return nil, nil, fmt.Errorf("decoder.MTPSpec.GenerateStream: unsupported model or empty prompt")
	}
	out := make(chan int)
	stats := &SpecStats{}
	g := &Generation{Spec: stats}
	leaveExact := s.m.enterExactAttention()
	s.m.runGen(ctx, out, g, leaveExact, func(ctx context.Context) {
		defer leaveExact()
		emit := func(ids []int) bool {
			for _, id := range ids {
				select {
				case out <- id:
				case <-ctx.Done():
					return false
				}
			}
			return true
		}
		toks, st, err := s.generate(ctx, prompt, MTPSpecOptions{MaxTokens: maxTokens, StopIDs: sp.StopIDs, scope: kvScopeOf(ctx)}, emit)
		stats.Rounds, stats.Emitted, stats.Drafted, stats.Accepted, stats.Evaluated = st.Rounds, len(toks), st.Drafted, st.Accepted, st.Rounds+st.Accepted
		if err != nil {
			g.err = err
		} else if ctx.Err() != nil {
			g.err = ctx.Err()
		}
	})
	return out, g, nil
}
