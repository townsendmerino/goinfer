package decoder

import (
	"context"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/specdecode"
)

type (
	SpecTrace          = specdecode.SpecTrace
	TraceCollector     = specdecode.TraceCollector
	SpecStats          = specdecode.SpecStats
	AdaptiveDepth      = specdecode.AdaptiveDepth
	VerifyCostReporter = specdecode.VerifyCostReporter
	OptFwdStats        = specdecode.OptFwdStats
	ConfidentDrafter   = specdecode.ConfidentDrafter
	OutcomeRecorder    = specdecode.OutcomeRecorder
	RouterDrafter      = specdecode.RouterDrafter
	GrammarDrafter     = specdecode.GrammarDrafter
	Drafter            = specdecode.Drafter
	NgramDrafter       = specdecode.NgramDrafter
	DraftInfo          = specdecode.DraftInfo
	TracingDrafter     = specdecode.TracingDrafter
	MTPSpec            = specdecode.MTPSpec
	MTPSpecOptions     = specdecode.MTPSpecOptions
	MTPSpecStats       = specdecode.MTPSpecStats

	specTracer   = specdecode.Tracer
	optFwdGate   = specdecode.OptFwdGate
	optFwdResult = specdecode.OptFwdResult[SampleInfo]
	ngramTarget  = specdecode.NgramTarget
)

const (
	defaultSpecDepth        = specdecode.DefaultSpecDepth
	defaultGrammarSpecDepth = specdecode.DefaultGrammarSpecDepth
	optFwdMaxTemp           = specdecode.OptFwdMaxTemp
)

// NewTraceCollector returns a collector that also writes each row as JSON to w if w is non-nil.
var NewTraceCollector = specdecode.NewCollector

// MTPSpecCapable reports whether m's resident can host a GPU-resident MTP head.
func MTPSpecCapable(m *Model) bool {
	return m != nil && m.resident != nil && specdecode.MTPSpecCapable(m.resRuntime(), m.w.Arch, m.hasRecurrentState())
}

// NewMTPSpec attaches a built-in GPU-resident MTP head to m.
func NewMTPSpec(m *Model, w resident.MTPWeights) (*MTPSpec, error) {
	_, done, err := m.enterCall(context.Background())
	if err != nil {
		return nil, err
	}
	defer done()
	out, err := attachMTPSpec(m, w, nil)
	return out, m.closeErr(context.Background(), err)
}

// NewMTPSpecWithDrafter binds an already-constructed resident.MTPDrafter to m.
func NewMTPSpecWithDrafter(m *Model, rd resident.MTPDrafter) (*MTPSpec, error) {
	return attachMTPSpec(m, nil, rd)
}

func attachMTPSpec(m *Model, w resident.MTPWeights, rd resident.MTPDrafter) (*MTPSpec, error) {
	host, rt, ok := m.blockSpecHost()
	if !ok {
		return nil, errBlockSpecUnsupported
	}
	rd, fold, arena, err := specdecode.PrepareMTPAttach(rt, m.w.Arch, m.hasRecurrentState(), m.SpecDecodeConflict, m.specRollbackSafeVia, w, rd)
	if err != nil {
		return nil, err
	}
	var fb [1][]float32
	return specdecode.NewMTPSpec(specdecode.MTPSpecHost{
		Host: host, Fold: fold, RD: rd, ArenaBytes: arena, Arch: m.w.Arch, EOSIDs: m.eosIDs,
		HasRecurrent: m.hasRecurrentState(), RollbackSafe: func() bool { return m.specRollbackSafeVia(fold, 2) },
		CheckPromptIDs: func(ids []int) error { return m.checkPromptIDs("MTPSpec", ids, nil) }, CtxCap: m.ResidentContextCap, EnterExact: m.enterExactAttention,
		Embed: m.embedResident, FinalNorm: m.finalNorm, CanFastGreedy: m.canDecode(outArgmax), SeedAnchor: (&BlockSpec{host: host}).seedAnchor,
		Claim: func(ctx context.Context, prompt []int) func() {
			if !m.tryClaimResident() {
				return nil
			}
			sc := kvScopeOf(ctx)
			sc.Off = true
			m.resHost().AcquireIn(prompt, nil, 0, nil, sc)
			m.resHost().ForgetIDs()
			return func() { atomic.StoreInt32(&m.resBusy, 0) }
		},
		Commit: func(p, o []int, k int) { m.resHost().CommitIDs(p, o[:k], nil, 0); m.resDrafterSynced = nil },
		FastGreedy: func(e []float32, pos int) (int, error) {
			fb[0] = e
			sr, err := m.step(stepBatch{Pass: passToken, Emb: fb[:], Pos: pos, Out: outArgmax})
			return sr.ID, err
		},
	}), nil
}

// StartMTPSpecStream is the serving entry point for greedy GPU-resident MTP speculation.
func StartMTPSpecStream(ctx context.Context, m *Model, s *MTPSpec, prompt []int, maxTokens int, sp SamplingParams) (<-chan int, *Generation, error) {
	if err := s.ValidateStream(prompt, sp.Temperature == 0 && sp.LogitProcessor == nil, sp.HistoryDependent()); err != nil {
		return nil, nil, err
	}
	out, stats := make(chan int), &SpecStats{}
	g, leaveExact := &Generation{Spec: stats}, m.enterExactAttention()
	m.runGen(ctx, out, g, leaveExact, func(ctx context.Context) {
		defer leaveExact()
		g.err = specdecode.RunMTPStream(ctx, s, stats, prompt, maxTokens, sp.StopIDs, out)
	})
	return out, g, nil
}

type ngramSamplerAdapter struct{ s *Sampler }

func (a ngramSamplerAdapter) DrawTarget(l []float32, h []int) int { return a.s.drawTarget(l, h) }
func (a ngramSamplerAdapter) DistVector(l []float32) []float64    { return a.s.distVector(l) }
func (a ngramSamplerAdapter) DistVectorHist(l []float32, h []int) []float64 {
	return a.s.distVectorHist(l, h)
}
func (a ngramSamplerAdapter) SpecStep(p []float64, t int) (int, bool) { return a.s.specStep(p, t) }
