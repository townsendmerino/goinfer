package specdecode

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/resident"
)

// MTPSpecOptions tunes GPU-resident k=1 (M=2) MTP speculative decoding.
type MTPSpecOptions struct {
	MaxTokens       int
	StopIDs         []int
	OnRound         func(accepted int)
	Emit            func([]int) bool
	DisableAdaptive bool                  // when true, stay on MTP without L=1 throughput self-gating
	AdaptiveConfig  *AdaptivePolicyConfig // optional policy override; nil uses default MTP<->Plain settings
}

// MTPSpecStats reports per-generation counters for RunMTPSpec and MTPSpec.Generate.
type MTPSpecStats struct {
	Rounds          int
	Drafted         int
	Accepted        int
	PlainTokens     int
	MTPRounds       int
	SwitchesToPlain int
	SwitchesToMTP   int
	Reprobes        int
	CalibratedL1TPS float64
	LastMTPTPS      float64
}

// MTPSpecHost carries the narrow target-model operations MTPSpec needs to attach and run
// a GPU-resident built-in MTP draft head without importing decoder.
type MTPSpecHost struct {
	Host           resident.DrafterHost
	Fold           resident.RuntimeSubsystem // nil when target has no recurrent state
	RD             resident.MTPDrafter
	ArenaBytes     int64
	Arch           *darch.Architecture
	EOSIDs         []int
	HasRecurrent   bool
	RollbackSafe   func() bool
	CheckPromptIDs func(prompt []int) error
	CtxCap         func() int
	Claim          func(ctx context.Context, prompt []int) (release func())
	Commit         func(prompt, out []int, keep int)
	EnterExact     func() func()
	Embed          func(id int) []float32
	FinalNorm      func(h []float32)
	SeedAnchor     func(embs [][]float32, pos int) (int, error)
	CanFastGreedy  bool
	FastGreedy     func(emb []float32, pos int) (int, error)
}

// MTPSpec is an attached built-in GPU-resident MTP draft head ready to run lossless greedy
// k=1 (M=2) batched-verify generations.
type MTPSpec struct {
	h     MTPSpecHost
	calMu sync.Mutex
	cal   AdaptiveCalibration
}

func (s *MTPSpec) loadCalibration(promptLen int) *AdaptiveCalibration {
	s.calMu.Lock()
	defer s.calMu.Unlock()
	if !s.cal.Calibrated {
		return nil
	}
	// Re-calibrate when context scale shifts substantially.
	if promptLen > s.cal.PromptLen*2+512 || s.cal.PromptLen > promptLen*2+512 {
		return nil
	}
	cp := s.cal
	return &cp
}

func (s *MTPSpec) storeCalibration(cal AdaptiveCalibration) {
	if !cal.Calibrated {
		return
	}
	s.calMu.Lock()
	s.cal = cal
	s.calMu.Unlock()
}

// NewMTPSpec wraps an already-prepared MTPSpecHost.
func NewMTPSpec(h MTPSpecHost) *MTPSpec { return &MTPSpec{h: h} }

// MTPSpecCapable reports whether rt can host a GPU-resident MTP head for arch.
func MTPSpecCapable(rt resident.RuntimeSubsystem, arch *darch.Architecture, hasRecurrent bool) bool {
	if rt == nil || arch == nil || arch.SlidingWindow > 0 {
		return false
	}
	if !rt.MTPHostAvailable() || !rt.DrafterHostAvailable() {
		return false
	}
	if hasRecurrent {
		return rt.RecurrentSpecAvailable() && RecurrentArenaBytes(arch, 2) > 0
	}
	return true
}

// PrepareMTPAttach validates host capabilities, prepares the M=2 deferred-fold verify arena
// on recurrent models, and attaches w onto rt when rd is nil.
func PrepareMTPAttach(
	rt resident.RuntimeSubsystem,
	arch *darch.Architecture,
	hasRecurrent bool,
	conflict func() error,
	rollbackOK func(resident.RuntimeSubsystem, int) bool,
	w resident.MTPWeights,
	rd resident.MTPDrafter,
) (outRD resident.MTPDrafter, fold resident.RuntimeSubsystem, arena int64, err error) {
	if rd == nil && conflict != nil {
		if err := conflict(); err != nil {
			return nil, nil, 0, err
		}
	}
	if rd == nil && w == nil {
		return nil, nil, 0, fmt.Errorf("specdecode: nil MTP weights")
	}
	if rt == nil || !rt.DrafterHostAvailable() || (rd == nil && !rt.MTPHostAvailable()) {
		return nil, nil, 0, ErrUnsupported
	}
	if arch.SlidingWindow > 0 {
		return nil, nil, 0, fmt.Errorf("specdecode: GPU MTP does not support sliding-window models")
	}
	if hasRecurrent {
		arena = RecurrentArenaBytes(arch, 2)
		if !rt.RecurrentSpecAvailable() || arena == 0 {
			return nil, nil, 0, fmt.Errorf("specdecode: recurrent fold path does not serve this model")
		}
		if err := rt.PrepareRecurrentSpec(2); err != nil {
			return nil, nil, 0, fmt.Errorf("specdecode: prepare recurrent verify arena for MTP: %w", err)
		}
		if rollbackOK != nil && !rollbackOK(rt, 2) {
			return nil, nil, 0, fmt.Errorf("specdecode: resident fold path holds %d rows, need 2 for MTP verify", rt.RecurrentSpecRows())
		}
		fold = rt
	}
	if rd == nil {
		rd, err = rt.AttachMTPDrafter(w)
		if err != nil {
			return nil, nil, 0, err
		}
	}
	return rd, fold, arena, nil
}

// Fold returns the recurrent fold subsystem bound to s, or nil on non-recurrent models.
func (s *MTPSpec) Fold() resident.RuntimeSubsystem {
	if s == nil {
		return nil
	}
	return s.h.Fold
}

// DeviceBytes reports device memory allocated by the attached MTP head plus any M=2 fold arena.
func (s *MTPSpec) DeviceBytes() int64 {
	if s == nil || s.h.RD == nil {
		return 0
	}
	return s.h.RD.DeviceBytes() + s.h.ArenaBytes
}

// ChannelEmit returns an Emit callback that streams token chunks to out until ctx is cancelled.
func ChannelEmit(ctx context.Context, out chan<- int) func([]int) bool {
	return func(ids []int) bool {
		for _, id := range ids {
			select {
			case out <- id:
			case <-ctx.Done():
				return false
			}
		}
		return true
	}
}

// RunMTPStream runs s.Generate streaming chunks to out, populates stats, and returns the
// generation error (falling back to ctx.Err() on cancellation).
func RunMTPStream(ctx context.Context, s *MTPSpec, stats *SpecStats, prompt []int, maxTokens int, stopIDs []int, out chan<- int) error {
	toks, st, err := s.Generate(ctx, prompt, MTPSpecOptions{MaxTokens: maxTokens, StopIDs: stopIDs, Emit: ChannelEmit(ctx, out)})
	stats.Rounds, stats.Emitted, stats.Drafted, stats.Accepted, stats.Evaluated = st.Rounds, len(toks), st.Drafted, st.Accepted, st.Rounds+st.Accepted
	if err != nil {
		return err
	}
	return ctx.Err()
}

// ValidateStream checks preconditions for serving-shaped greedy MTP streaming before touching
// any resident state.
func (s *MTPSpec) ValidateStream(prompt []int, greedyUnconstrained, historyDependent bool) error {
	if s == nil || !greedyUnconstrained || historyDependent {
		return fmt.Errorf("specdecode.MTPSpec: greedy unconstrained only")
	}
	if (s.h.RollbackSafe != nil && !s.h.RollbackSafe()) || len(prompt) == 0 {
		return fmt.Errorf("specdecode.MTPSpec: unsupported model or empty prompt")
	}
	return nil
}

// Generate runs lossless greedy k=1 (M=2) MTP speculative decoding on the attached target.
func (s *MTPSpec) Generate(ctx context.Context, prompt []int, opt MTPSpecOptions) (out []int, stats MTPSpecStats, err error) {
	if len(prompt) == 0 {
		return nil, stats, fmt.Errorf("specdecode.MTPSpec: empty prompt")
	}
	if s.h.CheckPromptIDs != nil {
		if err := s.h.CheckPromptIDs(prompt); err != nil {
			return nil, stats, err
		}
	}
	if s.h.CtxCap != nil {
		if ctxCap := s.h.CtxCap(); ctxCap > 0 {
			switch left := ctxCap - len(prompt); {
			case left < 0:
				return nil, stats, fmt.Errorf("specdecode.MTPSpec: prompt length %d exceeds context window %d", len(prompt), ctxCap)
			case left == 0:
				return nil, stats, nil
			case opt.MaxTokens <= 0 || opt.MaxTokens > left:
				opt.MaxTokens = left
			}
		}
	}
	if s.h.HasRecurrent && s.h.Fold == nil {
		return nil, stats, fmt.Errorf("specdecode.MTPSpec: recurrent model needs RecurrentSpecAvailable (at least 2 rows)")
	}
	if s.h.Claim != nil {
		release := s.h.Claim(ctx, prompt)
		if release == nil {
			return nil, stats, ErrResidentBusy
		}
		defer release()
	}
	if s.h.EnterExact != nil {
		defer s.h.EnterExact()()
	}
	if s.h.Fold != nil {
		defer s.h.Fold.DropFold()
	}
	if err := s.h.Host.SetBatchedCapture([]int{s.h.Arch.NumLayers - 1}); err != nil {
		return nil, stats, err
	}
	defer func() { _ = s.h.Host.SetBatchedCapture(nil) }()
	s.h.RD.Reset()

	eos := make(map[int]bool, len(s.h.EOSIDs)+len(opt.StopIDs))
	for _, id := range s.h.EOSIDs {
		eos[id] = true
	}
	for _, id := range opt.StopIDs {
		eos[id] = true
	}
	adaptCfg := opt.AdaptiveConfig
	var onCal func(AdaptiveCalibration)
	if !opt.DisableAdaptive && adaptCfg == nil {
		if prior := s.loadCalibration(len(prompt)); prior != nil {
			adaptCfg = &AdaptivePolicyConfig{Initial: prior}
		}
		onCal = s.storeCalibration
	}
	env := MTPSpecEnv{
		Host: s.h.Host, RD: s.h.RD, Fold: s.h.Fold, HiddenDim: s.h.Arch.HiddenDim, MaxTokens: opt.MaxTokens,
		EOS: eos, Embed: s.h.Embed, FinalNorm: s.h.FinalNorm, SeedAnchor: s.h.SeedAnchor,
		CanFastGreedy: s.h.CanFastGreedy, FastGreedy: s.h.FastGreedy, CtxCap: s.h.CtxCap,
		OnRound: opt.OnRound, Emit: opt.Emit,
		DisableAdaptive: opt.DisableAdaptive, AdaptiveConfig: adaptCfg, OnCalibration: onCal,
	}
	out, stats, pos, completed, err := RunMTPSpec(ctx, env, prompt)
	if err != nil || !completed {
		return out, stats, err
	}
	if s.h.Fold != nil {
		if err := s.h.Fold.FlushFold(); err != nil {
			return out, stats, err
		}
	}
	_ = s.h.Host.SetBatchedCapture(nil)
	if s.h.Commit != nil {
		keep := FinishMTPSpecTrailing(env, prompt, out, pos)
		s.h.Commit(prompt, out, keep)
	}
	return out, stats, nil
}

// MTPSpecEnv carries the narrow host operations RunMTPSpec needs to drive a k=1 (M=2)
// GPU-resident MTP speculative decode loop.
type MTPSpecEnv struct {
	Host            resident.DrafterHost
	RD              resident.MTPDrafter
	Fold            resident.RuntimeSubsystem // nil when the target has no recurrent state
	HiddenDim       int
	MaxTokens       int
	EOS             map[int]bool
	Embed           func(id int) []float32
	FinalNorm       func(h []float32) // applies the target's final norm in place
	SeedAnchor      func(embs [][]float32, pos int) (int, error)
	CanFastGreedy   bool
	FastGreedy      func(emb []float32, pos int) (int, error)
	CtxCap          func() int
	OnRound         func(accepted int)
	Emit            func([]int) bool
	DisableAdaptive bool
	AdaptiveConfig  *AdaptivePolicyConfig
	OnCalibration   func(AdaptiveCalibration)
}

type mtpLoopState struct {
	env         MTPSpecEnv
	ctxCap      int
	out         []int
	stats       MTPSpecStats
	plainTokens int
	pos         int
	curTok      int
	draft       int
	plainOnly   bool
	policy      *AdaptivePolicy
	deferred    *DeferredSync
	vin         [2][]float32
	stepE       [2][]float32
	stepH       [2][]float32
}

func (s *mtpLoopState) finishStats() MTPSpecStats {
	st := s.stats
	st.MTPRounds = st.Rounds
	st.PlainTokens = s.plainTokens
	if s.policy != nil {
		ps := s.policy.Stats()
		st.SwitchesToPlain = ps.SwitchesToPlain
		st.SwitchesToMTP = ps.SwitchesToMTP
		st.Reprobes = ps.Reprobes
		st.CalibratedL1TPS = ps.CalibratedL1TPS
		st.LastMTPTPS = ps.LastMTPTPS
	}
	return st
}

func (s *mtpLoopState) normRow(src []float32) []float32 {
	h := slices.Clone(src)
	if s.env.FinalNorm != nil {
		s.env.FinalNorm(h)
	}
	return h
}

func (s *mtpLoopState) canVerify2() bool {
	if s.plainOnly {
		return false
	}
	if s.env.MaxTokens > 0 && s.env.MaxTokens-len(s.out) < 2 {
		return false
	}
	return s.ctxCap <= 0 || s.pos+2 <= s.ctxCap
}

func (s *mtpLoopState) atLimit() bool {
	return (s.env.MaxTokens > 0 && len(s.out) >= s.env.MaxTokens) || (s.ctxCap > 0 && s.pos >= s.ctxCap)
}

func (s *mtpLoopState) forwardSingle() (int, error) {
	if s.env.CanFastGreedy {
		return s.env.FastGreedy(s.env.Embed(s.curTok), s.pos)
	}
	ids, err := s.env.Host.PrefillLastNArgmax([][]float32{s.env.Embed(s.curTok)}, s.pos)
	if err != nil {
		return 0, err
	}
	return ids[0], nil
}

func (s *mtpLoopState) singleStep() (cont, completed bool, err error) {
	if s.env.Fold != nil {
		if err := s.env.Fold.FlushFold(); err != nil {
			return false, false, err
		}
	}
	next, err := s.forwardSingle()
	if err != nil {
		return false, false, err
	}
	s.pos++
	if s.env.EOS[next] {
		return false, true, nil
	}
	s.plainTokens++
	s.out = append(s.out, next)
	if s.env.Emit != nil && !s.env.Emit([]int{next}) {
		return false, false, nil
	}
	s.curTok = next
	return true, true, nil
}

func (s *mtpLoopState) runPlainAdaptiveStep(ctx context.Context) (cont, completed bool, err error) {
	if s.env.Fold != nil {
		if err := s.env.Fold.FlushFold(); err != nil {
			return false, false, err
		}
	}
	t0 := s.policy.Now()
	next, err := s.forwardSingle()
	if err != nil {
		return false, false, err
	}
	stepSecs := s.policy.Now().Sub(t0).Seconds()
	s.pos++
	s.deferred.MarkMTPOverflow()
	if s.env.EOS[next] {
		return false, true, nil
	}
	s.plainTokens++
	s.out = append(s.out, next)
	if s.env.Emit != nil && !s.env.Emit([]int{next}) {
		return false, false, nil
	}
	s.curTok = next
	switched := s.policy.ObservePlain([]int{next}, stepSecs)
	if s.atLimit() {
		return false, true, nil
	}
	if switched && s.policy.Mode() == SpecModeMTP && s.canVerify2() {
		if err := ctx.Err(); err != nil {
			return false, false, err
		}
		return s.reenterMTP()
	}
	return true, true, nil
}

// reenterMTP advances one target token with batched hidden capture so the MTP head can resume
// from a fresh transition row (via DeferredSync catch-up or Reset when plain steps skipped capture).
func (s *mtpLoopState) reenterMTP() (cont, completed bool, err error) {
	if s.env.Fold != nil {
		if err := s.env.Fold.FlushFold(); err != nil {
			return false, false, err
		}
	}
	ids, err := s.env.Host.PrefillLastNArgmax([][]float32{s.env.Embed(s.curTok)}, s.pos)
	if err != nil {
		return false, false, err
	}
	next := ids[0]
	s.pos++
	if s.env.EOS[next] {
		return false, true, nil
	}
	s.plainTokens++
	s.out = append(s.out, next)
	if s.env.Emit != nil && !s.env.Emit([]int{next}) {
		return false, false, nil
	}
	s.curTok = next
	if s.atLimit() {
		return false, true, nil
	}
	if !s.canVerify2() {
		return true, true, nil
	}
	vcap := s.env.Host.BatchedCapture()
	hidden := s.env.HiddenDim
	if len(vcap) == 0 || len(vcap[0]) < hidden {
		return false, false, ErrUnsupported
	}
	hid := s.normRow(vcap[0][:hidden])
	if !s.deferred.MTPOverflowed() && s.deferred.MTPLen() > 0 {
		if s.deferred.EnqueueMTP(s.curTok, hid) {
			draft, _, _, err := s.deferred.FlushMTP(s.env.RD, s.env.Embed)
			if errors.Is(err, resident.ErrMTPSpanLimit) {
				s.plainOnly = true
				return true, true, nil
			}
			if err != nil {
				return false, false, err
			}
			s.draft = draft
			return true, true, nil
		}
	}
	s.deferred.ResetMTP()
	s.env.RD.Reset()
	s.stepE[0] = s.env.Embed(s.curTok)
	s.stepH[0] = hid
	draft, err := s.env.RD.StepArgmax(s.stepE[:1], s.stepH[:1], 0)
	if errors.Is(err, resident.ErrMTPSpanLimit) {
		s.plainOnly = true
		return true, true, nil
	}
	if err != nil {
		return false, false, err
	}
	s.draft = draft
	return true, true, nil
}

func (s *mtpLoopState) finishPlain(ctx context.Context) (completed bool, err error) {
	for !s.atLimit() {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		cont, ok, err := s.singleStep()
		if err != nil || !ok {
			return false, err
		}
		if !cont {
			return true, nil
		}
	}
	return true, nil
}

func (s *mtpLoopState) seedMTP(prompt []int, embs [][]float32) error {
	capt := s.env.Host.BatchedCapture()
	hidden := s.env.HiddenDim
	if len(capt) == 0 || len(capt[0]) < len(prompt)*hidden {
		return ErrUnsupported
	}
	seedCap := capt[0]
	mtpEmbs := make([][]float32, len(prompt))
	mtpHids := make([][]float32, len(prompt))
	for i := range len(prompt) - 1 {
		mtpEmbs[i] = embs[i+1]
		mtpHids[i] = s.normRow(seedCap[i*hidden : (i+1)*hidden])
	}
	mtpEmbs[len(prompt)-1] = s.env.Embed(s.curTok)
	mtpHids[len(prompt)-1] = s.normRow(seedCap[(len(prompt)-1)*hidden : len(prompt)*hidden])
	draft, err := s.env.RD.StepArgmax(mtpEmbs, mtpHids, 0)
	if errors.Is(err, resident.ErrMTPSpanLimit) {
		s.plainOnly = true
		return nil
	}
	s.draft = draft
	return err
}

func (s *mtpLoopState) fold(n int) error {
	if s.env.Fold == nil {
		return nil
	}
	return s.env.Fold.FoldVerified(n)
}

func (s *mtpLoopState) runRound() (cont, completed bool, err error) {
	var t0 time.Time
	if s.policy != nil {
		t0 = s.policy.Now()
	}
	s.vin[0] = s.env.Embed(s.curTok)
	s.vin[1] = s.env.Embed(s.draft)
	var tgt []int
	if s.env.Fold != nil {
		tgt, err = s.env.Fold.VerifyLastNArgmax(s.vin[:], s.pos)
	} else {
		tgt, err = s.env.Host.PrefillLastNArgmax(s.vin[:], s.pos)
	}
	if err != nil {
		return false, false, err
	}
	vcap := s.env.Host.BatchedCapture()
	hidden := s.env.HiddenDim
	if len(vcap) == 0 || len(vcap[0]) < 2*hidden {
		return false, false, ErrUnsupported
	}
	rowsCap := vcap[0]
	s.stats.Rounds++
	s.stats.Drafted++

	if tgt[0] != s.draft {
		return s.finishReject(tgt[0], rowsCap[:hidden], t0)
	}
	return s.finishAccept(tgt[1], rowsCap[:hidden], rowsCap[hidden:2*hidden], t0)
}

func (s *mtpLoopState) finishReject(next int, r0 []float32, t0 time.Time) (cont, completed bool, err error) {
	if err := s.fold(1); err != nil {
		return false, false, err
	}
	if s.env.OnRound != nil {
		s.env.OnRound(0)
	}
	s.pos++
	if s.env.EOS[next] {
		return false, true, nil
	}
	s.out = append(s.out, next)
	if s.env.Emit != nil && !s.env.Emit([]int{next}) {
		return false, false, nil
	}
	s.curTok = next
	if s.atLimit() {
		return false, true, nil
	}
	if !s.canVerify2() {
		return true, true, nil
	}
	s.stepE[0] = s.env.Embed(s.curTok)
	s.stepH[0] = s.normRow(r0)
	draft, err := s.env.RD.StepArgmax(s.stepE[:1], s.stepH[:1], s.env.RD.Pos())
	if errors.Is(err, resident.ErrMTPSpanLimit) {
		s.plainOnly = true
		return true, true, nil
	}
	if err != nil {
		return false, false, err
	}
	s.draft = draft
	if s.policy != nil {
		s.policy.ObserveMTP([]int{next}, s.policy.Now().Sub(t0).Seconds())
	}
	return true, true, nil
}

func (s *mtpLoopState) finishAccept(bonus int, r0, r1 []float32, t0 time.Time) (cont, completed bool, err error) {
	s.stats.Accepted++
	if s.env.EOS[s.draft] {
		if err := s.fold(1); err != nil {
			return false, false, err
		}
		if s.env.OnRound != nil {
			s.env.OnRound(1)
		}
		s.pos++
		return false, true, nil
	}
	if err := s.fold(2); err != nil {
		return false, false, err
	}
	if s.env.OnRound != nil {
		s.env.OnRound(1)
	}
	s.pos += 2
	if s.env.EOS[bonus] {
		s.out = append(s.out, s.draft)
		if s.env.Emit != nil && !s.env.Emit([]int{s.draft}) {
			return false, false, nil
		}
		return false, true, nil
	}
	acceptedTok := s.draft
	s.out = append(s.out, acceptedTok, bonus)
	if s.env.Emit != nil && !s.env.Emit([]int{acceptedTok, bonus}) {
		return false, false, nil
	}
	s.curTok = bonus
	if s.atLimit() {
		return false, true, nil
	}
	if !s.canVerify2() {
		return true, true, nil
	}
	s.stepE[0] = s.env.Embed(acceptedTok)
	s.stepE[1] = s.env.Embed(bonus)
	s.stepH[0] = s.normRow(r0)
	s.stepH[1] = s.normRow(r1)
	draft, err := s.env.RD.StepArgmax(s.stepE[:2], s.stepH[:2], s.env.RD.Pos())
	if errors.Is(err, resident.ErrMTPSpanLimit) {
		s.plainOnly = true
		return true, true, nil
	}
	if err != nil {
		return false, false, err
	}
	s.draft = draft
	if s.policy != nil {
		s.policy.ObserveMTP([]int{acceptedTok, bonus}, s.policy.Now().Sub(t0).Seconds())
	}
	return true, true, nil
}

// RunMTPSpec executes lossless greedy k=1 (M=2) batched-verify MTP speculative decoding.
// The caller must have claimed the resident, entered exact attention, armed batched capture
// on the last decoder layer, and reset the MTP drafter before calling.
// completed is true only when the generation finished normally (not cancelled, errored,
// stopped by Emit returning false, or immediate seed EOS).
func RunMTPSpec(ctx context.Context, env MTPSpecEnv, prompt []int) (out []int, stats MTPSpecStats, pos int, completed bool, err error) {
	embs := make([][]float32, len(prompt))
	for i, id := range prompt {
		embs[i] = env.Embed(id)
	}
	curTok, err := env.SeedAnchor(embs, 0)
	if err != nil {
		return nil, stats, 0, false, err
	}
	ctxCap := 0
	if env.CtxCap != nil {
		ctxCap = env.CtxCap()
	}
	s := mtpLoopState{env: env, ctxCap: ctxCap, pos: len(prompt), curTok: curTok}
	if !env.DisableAdaptive {
		var cfg AdaptivePolicyConfig
		if env.AdaptiveConfig != nil {
			cfg = *env.AdaptiveConfig
		}
		cfg.HasDFlash = false
		cfg.HasMTP = true
		if cfg.PromptLen == 0 {
			cfg.PromptLen = len(prompt)
		}
		s.policy = NewAdaptivePolicy(cfg)
		tail := prompt
		if len(tail) > 64 {
			tail = tail[len(tail)-64:]
		}
		s.policy.SeedPromptContext(tail, curTok)
		s.deferred = NewDeferredSync(0, 0)
	}
	if env.EOS[curTok] {
		return s.out, s.finishStats(), s.pos, false, nil
	}
	s.out = append(s.out, curTok)
	if env.Emit != nil && !env.Emit([]int{curTok}) {
		return s.out, s.finishStats(), s.pos, false, nil
	}
	if s.atLimit() {
		return s.out, s.finishStats(), s.pos, true, nil
	}
	if !s.canVerify2() {
		ok, err := s.finishPlain(ctx)
		return s.out, s.finishStats(), s.pos, ok, err
	}
	if s.policy != nil && s.policy.Mode() == SpecModePlain {
		s.deferred.MarkMTPOverflow()
	} else if err := s.seedMTP(prompt, embs); err != nil {
		return s.out, s.finishStats(), s.pos, false, err
	}
	for !s.atLimit() {
		if err := ctx.Err(); err != nil {
			return s.out, s.finishStats(), s.pos, false, err
		}
		if !s.canVerify2() {
			ok, err := s.finishPlain(ctx)
			if ok && err == nil && s.policy != nil && env.OnCalibration != nil {
				env.OnCalibration(s.policy.Calibration())
			}
			return s.out, s.finishStats(), s.pos, ok, err
		}
		var cont, ok bool
		if s.policy != nil && s.policy.Mode() == SpecModePlain {
			cont, ok, err = s.runPlainAdaptiveStep(ctx)
		} else {
			cont, ok, err = s.runRound()
		}
		if err != nil || !ok {
			return s.out, s.finishStats(), s.pos, false, err
		}
		if !cont {
			break
		}
	}
	if s.policy != nil && env.OnCalibration != nil {
		env.OnCalibration(s.policy.Calibration())
	}
	return s.out, s.finishStats(), s.pos, true, nil
}

// FinishMTPSpecTrailing forwards the single trailing emitted token if room permits, returning
// how many tokens of out are committed in the target resident's KV and recurrent state.
func FinishMTPSpecTrailing(env MTPSpecEnv, prompt, out []int, pos int) int {
	keep := len(out)
	if len(prompt)+len(out) <= pos {
		return keep
	}
	keep = max(0, pos-len(prompt))
	ctxCap := 0
	if env.CtxCap != nil {
		ctxCap = env.CtxCap()
	}
	if len(prompt)+len(out) == pos+1 && (ctxCap <= 0 || pos < ctxCap) {
		emb := env.Embed(out[len(out)-1])
		var e error
		if env.CanFastGreedy {
			_, e = env.FastGreedy(emb, pos)
		} else {
			_, e = env.Host.PrefillLastNArgmax([][]float32{emb}, pos)
		}
		if e == nil {
			keep = len(out)
		}
	}
	return keep
}
