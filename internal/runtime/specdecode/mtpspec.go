package specdecode

import (
	"context"
	"slices"

	"github.com/townsendmerino/goinfer/decoder/resident"
)

// MTPSpecStats reports per-generation counters for RunMTPSpec.
type MTPSpecStats struct {
	Rounds   int
	Drafted  int
	Accepted int
}

// MTPSpecEnv carries the narrow host operations RunMTPSpec needs to drive a k=1 (M=2)
// GPU-resident MTP speculative decode loop.
type MTPSpecEnv struct {
	Host          resident.DrafterHost
	RD            resident.MTPDrafter
	Fold          resident.RuntimeSubsystem // nil when the target has no recurrent state
	HiddenDim     int
	MaxTokens     int
	EOS           map[int]bool
	Embed         func(id int) []float32
	FinalNorm     func(h []float32) // applies the target's final norm in place
	SeedAnchor    func(embs [][]float32, pos int) (int, error)
	CanFastGreedy bool
	FastGreedy    func(emb []float32, pos int) (int, error)
	CtxCap        func() int
	OnRound       func(accepted int)
	Emit          func([]int) bool
}

type mtpLoopState struct {
	env    MTPSpecEnv
	ctxCap int
	out    []int
	stats  MTPSpecStats
	pos    int
	curTok int
	draft  int
	vin    [2][]float32
	stepE  [2][]float32
	stepH  [2][]float32
}

func (s *mtpLoopState) normRow(src []float32) []float32 {
	h := slices.Clone(src)
	if s.env.FinalNorm != nil {
		s.env.FinalNorm(h)
	}
	return h
}

func (s *mtpLoopState) canVerify2() bool {
	if s.env.MaxTokens > 0 && s.env.MaxTokens-len(s.out) < 2 {
		return false
	}
	return s.ctxCap <= 0 || s.pos+2 <= s.ctxCap
}

func (s *mtpLoopState) atLimit() bool {
	return (s.env.MaxTokens > 0 && len(s.out) >= s.env.MaxTokens) || (s.ctxCap > 0 && s.pos >= s.ctxCap)
}

func (s *mtpLoopState) singleStep() (emitted bool, err error) {
	if s.env.Fold != nil {
		if err := s.env.Fold.FlushFold(); err != nil {
			return false, err
		}
	}
	var next int
	if s.env.CanFastGreedy {
		next, err = s.env.FastGreedy(s.env.Embed(s.curTok), s.pos)
	} else {
		var ids []int
		ids, err = s.env.Host.PrefillLastNArgmax([][]float32{s.env.Embed(s.curTok)}, s.pos)
		if err == nil {
			next = ids[0]
		}
	}
	if err != nil {
		return false, err
	}
	s.pos++
	if s.env.EOS[next] {
		return true, nil
	}
	s.out = append(s.out, next)
	if s.env.Emit != nil && !s.env.Emit([]int{next}) {
		return false, nil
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
	var err error
	s.draft, err = s.env.RD.StepArgmax(mtpEmbs, mtpHids, 0)
	return err
}

func (s *mtpLoopState) fold(n int) error {
	if s.env.Fold == nil {
		return nil
	}
	return s.env.Fold.FoldVerified(n)
}

// runRound executes one M=2 target verify and schedules the next MTP draft step.
// cont is false when generation stopped normally; completed is false on early consumer stop.
func (s *mtpLoopState) runRound() (cont, completed bool, err error) {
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
		return s.finishReject(tgt[0], rowsCap[:hidden])
	}
	return s.finishAccept(tgt[1], rowsCap[:hidden], rowsCap[hidden:2*hidden])
}

func (s *mtpLoopState) finishReject(next int, r0 []float32) (cont, completed bool, err error) {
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
	s.draft, err = s.env.RD.StepArgmax(s.stepE[:1], s.stepH[:1], s.pos-1)
	if err != nil {
		return false, false, err
	}
	return true, true, nil
}

func (s *mtpLoopState) finishAccept(bonus int, r0, r1 []float32) (cont, completed bool, err error) {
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
	s.draft, err = s.env.RD.StepArgmax(s.stepE[:2], s.stepH[:2], s.pos-2)
	if err != nil {
		return false, false, err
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
	s := mtpLoopState{env: env, ctxCap: env.CtxCap(), pos: len(prompt), curTok: curTok}
	if env.EOS[curTok] {
		return s.out, s.stats, s.pos, false, nil
	}
	s.out = append(s.out, curTok)
	if env.Emit != nil && !env.Emit([]int{curTok}) {
		return s.out, s.stats, s.pos, false, nil
	}
	if s.atLimit() {
		return s.out, s.stats, s.pos, true, nil
	}
	if !s.canVerify2() {
		if err := ctx.Err(); err != nil {
			return s.out, s.stats, s.pos, false, err
		}
		ok, err := s.singleStep()
		return s.out, s.stats, s.pos, ok && err == nil, err
	}
	if err := s.seedMTP(prompt, embs); err != nil {
		return s.out, s.stats, s.pos, false, err
	}
	for !s.atLimit() {
		if err := ctx.Err(); err != nil {
			return s.out, s.stats, s.pos, false, err
		}
		if !s.canVerify2() {
			ok, err := s.singleStep()
			return s.out, s.stats, s.pos, ok && err == nil, err
		}
		cont, ok, err := s.runRound()
		if err != nil || !ok {
			return s.out, s.stats, s.pos, false, err
		}
		if !cont {
			break
		}
	}
	return s.out, s.stats, s.pos, true, nil
}

// FinishMTPSpecTrailing forwards the single trailing emitted token if room permits, returning
// how many tokens of out are committed in the target resident's KV and recurrent state.
func FinishMTPSpecTrailing(env MTPSpecEnv, prompt, out []int, pos int) int {
	keep := len(out)
	if len(prompt)+len(out) <= pos {
		return keep
	}
	keep = max(0, pos-len(prompt))
	ctxCap := env.CtxCap()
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
