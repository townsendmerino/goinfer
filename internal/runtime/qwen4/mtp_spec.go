package qwen4

import (
	"context"
	"fmt"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// MTPTarget is the narrow host interface RunSpecLoop needs from a Qwen4-MoE trunk model.
type MTPTarget interface {
	ForwardToken(id int) (logits, hyper []float32, err error)
	EmbedRow(id int, dst []float32)
	LMHead(mixed []float32) []float32
	Snapshot() *StateSnapshot
	Restore(*StateSnapshot)
}

// MTPSpecStats reports per-generation speculative decoding counters for RunSpecLoop.
type MTPSpecStats struct {
	Rounds   int
	Drafted  int
	Accepted int
}

func argmaxF32(logits []float32) int {
	best, bestV := 0, logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestV {
			best, bestV = i, logits[i]
		}
	}
	return best
}

// RunSpecLoop runs lossless greedy speculative decoding over target using Qwen4-MoE's MTP block.
// Every emitted token is verified against target.ForwardToken, rolling back target's recurrent
// GDN/PLE and QSA KV state on any rejected draft so the emitted sequence is bit-identical to
// plain greedy decoding.
func RunSpecLoop(
	ctx context.Context,
	target MTPTarget,
	a *darch.Architecture,
	mtp *archparts.Qwen4MTPWeights,
	prompt []int,
	maxTokens, K int,
	isStop func(int) bool,
	emit func(int) bool,
) (MTPSpecStats, error) {
	var stats MTPSpecStats
	if a == nil || a.Qwen4 == nil {
		return stats, fmt.Errorf("qwen4.RunSpecLoop: not a Qwen4-MoE architecture")
	}
	if mtp == nil {
		return stats, fmt.Errorf("qwen4.RunSpecLoop: nil MTP weights")
	}
	if len(prompt) == 0 {
		return stats, fmt.Errorf("qwen4.RunSpecLoop: empty prompt")
	}
	if maxTokens <= 0 {
		return stats, nil
	}
	if K < 1 {
		K = 1
	}

	ms := NewMTPState(a)
	embBuf := make([]float32, a.HiddenDim)

	// 1. Prefill prompt through trunk and align MTP KV cache on positions 0..len(prompt)-2.
	var logits, prevHyper []float32
	for i, id := range prompt {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		var err error
		var curHyper []float32
		if logits, curHyper, err = target.ForwardToken(id); err != nil {
			return stats, err
		}
		if i > 0 {
			target.EmbedRow(id, embBuf)
			RunMTPStep(embBuf, prevHyper, i-1, a, mtp, ms)
		}
		prevHyper = curHyper
	}

	curTok := argmaxF32(logits)
	if isStop(curTok) {
		return stats, nil
	}
	if !emit(curTok) {
		return stats, ctx.Err()
	}
	emitted := 1
	curHyper := prevHyper
	drafts := make([]int, K)
	acceptedHypers := make([][]float32, K+1)
	acceptedSnaps := make([]*StateSnapshot, K+1)

	// 2. Speculative decode rounds.
	for emitted < maxTokens {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		kStep := min(K, maxTokens-emitted)
		mtpBasePos := ms.Pos
		mtpSnap := ms.Snapshot()

		dTok := curTok
		dHyper := curHyper
		for j := range kStep {
			target.EmbedRow(dTok, embBuf)
			mixed, nextH := RunMTPStep(embBuf, dHyper, mtpBasePos+j, a, mtp, ms)
			dTok = argmaxF32(target.LMHead(mixed))
			drafts[j] = dTok
			dHyper = nextH
		}
		stats.Rounds++
		stats.Drafted += kStep

		trunkLogits, h0, err := target.ForwardToken(curTok)
		if err != nil {
			return stats, err
		}
		acceptedHypers[0] = h0
		acceptedSnaps[0] = target.Snapshot()
		targetTok := argmaxF32(trunkLogits)

		accepted := 0
		stopped := false
		for j := range kStep {
			if targetTok != drafts[j] {
				break
			}
			accepted++
			if isStop(targetTok) {
				stopped = true
				break
			}
			if !emit(targetTok) {
				return stats, ctx.Err()
			}
			emitted++
			if emitted >= maxTokens {
				stopped = true
				break
			}
			var hj []float32
			trunkLogits, hj, err = target.ForwardToken(targetTok)
			if err != nil {
				return stats, err
			}
			acceptedHypers[accepted] = hj
			acceptedSnaps[accepted] = target.Snapshot()
			targetTok = argmaxF32(trunkLogits)
		}
		stats.Accepted += accepted
		if stopped {
			return stats, nil
		}

		if isStop(targetTok) {
			return stats, nil
		}
		if !emit(targetTok) {
			return stats, ctx.Err()
		}
		emitted++

		target.Restore(acceptedSnaps[accepted])
		ms.Restore(mtpSnap)
		target.EmbedRow(curTok, embBuf)
		RunMTPStep(embBuf, curHyper, mtpBasePos, a, mtp, ms)
		for j := range accepted {
			target.EmbedRow(drafts[j], embBuf)
			RunMTPStep(embBuf, acceptedHypers[j], mtpBasePos+1+j, a, mtp, ms)
		}

		curTok = targetTok
		curHyper = acceptedHypers[accepted]
	}
	return stats, nil
}
