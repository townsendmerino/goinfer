package mtp

import (
	"context"
	"fmt"
)

// Target is the narrow host interface RunSpecLoopWith needs from a trunk decoder.
type Target interface {
	// ForwardToken advances the trunk by one token and returns (logits, hidden state).
	ForwardToken(id int) (logits, hidden []float32, err error)
	EmbedRow(id int, dst []float32)
	LMHead(normedHidden []float32) []float32
	Snapshot() any
	Restore(any)
}

// Stepper is the narrow drafter interface shared by built-in MTP heads (Qwen3.5, DeepSeek-V3).
type Stepper interface {
	// Step advances the MTP head at position pos, fusing next-token embedding emb with
	// previous hidden state prevHidden. Returns (normedOut for trunk LMHead, nextHidden
	// for chained drafting).
	Step(emb, prevHidden []float32, pos int) (normedOut, nextHidden []float32)
	Pos() int
	Truncate(pos int)
	Hidden() int
}

// SpecStats reports per-generation speculative decoding counters for RunSpecLoopWith.
type SpecStats struct {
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

// RunSpecLoopWith runs lossless greedy speculative decoding over target using stepper.
// Every emitted token is verified against target.ForwardToken, rolling back target and MTP
// state on any rejected draft so the emitted sequence is bit-identical to plain greedy decoding.
func RunSpecLoopWith(
	ctx context.Context,
	target Target,
	stepper Stepper,
	prompt []int,
	maxTokens, K int,
	isStop func(int) bool,
	emit func(int) bool,
) (SpecStats, error) {
	var stats SpecStats
	if stepper == nil {
		return stats, fmt.Errorf("mtp.RunSpecLoopWith: nil MTP stepper")
	}
	if len(prompt) == 0 {
		return stats, fmt.Errorf("mtp.RunSpecLoopWith: empty prompt")
	}
	if maxTokens <= 0 {
		return stats, nil
	}
	if K < 1 {
		K = 1
	}

	embBuf := make([]float32, stepper.Hidden())

	// 1. Prefill prompt through trunk and align MTP cache on positions 0..len(prompt)-2.
	var logits, prevHid []float32
	for i, id := range prompt {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		var err error
		var curHid []float32
		if logits, curHid, err = target.ForwardToken(id); err != nil {
			return stats, err
		}
		if i > 0 {
			target.EmbedRow(id, embBuf)
			stepper.Step(embBuf, prevHid, i-1)
		}
		prevHid = curHid
	}

	curTok := argmaxF32(logits)
	if isStop(curTok) {
		return stats, nil
	}
	if !emit(curTok) {
		return stats, ctx.Err()
	}
	emitted := 1
	curHid := prevHid
	drafts := make([]int, K)
	acceptedHids := make([][]float32, K+1)
	acceptedSnaps := make([]any, K+1)

	// 2. Speculative decode rounds.
	for emitted < maxTokens {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		kStep := min(K, maxTokens-emitted)
		mtpBasePos := stepper.Pos()

		dTok := curTok
		dHid := curHid
		for j := range kStep {
			target.EmbedRow(dTok, embBuf)
			normed, nextH := stepper.Step(embBuf, dHid, mtpBasePos+j)
			dTok = argmaxF32(target.LMHead(normed))
			drafts[j] = dTok
			dHid = nextH
		}
		stats.Rounds++
		stats.Drafted += kStep

		trunkLogits, h0, err := target.ForwardToken(curTok)
		if err != nil {
			return stats, err
		}
		acceptedHids[0] = h0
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
			acceptedHids[accepted] = hj
			acceptedSnaps[accepted] = target.Snapshot()
			targetTok = argmaxF32(trunkLogits)
		}
		stats.Accepted += accepted
		if stopped {
			break
		}

		// Rewind MTP cache to mtpBasePos and advance cleanly over the accepted tokens.
		stepper.Truncate(mtpBasePos)
		target.Restore(acceptedSnaps[accepted])
		prevH := curHid
		prevT := curTok
		for j := range accepted {
			target.EmbedRow(prevT, embBuf)
			stepper.Step(embBuf, prevH, mtpBasePos+j)
			prevH = acceptedHids[j]
			prevT = drafts[j]
		}
		// Emit the trunk's correction/bonus token and sync MTP on the last verified token.
		if isStop(targetTok) {
			break
		}
		if !emit(targetTok) {
			return stats, ctx.Err()
		}
		emitted++
		target.EmbedRow(prevT, embBuf)
		stepper.Step(embBuf, prevH, mtpBasePos+accepted)
		curTok = targetTok
		curHid = acceptedHids[accepted]
	}
	return stats, nil
}
