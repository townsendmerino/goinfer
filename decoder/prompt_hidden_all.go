package decoder

import (
	"context"
	"fmt"
	"slices"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
)

// PromptHiddenAll returns the post-final-norm hidden state at every position of prompt (K rows of HiddenDim).
// A resident backend supporting ResidualAllAvailable answers first with host f32 final norm, falling back to CPU on decline.
// Returned rows are caller-owned; ctx is checked per layer or token.
func (m *Model) PromptHiddenAll(ctx context.Context, prompt []int) ([][]float32, error) {
	parent := ctx
	ctx, done, err := m.enterCall(ctx)
	if err != nil {
		return nil, err
	}
	defer done()
	out, err := m.promptHiddenAll(ctx, prompt)
	return out, m.closeErr(parent, err)
}

// promptHiddenAll is PromptHiddenAll without the lifecycle guard (lifecycle.go).
func (m *Model) promptHiddenAll(ctx context.Context, prompt []int) ([][]float32, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("decoder.PromptHiddenAll: empty prompt")
	}
	if err := m.checkHiddenIDs("decoder.PromptHiddenAll", prompt); err != nil {
		return nil, err
	}
	a := m.w.Arch
	if canStep(m.resident, stepBatch{Pass: passRows, Emb: stepProbe, Out: outEveryResidual}) && m.tryClaimResident() {
		rows, err := m.residualAllResident(ctx, prompt)
		atomic.StoreInt32(&m.resBusy, 0)
		if err == nil {
			return rows, nil
		}
		if ctx.Err() != nil {
			return nil, err
		}
	}
	if m.canBatchN(len(prompt)) {
		cache := m.NewCache(len(prompt))
		e := m.cpuEngine()
		hN, err := e.RunLayersFromEmbedN(ctx, e.EmbedN(prompt), m.cpuCache(cache), false) // never fast: exact HF parity is the point
		if err != nil {
			return nil, err
		}
		return splitRows(hN, len(prompt), a.HiddenDim), nil
	}
	cache := m.NewCache(len(prompt))
	if m.qwen35BatchN(len(prompt), cache) {
		hN, err := m.runLayersQwen35N(ctx, m.embedN(prompt), cache)
		if err != nil {
			return nil, err
		}
		return splitRows(hN, len(prompt), a.HiddenDim), nil
	}
	return m.promptHiddenAllSequential(ctx, prompt)
}

// residualAllResident embeds on the host, runs the sequence on the resident, and applies host f32 final norm. Caller holds resident claim.
func (m *Model) residualAllResident(ctx context.Context, ids []int) ([][]float32, error) {
	a := m.w.Arch
	m.resHost().ForgetScratch()
	embs := make([][]float32, len(ids))
	for i, id := range ids {
		embs[i] = m.embedResident(id)
	}
	sr, err := m.step(stepBatch{Pass: passRows, Ctx: ctx, Emb: embs, Out: outEveryResidual})
	rows := sr.Rows
	if err != nil {
		return nil, err
	}
	if len(rows) != len(ids) {
		return nil, fmt.Errorf("decoder: the resident returned %d residual rows for %d tokens", len(rows), len(ids))
	}
	for i, row := range rows {
		if len(row) != a.HiddenDim {
			return nil, fmt.Errorf("decoder: resident residual row %d is %d wide, want %d", i, len(row), a.HiddenDim)
		}
		m.finalNorm(row)
	}
	return rows, nil
}

// promptHiddenAllSequential is PromptHiddenAll's per-token fallback.
func (m *Model) promptHiddenAllSequential(ctx context.Context, prompt []int) ([][]float32, error) {
	a := m.w.Arch
	cache := m.NewCache(len(prompt))
	out := make([][]float32, len(prompt))
	for i, id := range prompt {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		h, err := m.runLayers(id, cache)
		if err != nil {
			return nil, err
		}
		// Copy before normalizing: h aliases the decode scratch and cpuengine.Normalize mutates in place.
		row := slices.Clone(h[:a.HiddenDim])
		m.finalNorm(row)
		out[i] = row
	}
	return out, nil
}

// splitRows cuts a flat [K*hidden] buffer into K cap-limited rows.
func splitRows(flat []float32, k, hidden int) [][]float32 {
	rows := make([][]float32, k)
	for i := range rows {
		rows[i] = flat[i*hidden : (i+1)*hidden : (i+1)*hidden] // cap-limited: an append to one row cannot overwrite the next
	}
	return rows
}

// OutputEmbeddingRow writes the LM head's raw row for token id into dst (or Embed when tied), as loaded.
func (m *Model) OutputEmbeddingRow(id int, dst []float32) error {
	_, done, err := m.enterCall(context.Background())
	if err != nil {
		return err
	}
	defer done()
	return m.closeErr(context.Background(), m.outputEmbeddingRow(id, dst))
}

// outputEmbeddingRow is OutputEmbeddingRow without the lifecycle guard (lifecycle.go).
func (m *Model) outputEmbeddingRow(id int, dst []float32) error {
	a := m.w.Arch
	if id < 0 || id >= a.VocabSize {
		return fmt.Errorf("decoder.OutputEmbeddingRow: token id %d outside the vocabulary [0, %d)", id, a.VocabSize)
	}
	if len(dst) != a.HiddenDim {
		return fmt.Errorf("decoder.OutputEmbeddingRow: dst is %d wide, want %d", len(dst), a.HiddenDim)
	}
	w := &m.w.LMHead
	if a.TiedLMHead || w.Rows() == 0 {
		w = &m.w.Embed
	}
	w.Row(id, dst)
	return nil
}

// HiddenSize is the model's hidden width (the width PromptHiddenAll rows and OutputEmbeddingRow rows have).
func (m *Model) HiddenSize() int { return m.w.Arch.HiddenDim }

// PromptHiddenAllQwenVL returns post-final-norm hidden states for every position of a Qwen-VL multimodal prompt.
func PromptHiddenAllQwenVL(ctx context.Context, m *Model, ids []int, spans []ImageSpan, imageFeats []float32, grids [][3]int, merge, imageToken int) ([][]float32, error) {
	parent := ctx
	ctx, done, err := m.enterCall(ctx)
	if err != nil {
		return nil, err
	}
	defer done()
	if err := m.checkHiddenIDs("decoder.PromptHiddenAllQwenVL", ids); err != nil {
		return nil, m.closeErr(parent, err)
	}
	mropePos, err := vlprep.MRoPEPositions(ids, spans, grids, merge, imageToken)
	if err != nil {
		return nil, m.closeErr(parent, err)
	}
	e := m.cpuEngine()
	flat, err := vlprep.PrefillHiddenAllQwenVL(ctx, &e, qwen35VLPerToken, ids, spans, imageFeats, mropePos, m.cpuCache(m.NewCache(len(ids))))
	if err != nil {
		return nil, m.closeErr(parent, err)
	}
	return splitRows(flat, len(ids), m.w.Arch.HiddenDim), m.closeErr(parent, nil)
}
