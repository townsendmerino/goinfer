package decoder

import (
	"context"
	"fmt"
	"slices"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/decoder/interp"
)

// ForwardTrace runs one token forward through the CPU walker and returns next-token
// logits alongside the read-only intermediates requested by spec. Output logits and
// KV cache updates are bit-identical to a standard single-token forward.
func (m *Model) ForwardTrace(id int, cache *KVCache, spec interp.TraceSpec) ([]float32, interp.StepTrace, error) {
	_, done, err := m.enterCall(context.Background())
	if err != nil {
		return nil, interp.StepTrace{}, err
	}
	defer done()
	e := m.cpuEngine()
	lg, tr, ferr := e.ForwardTrace(id, m.cpuCache(cache), spec)
	return lg, tr, m.closeErr(context.Background(), ferr)
}

// ReplayCounterfactual forks an isolated deep copy of donor (including Gated DeltaNet
// recurrent state when present) and runs token id under ablate and spec without mutating
// donor. Architectures or cache states that copyStateFrom cannot clone return an error
// wrapping interp.ErrCounterfactualUnsupported.
func (m *Model) ReplayCounterfactual(id int, donor *KVCache, ablate interp.AblationSpec, spec interp.TraceSpec) ([]float32, interp.StepTrace, error) {
	_, done, err := m.enterCall(context.Background())
	if err != nil {
		return nil, interp.StepTrace{}, err
	}
	defer done()
	out, tr, ferr := replayCounterfactual(m, id, donor, ablate, spec)
	return out, tr, m.closeErr(context.Background(), ferr)
}

func replayCounterfactual(m *Model, id int, donor *KVCache, ablate interp.AblationSpec, spec interp.TraceSpec) ([]float32, interp.StepTrace, error) {
	if donor == nil {
		return nil, interp.StepTrace{}, fmt.Errorf("decoder.ReplayCounterfactual: nil donor cache")
	}
	fork := m.NewCache(max(donor.Pos()+2, 8))
	if err := fork.copyStateFrom(donor); err != nil {
		return nil, interp.StepTrace{}, fmt.Errorf("decoder.ReplayCounterfactual: %w: %v", interp.ErrCounterfactualUnsupported, err)
	}
	fork.lora = donor.lora
	e := m.cpuEngine()
	lg, tr, _, err := e.ForwardAblate(id, m.cpuCache(fork), ablate, spec)
	if err != nil {
		return nil, interp.StepTrace{}, err
	}
	return slices.Clone(lg), tr, nil
}

// AttributeStep runs one token forward while decomposing the pre-softcap logit contrast
// logit[winner] - logit[runnerUp] into exact first-order linear contributions across
// embedding and every layer's sublayers (plus optional per-head scores and Logit Lens).
func (m *Model) AttributeStep(id int, cache *KVCache, winner, runnerUp int, opts interp.AttributeOptions) ([]float32, interp.AttributionResult, interp.StepTrace, error) {
	_, done, err := m.enterCall(context.Background())
	if err != nil {
		return nil, interp.AttributionResult{}, interp.StepTrace{}, err
	}
	defer done()
	e := m.cpuEngine()
	lg, attr, tr, ferr := e.AttributeStep(id, m.cpuCache(cache), winner, runnerUp, opts)
	return lg, attr, tr, m.closeErr(context.Background(), ferr)
}

// PromptLayerCapture runs prompt through the model and returns the pre-final-norm
// residual at the last prompt position after each 0-based layer in layers (each a
// caller-owned [HiddenDim] slice). When a GPU resident supporting SetBatchedCapture
// is idle and accepts the prompt, capture executes on-device; else on the CPU walker.
func (m *Model) PromptLayerCapture(ctx context.Context, prompt []int, layers []int) ([][]float32, error) {
	parent := ctx
	ctx, done, err := m.enterCall(ctx)
	if err != nil {
		return nil, err
	}
	defer done()
	out, ferr := promptLayerCapture(ctx, m, prompt, layers)
	return out, m.closeErr(parent, ferr)
}

// PromptLogitLens projects the post-layer residuals at the end of prompt (via GPU
// SetBatchedCapture when available, else CPU) through the model's final norm, LM head
// rows for candidates, logit scale, and final softcap.
func (m *Model) PromptLogitLens(ctx context.Context, prompt []int, layers []int, candidates []int, winner, runnerUp int) ([]interp.LayerLensPoint, error) {
	parent := ctx
	ctx, done, err := m.enterCall(ctx)
	if err != nil {
		return nil, err
	}
	defer done()
	if len(candidates) == 0 {
		return nil, m.closeErr(parent, fmt.Errorf("decoder.PromptLogitLens: empty candidates"))
	}
	captured, ferr := promptLayerCapture(ctx, m, prompt, layers)
	if ferr != nil {
		return nil, m.closeErr(parent, ferr)
	}
	e := m.cpuEngine()
	pts, ferr := e.ProjectLensRows(layers, captured, candidates, winner, runnerUp)
	return pts, m.closeErr(parent, ferr)
}

// AttnLayerCounts reports how many softmax attention layers m has alongside its total
// transformer layer count (for example, 10 and 40 on a 3:1 Gated DeltaNet hybrid).
func AttnLayerCounts(m *Model) (fullAttn, total int) {
	if m == nil {
		return 0, 0
	}
	e := m.cpuEngine()
	return e.AttnLayerCounts()
}

// PromptSalienceAndResiduals computes head- and layer-averaged causal attention salience
// alpha[0..len(prompt)-1] across up to maxAttnLayers full-attention layers, plus optional
// final-token residuals at resLayers, in one GPU SetBatchedCapture pass (or CPU fallback).
func PromptSalienceAndResiduals(ctx context.Context, m *Model, prompt []int, maxAttnLayers int, resLayers []int) (salience []float32, residuals [][]float32, attnSampled, attnTotal int, err error) {
	parent := ctx
	ctx, done, err := m.enterCall(ctx)
	if err != nil {
		return nil, nil, 0, 0, err
	}
	defer done()
	if len(prompt) == 0 {
		return nil, nil, 0, 0, m.closeErr(parent, fmt.Errorf("decoder.PromptSalienceAndResiduals: empty prompt"))
	}
	if err := m.checkHiddenIDs("decoder.PromptSalienceAndResiduals", prompt); err != nil {
		return nil, nil, 0, 0, m.closeErr(parent, err)
	}
	e := m.cpuEngine()
	chosen, taps, tot := e.PlanSalienceTaps(maxAttnLayers, resLayers)
	rows, ok, ferr := promptCaptureRowsResident(ctx, m, prompt, taps, false)
	if ferr != nil {
		return nil, nil, 0, 0, m.closeErr(parent, ferr)
	}
	if !ok && len(taps) > 0 {
		sal, res, samp, ferr := e.ComputeSalienceAndResiduals(ctx, prompt, m.cpuCache(m.NewCache(len(prompt))), chosen, taps, resLayers, rows, false)
		return sal, res, samp, tot, m.closeErr(parent, ferr)
	}
	sal, res, samp, ferr := e.ComputeSalienceAndResiduals(ctx, prompt, nil, chosen, taps, resLayers, rows, ok)
	return sal, res, samp, tot, m.closeErr(parent, ferr)
}

func promptLayerCapture(ctx context.Context, m *Model, prompt []int, layers []int) ([][]float32, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("decoder.PromptLayerCapture: empty prompt")
	}
	if err := m.checkHiddenIDs("decoder.PromptLayerCapture", prompt); err != nil {
		return nil, err
	}
	nL := m.w.Arch.NumLayers
	for _, l := range layers {
		if l < 0 || l >= nL {
			return nil, fmt.Errorf("decoder.PromptLayerCapture: layer %d out of range [0,%d)", l, nL)
		}
	}
	if len(layers) == 0 {
		return nil, nil
	}
	uniq := slices.Clone(layers)
	slices.Sort(uniq)
	uniq = slices.Compact(uniq)
	if rows, ok, err := promptCaptureRowsResident(ctx, m, prompt, uniq, true); err != nil {
		return nil, err
	} else if ok {
		return remapCapturedLayers(layers, uniq, rows), nil
	}
	cache := m.NewCache(len(prompt))
	for _, id := range prompt[:len(prompt)-1] {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if _, err := m.runLayers(id, cache); err != nil {
			return nil, err
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	e := m.cpuEngine()
	_, hidden, err := e.ForwardCapture(prompt[len(prompt)-1], m.cpuCache(cache), uniq)
	if err != nil {
		return nil, err
	}
	return remapCapturedLayers(layers, uniq, hidden), nil
}

func promptCaptureRowsResident(ctx context.Context, m *Model, prompt []int, sortedUniqueTaps []int, lastOnly bool) ([][]float32, bool, error) {
	if len(sortedUniqueTaps) == 0 || m.resident == nil {
		return nil, false, nil
	}
	rt := m.resRuntime()
	canSeed := canStep(m.resident, stepBatch{Pass: passRows, Emb: stepProbe, Out: outArgmax})
	if !canSeed && !rt.LastNArgmaxAvailable() {
		return nil, false, nil
	}
	if cap := m.ResidentContextCap(); cap > 0 && len(prompt) > cap {
		return nil, false, nil
	}
	if !m.tryClaimResident() {
		return nil, false, nil
	}
	defer atomic.StoreInt32(&m.resBusy, 0)
	if err := rt.SetBatchedCapture(sortedUniqueTaps); err != nil {
		return nil, false, nil
	}
	defer func() { _ = rt.SetBatchedCapture(nil) }()
	m.resHost().ForgetScratch()
	defer m.resHost().ForgetScratch()
	embs := make([][]float32, len(prompt))
	for i, id := range prompt {
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		embs[i] = m.embedResident(id)
	}
	if canSeed {
		if _, err := m.step(stepBatch{Pass: passRows, Ctx: ctx, Emb: embs, Pos: 0, Out: outArgmax}); err != nil {
			return nil, false, ctx.Err()
		}
	} else if _, err := rt.PrefillLastNArgmax(embs, 0); err != nil {
		return nil, false, ctx.Err()
	}
	capt := rt.BatchedCapture()
	hidden := m.w.Arch.HiddenDim
	wantLen := len(prompt) * hidden
	if len(capt) != len(sortedUniqueTaps) {
		return nil, false, nil
	}
	out := make([][]float32, len(sortedUniqueTaps))
	lastOff := (len(prompt) - 1) * hidden
	for i, buf := range capt {
		if len(buf) < wantLen {
			return nil, false, nil
		}
		if lastOnly {
			out[i] = slices.Clone(buf[lastOff : lastOff+hidden])
		} else {
			out[i] = slices.Clone(buf[:wantLen])
		}
	}
	return out, true, nil
}

func remapCapturedLayers(requested, uniq []int, rows [][]float32) [][]float32 {
	out := make([][]float32, len(requested))
	for i, l := range requested {
		idx, _ := slices.BinarySearch(uniq, l)
		out[i] = slices.Clone(rows[idx])
	}
	return out
}
