//go:build darwin

package metal

import (
	"context"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"

	"github.com/townsendmerino/goinfer/internal/runtime/batchplan"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"

	"github.com/townsendmerino/goinfer/decoder"
	dresident "github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/specdecode"
)

// Batched decode: one decode token for up to batchMaxSeqs sequences in ONE
// command buffer, each sequence on its own resident KV slot at its own position, and every logit bit-identical to
// production's single-token forward on that sequence (TestMC3Step_bitIdentical). Per-row work runs production's own
// kernels, per sequence: norm + int8 quantisation, RoPE, the KV store into that sequence's slot, attention over that slot
// (attention_fa at or above attnFADepthFloor, attention_shallow below it, as a single-token step would plan it), ctx quantisation, SwiGLU +
// quantisation, the final norm. The five matmuls run once for all sequences on the matrix units and must reproduce
// production's arithmetic, so do not reorder their accumulation: the W4A8 projections (mc3_bt, mc3_btd) sum each 32-k
// group exactly in the f32 fragment, accumulate per lane residue in the decode GEMV's lane order and reduce by simd_sum's
// own xor tree 1, 2, 4, 8, 16 (batchSimdSumTreeOK checks that tree at build); the int8 LM head (mc3_lm) sums in int32.
// On the W4F16 lane (canUseF16Lane) nothing is quantized or packed: the projections are gemv_w4f16_qmv_*_rows, each reading the
// weights once for up to kernels.W4F16RowsMax rows.
// The decoder calls this at B >= batchMinSeqs only. Measurements: docs/code-notes/metal.md#batchMaxSeqs.

// batchMaxSeqs is the fragment's token width: every batched matmul computes 8 token columns.
const batchMaxSeqs = 8

// batchMinSeqs is the smallest batch the decoder should send here: the fragment's cost does not shrink with the batch,
// so at B = 1 a step costs more than a production token, and B = 2 is about even but spares the per-token KV-slot
// rebinding two interleaved single-token decodes would pay (docs/code-notes/metal.md#batchMinSeqs).
const batchMinSeqs = 2

// batchState is a resident's batched-step machinery: pipelines, per-row scratch for batchMaxSeqs sequences, and
// per-sequence uniforms. nil when the resident cannot batch (batchIneligible).
type batchState struct {
	pack, packLM, bt, btd, lm Pipeline
	xB, qkvB, guB, logitsB    Buffer // f32 rows
	aqB, cqB, mqB, dqB        Buffer // int8 rows
	aScB, cScB, mScB, dScB    Buffer // one f32 per row
	aT, aTp                   Buffer // half [K][8]
	uM, uQKV, uGU, uV         Buffer
	uMode                     [3]Buffer
	uPos, uNKeys, uQTemp      []Buffer
	uFANSplit                 []Buffer
	pleInB                    []Buffer       // each row's [L·P] per-layer embedding inputs, on a Gemma 4 E-model (OP4m-d5a)
	uGUByI                    map[int]Buffer // 2·ffnI, for each distinct width of a Gemma 4 layer's dense FFN (OP4m-d5b)
	// per-row uniforms and outputs of a device draw (ForwardSample's gumbel dispatches, run on a row of logitsB)
	uGInvT, uGK0, uGK1, uGD0, uGD1 []Buffer
	gOut                           Buffer // [batchMaxSeqs] int32 ids
	amaxPart, amaxTok, uAmaxP      Buffer // each greedy row's argmax partials, its id, and the partial count
	greedyDevRows                  int    // greedy-draw rows a step served from the device argmax (a test reads it)
	noHeadSteps                    int    // steps that ran no head (prefillByStep's pieces before the last; a test reads it)
	// per-row positions and Q temperature scales for mc3_rope2_rows, and per-row attention outputs, so the ctx quantisation
	// runs over every row at once
	posB, qtB, ctxB          Buffer
	nKeysB, rowmapB, tabOffB Buffer // per-row key counts; the rows not on attention_fa (beginStep's order); each row's table, as an entry offset into kvTab
	// per-row split counts, the rows the multi-row flash attention serves, one partial region per row, and the uniforms for
	// that region's length and the step's largest split count
	nSplitB, rowmapFA, faPartB Buffer
	uPartStride, uMaxS         Buffer
	uCount                     []Buffer // uCount[k] holds k (0..batchMaxSeqs): a row count for a dispatch
	noBias                     Buffer
	qkvRows, nHhd, kOff, vOff  int
	// qkv / gate|up run as per-row production GEMVs at B <= rowsQKV / rowsGU, and as the fragment above that (0: always the
	// fragment). Set by calibrateRows at build; tests set them to force either path.
	rowsQKV, rowsGU int
	// The q4k lane's f32 rows (the normed residual, SwiGLU's output) and its row strides as uniforms, by width.
	axB, swB Buffer
	uLd      map[int]Buffer
	// steps / seqs / maxSeqs count completed batched steps, the sequences they served, and the largest batch — read by
	// tests to confirm a concurrent run really batched. Written only inside forwardMulti, which the decoder serialises.
	steps, seqs, maxSeqs int
}

// batchSeq is one sequence of a batched step: its resident KV slot, the position it decodes, and its input embedding.
type batchSeq struct {
	slot, pos int
	emb       []float32
	draw      *dresident.BatchDraw // non-nil: draw this row's next token on-device (ForwardSample's draw)
}

// batchIneligible is why this resident cannot run a batched step ("" if it can): the step covers the plain dense W4A8 decode
// path — the family flags every per-row kernel in forwardMulti assumes — with each layer's KV slots in one f16
// allocation. One slot is enough to prefill a prompt on the step (one sequence's consecutive rows); batched decode and the
// step verify need two, which BatchStepRange, BatchGreedyDraw and VerifyCost check.
func (r *resident) batchIneligible() string { return r.stepInputs().ineligible() }

// stepLayerInfo is what the step's limits and scratch read from one layer.
type stepLayerInfo struct {
	steps   []layerStep
	whole   bool // the step runs it whole, per row, on decode's own layer encoder
	qGate   bool
	hasGeom bool // it has attention geometry
	hd, nKV int
	kEqV    bool
	ffnI    int
}

// batchesAttn reports whether this layer's attention runs on the step's batched attention kernels.
func (l *stepLayerInfo) batchesAttn() bool {
	return len(l.steps) > 0 && l.steps[0] == stepAttention && !l.qGate && !l.whole
}

// stepInputs is everything the step's limits and its scratch read, so a build and a reading before any build take one answer: the
// build's own (resident.stepInputs) and the model's (metalStepInputs), which TestMemGate_metal holds equal on every build. Compiling
// the kernels and the simd_sum check can still turn a step off, and neither is knowable before the device runs them.
type stepInputs struct {
	prog                          *program.Program
	stepsErr                      string // why the program's layers have no steps
	H, V, I, nH, pleIn, faPartial int
	moeStep, recurrentStep        bool
	gemma4Step, recurrentBlocks   bool
	q4k                           bool
	oneKVAllocation               bool
	attnSink, pagedMoE            bool
	layers                        []stepLayerInfo
}

// stepInputs reads this build.
func (r *resident) stepInputs() *stepInputs {
	in := &stepInputs{prog: r.prog, stepsErr: stepsErrOf(r.prog), H: r.H, V: r.V, I: r.I, nH: r.nH, faPartial: r.attnFAPartialLen, moeStep: r.moeStep, recurrentStep: r.recurrentStep,
		gemma4Step: r.gemma4Step, recurrentBlocks: r.recurrentBlocks(), q4k: r.q4kLane, oneKVAllocation: len(r.kvSlotBufs) > 0 && r.kvContig,
		attnSink: r.attnSink, pagedMoE: (r.moe != nil && r.moe.paged) || (r.ink != nil && r.ink.paged) || (r.q4 != nil && r.q4.paged)}
	if r.pleP > 0 {
		in.pleIn = r.pleIn.Len()
	}
	for l := range r.layers {
		L := &r.layers[l]
		info := stepLayerInfo{steps: L.steps, whole: r.stepWholeLayer(l), qGate: L.qGate, ffnI: L.ffnI}
		if g := L.geom; g != nil {
			info.hasGeom, info.hd, info.nKV, info.kEqV = g.hd > 0, g.hd, g.nKV, g.kEqV
		}
		in.layers = append(in.layers, info)
	}
	return in
}

// metalStepInputs reads m before any build, as buildResident will decide each of them. The slots it reads are those the load asks for, since
// the granted count depends on this price: a defaulted step on a load memory then holds to one slot is priced here and not built.
func metalStepInputs(m residentModel, plan metalCtxPlan) *stepInputs {
	shape := m.Shape()
	H, nL, nH, I, V := shape.Hidden, shape.Layers, shape.Heads, shape.Inter, shape.Vocab
	p := m.Program()
	wanted := metalKVSlotsWanted(m)
	in := &stepInputs{prog: p, H: H, V: V, I: I, nH: nH, moeStep: m.ResidentMoEStep(), recurrentStep: m.ResidentRecurrentStepOn(wanted),
		gemma4Step: m.ResidentGemma4StepOn(wanted), q4k: usesQ4KLane(m)}
	in.attnSink = m.BackendView().HasAttnSinks()
	if mo, ok := m.BackendView().MoE(); ok {
		n := metalMoESlotsFromEnv(m, plan)
		in.pagedMoE = n > 0 && (n < mo.NumExperts || moePagedAllSlotsForTest)
	}
	if P := m.BackendView().Gemma4PLEDim(); P > 0 {
		in.pleIn = nL * P
	}
	w := m.Weights()
	has := func(ops []program.Op, k program.OpKind) bool {
		return slices.ContainsFunc(ops, func(o program.Op) bool { return o.Kind == k })
	}
	recurrent := false
	for l, ops := range p.Layers {
		spans, err := layerStepsOf(ops)
		if err != nil && in.stepsErr == "" {
			in.stepsErr = stepsErrText(l, err)
		}
		info := stepLayerInfo{whole: in.gemma4Step && has(ops, program.OpGemma4Attn), qGate: has(ops, program.OpGatedAttn), ffnI: I}
		for _, sp := range spans {
			info.steps = append(info.steps, sp.Kind)
			recurrent = recurrent || sp.Kind == stepDeltaNet || sp.Kind == stepMamba
		}
		recurrent = recurrent || info.qGate
		if r := w.Layers[l].GateProj.Rows(); r > 0 {
			info.ffnI = r
		}
		if mixer, _ := m.BackendView().Layer(l).Ops(); mixer == decoder.MixerAttention {
			info.hd, info.nKV = m.BackendView().Layer(l).HeadDim(), m.BackendView().Layer(l).KVHeads()
			info.hasGeom, info.kEqV = info.hd > 0, m.BackendView().Layer(l).VFromK() && m.BackendView().Layer(l).KVSrc() == l
			in.oneKVAllocation = true
			in.faPartial = max(in.faPartial, attnFAPartialFloats(info.hd, nH, info.nKV, m.FlashDecodeHD96()))
		} else if mixer == decoder.MixerMLA || mixer == decoder.MixerInkling2 || (mixer == decoder.MixerQwen4 && !w.Arch.IsLinearLayer(l)) {
			in.oneKVAllocation = true
		}
		in.layers = append(in.layers, info)
	}
	in.recurrentBlocks = in.recurrentStep && recurrent
	return in
}

// stepsErrOf is why a layer of p has no steps, "" if every layer has them.
func stepsErrOf(p *program.Program) string {
	if p == nil {
		return ""
	}
	for l, ops := range p.Layers {
		if _, err := layerStepsOf(ops); err != nil {
			return stepsErrText(l, err)
		}
	}
	return ""
}

func stepsErrText(l int, err error) string { return fmt.Sprintf("layer %d: %v", l, err) }

// ineligible is why these inputs run no batched step, "" if they can.
func (in *stepInputs) ineligible() string {
	switch {
	case in.stepsErr != "":
		return in.stepsErr
	case !in.oneKVAllocation:
		return "KV slots that are not one allocation per layer"
	case in.attnSink: // gpt-oss's learned sink is set from the weights at the call, not in the program
		return "an attention sink"
	}
	if why := stepProgramIneligible(in.prog, in.moeStep, in.recurrentStep, in.gemma4Step); why != "" {
		return why
	}
	if in.pagedMoE {
		return "a paged MoE, whose experts are staged between command buffers"
	}
	for l := range in.layers {
		L := &in.layers[l]
		if L.whole {
			continue // the whole layer runs per row on decode's encoder, whatever its steps
		}
		if !in.layerShapeOK(L.steps) {
			return fmt.Sprintf("layer %d's steps are %v, and the step runs a mixer step (attention; with its recurrent blocks on, DeltaNet or Mamba-2), "+
				"an FFN step (dense; with its MoE block on, MoE; with its recurrent blocks on, non-gated), or a mixer then an FFN", l, L.steps)
		}
		if L.qGate && !in.recurrentStep {
			return fmt.Sprintf("layer %d's gated attention, whose block runs only with the step's recurrent blocks on", l)
		}
	}
	if in.geomLayer() < 0 {
		return "no attention layer, whose geometry the step's attention scratch is sized from"
	}
	la := in.attnLayer()
	if la < 0 {
		return "" // every mixer runs per row on decode's kernels, at any width they take
	}
	g0 := &in.layers[la]
	for l := range in.layers {
		if L := &in.layers[l]; L.batchesAttn() && (L.kEqV || L.hd != g0.hd || L.nKV != g0.nKV) {
			return "a layer the batched step does not reproduce"
		}
	}
	if in.q4k { // its rows GEMVs take any width its decode GEMVs take, and its head runs decode's kernel per row
		return ""
	}
	return stepWidthsIneligible(in.H, in.I, in.V, in.nH*g0.hd, g0.nKV*g0.hd)
}

// layerShapeOK reports whether the step has a block for a layer of steps s: a mixer then an FFN, of the kinds its switched-on blocks
// run. The recurrent hybrids' shapes (a DeltaNet or Mamba-2 mixer, the non-gated FFN, and a layer of one step) are admitted only where
// recurrentBlocks holds, since the step's pricing and prompt route follow it.
func (in *stepInputs) layerShapeOK(s []layerStep) bool {
	rb := in.recurrentBlocks
	mixer := func(st layerStep) bool {
		return st == stepAttention || (rb && (st == stepDeltaNet || st == stepMamba))
	}
	ffn := func(st layerStep) bool {
		return st == stepDenseFFN || (in.moeStep && st == stepMoE) || (rb && st == stepNonGatedFFN)
	}
	switch len(s) {
	case 1:
		return rb && (mixer(s[0]) || ffn(s[0]))
	case 2:
		return mixer(s[0]) && ffn(s[1])
	}
	return false
}

// attnLayer is the first layer whose attention the step batches, -1 if none.
func (in *stepInputs) attnLayer() int {
	for l := range in.layers {
		if in.layers[l].batchesAttn() {
			return l
		}
	}
	return -1
}

// geomLayer is the layer whose geometry sizes the step's attention scratch: the first batched-attention layer, else the first with any
// attention, else -1, which ineligible declines.
func (in *stepInputs) geomLayer() int {
	if la := in.attnLayer(); la >= 0 {
		return la
	}
	for l := range in.layers {
		if in.layers[l].hasGeom {
			return l
		}
	}
	return -1
}

// shape is the step's stepShape. The caller has checked geomLayer.
func (in *stepInputs) shape() stepShape {
	g0 := &in.layers[in.geomLayer()]
	s := stepShape{H: in.H, V: in.V, I: in.I, nHhd: in.nH * g0.hd, kvDim: g0.nKV * g0.hd, ffnWidth: max(in.I, 1), faPartial: in.faPartial, q4k: in.q4k}
	widths, whole := map[int]bool{}, false
	for l := range in.layers {
		L := &in.layers[l]
		s.ffnWidth, whole = max(s.ffnWidth, L.ffnI), whole || L.whole
		if L.ffnI > 0 {
			widths[L.ffnI] = true
		}
	}
	if whole {
		s.gemma4FFNWidths = slices.Sorted(maps.Keys(widths))
		s.pleIn = in.pleIn
	}
	return s
}

// stepProgramIneligible is why the step's tables refuse p at the blocks a build has on ("" if they admit it). A layer the step
// does not run whole runs on its batched blocks, so it is held to the table they implement: the Gemma 4 table's extra operations
// and parameters are admitted only inside a whole layer.
func stepProgramIneligible(p *program.Program, moeStep, recurrentStep, gemma4Step bool) string {
	table := stepTable(moeStep, recurrentStep)
	if gemma4Step && hasGemma4Attn(p) {
		for l, layer := range p.Layers {
			whole := slices.ContainsFunc(layer, func(o program.Op) bool { return o.Kind == program.OpGemma4Attn })
			if !whole {
				if err := table.CheckLayer(layer); err != nil {
					return fmt.Sprintf("layer %d, which the step does not run whole: %v", l, err)
				}
			}
		}
		table = program.MetalStepGemma4
	}
	if err := table.Check(p); err != nil {
		return err.Error()
	}
	return ""
}

// stepWidthsIneligible is why the batched kernels cannot tile these widths ("" if they can), at the geometry of the step's batched
// attention.
func stepWidthsIneligible(H, I, V, nHhd, kvDim int) string {
	for _, c := range []struct{ n, by int }{{nHhd + 2*kvDim, 16}, {H, 16}, {2 * I, 16}, {V, 128}, {H, 32}, {nHhd, 32}, {I, 32}} {
		if c.n%c.by != 0 {
			return fmt.Sprintf("a width (%d) the batched kernels do not tile (%% %d)", c.n, c.by)
		}
	}
	return ""
}

// stepDeltaSlot0PlantForTest and stepAttnRow0PlantForTest are OP4m-d4b's planted defects: every row's DeltaNet on slot
// 0's state, and every row's gated attention at row 0's position.
var stepDeltaSlot0PlantForTest, stepAttnRow0PlantForTest = false, false

// stepTable is the step's table for the blocks a build has on.
func stepTable(moeStep, recurrentStep bool) *program.Support {
	switch {
	case moeStep && recurrentStep:
		return program.MetalStepRecurrentMoE
	case recurrentStep:
		return program.MetalStepRecurrent
	case moeStep:
		return program.MetalStepMoE
	}
	return program.MetalStep
}

// stepPLERow0PlantForTest is OP4m-d5a's planted defect: every Gemma 4 row's per-layer-embedding input from row 0's.
var stepPLERow0PlantForTest = false

// stepMambaSlot0PlantForTest and stepNonGatedRow0PlantForTest are OP4m-d6b's planted defects: every row's Mamba-2 on slot
// 0's state, and every row's non-gated FFN activation from row 0's up projection.
var stepMambaSlot0PlantForTest, stepNonGatedRow0PlantForTest = false, false

// stepBatchesAttn reports whether layer l's attention runs on the step's batched attention kernels, as opposed to its
// per-row gated-attention block or no attention at all.
func (r *resident) stepBatchesAttn(l int) bool {
	L := &r.layers[l]
	return len(L.steps) > 0 && L.steps[0] == stepAttention && !L.qGate && !r.stepWholeLayer(l)
}

// rowState is the recurrent state layer L's step runs on for a row on slot q.slot: the slot's conv window and state, or the
// zero value (the layer's own pair) for a one-slot build or a layer with none.
func rowState(L *residLayer, q batchSeq) stepState {
	if D := L.delta; D != nil && len(D.slotWin) > 0 {
		s := q.slot
		if stepDeltaSlot0PlantForTest {
			s = 0
		}
		return stepState{D.slotWin[s], D.slotState[s]}
	}
	if M := L.mamba; M != nil && len(M.slotWin) > 0 {
		s := q.slot
		if stepMambaSlot0PlantForTest {
			s = 0
		}
		return stepState{M.slotWin[s], M.slotSSM[s]}
	}
	return stepState{}
}

// stepWholeLayer reports whether the step runs layer l whole, per row, on decode's own layer encoder: a Gemma 4 layer, with
// the step's Gemma 4 blocks on (OP4m-d5a).
func (r *resident) stepWholeLayer(l int) bool {
	return r.gemma4Step && r.prog != nil && l < len(r.prog.Layers) && slices.ContainsFunc(r.prog.Layers[l], func(o program.Op) bool {
		return o.Kind == program.OpGemma4Attn
	})
}

// gemma4FFNSplitOffForTest keeps every Gemma 4 layer whole per row: the do-nothing arm of the FFN split's A/B.
var gemma4FFNSplitOffForTest = false

// stepFFNRow0PlantForTest is OP4m-d5b's planted defect: every Gemma 4 row's down projection from row 0's activation.
var stepFFNRow0PlantForTest = false

// gemma4FFNSplits reports whether the step batches the front of whole layer l's dense FFN (encodeGemma4FFNRows): a sandwich
// layer on the plain int4 lane, whose FFN decode encodes as norm, gate|up, activation, down into scratch, post-norm and
// residual (encodeFFNWalk), at a width the step's kernels tile.
func (r *resident) gemma4FFNSplits(l int) bool {
	L := &r.layers[l]
	return !gemma4FFNSplitOffForTest && r.sandwich && !r.q4kLane && !r.w8 && !r.parallelBlock && !r.postOnly && !r.canUseF16Lane(l) &&
		L.moe == nil && L.g4moe == nil && L.ffnI > 0 && L.ffnI%32 == 0 && r.batch != nil && r.batch.uGUByI[L.ffnI] != (Buffer{})
}

// encodeGemma4FFNRows is whole layer l's dense FFN with its front batched (OP4m-d5b). The input norm, the fused gate|up and
// the activation run over all B rows on the step's dense-FFN kernels at the layer's own width, the choice ffnRows makes. Then
// each row's down GEMV into scratch, post-MLP norm and residual add run on decode's own dispatches (encodeFFNWalk's
// sandwich form), since the step's batched down kernel is fused with the residual and is not that arithmetic.
func (r *resident) encodeGemma4FFNRows(e *Encoder, l int, L *residLayer, B int) {
	b, H, w := r.batch, r.H, L.ffnI
	f32 := func(buf Buffer, m, n int) Buffer { return buf.At(4 * m * n) }
	uGU := b.uGUByI[w]
	e.Dispatch(r.pRmsRows, B*tgReduceNorm, tgReduceNorm, b.xB, L.postNorm, b.mqB, b.mScB, r.uH, r.uEps, r.uAddOne)
	pg, ng := saRowsPick(r.pSA, r.pSARows, 2*w, r.gemvRows.gu)
	switch rowsGU := B <= b.rowsGU; {
	case rowsGU && mc3AdjRowsOn && B >= 2 && r.gemvRows.gu > 0:
		e.DispatchTG(r.pSARowsAdj, B*ng, 256, H*2, L.guW, L.guS, b.mqB, b.mScB, b.guB, r.uH, uGU, b.uCount[B])
	case rowsGU:
		for m := range B {
			e.DispatchTG(pg, ng, 256, H*2, L.guW, L.guS, b.mqB.At(m*H), b.mScB.At(4*m), f32(b.guB, m, 2*w), r.uH)
		}
	default:
		e.Dispatch(b.pack, H*8, 256, b.mqB, b.aT, b.uM, r.uH)
		e.DispatchTG(b.bt, 2*w/16*128, 128, batchTGBytes, L.guW, L.guS, b.aT, b.mScB, b.guB, r.uH, uGU, b.uM, b.noBias, b.uMode[0])
	}
	e.Dispatch(r.pSwRows, B*256, 256, b.guB, b.guB, b.dqB, b.dScB, L.uFFNI, r.uAct)
	for m := range B {
		src := m
		if stepFFNRow0PlantForTest {
			src = 0
		}
		x := f32(b.xB, m, H)
		e.Dispatch(r.pGemv, H*32, 32, L.dW, L.dS, b.dqB.At(src*w), b.dScB.At(4*src), r.dO, L.uFFNI) // down into scratch
		e.Dispatch(r.pRmsF32, tgReduceNorm, tgReduceNorm, r.dO, L.postMLPNorm, r.uH, r.uPostEps, r.uAddOne)
		e.Dispatch(r.pRes, H, 256, x, r.dO)
	}
}

// encodeNonGatedFFNRows is a non-gated dense FFN (Nemotron-H's ReLU²) with its front batched (OP4m-d6b). The input norm runs
// over all B rows, then the up projection: decode's own SA-bias GEMV per row below the calibrated size, or the step's batched
// kernel in its bias mode (mc3_bt mode 1, gemv_w4a8_sa_bias's arithmetic) above it. Each row's activation and down
// projection, fused with its bias and the residual add, then run on decode's own dispatches (encodeFFNWalk's non-gated
// form), whose down kernel the step's batched one is not.
func (r *resident) encodeNonGatedFFNRows(e *Encoder, L *residLayer, B int) {
	b, H, I := r.batch, r.H, r.I
	f32 := func(buf Buffer, m, n int) Buffer { return buf.At(4 * m * n) }
	e.Dispatch(r.pRmsRows, B*tgReduceNorm, tgReduceNorm, b.xB, L.postNorm, b.mqB, b.mScB, r.uH, r.uEps, r.uAddOne)
	if B <= b.rowsGU {
		for m := range B {
			e.DispatchTG(r.pSABias, I*32, 256, H*2, L.upW, L.upS, b.mqB.At(m*H), b.mScB.At(4*m), f32(b.guB, m, I), L.upBias, r.uH)
		}
	} else {
		e.Dispatch(b.pack, H*8, 256, b.mqB, b.aT, b.uM, r.uH)
		e.DispatchTG(b.bt, I/16*128, 128, batchTGBytes, L.upW, L.upS, b.aT, b.mScB, b.guB, r.uH, r.uI, b.uM, L.upBias, b.uMode[1])
	}
	for m := range B {
		src := m
		if stepNonGatedRow0PlantForTest {
			src = 0
		}
		e.Dispatch(r.pActQuant, 256, 256, f32(b.guB, src, I), r.dq, r.dSc, r.uI, r.uAct)
		e.Dispatch(r.pCoalBiasResid, H*32, 32, L.dW, L.dS, r.dq, r.dSc, f32(b.xB, m, H), L.downBias, r.uI)
	}
}

// stepFFNWidth is the widest dense FFN of any layer, at least 1: the step's gate|up and activation scratch is sized for it.
func (r *resident) stepFFNWidth() int {
	w := max(r.I, 1)
	for l := range r.layers {
		w = max(w, r.layers[l].ffnI)
	}
	return w
}

// hasGemma4Attn reports whether p has a Gemma 4 attention operation: a model the step's Gemma 4 blocks apply to.
func hasGemma4Attn(p *program.Program) bool {
	return p != nil && p.AnyOp(func(o *program.Op) bool { return o.Kind == program.OpGemma4Attn })
}

// gemma4Blocks reports whether this build's step runs its per-row Gemma 4 layers: they are on, and the model has one.
func (r *resident) gemma4Blocks() bool {
	for l := range r.layers {
		if r.stepWholeLayer(l) {
			return true
		}
	}
	return false
}

// stepAttnLayer is the first layer whose attention the step batches, -1 if none: its geometry is the one the batched
// attention kernels, their scratch and the rows' slot offsets are sized from (batchIneligible holds the others to it).
func (r *resident) stepAttnLayer() int {
	for l := range r.layers {
		if r.stepBatchesAttn(l) {
			return l
		}
	}
	return -1
}

// stepGeomLayer is the layer whose geometry sizes the step's attention scratch: the first batched-attention layer, else the
// first layer with any attention, else -1, which batchIneligible declines.
func (r *resident) stepGeomLayer() int {
	if la := r.stepAttnLayer(); la >= 0 {
		return la
	}
	for l := range r.layers {
		if g := r.layers[l].geom; g != nil && g.hd > 0 {
			return l
		}
	}
	return -1
}

// recurrentBlocks reports whether this build's step runs its recurrent hybrids' blocks: they are on, and the model has a
// Gated-DeltaNet, Mamba-2 or gated-attention layer.
func (r *resident) recurrentBlocks() bool {
	if !r.recurrentStep {
		return false
	}
	if r.dnet != nil || r.mamba != nil {
		return true
	}
	for l := range r.layers {
		if r.layers[l].qGate {
			return true
		}
	}
	return false
}

// buildBatch compiles and allocates the batched step when the resident is eligible and this GPU's simd_sum is the tree
// the kernels reproduce; otherwise it leaves r.batch nil (the decoder then never batches). It compiles with the build's
// own fast-math setting (r.preciseMath), so the batched kernels round like the kernels they must match.
func (r *resident) buildBatch() {
	if why := r.batchIneligible(); why != "" {
		return
	}
	if need := r.stepScratchBytes(); need > r.stepHeadroom { // a miss declines the step, not the load
		if r.stepHeadroom < 0 {
			r.stepDecline = "this machine's RAM size is unreadable, so the batched step's scratch cannot be priced"
		} else {
			r.stepDecline = fmt.Sprintf("the batched step's %.1f MB of scratch does not fit beside %d KV slot(s) (the memory guard leaves %.1f MB)",
				float64(need)/(1<<20), len(r.kvSlotBufs), float64(r.stepHeadroom)/(1<<20))
		}
		logs.Warnf("metal: batched step off: %s; prompts prefill one token at a time", r.stepDecline)
		return
	}
	compile := r.d.CompileLibrary
	if r.preciseMath {
		compile = r.d.CompileLibraryPrecise
	}
	src := batchKernelsHeader + batchKernels
	lib, err := compile(src, MSL3_1) // its own small library: allKernels is compiled once, above
	if err != nil {
		logs.Warnf("metal: batched decode off (compile: %v)", err)
		return
	}
	arch := r.d.OpenLibraryArchive(src, MSL3_1, r.preciseMath)
	defer arch.Close()
	p := func(n string) Pipeline {
		pp, e := r.d.NewComputePipelineCached(lib, n, arch)
		if e != nil {
			panic(fmt.Sprintf("metal pipeline %s: %v", n, e))
		}
		return pp
	}
	if !batchSimdSumTreeOK(r.d, p("mc3_sstree")) {
		logs.Warnf("metal: batched decode off — this GPU's simd_sum is not the xor tree the batched kernels reproduce, so their output would not be bit-identical")
		return
	}
	d, g0 := r.d, r.layers[r.stepGeomLayer()].geom
	b := &batchState{nHhd: r.nH * g0.hd}
	b.qkvRows = b.nHhd + 2*g0.kvDim
	b.kOff, b.vOff = b.nHhd*4, (b.nHhd+g0.kvDim)*4
	b.pack, b.packLM, b.bt, b.btd, b.lm = p("mc3_pack"), p("mc3_pack_lm"), p("mc3_bt_fb2"), p("mc3_btd_fb2"), p("mc3_lm_fb4")
	_ = arch.Flush()
	arch.Close()
	for _, sb := range r.stepShape().buffers(b) {
		sb.set(sb.alloc(d))
	}
	if r.q4kLane {
		r.batch = b // calibrateRows picks between int4 kernels the lane does not run
		return
	}
	r.batch = b
	if r.allF16Lane() {
		return // every layer runs W4F16 kernels; rowsQKV/rowsGU are never read
	}
	r.calibrateRows()
}

// stepScratchBytes is what buildBatch allocates, each buffer rounded up to the page Metal allocates in, so the price does not
// under-count (TestP29_oneSlotStepScratchPriced holds it against the driver's own count).
func (r *resident) stepScratchBytes() int64 { return r.stepShape().scratchBytes() }

// stepShape is this resident's: what its step's buffers are sized from.
func (r *resident) stepShape() stepShape { return r.stepInputs().shape() }

// attnFAPartialSplits is the most splits the fused attention's partial buffer holds per element.
const attnFAPartialSplits = 32

// stepShape is what the step's scratch is sized from: the widths, in elements, its buffers take.
type stepShape struct {
	H, V, I, nHhd, kvDim, ffnWidth int
	faPartial                      int   // the fused attention's partial buffer, per row; 0 where it never runs
	pleIn                          int   // a Gemma 4 row's per-layer input; 0 without the blocks and the branch
	gemma4FFNWidths                []int // the distinct dense FFN widths the Gemma 4 blocks hold a uniform for
	q4k                            bool  // the q4k lane's extra rows
}

// stepBuf is one scratch buffer of a list that allocates and prices it: the batched step's (stepShape.buffers) or decode's
// (decodeShape.buffers).
type stepBuf struct {
	kind stepBufKind
	n    int      // elements; a uniform has 1
	u    uint32   // a stepU32's value
	f    float32  // a stepFloatsOf's fill
	us   []uint32 // a stepU32s's values, n of them
	set  func(Buffer)
}

type stepBufKind uint8

const (
	stepFloats   stepBufKind = iota // n f32s, as the device hands them out
	stepFloatsOf                    // n f32s, filled with f
	stepBytes                       // n bytes
	stepHalves                      // n half-words, zeroed
	stepU32                         // one u32 holding u
	stepU32s                        // n u32s holding us
)

// bytes is what the buffer asks the device for.
func (sb stepBuf) bytes() int {
	switch sb.kind {
	case stepBytes:
		return sb.n
	case stepHalves:
		return 2 * sb.n
	case stepU32:
		return 4
	}
	return 4 * sb.n
}

// alloc asks d for the buffer, on the scratch line.
func (sb stepBuf) alloc(d *Device) Buffer {
	switch sb.kind {
	case stepBytes:
		return d.NewBufferBytesOn(mem.LineScratch, sb.n)
	case stepHalves:
		return NewBufferU16sOn(mem.LineScratch, d, make([]uint16, sb.n))
	case stepU32:
		return NewBufferU32On(mem.LineScratch, d, sb.u)
	case stepU32s:
		return NewBufferUint32sOn(mem.LineScratch, d, sb.us)
	case stepFloatsOf:
		data := make([]float32, sb.n)
		for i := range data {
			data[i] = sb.f
		}
		return NewBufferFloatsOn(mem.LineScratch, d, data)
	}
	return d.NewBufferLenOn(mem.LineScratch, sb.n)
}

// buffers is every buffer the step holds, each set into b as it is allocated. Nothing else in buildBatch allocates, which
// TestStepBuffers_listIsWhatBuilds holds through the ledger. A new buffer goes here, and so is priced.
func (s stepShape) buffers(b *batchState) []stepBuf {
	const B = batchMaxSeqs
	qkvRows := s.nHhd + 2*s.kvDim
	var out []stepBuf
	floats := func(dst *Buffer, n int) {
		out = append(out, stepBuf{kind: stepFloats, n: n, set: func(x Buffer) { *dst = x }})
	}
	floatsOf := func(dst *Buffer, n int, v float32) {
		out = append(out, stepBuf{kind: stepFloatsOf, n: n, f: v, set: func(x Buffer) { *dst = x }})
	}
	byteRows := func(dst *Buffer, n int) {
		out = append(out, stepBuf{kind: stepBytes, n: n, set: func(x Buffer) { *dst = x }})
	}
	halves := func(dst *Buffer, n int) {
		out = append(out, stepBuf{kind: stepHalves, n: n, set: func(x Buffer) { *dst = x }})
	}
	u32 := func(dst *Buffer, v int) {
		out = append(out, stepBuf{kind: stepU32, n: 1, u: uint32(v), set: func(x Buffer) { *dst = x }})
	}

	floats(&b.xB, B*s.H)
	floats(&b.qkvB, B*qkvRows)
	floats(&b.guB, B*2*s.ffnWidth) // at the widest layer (a model with no dense FFN, I = 0, still gets a buffer)
	floats(&b.logitsB, B*s.V)
	byteRows(&b.aqB, B*s.H)
	byteRows(&b.cqB, B*s.nHhd)
	byteRows(&b.mqB, B*s.H)
	byteRows(&b.dqB, B*s.ffnWidth)
	floats(&b.aScB, B)
	floats(&b.cScB, B)
	floats(&b.mScB, B)
	floats(&b.dScB, B)
	// aT's widest K is I, not ffnWidth: the only batched matmul with K = ffnI is the down projection at I, and a Gemma 4 layer at
	// its own ffnI runs its down projection per row (encodeGemma4FFNRows), off aT.
	halves(&b.aT, max(s.H, s.nHhd, s.I)*8)
	halves(&b.aTp, s.H*8)
	u32(&b.uM, 1)
	u32(&b.uQKV, qkvRows)
	u32(&b.uGU, 2*s.I)
	u32(&b.uV, s.V)
	for mode := range b.uMode {
		u32(&b.uMode[mode], mode)
	}
	floats(&b.noBias, max(s.H, 2*s.I))
	b.uPos, b.uNKeys, b.uQTemp, b.uFANSplit = make([]Buffer, B), make([]Buffer, B), make([]Buffer, B), make([]Buffer, B)
	b.uGInvT, b.uGK0, b.uGK1, b.uGD0, b.uGD1 = make([]Buffer, B), make([]Buffer, B), make([]Buffer, B), make([]Buffer, B), make([]Buffer, B)
	for m := range B {
		u32(&b.uPos[m], 0)
		u32(&b.uNKeys[m], 1)
		floatsOf(&b.uQTemp[m], 1, 1)
		u32(&b.uFANSplit[m], 1)
		floatsOf(&b.uGInvT[m], 1, 1)
		u32(&b.uGK0[m], 0)
		u32(&b.uGK1[m], 0)
		u32(&b.uGD0[m], 0)
		u32(&b.uGD1[m], 0)
	}
	floats(&b.gOut, B)
	floats(&b.amaxPart, 2*B*batchArgmaxParts)
	floats(&b.amaxTok, B)
	u32(&b.uAmaxP, batchArgmaxParts)
	floats(&b.posB, B)
	floatsOf(&b.qtB, B, 0)
	floats(&b.ctxB, B*s.nHhd)
	if s.pleIn > 0 {
		b.pleInB = make([]Buffer, B)
		for m := range B {
			floats(&b.pleInB[m], s.pleIn)
		}
	}
	if s.gemma4FFNWidths != nil {
		b.uGUByI = map[int]Buffer{}
		for _, w := range s.gemma4FFNWidths {
			out = append(out, stepBuf{kind: stepU32, n: 1, u: uint32(2 * w), set: func(x Buffer) { b.uGUByI[w] = x }})
		}
	}
	floats(&b.nKeysB, B)
	floats(&b.rowmapB, B)
	floats(&b.tabOffB, B)
	floats(&b.nSplitB, B)
	floats(&b.rowmapFA, B)
	u32(&b.uMaxS, 1)
	if s.faPartial > 0 {
		floats(&b.faPartB, B*s.faPartial)
		u32(&b.uPartStride, s.faPartial)
	}
	b.uCount = make([]Buffer, B+1)
	for k := range B + 1 {
		u32(&b.uCount[k], k)
	}
	if s.q4k {
		floats(&b.axB, B*s.H)
		floats(&b.swB, B*s.ffnWidth)
		b.uLd = map[int]Buffer{}
		for _, n := range s.uLdWidths() {
			out = append(out, stepBuf{kind: stepU32, n: 1, u: uint32(n), set: func(x Buffer) { b.uLd[n] = x }})
		}
	}
	return out
}

// uLdWidths is the q4k lane's distinct load widths, one uniform each.
func (s stepShape) uLdWidths() []int {
	widths := []int{s.H, s.nHhd, s.I, 2 * s.I, s.nHhd + 2*s.kvDim}
	slices.Sort(widths)
	return slices.Compact(widths)
}

// listBytes is what the list asks the device for, before any rounding.
func (s stepShape) listBytes() int64 {
	var n int64
	for _, sb := range s.buffers(&batchState{}) {
		n += int64(sb.bytes())
	}
	return n
}

// scratchBytes is the list's price, each buffer rounded up to the page Metal allocates in. Metal sub-allocates small buffers, so
// this is above what they take by up to a page each: the step's uniforms account for most of its price on a small model.
func (s stepShape) scratchBytes() int64 {
	page := os.Getpagesize()
	var n int64
	for _, sb := range s.buffers(&batchState{}) {
		n += int64((sb.bytes() + page - 1) / page * page)
	}
	return n
}

// attnFAPartialFloats is the fused attention's partial buffer for a layer of this geometry, 0 where that kernel never runs on it.
func attnFAPartialFloats(hd, nH, nKV int, hd96 bool) int {
	if !attnFAHeadDimOK(hd, nH, nKV, hd96) || !attnFAGroupOK(nH, nKV) {
		return 0
	}
	return nH * (hd + 2) * attnFAPartialSplits
}

// metalStepScratchReserve is what the step's scratch takes on m, read before a build: the price the build will set, or 0 where the
// step cannot build.
func metalStepScratchReserve(m residentModel, plan metalCtxPlan) int64 {
	return metalStepInputs(m, plan).reserve()
}

// reserve is the step's price at these inputs, 0 where it cannot build.
func (in *stepInputs) reserve() int64 {
	if in.ineligible() != "" {
		return 0
	}
	return in.shape().scratchBytes()
}

// mc3W8RowsOn runs a native int8 resident's step projections as mc3_gemv_w8a8_rows (each weight row read once for all
// B rows; int8 slice 3b) rather than production's int8 GEMV once per row; both are decode's bits. Tests turn it off
// for the per-row arm.
var mc3W8RowsOn = true

// mc3FARowsOn runs the batched step's rows at attention_fa depth through one multi-row dispatch pair
// (mc3_attention_fa*_rows), bit-identical to their per-row pairs. On by default; tests turn it off for the per-row arm.
// Evidence: docs/code-notes/metal.md#mc3FARowsOn.
var mc3FARowsOn = true

// mc3DeviceArgmaxOn takes a batched step's greedy rows' argmax on the GPU: argmax_rows_part then argmax_finish
// over each row of logitsB, so the host reads 4 bytes a row instead of scanning V floats after the command buffer. The id
// is the host argmaxF32's (the first maximum; a row that starts with NaN is 0, as there), so output is unchanged.
var mc3DeviceArgmaxOn = true

// batchArgmaxParts is the partial count argmax_rows_part writes a row: 64 threadgroups of 256 threads.
const batchArgmaxParts = 64

// mc3AdjRowsOn runs the batched step's per-row qkv and gate|up GEMVs (the sizes calibrateRows gives to per-row) as one
// dispatch with each weight tile's B threadgroups adjacent (mc3_gemv_w4a8_sa_{bias_}rows_adj), bit-identical to the B
// per-row dispatches. On by default; evidence: docs/code-notes/metal.md#mc3AdjRowsOn.
var mc3AdjRowsOn = true

// batchTGBytes is mc3_bt's / mc3_btd's threadgroup memory at FB = 2: the Q exchange.
const batchTGBytes = 4 * 2 * 32 * 8

// calibrateRows decides, once, at which batch sizes qkv and gate|up are cheaper as B per-row production GEMVs than as one
// fragment dispatch. The fragment's cost is fixed for any B up to 8 and a
// GEMV's is per row, so on large shapes (a bandwidth-bound GEMV against an ALU-bound fragment) the GEMVs win at small B.
// Both arms run on the real weights of the first layers, one layer's weights per dispatch so the cache does not serve
// them, and the fastest of 7 command buffers after 3 warm-ups decides. The choice changes speed only: the per-row path is
// production's own kernel on each row.
// History: docs/code-notes/metal.md#calibrateRows.
func (r *resident) calibrateRows() {
	b := r.batch
	if r.w8 { // int8 slice 3: the fragment kernels read int4, so every projection runs production's int8 GEMV per row
		b.rowsQKV, b.rowsGU = batchMaxSeqs, batchMaxSeqs
		return
	}
	attnInt8 := r.w8Attn // int4mix: qkv is int8 (never the int4 fragment); gate|up is int4 and calibrates as usual
	n := min(8, r.nL)
	b.uM.SetU32(batchMaxSeqs)
	pq, nq := saRowsPick(r.pSABias, r.pSABiasRows, b.qkvRows, r.gemvRows.qkv)
	pg, ng := saRowsPick(r.pSA, r.pSARows, 2*r.I, r.gemvRows.gu)
	arms := []func(e *Encoder, L *residLayer){
		func(e *Encoder, L *residLayer) { // qkv, fragment
			e.DispatchTG(b.bt, b.qkvRows/16*128, 128, batchTGBytes, L.qkvW, L.qkvS, b.aT, b.aScB, b.qkvB, r.uH, b.uQKV, b.uM, L.qkvBias, b.uMode[1])
		},
		func(e *Encoder, L *residLayer) { // qkv, one production GEMV
			e.DispatchTG(pq, nq, 256, r.H*2, L.qkvW, L.qkvS, b.aqB, b.aScB, b.qkvB, L.qkvBias, r.uH)
		},
		func(e *Encoder, L *residLayer) { // gate|up, fragment
			e.DispatchTG(b.bt, 2*r.I/16*128, 128, batchTGBytes, L.guW, L.guS, b.aT, b.mScB, b.guB, r.uH, b.uGU, b.uM, b.noBias, b.uMode[0])
		},
		func(e *Encoder, L *residLayer) { // gate|up, one production GEMV
			e.DispatchTG(pg, ng, 256, r.H*2, L.guW, L.guS, b.mqB, b.mScB, b.guB, r.uH)
		},
	}
	// The arms interleave rep by rep, so both of a pair see the same GPU state: a first use of a pipeline, or a clock still
	// ramping, only ever makes a buffer slower.
	best := make([]float64, len(arms))
	for rep := range 10 {
		for a, enc := range arms {
			if attnInt8 && a < 2 { // the qkv fragment reads int4 weights and f16 group scales, which int4mix's qkv is not
				continue
			}
			e := r.q.Begin()
			for l := range n {
				enc(e, &r.layers[l])
			}
			e.End()
			if e.Err() != nil {
				return // keep the fragment everywhere (rowsQKV = rowsGU = 0)
			}
			if t := (e.GPUEnd() - e.GPUStart()) / float64(n); rep >= 3 && (best[a] == 0 || t < best[a]) {
				best[a] = t
			}
		}
	}
	rows := func(frag, gemv float64) int {
		k := 0
		for B := batchMinSeqs; B <= batchMaxSeqs && frag > 0 && gemv > 0 && float64(B)*gemv < frag; B++ {
			k = B
		}
		return k
	}
	b.rowsQKV, b.rowsGU = rows(best[0], best[1]), rows(best[2], best[3])
	if attnInt8 {
		b.rowsQKV = batchMaxSeqs
	}
	logs.Debugf("metal: batched step: qkv as per-row GEMVs at B <= %d (GEMV %.3f ms, fragment %.3f ms), gate|up at B <= %d (%.3f, %.3f); 0 = always the fragment",
		b.rowsQKV, best[1]*1e3, best[0]*1e3, b.rowsGU, best[3]*1e3, best[2]*1e3)
}

// batchSimdSumTreeOK runs mc3_sstree over random vectors spanning 24 binades (where different addition trees round
// differently) and reports whether simd_sum equalled the xor tree 1, 2, 4, 8, 16 on every one.
func batchSimdSumTreeOK(d *Device, p Pipeline) bool {
	const W = 4096 // simdgroups
	in := make([]float32, W*32)
	seed := uint32(12345)
	rnd := func() uint32 { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed }
	for i := range in {
		m := float64(rnd())/float64(1<<32) - 0.5
		in[i] = float32(math.Ldexp(m, int(rnd()%24)-12))
	}
	ib, ob := NewBufferFloatsOn(mem.LineScratch, d, in), d.NewBufferLenOn(mem.LineScratch, W*2)
	defer d.ReleaseBuf(ib)
	defer d.ReleaseBuf(ob)
	q := d.NewCommandQueue()
	e := q.Begin()
	e.DispatchTG(p, W*32, 256, 0, ib, ob)
	e.End()
	if e.Err() != nil {
		return false
	}
	o := ob.Floats()[:W*2]
	for w := range W {
		if math.Float32bits(o[w*2]) != math.Float32bits(o[w*2+1]) {
			return false
		}
	}
	return true
}

// canUseAttnFAAt is canUseAttnFA for a given key count rather than the one planNKeys reports: the batched step plans
// each sequence's attention for its own depth, exactly as that sequence's single-token step would.
func (r *resident) canUseAttnFAAt(l, nKeys int) bool {
	if r.exactAttnDepth.Load() != 0 || !r.decodeAttnFA || r.attnFAPartial == (Buffer{}) || !r.attnOnlineSoftmaxLayer(l) {
		return false
	}
	g := r.layers[l].geom
	return g.nH == r.nH && attnFAHeadDimOK(g.hd, r.nH, g.nKV, r.faHD96On()) && attnFAGroupOK(r.nH, g.nKV) && nKeys >= r.attnFAFloor()
}

// forwardMulti runs one decode token for each of seqs — 1..batchMaxSeqs sequences, each on its own resident KV slot at
// its own position — in one command buffer. It returns each row's logits (fresh slices), or, for a row that carries a
// draw, the id ForwardSample would have drawn (ids[m] >= 0, logits[m] nil); ids[m] is -1 for a logits row. It leaves the bound
// slot's table (r.kt) bound; every sequence's KV is addressed through its own slot's table. The pipelined executor is
// stopped first: a command buffer it pre-encoded would otherwise run after this one's writes with its own stale plan.
func (r *resident) forwardMulti(seqs []batchSeq) (logits [][]float32, ids []int, err error) {
	return r.forwardMultiInto(seqs, false)
}

// forwardMultiInto is forwardMulti; with argmaxOnly it returns no logits, only each row's argmax, read in place from
// the step's logits buffer (no per-row copy). That is the same id the copied row's argmax gives when no logit transform
// applies, and the caller falls back to the full rows when one does (softcap, a logit scale).
func (r *resident) forwardMultiInto(seqs []batchSeq, argmaxOnly bool) (logits [][]float32, ids []int, err error) {
	if argmaxOnly {
		return r.forwardMultiOut(seqs, multiArgmax)
	}
	return r.forwardMultiOut(seqs, multiFull)
}

// multiOut is what a step returns. multiNoHead and multiLastRow serve a prompt run on the step kernels: a piece before the last needs only its K/V, so the step encodes no final norm, LM head
// or argmax and returns nothing; the last piece needs only its last row's logits, so only that row is copied out (the head
// still runs for every row: it reads the whole LM head's weights once at any row count).
type multiOut int

// stepPrefillAllHeads restores prefillByStep's pre-R-19 modes (every piece runs the head; the last converts every row),
// for the test that compares the two and the A/B that times them. Tests only.
var stepPrefillAllHeads = false

// stepSlotOffsetPlantForTest shifts every row's entry in tabOffB by this many table entries: the planted defect that the one-slot
// step-prefill identity check must catch. Zero in production.
var stepSlotOffsetPlantForTest = 0

const (
	multiFull    multiOut = iota // every row's logits, or a draw row's id
	multiArgmax                  // every row's argmax, read in place
	multiNoHead                  // the trunk only: K/V written, no head, nothing returned
	multiLastRow                 // multiFull for the last row only; the other rows' logits are nil
)

// stepRowsGrid is the threads a Q4_K or Q5_K step GEMV over rows output rows is dispatched on: stepRowsNR rows a simdgroup, rounded up
// so a last partial tile gets its simdgroup (the kernels guard the rows past N).
func stepRowsGrid(rows int) int { return (rows + stepRowsNR - 1) / stepRowsNR * 32 }

// q4kStepGemv is q4kGemv for the B rows of a batched step: activation row m at ax + m*lda floats, output row m at
// out + m*ldo, each segment into its own rows of every output row, each weight row read once for all B rows. A non-empty
// bias is added per row, as decode's bias variant does; resid accumulates. Every row is decode's arithmetic
// (batch_rows.go, q4kRowsSrc).
func (r *resident) q4kStepGemv(e *Encoder, B int, segs []q4kSeg, bias, ax Buffer, lda int, out Buffer, ldo int, uK Buffer, resid ...bool) {
	b := r.batch
	mode, bs := b.uMode[0], b.noBias
	switch {
	case len(resid) > 0 && resid[0]:
		mode = b.uMode[2]
	case bias != (Buffer{}):
		mode = b.uMode[1]
	}
	uLda, uLdo := b.uLd[lda], b.uLd[ldo]
	if uLda == (Buffer{}) || uLdo == (Buffer{}) {
		panic(fmt.Sprintf("metal: q4k step: no stride uniform for %d or %d", lda, ldo))
	}
	for _, sg := range segs {
		o := out.At(sg.off * 4)
		if bias != (Buffer{}) {
			bs = bias.At(sg.off * 4)
		}
		switch sg.kind {
		case "q4k":
			e.Dispatch(r.pQ4KRows[B], stepRowsGrid(sg.rows), 256, sg.w, ax, o, uK, sg.uN, uLda, uLdo, bs, mode)
		case "q5k":
			e.Dispatch(r.pQ5KRows[B], stepRowsGrid(sg.rows), 256, sg.w, ax, o, uK, sg.uN, uLda, uLdo, bs, mode)
		case "q6k":
			e.Dispatch(r.pQ6KRows[B], sg.rows*32, 256, sg.w, ax, o, uK, sg.uN, uLda, uLdo, bs, mode)
		case "q8_0":
			e.Dispatch(r.pQ8_0Rows[B], sg.rows*32, 256, sg.w, ax, o, uK, sg.uN, uLda, uLdo, bs, mode)
		default:
			if isNativeDenseSegKind(sg.kind) {
				isResid := len(resid) > 0 && resid[0]
				for m := range B {
					r.q4kNativeDenseDispatch(e, sg, isResid, bias, ax.At(m*lda*4), out.At((m*ldo+sg.off)*4), uK)
				}
				continue
			}
			e.Dispatch(r.pW8F32Rows[B], sg.rows*32, 256, sg.w, sg.s, ax, o, uK, sg.uN, uLda, uLdo, bs, mode)
		}
	}
}

// logitTransform reports whether a step's logits row is transformed on the host before it is returned (a final softcap
// or a logit scale), which the device argmax over the raw row would not see.
func (r *resident) logitTransform() bool {
	return r.finalSoftcap > 0 || (r.logitScale != 0 && r.logitScale != 1)
}

// transformedRow is a copy of one raw logits row of a step with the host's transforms applied: the row forwardMulti
// returns.
func (r *resident) transformedRow(raw []float32) []float32 {
	row := make([]float32, r.V)
	copy(row, raw)
	r.transformLogits(row)
	return row
}

// BatchGreedyDraw is decoder.ResidentCaps' BatchGreedyDraw: a step returns a Greedy draw row's argmax id, the argmax of
// the row forwardMulti would have returned, first maximum on a tie.
func (a *metalResident) BatchGreedyDraw() bool {
	return a.r != nil && a.r.batch != nil && len(a.r.kvSlotBufs) >= 2
}

// BatchStepRange is decoder.ResidentDecodeSubsystem's: the batch sizes StepBatch serves well (batchMinSeqs..the smaller
// of batchMaxSeqs and the slot count), or (0, 0) when this resident cannot batch.
func (a *metalResident) BatchStepRange() (lo, hi int) {
	if a.r.batch == nil || len(a.r.kvSlotBufs) < 2 {
		return 0, 0
	}
	return batchMinSeqs, min(batchMaxSeqs, len(a.r.kvSlotBufs))
}

// StepBatch is decoder.ResidentDecodeSubsystem's: one decode token for each sequence, each on its own KV slot.
func (a *metalResident) StepBatch(seqs []dresident.BatchSeq) ([]dresident.BatchOut, error) {
	bs := make([]batchSeq, len(seqs))
	for i, q := range seqs {
		bs[i] = batchSeq{slot: q.Slot, pos: q.Pos, emb: q.Emb, draw: q.Draw}
	}
	logits, ids, err := a.r.forwardMulti(bs)
	if err != nil {
		return nil, err
	}
	out := make([]dresident.BatchOut, len(seqs))
	for i := range out {
		out[i] = dresident.BatchOut{Logits: logits[i], ID: ids[i]}
	}
	return out, nil
}

// stepVerifyCost is the step-kernel verify's cost in single-token steps, indexed by rows verified: the conservative end of
// TestMC3Verify_rowCost (the dearest cell measured). 1 row is production's own Forward; 3 and 5-7 are interpolated; 9 rows
// are an 8-row step plus one Forward. Derivation: docs/code-notes/metal.md#stepVerifyCost.
var stepVerifyCost = []float64{0, 1, 1.79, 1.95, 2.11, 2.25, 2.38, 2.52, 2.65, 3.65}

// stepVerifyCostW4F16 is stepVerifyCost for a resident whose every layer runs the W4F16 lane, whose step shares each weight read between
// up to 4 rows: wall time of PrefillLastNArgmax, the dearest cell of the measured models and depths, every count measured
// (docs/code-notes/metal.md#stepVerifyCostW4F16).
var stepVerifyCostW4F16 = []float64{0, 1, 1.24, 1.47, 1.83, 2.28, 2.55, 2.80, 3.06, 4.10}

var (
	_ specdecode.VerifyCostReporter = (*metalResident)(nil)
)

// stepPrefill reports whether a prompt can prefill on the step kernels: the step exists, no adapter is bound (the step applies
// no delta; checkStepRows refuses it), and no logit transform separates its rows from Forward's. One KV slot is enough, since a prompt is one sequence's consecutive rows.
func (a *metalResident) stepPrefill() bool {
	return a.r != nil && a.r.batch != nil && a.r.loraLayers == nil && len(a.r.kvSlotBufs) > 0 && a.r.finalSoftcap == 0 && (a.r.logitScale == 0 || a.r.logitScale == 1)
}

// VerifyCost (decoder.VerifyCostReporter): the argmax-only verify's cost curve when this resident can run it on the
// step kernels, nil otherwise. It needs two KV slots: a one-slot resident prefills on the step but gives speculation no
// verify cost, and enabling one there is its own decision with its own gate.
func (a *metalResident) VerifyCost() []float64 {
	if !a.stepPrefill() || len(a.r.kvSlotBufs) < 2 {
		return nil
	}
	if a.r.allF16Lane() {
		return stepVerifyCostW4F16
	}
	return stepVerifyCost
}

// ArgmaxVerifyIsDecode: PrefillLastNArgmax on the step kernels plans each row's attention for that row's own depth, attention_fa
// included, as a single-token step does (TestMC3Verify_sameSlotRowsBitIdentical). An armed capture takes the batched verify instead.
func (a *metalResident) ArgmaxVerifyIsDecode() bool {
	return a.VerifyCost() != nil && len(a.r.capTaps) == 0
}

// PrefillLastNArgmax is the n-gram loop's argmax-only verify (decoder spec_ngram.go, idsVerify) on the step kernels:
// the rows are consecutive positions of the bound slot's sequence from startPos, run by forwardMulti, which is
// bit-identical to production decode for such rows (TestMC3Verify_sameSlotRowsBitIdentical), in pieces of at most
// batchMaxSeqs, the fragment's width. A one-row piece runs production's own Forward, so a round with no draft costs
// what plain decode does. Each id is the row's first maximum, as the decoder's own argmax.
func (a *metalResident) PrefillLastNArgmax(embeddings [][]float32, startPos int) ([]int, error) {
	r := a.r
	if len(r.capTaps) > 0 {
		if e := a.checkPass(startPos, len(embeddings)); e != nil {
			return nil, e
		}
		return r.forwardVerifyArgmax(embeddings, startPos, false, false)
	}
	if len(embeddings) == 1 {
		lg, err := a.Forward(embeddings[0], startPos)
		if err != nil {
			return nil, err
		}
		return []int{argmaxF32(lg)}, nil
	}
	if a.VerifyCost() == nil {
		return nil, fmt.Errorf("metal: no step-kernel verify on this resident")
	}
	if e := a.checkPass(startPos, len(embeddings)); e != nil {
		return nil, e
	}
	if err := r.flushFold(); err != nil {
		return nil, err
	}
	ids := make([]int, 0, len(embeddings))
	err := batchplan.StepPieces(len(embeddings), batchMaxSeqs, func(from, n int, _ bool) error {
		if n == 1 {
			lg, err := a.Forward(embeddings[from], startPos+from)
			if err != nil {
				return err
			}
			ids = append(ids, argmaxF32(lg))
			return nil
		}
		seqs := make([]batchSeq, n)
		for i := range n {
			seqs[i] = batchSeq{slot: r.kvSlot, pos: startPos + from + i, emb: embeddings[from+i]}
		}
		_, got, err := r.forwardMultiInto(seqs, true)
		if err != nil {
			return err
		}
		ids = append(ids, got...)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return ids, nil
}

// promptStepMaxAboveFloor is the longest suffix the above-floor half of the step route takes (promptStepAboveFloor): the
// step is faster than the pass only up to this length, so it stops at the last K measured faster
// (docs/code-notes/metal.md#promptStepMaxAboveFloor).
const promptStepMaxAboveFloor = 32

// promptStepAboveFloor turns on the step prefill's above-floor half: a suffix of up to promptStepMaxAboveFloor tokens on a prompt
// that reaches the floor also runs on the step. OFF, and test-only, until the owner decides: unlike the below-floor half
// it changes numerics. The pass computes a suffix's K/V from f16 activations and the step from decode's int8 ones, so
// a reuse turn would no longer equal a cold prefill of the same prompt (TestPromptStepAboveFloor_reuseVsCold measures
// by how much), and a chunked prefill's short tail would differ from the whole pass unless the decoder keeps tails
// longer than promptStepMaxAboveFloor.
var promptStepAboveFloor = false

// promptStepOK reports whether PrefillLast takes the step route for n tokens at startPos: the resident prefills on the step
// (stepPrefill: the batched step exists, and no logit transform separates its rows from Forward's), and the prompt ends
// below the fast-prefill floor, where the batched pass declines and the decoder would run the sequential loop. The step's
// rows are that loop's bits, so this route changes no output. Above the floor the route is promptStepAboveFloor, off: it
// would replace the pass's numerics with decode's, and a chunked prefill's short tail must equal the whole pass
// (TestMC5_prefillChunkInvariance; docs/code-notes/metal.md#promptStepOK).
func (a *metalResident) promptStepOK(n, startPos, floor int) bool {
	if a.r.promptStepOff || n < 2 || !a.stepPrefill() {
		return false
	}
	if !a.r.prefillOK || a.r.kvF32 { // the pass never runs here (an arch it does not implement; an f32 cache), so every prompt would otherwise take the sequential loop
		return true
	}
	if floor > 0 && startPos+n < a.stepPrefillBound(floor) { // the step keeps prompts where it beats the pass
		return true
	}
	return promptStepAboveFloor && n <= promptStepMaxAboveFloor
}

// stepPrefillBound is the prompt length below which a resident with the step prefills on it, given the pass's floor. A dense
// model keeps the step up to metalStepPrefillCeiling (metalStepPrefillCeilingQ4KMix on the q4k and int4mix lanes), and a native int8 one only
// below the floor: its pass is faster from there and closer to the f32-activation reference than its step. A MoE or
// Gated-DeltaNet model also keeps it only below the floor, where it replaces the sequential loop bit for bit. Their blocks run each row separately, and the step's advantage
// was measured on dense models, so above the floor the pass stays and turning the blocks on changes no prompt's output
// (TestMC3Step_moePromptRouteChangesNoOutput, TestMC3Step_recurrentPromptRouteChangesNoOutput).
func (a *metalResident) stepPrefillBound(floor int) int {
	if a.r.w8 || a.r.moe != nil || a.r.recurrentBlocks() || a.r.gemma4Blocks() {
		return floor
	}
	if a.r.q4kLane || a.r.w8Attn {
		return max(floor, metalStepPrefillCeilingQ4KMix)
	}
	return max(floor, metalStepPrefillCeiling)
}

// prefillByStep is PrefillLast on the step kernels: the prompt's positions run as consecutive rows of the bound slot's
// sequence, batchMaxSeqs at a time, exactly as PrefillLastNArgmax runs a verify, and the last row's logits come back.
// forwardMulti is bit-identical to production decode for such rows (TestMC3Verify_sameSlotRowsBitIdentical,
// TestMC3Step_promptInRowsBitIdentical), so this is the sequential path's numerics in a fraction of its time. Pieces before
// the last run no head at all (multiNoHead), and the last piece copies out only its last row (multiLastRow); a one-row last
// piece runs production's own Forward. Cancellation is checked between pieces.
// History: docs/code-notes/metal.md#prefillByStep.
func (a *metalResident) prefillByStep(ctx context.Context, embeddings [][]float32, startPos int) (logits []float32, err error) {
	return a.prefillByStepSrc(ctx, sliceRows(embeddings), startPos)
}

// prefillByStepSrc is prefillByStep over a row source (rows.go), read one piece at a time.
func (a *metalResident) prefillByStepSrc(ctx context.Context, src rowSource, startPos int) (logits []float32, err error) {
	r := a.r
	defer func() {
		if p := recover(); p != nil {
			mem.RepanicBug(p)
			logits, err = nil, fmt.Errorf("metal: step prefill aborted: %v", p)
		}
	}()
	if err := batchplan.StepPieces(src.n, batchMaxSeqs, func(from, n int, last bool) error {
		if e := ctx.Err(); e != nil {
			return e
		}
		piece := src.rows(from, from+n)
		if n == 1 {
			lg, err := a.Forward(piece[0], startPos+from)
			if err != nil {
				return err
			}
			logits = lg
			return nil
		}
		seqs := make([]batchSeq, n)
		for i := range n {
			seqs[i] = batchSeq{slot: r.kvSlot, pos: startPos + from + i, emb: piece[i]}
		}
		mode := multiNoHead // a piece before the last needs only its K/V
		if last {
			mode = multiLastRow
		}
		if stepPrefillAllHeads { // the route as it was, for the test that compares the two
			mode = multiArgmax
			if last {
				mode = multiFull
			}
		}
		rows, _, err := r.forwardMultiOut(seqs, mode)
		if err != nil {
			return err
		}
		if last {
			logits = rows[n-1]
		}
		return nil
	}); err != nil {
		return nil, err
	}
	if err := r.takeExecErr(); err != nil {
		return nil, err
	}
	return logits, nil
}
