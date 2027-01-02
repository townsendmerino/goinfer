package program

import (
	"fmt"
	"maps"
	"slices"
)

// Support is one backend's operation-and-parameter table: the operation kinds it has a step for, and the parameter values its
// blocks implement. The backend's walker checks a program against it at build, and decoder's admission reads the same table, so
// a decline names the operation and parameter. A parameter the table does not name is implemented at every value. A tier-0 test
// per backend holds the table to its walker.
type Support struct {
	Backend string
	Kinds   []OpKind
	FFN     map[FFNForm][]ActKind // each FFN form with a block, and the activations that block computes
	QKNorms []QKNormForm          // an opQKNorm's, and the one inside opGatedAttn
	Ropes   []RopeKernel          // an opRope's, and the one inside opGatedAttn

	PairwiseRope       bool // GPT-J pairwise rotation (dims 2d, 2d+1), m-RoPE sections included, beside the NeoX half-split
	AttnChunk          bool // an attention with Chunk set
	AttnWindow         bool // an attention with Window set
	AttnSoftcap        bool // an attention with Softcap set
	QKNormWhole        bool // a QK-norm with one statistic over all heads
	ResidualScale      bool // a residual add with a Scale other than 0 or 1
	DeltaNegEigval     bool // DeltaNet's write gate widened to [0, 2)
	DeltaONormEps      bool // DeltaNet's output norm at an epsilon of its own
	OutGateSigmoid     bool // OpOutGate with sigmoid activation (olmicro, lfm3, spark2_5)
	OutGateSoftplus    bool // OpOutGate with softplus activation (laguna)
	PerLayerQueryHeads bool // per-layer query-head count (laguna XS)
	MoEGroupMax        bool // a MoE router that scores an expert group by its single best expert (MoEConfig.GroupMaxScore)

	// The placements and forms of the generic layer, and the embedding stage.
	SandwichNorm  bool // a norm on a sublayer's output (the post-attention or post-MLP slot)
	PostOnlyNorm  bool // an input norm of form NormCopy: the sublayer reads the raw residual
	ParallelBlock bool // a residual add of two sublayers' outputs
	LayerNorm     bool // a norm of form NormLayer, the head's included
	OutBias       bool // an output projection with a bias
	LearnedPos    bool // learned position embeddings
	SubNorms      bool // an RMSNorm inside a sublayer, on the input of its output projection (BitNet)
	LoopedLayers  bool // looped decoder layers + optional inter-loop FinalNorm (Nanbeige)

	// RecurrentSlots is the recurrent operation kinds (OpKind.Recurrent) whose state the backend keeps once per KV slot.
	// A recurrent kind not listed is held once per layer, so a model with it keeps one slot (RecurrentSlotsCover).
	RecurrentSlots []OpKind
}

// RecurrentSlotsCover reports whether s keeps every recurrent operation of p once per KV slot, so sequences on different
// slots never share a state. True for a program with no recurrent operation.
func (s *Support) RecurrentSlotsCover(p *Program) bool {
	return !p.AnyOp(func(o *Op) bool { return o.Kind.Recurrent() && !slices.Contains(s.RecurrentSlots, o.Kind) })
}

// Check returns an error naming the first layer, operation and parameter of p outside s, or nil.
func (s *Support) Check(p *Program) error {
	if g := s.stageGaps(p); len(g) > 0 {
		return fmt.Errorf("%s", g[0])
	}
	for l, ops := range p.Layers {
		if err := s.CheckLayer(ops); err != nil {
			return fmt.Errorf("layer %d: %w", l, err)
		}
	}
	return nil
}

// stageGaps is every way p's embedding and head stages fall outside s.
func (s *Support) stageGaps(p *Program) []string {
	var out []string
	if p.Embed.LearnedPos && !s.LearnedPos {
		out = append(out, "the embedding stage: "+s.Backend+" does not implement learned position embeddings")
	}
	// The head's LayerNorm is named only when no layer's is: a layer's gap already names the form.
	layerLN := p.AnyOp(func(o *Op) bool { return o.Kind == OpNorm && o.Norm.Form == NormLayer })
	if p.Head.Norm.Form == NormLayer && !s.LayerNorm && !layerLN {
		out = append(out, "the head: "+s.Backend+" does not implement LayerNorm")
	}
	return out
}

// Gaps is every distinct way p falls outside s, each named at its first layer and operation, several on one operation
// included: an admission that reports only the first would hide the rest, and lifting one leaves the others.
func (s *Support) Gaps(p *Program) []string {
	out := s.stageGaps(p)
	seen := map[string]bool{}
	for l, ops := range p.Layers {
		for i := range ops {
			for _, why := range s.gaps(&ops[i]) {
				if key := ops[i].Kind.String() + why; !seen[key] {
					seen[key] = true
					out = append(out, fmt.Sprintf("layer %d: operation %d (%v): %s %s", l, i, ops[i].Kind, s.Backend, why))
				}
			}
		}
	}
	return out
}

// CheckLayer is Check for one layer's operations.
func (s *Support) CheckLayer(ops []Op) error {
	for i := range ops {
		if g := s.gaps(&ops[i]); len(g) > 0 {
			return fmt.Errorf("operation %d (%v): %s %s", i, ops[i].Kind, s.Backend, g[0])
		}
	}
	return nil
}

// HasStep reports whether s has a step for o: its kind, and for an FFN its form. The parameters Check also reads are not a
// step's choice.
func (s *Support) HasStep(o *Op) bool {
	if !slices.Contains(s.Kinds, o.Kind) {
		return false
	}
	if o.Kind == OpNorm && o.Norm.Slot == SlotFinal {
		return s.LoopedLayers
	}
	_, ok := s.FFN[o.FFN.Form]
	return o.Kind != OpFFN || ok
}

// gaps is every way s does not implement o, in a fixed order; none when it does.
func (s *Support) gaps(o *Op) []string {
	if !s.HasStep(o) {
		if o.Kind == OpFFN {
			return []string{fmt.Sprintf("has no block for the FFN form %v", o.FFN.Form)}
		}
		return []string{"has no step for it"}
	}
	qk, rope, attn := o.QKNorm.Form, &o.Rope, &o.Attn
	if o.Kind == OpGatedAttn {
		qk, rope, attn = o.Gated.QKNorm.Form, &o.Gated.Rope, &o.Gated.Attn
	}
	qkOp, ropeOp, attnOp := o.Kind == OpQKNorm || o.Kind == OpGatedAttn, o.Kind == OpRope || o.Kind == OpGatedAttn,
		o.Kind == OpAttention || o.Kind == OpGatedAttn
	var out []string
	add := func(gap bool, format string, args ...any) {
		if gap {
			out = append(out, fmt.Sprintf(format, args...))
		}
	}
	add(o.Kind == OpFFN && !slices.Contains(s.FFN[o.FFN.Form], o.FFN.Act), "has no %v activation in its %v block", o.FFN.Act, o.FFN.Form)
	add(qkOp && !slices.Contains(s.QKNorms, qk), "does not implement the %s QK-norm",
		map[QKNormForm]string{QKRMS: "weighted RMS", QKL2: "parameter-free L2"}[qk])
	add(ropeOp && !slices.Contains(s.Ropes, rope.Kernel), "does not implement the %s rotation",
		map[RopeKernel]string{RopeAtKernel: "ropeAt", RopeMLAKernel: "de-interleaving (mlaRope)"}[rope.Kernel])
	add(ropeOp && rope.Interleave && !s.PairwiseRope, "does not implement GPT-J pairwise rotation")
	add(attnOp && attn.Chunk != 0 && !s.AttnChunk, "does not implement chunked attention")
	add(attnOp && attn.Window != 0 && !s.AttnWindow, "does not implement a windowed attention (%d)", attn.Window)
	add(attnOp && attn.Softcap != 0 && !s.AttnSoftcap, "does not implement an attention softcap (%g)", attn.Softcap)
	add(qkOp && (o.QKNorm.Whole || o.Gated.QKNorm.Whole) && !s.QKNormWhole, "does not implement a whole-vector QK-norm")
	add(o.Kind == OpNorm && (o.Norm.Slot == SlotPostAttn || o.Norm.Slot == SlotPostMLP) && !s.SandwichNorm,
		"does not implement a norm on a sublayer's output")
	add(o.Kind == OpNorm && o.Norm.Form == NormCopy && !s.PostOnlyNorm, "does not implement post-only placement (no input norm)")
	add(o.Kind == OpNorm && o.Norm.Form == NormLayer && !s.LayerNorm, "does not implement LayerNorm")
	add(o.Kind == OpResidual && o.Res.Two && !s.ParallelBlock, "does not implement a parallel block's residual of two outputs")
	add(o.Kind == OpProjO && o.Proj.Bias && !s.OutBias, "does not implement an output projection bias")
	add(o.Kind == OpResidual && o.Res.Scale != 0 && o.Res.Scale != 1 && !s.ResidualScale, "does not implement a residual scale (%.4g)", o.Res.Scale)
	add(o.Kind == OpDeltaNet && o.Delta.NegEigval && !s.DeltaNegEigval, "does not implement DeltaNet's widened write gate (NegEigval)")
	add(o.Kind == OpDeltaNet && o.Delta.ONormEps != 0 && o.Delta.ONormEps != o.Delta.Eps && !s.DeltaONormEps,
		"does not implement DeltaNet's own output-norm epsilon (%g, beside %g)", o.Delta.ONormEps, o.Delta.Eps)
	add(o.Kind == OpOutGate && ((o.Gate.Sigmoid && !s.OutGateSigmoid) || (!o.Gate.Sigmoid && !s.OutGateSoftplus)), "does not implement this attention output gate")
	add(o.Kind == OpFFN && o.FFN.MoE.NGroup > 1 && o.FFN.MoE.GroupMaxScore && !s.MoEGroupMax,
		"does not implement a router that scores an expert group by its best expert (DeepSeek-V2 group_limited_greedy)")
	add(o.Kind == OpProjO && o.Proj.SubNormEps != 0 && !s.SubNorms, "does not implement a norm on the attention context before the output projection")
	add(o.Kind == OpFFN && o.FFN.SubNormEps != 0 && !s.SubNorms, "does not implement a norm on the gated product before the down projection")
	return out
}

// Metal is the Metal resident's table. Its walker is metal's layerStepsOf.
var Metal = &Support{
	Backend: "metal",
	Kinds: []OpKind{OpNorm, OpProjQKV, OpQKNorm, OpRope, OpAttnTemp, OpAttention, OpOutGate, OpProjO, OpFFN, OpResidual, OpMLA, OpMamba2,
		OpDeltaNet, OpKDA, OpShortConv, OpGatedAttn, OpGemma4Attn, OpGemma4MoE, OpPLE, OpLayerScale, OpInkling2, OpQwen4},
	FFN: map[FFNForm][]ActKind{
		FfnGated:       {ActSiLU, ActGeluTanh, ActGelu},
		FfnNonGated:    {ActGeluTanh, ActSiLU, ActReLU2},
		FfnMoE:         {ActSiLU, ActGeluTanh},
		FfnGptOss:      {ActSiLU, ActGeluTanh},
		FfnNemotronMoE: {ActReLU2},
		FfnLlama4MoE:   {ActSiLU},
		FfnGemma4Dense: {ActSiLU, ActGeluTanh},
	},
	QKNorms:      []QKNormForm{QKRMS, QKL2},
	Ropes:        []RopeKernel{RopeAtKernel, RopeMLAKernel},
	PairwiseRope: true, AttnChunk: true, OutGateSigmoid: true, OutGateSoftplus: true, PerLayerQueryHeads: true,
	AttnWindow: true, AttnSoftcap: true, QKNormWhole: true,
	SandwichNorm: true, PostOnlyNorm: true, ParallelBlock: true, LayerNorm: true, OutBias: true, LearnedPos: true, ResidualScale: true, LoopedLayers: true,
	DeltaNegEigval: true, DeltaONormEps: true, // delta_gates' betaScale and the gated norm's own epsilon (uDnBetaScale, uDnONormEps)
	RecurrentSlots: []OpKind{OpDeltaNet, OpKDA, OpMamba2, OpShortConv, OpInkling2}, // metal's useKVSlot binds each slot's own Gated-DeltaNet, KDA, Mamba-2, short-conv and Inkling 2 windows and states
}

// MetalStep is the table of Metal's multi-sequence step (metal/batch.go, the batched multi-sequence decode): one layer shape, pre-norm
// attention and a gated dense FFN, with the per-head QK-norm, the query temperature and the NeoX rotation (ropeAt; neither
// pairwise nor mlaRope). Its other limits (one KV allocation per layer, uniform attention geometry, tiled widths) are checked by the step, not here.
var MetalStep = &Support{
	Backend: "metal's batched step",
	Kinds:   []OpKind{OpNorm, OpProjQKV, OpQKNorm, OpRope, OpAttnTemp, OpAttention, OpProjO, OpFFN, OpResidual},
	FFN:     map[FFNForm][]ActKind{FfnGated: {ActSiLU, ActGeluTanh}},
	QKNorms: []QKNormForm{QKRMS},
	Ropes:   []RopeKernel{RopeAtKernel},
}

// MetalStepMoE is MetalStep with the step's MoE block (the generic routed FFN, its shared expert included), which runs
// decode's MoE dispatches row by row. The step reads it in place of MetalStep only while that block is switched on; it is
// opt-in.
var MetalStepMoE = func() *Support {
	s := *MetalStep
	s.FFN = map[FFNForm][]ActKind{FfnGated: {ActSiLU, ActGeluTanh}, FfnMoE: {ActSiLU, ActGeluTanh}}
	return &s
}()

// MetalStepRecurrent and MetalStepRecurrentMoE are MetalStep and MetalStepMoE with the step's blocks for the recurrent
// hybrids: Gated-DeltaNet and Mamba-2, each on its row's own slot state, and gated attention, each running decode's
// dispatches on each row in turn; and Nemotron-H's non-gated ReLU² FFN, its front batched. The step reads them in place of
// MetalStep and MetalStepMoE only while those blocks are switched on; they are opt-in.
var (
	MetalStepRecurrent    = withNonGatedReLU2(withKinds(MetalStep, OpDeltaNet, OpGatedAttn, OpMamba2))
	MetalStepRecurrentMoE = withNonGatedReLU2(withKinds(MetalStepMoE, OpDeltaNet, OpGatedAttn, OpMamba2))
)

// withNonGatedReLU2 is s, a copy, with the step's non-gated FFN block at ReLU².
func withNonGatedReLU2(s *Support) *Support {
	c := *s
	ffn := make(map[FFNForm][]ActKind, len(s.FFN)+1)
	maps.Copy(ffn, s.FFN)
	ffn[FfnNonGated] = []ActKind{ActReLU2}
	c.FFN = ffn
	return &c
}

// MetalStepGemma4 is MetalStep with the step's per-row Gemma 4 layers: Gemma 4 attention, its dense FFN, its per-layer
// embedding branch and layer scale, and the norms on sublayer outputs they carry. Each row runs decode's own layer encoder in
// turn. The step reads it in place of MetalStep only while those blocks are switched on; it is opt-in.
var MetalStepGemma4 = func() *Support {
	s := withKinds(MetalStep, OpGemma4Attn, OpPLE, OpLayerScale)
	s.FFN = map[FFNForm][]ActKind{FfnGated: {ActSiLU, ActGeluTanh}, FfnGemma4Dense: {ActSiLU, ActGeluTanh}}
	s.SandwichNorm = true
	return s
}()

// withKinds is a copy of s that also has a step for each of kinds.
func withKinds(s *Support, kinds ...OpKind) *Support {
	c := *s
	c.Kinds = append(slices.Clone(s.Kinds), kinds...)
	return &c
}

func (f FFNForm) String() string {
	names := [...]string{FfnGated: "gated", FfnNonGated: "non-gated", FfnMoE: "MoE", FfnGptOss: "gpt-oss MoE", FfnLlama4MoE: "Llama 4 MoE",
		FfnNemotronMoE: "Nemotron MoE", FfnGemma4Dense: "Gemma 4 dense"}
	if int(f) < len(names) && names[f] != "" {
		return names[f]
	}
	return fmt.Sprintf("ffn-form(%d)", uint8(f))
}

// CUDA is the CUDA resident's table. Its walker is cuda's
// cudaStepsOf, which matches a layer's sublayer pattern; the build checks the program against this table first. CUDA's DeltaNet
// reads NegEigval and its own output-norm epsilon per layer (cuda's deltaNetGateSettings), and it keeps a recurrent state once
// per layer.
var CUDA = &Support{
	Backend: "cuda",
	Kinds: []OpKind{OpNorm, OpProjQKV, OpQKNorm, OpRope, OpAttnTemp, OpAttention, OpOutGate, OpProjO, OpFFN, OpResidual, OpMLA, OpMamba2,
		OpDeltaNet, OpShortConv, OpGatedAttn, OpGemma4Attn, OpGemma4MoE, OpPLE, OpLayerScale, OpInkling2, OpQwen4},
	FFN: map[FFNForm][]ActKind{
		FfnGated:       {ActSiLU, ActGeluTanh, ActGelu},
		FfnNonGated:    {ActReLU2, ActGeluTanh},
		FfnMoE:         {ActSiLU},
		FfnGptOss:      {ActSiLU},
		FfnNemotronMoE: {ActReLU2},
		FfnGemma4Dense: {ActGeluTanh},
	},
	QKNorms:      []QKNormForm{QKRMS},
	Ropes:        []RopeKernel{RopeAtKernel},
	PairwiseRope: true, OutGateSigmoid: true,
	AttnWindow: true, AttnSoftcap: true, QKNormWhole: true,
	SandwichNorm: true, PostOnlyNorm: true, ParallelBlock: true, LayerNorm: true, OutBias: true, LearnedPos: true, ResidualScale: true,
	DeltaNegEigval: true, DeltaONormEps: true,
	RecurrentSlots: []OpKind{OpDeltaNet, OpMamba2, OpShortConv, OpInkling2}, // UseKVSlot binds each slot's own Gated-DeltaNet, Mamba-2, short-conv and Inkling 2 window and state
}

// CUDAStep is the table of CUDA's multi-sequence step (cuda/batchstep.go, the batched multi-sequence decode): what its rows run through
// prefillCore's batched layers and decode's attention gap. Its
// runtime limits (a batched prefill, C′ expert streaming, two or more KV slots, the batched pass's static declines) are checked by
// the step, not here.
var CUDAStep = func() *Support {
	s := *CUDA
	s.Backend = "cuda's batched step"
	s.Kinds = slices.DeleteFunc(slices.Clone(CUDA.Kinds), func(k OpKind) bool {
		return k == OpMLA || k == OpMamba2 || k == OpDeltaNet || k == OpShortConv || k == OpGemma4MoE || k == OpInkling2 || k == OpQwen4 || k == OpOutGate
	})
	s.FFN = map[FFNForm][]ActKind{}
	for f, acts := range CUDA.FFN {
		if f != FfnMoE && f != FfnGptOss && f != FfnNemotronMoE {
			s.FFN[f] = acts
		}
	}
	return &s
}()

// WebGPU is the WebGPU resident's table. Its runner implements the generic GQA/MoE stack, MLA, Mamba-2, Gated-DeltaNet,
// short convolution, gated attention, Gemma 4, Inkling 2 and Qwen4-MoE, without attention-logit softcapping or per-slot
// recurrent state.
var WebGPU = &Support{
	Backend: "webgpu",
	Kinds: []OpKind{OpNorm, OpProjQKV, OpQKNorm, OpRope, OpAttnTemp, OpAttention, OpOutGate, OpProjO, OpFFN, OpResidual, OpMLA, OpMamba2,
		OpDeltaNet, OpShortConv, OpGatedAttn, OpGemma4Attn, OpGemma4MoE, OpPLE, OpLayerScale, OpInkling2, OpQwen4},
	FFN: map[FFNForm][]ActKind{
		FfnGated:       {ActSiLU, ActGeluTanh, ActGelu},
		FfnNonGated:    {ActReLU2, ActGeluTanh},
		FfnMoE:         {ActSiLU},
		FfnGptOss:      {ActSiLU},
		FfnNemotronMoE: {ActReLU2},
		FfnGemma4Dense: {ActGeluTanh},
	},
	QKNorms:      []QKNormForm{QKRMS},
	Ropes:        []RopeKernel{RopeAtKernel},
	PairwiseRope: true, OutGateSigmoid: true,
	AttnWindow: true, QKNormWhole: true,
	SandwichNorm: true, PostOnlyNorm: true, ParallelBlock: true, LayerNorm: true, OutBias: true, LearnedPos: true, ResidualScale: true,
	DeltaNegEigval: true, DeltaONormEps: true,
}
