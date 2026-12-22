//go:build darwin

package metal

import (
	"fmt"
	"slices"
	"strings"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/backend/metal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// residentBuild is buildResident's state: what each build phase reads from the phases before it. A phase is a method that
// runs in build order and returns the error that declines the build; buildResident calls them in sequence, and the device's
// ledgers (buildResident's deferred release) own whatever a phase allocated when a later one fails.
type residentBuild struct {
	m                residentModel
	bv               decoder.BackendModelView
	d                *Device
	r                *resident
	shape            program.Shape
	pipe             func(name string) Pipeline
	archive          *BinaryArchive
	plan             metalCtxPlan // the context this build sizes from (residentPreBuild's, or the zero plan for a direct buildResident)
	kvSlots          int
	stepHeadroom     int64
	ckptBefore       int64 // ckptRoom.before
	attnSoftcap      float32
	addOne           uint32
	win              int
	kq               *decoder.KQuantReader // the file's Q5_K and Q6_K blocks for the q4k lane (q4kLaneProj); nil uploads their int8 copies
	w                *darch.Weights
	alias            *weightAlias
	maxNHhd          int // the widest layer's attention sizes, which the shared per-token scratch is cut to
	maxKvDim         int
	maxHd            int
	guDim            int // the gate|up and down scratch width, and the widest dense FFN (a Gemma 4 E-model's double-wide shared layers)
	maxFFNI          int
	mk               func(wm *linalg.WeightMat) (Buffer, Buffer) // the layer upload helpers, which close over r and the alias
	fuse             func(wms ...*linalg.WeightMat) (Buffer, Buffer)
	geomCache        map[[5]int]*attnGeom
	kvWinSet         map[int]bool // the layers that read the window group (kvWindowLayers), taken once from the model's KV geometry
	kvWinBlocks      int          // the blocks a slot's window group holds when its pool is bounded (windowPoolBlocks), 0 for the context's
	attnGate, dnetOK bool
	maxAttnFAPartial int // attnFAPartialFloats at its widest layer; see attnFAPartial's own comment
}

// compileKernels compiles the kernel library and creates the resident, with its dimensions, context cap and the memory-guard readings
// the later phases size from. It sets b.bv, b.pipe and b.r.
func (b *residentBuild) compileKernels() error {
	m, d, kvSlots, stepHeadroom := b.m, b.d, b.kvSlots, b.stepHeadroom
	// preciseMathCompile (a test and measurement toggle) turns fast-math off, which removes the compiler's
	// contraction, reassociation and transcendental discretion: the axis that makes within-machine bit-identity
	// fragile to an OS toolchain update. The default is fast-math: precise costs a few percent of decode speed and
	// does not improve CPU parity (docs/ollama-chase.md §A2-Metal). GOINFER_PRECISE_MATH is a documented opt-in for
	// bits robust to a toolchain update; the snapshot golden otherwise detects such drift.
	compile := d.CompileLibrary
	preciseMath := preciseMathCompile || modelKnob(m, "GOINFER_PRECISE_MATH") != "" || w8PreciseMath(m, b.plan)
	if preciseMath {
		compile = d.CompileLibraryPrecise
	}
	bv := m.BackendView()
	attnSoftcap := bv.AttnLogitSoftcap()
	if attnSoftcapDropForTest {
		attnSoftcap = 0
	}
	libSrc, err := withAttnSoftcap(allKernels+mc3RowsKernels+kvF32Kernels+kvRowsKernels, attnSoftcap) // + the batched step's multi-row forms (batch_rows.go), attention_f32 (kv_f32.go) and the step's int8 and f32 KV forms (kv_rows.go), derived from allKernels
	if ksc2OldDownForTest {
		libSrc = "#define KSC2_OLD_DOWN 1\n" + libSrc
	}
	if p := mambaSrcPlantForTest; err == nil && p[0] != "" {
		libSrc = strings.Replace(libSrc, p[0], p[1], 1)
	}
	if err != nil {
		return err
	}
	lib, err := compile(libSrc, MSL3_1)
	if err != nil {
		return err
	}
	arch := d.OpenLibraryArchive(libSrc, MSL3_1, preciseMath)
	pipe := func(name string) Pipeline {
		p, e := d.NewComputePipelineCached(lib, name, arch)
		if e != nil {
			panic(fmt.Sprintf("metal pipeline %s: %v", name, e))
		}
		return p
	}
	dims := bv.Dims() // model-level hd/nKV dropped — geometry is per-layer (geom.go)
	H, nL, nH, I, V := dims.Hidden, dims.Layers, dims.Heads, dims.Inter, dims.Vocab
	r := &resident{knob: m.Knob, prog: m.Program(), d: d, H: H, nL: nL, nH: nH, I: I, V: V, preciseMath: preciseMath, stepHeadroom: stepHeadroom,
		moeStep: m.ResidentMoEStep(), recurrentStep: m.ResidentRecurrentStepOn(kvSlots), gemma4Step: m.ResidentGemma4StepOn(kvSlots),
		recurrentCkpt: recurrentCkpt{ckptSlot: -1}}
	r.chainEmbBase = residentNeedBytes(m, b.plan) + int64(kvSlots-1)*metalSlotBytes(m, b.plan) // every slot's KV and recurrent state
	r.chainEmbGuardOff = modelKnob(m, "GOINFER_NO_RESIDENT_MEM_GUARD") != ""
	if r.ctxCap, err = resolveMetalCtxCap(m, b.plan); err != nil {
		return err
	}
	b.bv, b.pipe, b.archive, b.r, b.attnSoftcap = bv, pipe, arch, r, attnSoftcap
	return nil
}

// bindPipelines creates the decode, batched-step and head pipelines every build takes, and the lane and flag fields they pick
// (the q4k lane, the pairwise rope, the KV precision), from the shape the program resolved.
func (b *residentBuild) bindPipelines() {
	m, r, bv, pipe, shape, V := b.m, b.r, b.bv, b.pipe, b.shape, b.r.V
	attnSoftcap := b.attnSoftcap
	r.pRms, r.pQv, r.pGemv = pipe("rmsnorm_quant"), pipe("quant_vec"), pipe("gemv_w4a8_coal")
	r.pGemvResid = pipe("gemv_w4a8_resid")
	r.pSA, r.pSABias, r.pSAResid = pipe("gemv_w4a8_sa"), pipe("gemv_w4a8_sa_bias"), pipe("gemv_w4a8_sa_resid")
	r.pRmsF16 = pipe("rmsnorm_f16_act")
	r.pF32ToF16 = pipe("f32_to_f16")
	r.pSAf16, r.pSAf16Bias = pipe("gemv_w4f16_sa"), pipe("gemv_w4f16_sa_bias")
	r.pQmvF16BiasExact, r.pQmvF16Resid, r.pQmvF16Swiglu = pipe("gemv_w4f16_qmv_bias_exact"), pipe("gemv_w4f16_qmv_resid"), pipe("gemv_w4f16_qmv_swiglu")
	r.decodeLaneW4F16 = !strings.EqualFold(strings.TrimSpace(modelKnob(m, "GOINFER_METAL_DECODE_LANE")), "w4a8")
	if r.q4kLane = m.Quant() == "q4k"; r.q4kLane {
		r.decodeLaneW4F16 = false
		r.q4kR, r.w8F32R = q4kGemvRows, w8F32GemvRows
		qr, wr := fmt.Sprint(q4kGemvRows), fmt.Sprint(w8F32GemvRows)
		r.pQ4K, r.pQ4KResid, r.pQ4KBias = pipe("gemv_q4k_f32_rows"+qr), pipe("gemv_q4k_f32_resid_rows"+qr), pipe("gemv_q4k_f32_bias_rows"+qr)
		r.pW8F32, r.pW8F32Resid, r.pW8F32Bias = pipe("gemv_w8_f32_rows"+wr), pipe("gemv_w8_f32_resid_rows"+wr), pipe("gemv_w8_f32_bias_rows"+wr)
		r.pRmsF32Out, r.pSwF32 = pipe("rmsnorm_f32_out"), pipe("swiglu_f32")
		r.pRmsF32OutRows, r.pSwF32Rows = pipe("mc3_rmsnorm_f32_out_rows"), pipe("mc3_swiglu_f32_rows")
		for k, p := range map[string]*[3]Pipeline{"q5k": &r.pQ5K, "q6k": &r.pQ6K} {
			R := map[string]int{"q5k": q5kGemvRows, "q6k": q6kGemvRows}[k]
			*p = [3]Pipeline{pipe(fmt.Sprintf("gemv_%s_f32_rows%d", k, R)), pipe(fmt.Sprintf("gemv_%s_f32_resid_rows%d", k, R)), pipe(fmt.Sprintf("gemv_%s_f32_bias_rows%d", k, R))}
		}
		for B := 1; B <= batchMaxSeqs; B++ {
			r.pQ4KRows[B], r.pW8F32Rows[B] = pipe(fmt.Sprintf("mc3_gemv_q4k_f32_rows%d", B)), pipe(fmt.Sprintf("mc3_gemv_w8_f32_rows%d", B))
			r.pQ5KRows[B], r.pQ6KRows[B] = pipe(fmt.Sprintf("mc3_gemv_q5k_f32_rows%d", B)), pipe(fmt.Sprintf("mc3_gemv_q6k_f32_rows%d", B))
		}
	}
	r.pAttnFA, r.pAttnFACombine = pipe("attention_fa"), pipe("attention_fa_combine")
	r.pAttnFARows, r.pAttnFACombineRows = pipe("mc3_attention_fa_rows"), pipe("mc3_attention_fa_combine_rows")
	r.decodeAttnFA = metalAttnFAEnabled(modelKnob(m, "GOINFER_METAL_ATTN_FA"))
	r.faHD96, r.faHD96Default = m.FlashDecodeHD96(), m.FlashDecodeHD96Default()
	r.pArgFinish = pipe("argmax_finish")
	r.pArgRowsPart = pipe("argmax_rows_part") // E-P08: the batched step's greedy rows (batch.go)
	r.pEmbedGather = pipe("embed_gather_i8")
	// gemv_w4a8_bias and gemv_w4a8_sa_amax are not built: nothing dispatches them (ForwardArgmax uses the int8
	// pGemvW8Amax head; the profiler builds gemv_w4a8_bias locally). If gemv_w4a8_sa_amax is wired, it needs an
	// N/row>=N guard (see the note on the kernel in kernels.go): it is a reduction, so mask the logit to -INF, do
	// not early-return past the barrier.
	r.pRope, r.pRope2, r.pKv, r.pAttn = pipe("rope"), pipe("rope2"), pipe("kv_store"), pipe("attention")
	// Pairwise rope: a GPT-J pairwise family (Cohere, Command-R7B, Aya,
	// GLM-OCR) binds the pairwise twins into the same fields, so no dispatch site changes; every other family keeps these.
	if r.pairwiseRoPE = bv.PairwiseRoPE() || m.Weights().Arch.Llama4 != nil; r.pairwiseRoPE {
		r.pRope, r.pRope2 = pipe("rope_pw"), pipe("rope2_pw")
	}
	r.pSw, r.pRes = pipe("swiglu_quant"), pipe("residual")
	r.pLayerScale = pipe("layer_scale")
	if P := bv.Gemma4PLEDim(); P > 0 {
		r.pPLEGeluMul, r.pleP = pipe("ple_gelu_mul"), P
	}
	r.pRmsRows, r.pQvRows = pipe("mc3_rmsnorm_quant_rows"), pipe("mc3_quant_vec_rows")
	r.pSwRows, r.pRope2Rows = pipe("mc3_swiglu_quant_rows"), pipe("mc3_rope2_rows")
	r.pKvRows, r.pAttnRows = pipe("mc3_kv_store_rows"), pipe("mc3_attention_rows")
	r.pQKNormRows = pipe("mc3_qk_norm_rows")
	r.pMoeBatch[2], r.pMoeBatch[4] = pipe("moe_batch_gemv2"), pipe("moe_batch_gemv4")
	r.pMoeCombine, r.pMoeCombineAcc = pipe("moe_batch_combine"), pipe("moe_batch_combine_acc")
	r.pGemvW8, r.pGemvW8Amax = pipe("gemv_w8a8_coal"), pipe("gemv_w8a8_amax")
	r.pW8Body, r.pW8BodyResid = pipe("gemv_w8a8_body"), pipe("gemv_w8a8_body_resid")
	if r.q4kLane { // the same buffer order and launch shapes, f32 activations: every head dispatch site runs unchanged
		r.pGemvW8, r.pGemvW8Amax = pipe("gemv_w8f32_head"), pipe("gemv_w8f32_amax")
	}
	r.pCopyVec = pipe("copy_f32")
	r.pCopyU32 = pipe("copy_u32")
	// Device Gumbel-max sampler over r.logits (the same buffer pGemvW8 writes for
	// forwardLogits/ForwardEmbPipe) — see gumbel_sample.go. Always built, sized once for V.
	r.pGumbel1, r.pGumbel2 = pipe("gumbel_stage1"), pipe("gumbel_stage2")
	r.gumbelNB = gumbelBlocks(V)
	r.pQKNorm, r.pRmsF32 = pipe("qk_norm"), pipe("rmsnorm_f32")
	r.pDnQSplit = pipe("delta_qsplit")
	r.pDnAttnGate, r.pAttnGateHead = pipe("delta_attn_gate"), pipe("delta_attn_gate_head")
	r.pAttnGateSoftplus, r.pAttnGateSoftplusHead = pipe("attn_gate_softplus"), pipe("attn_gate_softplus_head")
	r.embedNorm, r.embedNormEps = m.Weights().Arch.EmbedNorm, m.Weights().Arch.EmbedNormEps
	r.qkNorm = shape.QKNorm
	r.qkNormWhole = shape.QKNormWhole // Olmo 3/Olmo Hybrid
	r.sandwich = shape.Sandwich
	r.attnSoftcap = attnSoftcap
	r.postOnly = shape.PostOnly // Olmo 3/Olmo Hybrid
	r.pLayerNorm, r.pActQuant = pipe("layernorm_quant"), pipe("act_quant")
	r.pLoraDelta = pipe("lora_delta") // G3/P-11: compute-time LoRA, down+up fused into one kernel
	r.pSABiasResid, r.pCoalBiasResid = pipe("gemv_w4a8_sa_bias_resid"), pipe("gemv_w4a8_resid_bias")
	r.layerNorm = shape.LayerNorm
	r.parallelBlock = shape.Parallel  // Cohere/Command-R + Cohere2/Command-R7B
	r.logitScale, _ = bv.LogitScale() // ok=false ⇒ 1, already finalizeLogits's no-op value
	r.nonGatedMLP = shape.NonGated
	if r.nonGatedMLP {
		r.pNgActRows = pipe("nongated_act_rows_f16")
	}
	r.outBias = shape.OutBias
	r.learnedPos = shape.LearnedPos
	r.attnSink = bv.HasAttnSinks()
	if alpha, limit, isGptOss := bv.GptOssAct(); isGptOss {
		r.gptossAlpha, r.gptossLimit = float64(alpha), float64(limit)
	}
	// The f32 KV path (kv_store_f32, attention_f32) runs when the resolver delivers f32: on an explicit --kv f32, never for auto
	// (a matched-input confirmer showed f16 versus f32 KV storage is not what degrades Gemma's contexts,
	// docs/code-notes/metal.md#buildResident.kvF32). Every fast path declines it by name.
	// The resolver's answer, not the raw request (decoder.ResolveKV). It names the GQA K/V cache; an MLA model's latent is f32
	// whatever it says (metal/mla.go), so neither flag applies there.
	kvDelivered := m.KVDeliveredFor("metal")
	if _, isMLA := m.BackendView().MLA(); isMLA {
		kvDelivered = ""
	}
	r.kvF32 = kvDelivered == "f32"
	if r.kvF32 {
		r.pKv, r.pAttn = pipe("kv_store_f32"), pipe("attention_f32")
		r.pKvRows, r.pAttnRows = pipe("mc3_kv_store_f32_rows"), pipe("mc3_attention_f32_rows")
	}
	r.kvI8 = kvDelivered == "i8"
	if r.kvI8 {
		r.pKvI8, r.pAttnI8 = pipe("kv_store_i8"), pipe("attention_i8")
		r.pKvI8Rows, r.pAttnI8Rows = pipe("mc3_kv_store_i8_rows"), pipe("mc3_attention_i8_rows")
	}
}

// buildMixers builds the model-level state of the MoE, Gemma 4 MoE, Gated-DeltaNet, Mamba-2 and MLA mixers, and their pipelines, for the
// families that have them (each is nil otherwise), and reads the gated-MLP activation and sliding window the decode shape takes. It sets b.addOne
// and b.win.
func (b *residentBuild) buildMixers() error {
	m, d, r, pipe := b.m, b.d, b.r, b.pipe
	H, nL := r.H, r.nL
	var err error
	// Gated-MLP activation: ordinals ARE decoder.ActKind's iota (0=GELU-tanh, 1=SiLU), so this
	// passes straight through to glu_act. Gemma is GeGLU; everything else admitted is SwiGLU.
	addOne := uint32(0)
	if m.BackendView().RMSAddOne() {
		addOne = 1
	}
	win := max(m.BackendView().SlidingWindow(), 0)                // 0 = full causal; Mistral is all-local with this window
	if r.moe, err = buildMoE(d, m, b.plan, pipe, H); err != nil { // nil for a dense (or gemma4-MoE) model; error ⇒ decline
		return err
	}
	if r.g4moe, err = buildGemma4MoE(d, m, b.plan, pipe, H, nL); err != nil { // Gemma-4 enable_moe_block; nil otherwise; error ⇒ decline
		return err
	}
	if r.ink, err = buildInkling2(d, m, b.plan, pipe, H, nL, r.preciseMath); err != nil { // Inkling 2; nil otherwise; error ⇒ decline
		return err
	}
	if r.q4, err = buildQwen4(d, m, b.plan, pipe, H, nL, r.preciseMath); err != nil { // Qwen4-MoE; nil otherwise; error ⇒ decline
		return err
	}
	if r.dnet, err = buildDeltaNet(d, m, pipe); err != nil {
		return err
	}
	if err = r.initKDA(m, pipe); err != nil {
		return err
	}
	if r.sconv, err = buildShortConv(m); err != nil {
		return err
	}
	if r.sconv != nil {
		r.pScStep = pipe("short_conv_step")
	}
	if r.mamba, err = buildMamba(m); err != nil {
		return err
	}
	if r.mamba != nil {
		r.buildMambaPipes(pipe)
	}
	if r.mla, err = buildMLA(m, r.nH, H); err != nil {
		return err
	}
	if r.mla != nil {
		r.pMlaStore, r.pMlaHeadMV, r.pMlaQRope, r.pMlaAttn = pipe("mla_store"), pipe("mla_head_mv"), pipe("mla_qrope"), pipe("mla_attn")
		r.mlaS = buildMLAScratch(d, m)
	}
	if r.dnet != nil {
		r.pDnConv, r.pDnGates, r.pDnNorm, r.pDnRule, r.pDnGNorm = pipe("delta_conv"), pipe("delta_gates"), pipe("delta_norm"), pipe("delta_rule"), pipe("delta_gnorm")
		r.pDnConvSeq, r.pDnGatesRows, r.pDnNormRows, r.pDnRuleSeq, r.pDnGNormRows, r.pDnProjW8Rows = pipe("delta_conv_seq"), pipe("delta_gates_rows"), pipe("delta_norm_rows"), pipe("delta_rule_seq"), pipe("delta_gnorm_rows"), pipe("delta_proj_w8_rows")
		r.pDnRuleSeqTG, r.pDnConvSeqReg = pipe("delta_rule_seq_tg"), pipe("delta_conv_seq_reg")
		r.pDnConvF32Spec, r.pDnRuleSeqTGSpec = pipe("delta_conv_f32_spec"), pipe("delta_rule_seq_tg_spec")
	}
	b.addOne, b.win = addOne, win
	return nil
}

// selectLanes decides which weight lane the build takes (native int8, int4-with-int8-attention, the q4k lane) and whether the batched prefill
// pass is admitted, and declines a model none of them can run. It opens the q4k lane's K-quant reader into b.kq, which buildResident closes.
func (b *residentBuild) selectLanes() error {
	m, r, pipe := b.m, b.r, b.pipe
	var err error
	// Native int8: a dense model whose body projections are all int8 runs
	// them as W8A8 instead of re-quantizing them to int4. The int4-only paths cannot read those buffers, so they are
	// off for it: the f16 lane here, the rows-per-simdgroup kernels and the batched step below. The batched prefill pass reads
	// them through its W8 tiles (gemm_w8f16_*).
	r.w8 = w8Eligible(m, r)
	if r.w8 && r.moe != nil { // slice 4: the experts' GEMVs on their int8 weights (buildMoELayer uploads them as int8)
		r.moe.w8 = true
		r.moe.pGU, r.moe.pDownWacc = pipe("gemv_w8a8_moe"), pipe("gemv_w8a8_moe_wacc")
		r.moe.guR, r.moe.downR = 0, 0
		if moeExpertRowsOn { // the int8 expert GEMVs' rows form (gemv_w8a8_moe_rows), where the row counts admit it
			if R := gemvRowsFor(2*r.moe.inter, 4); R > 0 {
				r.moe.pGU, r.moe.guR = pipe(fmt.Sprintf("gemv_w8a8_moe_rows%d", R)), R
			}
			if R := gemvRowsFor(r.H, 4); R > 0 {
				r.moe.pDownWacc, r.moe.downR = pipe(fmt.Sprintf("gemv_w8a8_moe_wacc_rows%d", R)), R
			}
		}
		r.moe.kSlots = false // the k-slot kernels read int4
	}
	r.w8Attn = !r.w8 && w8AttnEligible(m, r)
	if r.q4kLane {
		r.w8, r.w8Attn = false, false
		if !q4kNativeOffForTest {
			if b.kq, err = m.OpenKQuant(); err != nil {
				return err
			}
		}
	}
	if r.w8Attn {
		r.decodeLaneW4F16 = false // the f16 lane reads int4 attention weights
	}
	if why := f32Projection(m); why != "" {
		// An f32 load reaches here only when f32 was asked for; this backend runs int4 or int8 weights and does not
		// quantize them behind the request. A clear decline instead of
		// int4Concat's panic on an f32 kind.
		return fmt.Errorf("weights loaded at f32 (%s); metal runs int4 or int8 weights: load with -quant int4 or int8int8 to use the GPU", why)
	}
	if r.w8 {
		r.decodeLaneW4F16 = false
	}
	// prefillOK is derived, not hand-listed: the f16 prefill kernels implement exactly the features in
	// prefillFeatures, so a model needing more (MoE never packs the dense FFN buffers at all) declines prefill and
	// falls back to the sequential Forward loop. Admission by prefillFeatures alone is not enough, so these are
	// declined explicitly:
	// - Per-layer geometry. PrefillLast reads r.layers[0].geom once and reuses it for every layer's rope and
	//   attention dims. That is right for every uniform-geometry family (Gemma 3's dual-base RoPE keeps head_dim
	//   uniform) but not for Gemma 4's local/global split (head_dim 256 versus 512). Check !m.HasPerLayerGeometry()
	//   directly: decoder.Model.PerLayerGeomOK("metal") answers whether Metal's decode path supports per-layer
	//   geometry, so it would wrongly clear Gemma 4.
	// - Gemma 4's enable_moe_block (parallel dense||MoE FFN, residLayer.g4moe, encodeGemma4MoEFFN) is a third FFN
	//   shape that PrefillLast's L.moe != nil branch does not cover. Geometry does not catch it, so it is checked
	//   directly.
	// - A paged generic MoE: its per-layer expGuW/expGuS/expDW/expDS buffers are zero-value (the weights live in the
	//   slot pool), but both of PrefillLast's MoE paths (the row loop's non-paged encodeMoERoute/encodeMoEExperts pair
	//   and the expert-major pass) read those stacked buffers unconditionally.
	// - An int8 KV cache (-kv i8). The prefill kernels write K/V with kv_store_f16 (half per element at pos*kvDim)
	//   and PrefillLast's attention reads half, but the int8 cache is one byte per element with separate scale
	//   buffers: every position would land in the wrong layout, and positions at or past ctxCap/2 would write past
	//   the buffer. Such a model takes the sequential path, whose decode kernels write and read the int8 cache.
	// - A Gated-DeltaNet hybrid takes the pass only with dnetPrefillOn, and only in the shape prefill_deltanet.go
	//   implements: Qwen3.5's pre-norm layers, no LayerNorm bias. Olmo Hybrid (postOnly) stays sequential.
	missing := m.MissingResidentFeatures(prefillFeatures)
	dnetOK := r.recurrentPrefillOK()
	if r.dnet != nil && dnetOK {
		missing = slices.DeleteFunc(missing, func(f darch.ResidentFeature) bool { return f == darch.FeatDeltaNet })
	}
	if r.mamba != nil && dnetOK {
		missing = slices.DeleteFunc(missing, func(f darch.ResidentFeature) bool { return f == darch.FeatSSM })
	}
	if r.nonGatedMLP && !slices.ContainsFunc(m.Weights().Layers, func(lw darch.LayerWeights) bool { return len(lw.DownBias) > 0 }) {
		// The pass's non-gated MLP takes a relu² activation and no down-projection bias (another activation stays
		// missing on its own feature). This runs before r.layers is built, so it reads the weights, not residLayer.downBiasSet.
		missing = slices.DeleteFunc(missing, func(f darch.ResidentFeature) bool {
			return f == darch.FeatNonGatedMLP || f == darch.FeatNonGatedReLU2
		})
	}
	if r.q4kLane && !r.q4kLaneShapeOK() {
		return fmt.Errorf("metal: --quant q4k runs on Metal for the plain dense pre-norm shape only (Phi-3, Llama); this family has a variant the q4k lane does not cover")
	}
	r.ksd7Old = ksd7OldDequantForTest
	r.prefillOK = len(missing) == 0 && !m.HasPerLayerGeometry() &&
		!(r.moe != nil && r.moe.paged) && dnetOK && !r.kvF32 &&
		!r.attnSink && // gpt-oss's sink and clamped, biased SwiGLU are in no prefill kernel; explicit, so a feature-map edit cannot admit it
		m.Weights().Arch.Llama4 == nil && // Llama 4 runs sequential Metal decode (post-RoPE QKL2, NoPE AttnTemp, chunked attn, input-scaled MoE)
		prefillStepsDecline(m.Program()) == "" // a step with no batched block: MLA's latent attention, Gemma 4's MoE block

	return nil
}

// uploadLayers creates the command queue, uploads the embedding, every layer's weights and norms, and allocates each layer's KV pool,
// and checks that every layer's declared KV rows are what the build holds. It sets b.w, b.alias and the widest-layer sizes the scratch is cut to.
func (b *residentBuild) uploadLayers() error {
	m, d, r, bv := b.m, b.d, b.r, b.bv
	nL := r.nL
	r.q = d.NewCommandQueue()

	w := bv.Weights()
	r.embed = &w.Embed
	if r.learnedPos {
		r.posEmbed = bv.PosEmbed()
	}
	// Whether THIS family's LayerNorm carries a bias (GPT-2) or not (Cohere) — a per-arch
	// constant, so layer 0's presence/absence decides it for every layer.
	if r.layerNorm && len(w.Layers) > 0 {
		r.layerNormBias = len(w.Layers[0].PreAttnNormBias) > 0
	}
	alias := newWeightAlias(m) // on for a .giw-mapped model unless GOINFER_METAL_ALIAS=0
	if r.g4moe != nil {
		r.g4moe.alias = alias
	}
	if r.moe != nil {
		r.moe.alias = alias
	}
	if r.ink != nil {
		r.ink.alias = alias
	}
	if r.q4 != nil {
		r.q4.alias = alias
	}
	// The native int8 path uploads int8 weights as int8: every projection on r.w8, the attention ones on r.w8Attn
	// (int4mix, whose FFN stays int4). Anything else re-quantizes an int8 weight to int4.
	upload := func(d *Device, a *weightAlias, wm *linalg.WeightMat) (Buffer, Buffer, error) {
		if _, _, _, ok := wm.Int8(); ok && (r.w8 || r.w8Attn) {
			return int8BufAOn(mem.LineDense, d, a, wm)
		}
		return int4BufAOn(mem.LineDense, d, a, wm)
	}
	mk := func(wm *linalg.WeightMat) (Buffer, Buffer) {
		if r.q4kLane { // the lane uploads its own segments (q4kLaneProj, below)
			return Buffer{}, Buffer{}
		}
		q, s, e := upload(d, alias, wm)
		if e != nil {
			panic(e)
		}
		return q, s
	}
	// fuse uploads a fused group (QKV, gate|up): int4ConcatA, or int8Concat on the native int8 path.
	fuse := func(wms ...*linalg.WeightMat) (Buffer, Buffer) {
		if r.q4kLane {
			return Buffer{}, Buffer{}
		}
		if _, _, _, ok := wms[0].Int8(); ok && (r.w8 || r.w8Attn) {
			return int8ConcatOn(mem.LineDense, d, alias, wms...)
		}
		return int4ConcatAOn(mem.LineDense, d, alias, wms...)
	}
	r.layers = make([]residLayer, nL)
	r.kc, r.vc = make([]Buffer, nL), make([]Buffer, nL)
	r.kvSlotBytes = make([]int, nL)
	r.kvNullBytes = make([]int, nL)
	if r.kvI8 {
		r.ks, r.vs = make([]Buffer, nL), make([]Buffer, nL)
	}
	// Per-layer attention geometry, deduped by value (geom.go). Uniform families resolve every
	// layer to one geom; Gemma 4's local/global interleave resolves to two. maxNHhd/maxKvDim size
	// the shared per-token scratch to the widest layer (== the model shape for a uniform family).
	geomCache := map[[5]int]*attnGeom{}
	q35, dnetOK := m.BackendView().Qwen35()
	attnGate := q35.AttnGate
	b.w, b.alias, b.mk, b.fuse, b.geomCache, b.attnGate, b.dnetOK = w, alias, mk, fuse, geomCache, attnGate, dnetOK
	if r.ink != nil {
		if err := r.ink.uploadPhysLayers(d, m, w); err != nil {
			return err
		}
	}
	if r.q4 != nil {
		if err := r.q4.uploadFinalMixer(d); err != nil {
			return err
		}
	}
	for l := range nL {
		if err := b.buildLayer(l); err != nil {
			return err
		}
	}
	for l := range r.layers { // a layer with no pool of its own declares no row: the plan prices what the build holds
		if r.kc[l] == (Buffer{}) && !r.layers[l].kvShared {
			if _, e := kvCheckRows(l, m.LayerBuffers(l), kvLayerWant{}); e != nil {
				return e
			}
		}
	}
	return nil
}

// buildLayer uploads layer l's weights and norms and allocates its KV pool, as the mixer and FFN kinds it carries ask. It grows the
// widest-layer sizes on b that the shared scratch is cut to.
func (b *residentBuild) buildLayer(l int) error {
	lv := b.bv.Layer(l)
	mixer, hasFFN := lv.Ops()
	lb := &layerBuild{l: l, lw: &b.w.Layers[l], lv: lv, mixer: mixer, hasFFN: hasFFN, isAttn: mixer == decoder.MixerAttention}
	lb.L.ffn = hasFFN
	if err := b.buildWeights(lb); err != nil {
		return err
	}
	lb.L.loopNorm = b.loopNormAfter(l)
	if err := b.buildAttnKV(lb); err != nil {
		return err
	}
	b.r.layers[l] = lb.L
	return nil
}

// layerBuild is one layer's state through buildLayer's phases: its weights and view, the layer being built, and what the
// mixer phase decides for the geometry phase.
type layerBuild struct {
	l              int
	lw             *darch.LayerWeights
	lv             decoder.ResidentLayerView
	L              residLayer
	mixer          decoder.ResidentMixer
	hasFFN, isAttn bool
	shared         bool // a looped decoder's later visit: L already holds its first visit's weight buffers (buildWeights)
	kEqV           bool // false for isDelta (no geometry) and qGate (this family never has K=V); set by buildMixer otherwise
}

// uploadScaledOProj uploads OProj with a non-alias writable scale buffer and folds residMul into its scales in place.
func (b *residentBuild) uploadScaledOProj(wm *linalg.WeightMat, residMul float32) (Buffer, Buffer, error) {
	if _, _, _, isI8 := wm.Int8(); isI8 && (b.r.w8 || b.r.w8Attn) {
		w, s, err := int8BufAOn(mem.LineDense, b.d, b.alias, wm)
		if err != nil {
			return Buffer{}, Buffer{}, err
		}
		sc := s.Floats()
		for i, v := range sc {
			sc[i] = v * residMul
		}
		return w, s, nil
	}
	w, s, err := int4BufWritableScalesOn(mem.LineDense, b.d, b.alias, wm)
	if err != nil {
		return Buffer{}, Buffer{}, err
	}
	sc := s.U16s()
	for i, h := range sc {
		sc[i] = kernels.F32ToF16(linalg.F16ToF32(h) * residMul)
	}
	return w, s, nil
}

// buildMixer uploads the layer's mixer: a DeltaNet, Mamba-2 or MLA block, a gated or plain attention's projections and
// qk-norms, and an attention layer's sinks. An MLA layer's latent KV pool is allocated here.
func (b *residentBuild) buildMixer(lb *layerBuild) error {
	m, d, r, bv := b.m, b.d, b.r, b.bv
	H, kvSlots := r.H, b.kvSlots
	mk, fuse, alias := b.mk, b.fuse, b.alias
	l, lw, lv, L, mixer, isAttn := lb.l, lb.lw, lb.lv, &lb.L, lb.mixer, lb.isAttn
	isDelta := b.dnetOK && mixer == decoder.MixerDeltaNet
	if isDelta {
		// Gated-DeltaNet mixer layer (deltanet.go): no KV cache or attention geometry.
		DL, e := buildDeltaNetLayer(d, m, l, r.dnet, mk)
		if e != nil {
			return e
		}
		L.delta = DL
	} else if mixer == decoder.MixerKDA {
		KL, e := buildKDALayer(d, m, l, r.kda, mk)
		if e != nil {
			return e
		}
		L.kda = KL
	} else if mixer == decoder.MixerShortConv {
		if r.sconv == nil {
			return fmt.Errorf("metal: layer %d is a short-conv layer but the model gives no LFM2 geometry", l)
		}
		SL, e := buildShortConvLayer(d, m, b.alias, l, H, r.sconv)
		if e != nil {
			return e
		}
		L.sconv = SL
	} else if mixer == decoder.MixerMamba {
		// Mamba-2 mixer layer (mamba.go): no attention projections, no KV cache, no geometry, as for DeltaNet.
		if r.mamba == nil {
			return fmt.Errorf("metal: layer %d is a Mamba-2 layer but the model gives no Mamba geometry", l)
		}
		ML, e := buildMambaLayer(d, m, b.alias, l, H, r.mamba)
		if e != nil {
			return e
		}
		L.mamba = ML
	} else if mixer == decoder.MixerMLA {
		// MLA (mla.go): the latent rows are this layer's KV cache, in kc with its slots as for attention (vc aliases kc).
		if r.mla == nil {
			return fmt.Errorf("metal: layer %d is an MLA layer but the model gives no MLA geometry", l)
		}
		ML, e := buildMLALayer(d, m, b.alias, l, H, r.mla)
		if e != nil {
			return e
		}
		L.mla = ML
		lat, e := kvCheckRows(l, m.LayerBuffers(l), kvLayerWant{latent: r.mla.latDim})
		if e != nil {
			return e
		}
		r.kvNullBytes[l] = kvmgr.BlockRows * lat * 4
		kvBytes := kvBlocksFor(r.ctxCap) * r.kvNullBytes[l]
		r.kvContig = true
		r.kvSlotBytes[l] = kvBytes
		r.kc[l] = byteBufOn(mem.LineKV, d, r.kvNullBytes[l]+kvBytes*kvSlots)
		r.vc[l] = r.kc[l]
	} else if mixer == decoder.MixerInkling2 {
		if r.ink == nil {
			return fmt.Errorf("metal: layer %d is an Inkling 2 visit but the model gives no Inkling 2 state", l)
		}
		IL, e := buildInkling2VisitLayer(d, m, l, r.ink)
		if e != nil {
			return e
		}
		L.ink = IL
		kw, e := kvCheckRows(l, m.LayerBuffers(l), kvLayerWant{kvDim: r.ink.kvDim, nKV: r.ink.nKV})
		if e != nil {
			return e
		}
		blocks := kvBlocksFor(r.ctxCap)
		r.kvNullBytes[l] = kvmgr.BlockRows * kw * r.kvElemBytes()
		kvBytes := blocks * r.kvNullBytes[l]
		r.kvContig = true
		r.kvSlotBytes[l] = kvBytes
		r.kc[l] = byteBufOn(mem.LineKV, d, r.kvNullBytes[l]+kvBytes*kvSlots)
		r.vc[l] = byteBufOn(mem.LineKV, d, r.kvNullBytes[l]+kvBytes*kvSlots)
		if r.kvI8 {
			scaleFloats := (1 + blocks*kvSlots) * kvmgr.BlockRows * r.ink.nKV
			r.ks[l] = d.NewBufferLenOn(mem.LineKV, scaleFloats)
			r.vs[l] = d.NewBufferLenOn(mem.LineKV, scaleFloats)
		}
	} else if mixer == decoder.MixerQwen4 {
		if err := b.buildQwen4Mixer(lb); err != nil {
			return err
		}
	} else if mixer == decoder.MixerNone {
		// A feed-forward-only block (Nemotron-H's MLP): no mixer to build.
	} else if b.dnetOK && b.attnGate {
		// The same family's gated softmax layer (qwen3_5, qwen3_5_moe, qwen3_next), not every b.dnetOK family: Olmo
		// Hybrid's full-attention layer is olmo3's plain scheme (AttnGate=false) and takes the ordinary branch below.
		// Its q/k/v/o live off qattn, not lw.QProj/KProj/VProj/OProj, and q_proj is double width: [query || gate] per
		// head, interleaved, not two concatenated blocks; treated as an ordinary q_proj it yields plausible logits
		// from the wrong tensor. So the fused QKV path does not apply: K||V still fuse into L.qkvW (2-way), and Q is a
		// separate double-width projection (L.dnQw/dnQs), split on the activation at encode time (delta_qsplit),
		// because slicing rows out of a quantized int4 bundle with per-group scales is real surgery.
		qP, kP, vP, oP, qN, kN := lv.Qwen35AttnWeights()
		if len(qN) == 0 || len(kN) == 0 {
			return fmt.Errorf("metal: layer %d: qwen35 softmax layer has empty q_norm/k_norm "+
				"(%d/%d) — the loader did not populate them for this container", l, len(qN), len(kN))
		}
		L.qGate = true
		L.dnQw, L.dnQs = mk(qP)
		L.qkvW, L.qkvS = int4ConcatAOn(mem.LineDense, d, alias, kP, vP) // K‖V fused (Q handled separately above)
		L.oW, L.oS = mk(oP)
		L.qNorm, L.kNorm = NewBufferFloatsOn(mem.LineDense, d, qN), NewBufferFloatsOn(mem.LineDense, d, kN)
	} else {
		// The ordinary plain-attention layer: every layer that is neither DeltaNet nor qGate, including a b.dnetOK
		// family's full-attention layer when AttnGate is false (Olmo Hybrid). lw.QProj/KProj/VProj/OProj/QNorm/KNorm
		// are read normally.
		//
		// K=V (attention_k_eq_v, Gemma 4 global layers): no v_proj; V = v_norm(the raw k_proj output). The V slot is
		// fused with k_proj (the fused projection yields qkv=[Q|K_raw|K_raw]); at encode time (encodeTrunkInto) the V
		// slot is scale-less-v_norm'd and left un-roped, while the K slot gets k_norm and RoPE. This is a build-time
		// weight-layout difference, so the value-independent ForwardEmbPipe pre-encode stays correct (see geom.kEqV).
		// False (and a no-op) for every family without K=V layers.
		lb.kEqV = lv.VFromK()
		if src := lv.KVSrc(); src != l {
			// Gemma 4 E-model KV-shared layer: the checkpoint has no k_proj/v_proj/k_norm here; it attends
			// over layer src's keys and values. Q-only projection; kEqV does not apply (no K of its own).
			if src < 0 || src >= l {
				return fmt.Errorf("metal: layer %d: KV source %d is not an earlier layer", l, src)
			}
			if g4KVSrcOffForTest { // planted defect (3): the previous owning layer of the same attention type, if any
				for j := src - 1; j >= 0; j-- {
					if bv.Layer(j).KVSrc() == j && bv.Layer(j).IsLocal() == bv.Layer(src).IsLocal() {
						src = j
						break
					}
				}
			}
			L.kvShared, L.kvSrc, lb.kEqV = true, src, false
			L.qkvW, L.qkvS = fuse(&lw.QProj)
		} else if lb.kEqV {
			L.qkvW, L.qkvS = int4ConcatOn(mem.LineDense, d, &lw.QProj, &lw.KProj, &lw.KProj) // V slot = raw k_proj
		} else {
			L.qkvW, L.qkvS = fuse(&lw.QProj, &lw.KProj, &lw.VProj) // fused QKV
		}
		if g, ok := bv.Granite(); ok && g.ResidMul != 0 && g.ResidMul != 1 && !r.q4kLane {
			var oe error
			if L.oW, L.oS, oe = b.uploadScaledOProj(&lw.OProj, float32(g.ResidMul)); oe != nil {
				return oe
			}
		} else {
			L.oW, L.oS = mk(&lw.OProj)
		}
		if lw.GProj.Rows() > 0 {
			if lw.GProj.Kind() == "f32" {
				qm, qerr := quantizeShortConvMat(&lw.GProj)
				if qerr != nil {
					return qerr
				}
				var berr error
				if L.gW, L.gS, berr = int8BufOn(mem.LineDense, d, &qm); berr != nil {
					return berr
				}
				L.gW8 = true
			} else {
				L.gW, L.gS = mk(&lw.GProj)
			}
			L.gRows = lw.GProj.Rows()
		}
		if r.outBias {
			L.oBias = NewBufferFloatsOn(mem.LineDense, d, lw.OBias)
		}
		if r.qkNorm { // Qwen3 per-head Q/K norm weights [hd] — qGate layers set these above instead
			// QKNormWhole (Olmo 3/Olmo Hybrid): the resident kernel launch that reproduces
			// this collapses the grid to one Q block + one K block sized from a SINGLE hd
			// argument (encodeAttention), which is only correct when nH==nKV (MHA). Decline
			// rather than silently mis-normalize a hypothetical future GQA family.
			if r.qkNormWhole {
				if nKVL := lv.KVHeads(); r.nH != nKVL {
					return fmt.Errorf("metal: layer %d: arch claims QKNormWhole but nH=%d != nKV=%d — the resident whole-vector kernel launch requires MHA", l, r.nH, nKVL)
				}
			}
			L.qNorm = NewBufferFloatsOn(mem.LineDense, d, lw.QNorm)
			if L.kvShared {
				L.kNorm = L.qNorm // bound, never read: a shared layer's qk_norm grid covers the Q heads only
			} else {
				L.kNorm = NewBufferFloatsOn(mem.LineDense, d, lw.KNorm)
			}
		}
	}
	if isAttn {
		// attention always dispatches L.attnSinks/L.uHasSink (unlike L.invf, which is only bound
		// when the rope dispatch itself runs) — every family needs a VALID buffer bound, gated by
		// the flag, so non-gpt-oss gets a real but unused 1-element dummy, not a zero Buffer.
		if r.attnSink {
			L.attnSinks = NewBufferFloatsOn(mem.LineDense, d, lw.AttnSinks)
		} else {
			L.attnSinks = NewBufferFloatsOn(mem.LineDense, d, []float32{0})
		}
	}
	return nil
}

// buildFFN uploads the layer's feed-forward block (Gemma 4's dense||MoE, a generic MoE, a non-gated MLP or a dense
// SwiGLU) and, on the q4k lane, its projections' Q4_K segments.
func (b *residentBuild) buildFFN(lb *layerBuild) error {
	m, d, r := b.m, b.d, b.r
	mk, fuse, kq := b.mk, b.fuse, b.kq
	l, lw, lv, L, hasFFN, isAttn, kEqV := lb.l, lb.lw, lb.lv, &lb.L, lb.hasFFN, lb.isAttn, lb.kEqV
	g4b, isG4MoE := decoder.Gemma4MoEResidentBundle{}, false
	if r.g4moe != nil {
		g4b, isG4MoE = lv.Gemma4MoEBundle()
	}
	switch {
	case !hasFFN: // the layer is its mixer alone (Nemotron-H's Mamba and attention blocks)
	case lb.mixer == decoder.MixerInkling2: // Inkling 2 visit: SITU MoE experts live on r.ink.phys
	case lb.mixer == decoder.MixerQwen4: // Qwen4-MoE: sparse MoE + shared expert live on L.q4
	case isG4MoE: // Gemma-4 enable_moe_block: parallel dense‖MoE FFN (its own norms/router/experts)
		L.g4moe = buildGemma4MoELayer(d, m, &g4b, r.g4moe)
	case r.moe != nil && len(lw.Experts) > 0: // generic MoE layer: stacked experts instead of a dense FFN
		L.moe = buildMoELayer(d, m, l, lw, r.moe)
	case r.nonGatedMLP: // GPT-2/Nemotron relu²: single up-proj (no gate) + biases (zero where the family has none)
		L.upW, L.upS = mk(&lw.UpProj)
		L.dW, L.dS = mk(&lw.DownProj)
		L.upBias = NewBufferFloatsOn(mem.LineDense, d, orZeros(lw.UpBias, lw.UpProj.Rows()))
		L.downBias = NewBufferFloatsOn(mem.LineDense, d, orZeros(lw.DownBias, lw.DownProj.Rows()))
		L.downBiasSet = len(lw.DownBias) > 0
	default: // dense FFN (also GLM/DeepSeek's FirstKDense prefix layers, and gemma4 dense layers)
		L.guW, L.guS = fuse(&lw.GateProj, &lw.UpProj) // fused gate/up
		L.dW, L.dS = mk(&lw.DownProj)
		L.ffnI = lw.GateProj.Rows()
	}
	if r.q4kLane {
		// The q4k lane covers the plain dense shape (Phi-3, Llama, Qwen2): pre-norm attention (q/k/v bias allowed), a
		// SwiGLU FFN.
		if !isAttn || !hasFFN || L.moe != nil || L.g4moe != nil || L.qGate || L.kvShared || kEqV || r.nonGatedMLP {
			return fmt.Errorf("metal: --quant q4k runs on Metal for dense attention+SwiGLU layers only (layer %d is not)", l)
		}
		L.qkvSegs = q4kLaneProjOn(mem.LineDense, d, b.alias, kq, &lw.QProj, &lw.KProj, &lw.VProj)
		L.oSegs, L.dSegs = q4kLaneProjOn(mem.LineDense, d, b.alias, kq, &lw.OProj), q4kLaneProjOn(mem.LineDense, d, b.alias, kq, &lw.DownProj)
		L.guSegs = q4kLaneProjOn(mem.LineDense, d, b.alias, kq, &lw.GateProj, &lw.UpProj)
	}
	return nil
}

// buildNorms uploads the layer's norms: pre-attention and pre-MLP (with LayerNorm biases), the sandwich or postOnly
// post-norms, Gemma 4's dense layer scalar and the PLE branch's weights.
func (b *residentBuild) buildNorms(lb *layerBuild) error {
	d, r, bv := b.d, b.r, b.bv
	H, mk := r.H, b.mk
	l, lw, lv, L, mixer, hasFFN, isAttn := lb.l, lb.lw, lb.lv, &lb.L, lb.mixer, lb.hasFFN, lb.isAttn
	if mixer == decoder.MixerInkling2 || mixer == decoder.MixerQwen4 {
		return nil
	}
	// postOnly (Olmo 3, Olmo Hybrid) is a model-level flag, but Olmo Hybrid's DeltaNet layers reach NormPre2
	// through NormPlacementLinear and carry real pre-norm weights regardless; isDelta is resolved in buildMixer,
	// so gate on the per-layer truth, not the model-level flag.
	postOnlyHere := r.postOnly && isAttn
	if !postOnlyHere {
		// A postOnly (non-delta) layer has NO pre-norm weight at all (lw.PreAttnNorm/
		// PreMLPNorm are 0-length — NewBufferFloats on an empty slice is a build-time error,
		// not a no-op), so this is skipped entirely; segA/encodeLayer quantize the raw
		// residual instead (see encodeAttention/encodeLayer's own postOnly branch).
		L.preNorm = NewBufferFloatsOn(mem.LineDense, d, lw.PreAttnNorm)
		// parallelBlock (Cohere/Command-R) has no pre-MLP norm tensor at all: the MLP reuses the shared input norm the
		// attention branch computed (encodeLayer's r.aq/r.aSc reuse), so lw.PreMLPNorm is empty (see
		// Model.ParallelBlockResident), with the same NewBufferFloats hazard postOnly's comment above names.
		switch {
		case !hasFFN: // no FFN, no pre-MLP norm
		case mixer == decoder.MixerNone: // a feed-forward-only block's one norm is its input norm (Nemotron-H)
			L.postNorm = L.preNorm
		case L.g4moe == nil && !r.parallelBlock: // dense/generic FFN entry norm (PreMLPNorm); g4moe carries its five norms in the bundle
			L.postNorm = NewBufferFloatsOn(mem.LineDense, d, lw.PreMLPNorm)
		}
		if r.layerNorm && r.layerNormBias {
			L.preNormBias = NewBufferFloatsOn(mem.LineDense, d, lw.PreAttnNormBias)
			if hasFFN && mixer != decoder.MixerNone && L.g4moe == nil && !r.parallelBlock {
				L.postNormBias = NewBufferFloatsOn(mem.LineDense, d, lw.PreMLPNormBias)
			}
		}
	}
	// qk-norm weights are set above, in whichever of the isDelta/qGate/default branches applies: a qGate layer's
	// qattn-sourced qNorm/kNorm must not be overwritten by the generic lw.QNorm/lw.KNorm, which this family does
	// not populate.
	// Gemma sandwich / Olmo 3 postOnly norms on each sublayer OUTPUT — postOnly is the
	// post-norm half of sandwich, minus the pre half (see PostOnlyNormResident's own
	// comment). Required to be present when the arch declares either — a silently-missing
	// one would DROP the norm rather than error. A g4moe layer still runs the ATTENTION
	// sandwich (postAttnNorm) but its FFN block is the parallel dense‖MoE, which carries its
	// own post-norms (postFFN1/postFFN2/postFFN) in the bundle and never touches
	// postMLPNorm — exactly as decoder/forward_gemma4.go skips PostMLPNorm for
	// enable_moe_block layers. So require/build postMLPNorm only for the non-g4moe FFN path.
	if r.sandwich || postOnlyHere {
		if len(lw.PostAttnNorm) != H {
			return fmt.Errorf("metal: layer %d declares sandwich/postOnly norms but PostAttnNorm is not len==hidden(%d) (got %d)",
				l, H, len(lw.PostAttnNorm))
		}
		L.postAttnNorm = NewBufferFloatsOn(mem.LineDense, d, lw.PostAttnNorm)
		if L.g4moe == nil {
			if len(lw.PostMLPNorm) != H {
				return fmt.Errorf("metal: layer %d declares sandwich/postOnly norms but PostMLPNorm is not len==hidden(%d) (got %d)",
					l, H, len(lw.PostMLPNorm))
			}
			L.postMLPNorm = NewBufferFloatsOn(mem.LineDense, d, lw.PostMLPNorm)
		}
	}
	// Gemma 4's per-layer output scalar on a dense layer (h *= layer_scalar after the FFN residual;
	// decoder/forward_gemma4.go, HF Gemma4DecoderLayer). The g4moe join applies its own. 1 and absent (0) are
	// no-ops, as on the CPU, so no dispatch is encoded for them.
	if L.g4moe == nil && bv.IsGemma4() {
		L.layerScaleRead = true
		if s := lv.Gemma4DenseScalar(); s != 0 && s != 1 {
			L.uLayerScalar = NewBufferFloatsOn(mem.LineDense, d, []float32{s})
		}
	}
	if r.pleP > 0 { // Gemma 4 E-model PLE branch weights
		if lw.PLEGate.Rows() != r.pleP || lw.PLEProj.Rows() != H || len(lw.PostPLENorm) != H {
			return fmt.Errorf("metal: layer %d: PLE weights %dx? / %dx? / %d, want P=%d and H=%d", l, lw.PLEGate.Rows(), lw.PLEProj.Rows(), len(lw.PostPLENorm), r.pleP, H)
		}
		L.pleGW, L.pleGS = mk(&lw.PLEGate)
		L.plePW, L.plePS = mk(&lw.PLEProj)
		L.postPLENorm = NewBufferFloatsOn(mem.LineDense, d, lw.PostPLENorm)
	}
	return nil
}

// buildAttnKV gives an attention layer its RoPE table, geometry, window and fused QKV bias, and its KV pool: its own
// blocks, or its source layer's for a KV-shared one. It grows the widest-layer sizes on b that the shared scratch is cut to.
func (b *residentBuild) buildAttnKV(lb *layerBuild) error {
	m, d, r := b.m, b.d, b.r
	kvSlots, win, geomCache := b.kvSlots, b.win, b.geomCache
	l, lw, lv, L, isAttn, kEqV := lb.l, lb.lw, lb.lv, &lb.L, lb.isAttn, lb.kEqV
	if isAttn {
		// Per-layer RoPE table (Gemma local 10k vs global 1M base) and per-layer window. The rope
		// KERNEL is unchanged — all per-layer variation rides in the table contents AND the width
		// (geom.half). lv.RopeInvFreq() is the resident per-layer table (== the generic
		// RopeInvFreqLayer for every uniform family; Gemma 4's global proportional-rotary tail is
		// what makes it differ). Its length is this layer's rhalf (rotated pairs/head). A DeltaNet
		// layer has no attention geometry at all (see residLayer.delta's doc) — skip this whole
		// block for it: no RoPE table, no geom (L.geom stays nil), no KV cache allocated.
		invf, mscale := lv.RopeInvFreq(), float32(lv.RopeMscale())
		if lp := m.Weights().Arch.Llama4; lp != nil && !lp.UseRope[l] {
			invf, mscale = make([]float32, len(invf)), 1
		}
		if len(invf) > 0 && !lb.shared { // GPT-2 (FeatLearnedPos): no RoPE at all, invf is empty — NewBufferFloats panics on empty; L.invf stays unused (rope dispatch is skipped)
			L.invf = NewBufferFloatsOn(mem.LineDense, d, invf)
			L.mscale = NewBufferFloatsOn(mem.LineDense, d, []float32{mscale}) // 1.0 for every family without YaRN
		}
		// Per-layer attention geometry — the whole point of the 9c seam. Uniform families resolve
		// every layer to the same {hd, nKV, half, kEqV}; Gemma 4 varies hd/nKV/kEqV between its
		// local and global layers. geomFor dedups by value so a uniform model shares one geom.
		L.geom = r.geomFor(geomCache, b.w.Arch.HeadsAt(l), lv.HeadDim(), lv.KVHeads(), len(invf), kEqV)
		if L.geom.hd > b.maxHd {
			b.maxHd = L.geom.hd
		}
		if L.geom.kvDim > b.maxKvDim {
			b.maxKvDim = L.geom.kvDim
		}
		if L.geom.nH*L.geom.hd > b.maxNHhd {
			b.maxNHhd = L.geom.nH * L.geom.hd
		}
		if e := attnFAPartialFloats(L.geom.hd, L.geom.nH, L.geom.nKV, r.faHD96); e > 0 {
			b.maxAttnFAPartial = max(b.maxAttnFAPartial, e)
			// Cache nKV here: attention_fa is dense-GQA-only, so every eligible layer shares one nKV (canUseAttnFA's own
			// gate is this same condition), and setPos can compute G and nSplit once per decode step instead of the
			// per-layer dispatch site doing it during encode-ahead (see uAttnFAG/uAttnFANSplit's field comment for the
			// race that would be).
			if r.attnFANKV == 0 {
				r.attnFANKV, r.attnFALayer = L.geom.nKV, l
			}
		}
		lw2 := uint32(0) // 0 = full causal; only local layers carry the window
		if lv.IsLocal() {
			lw2 = uint32(win)
		}
		if lp := m.Weights().Arch.Llama4; lp != nil {
			if lp.UseRope[l] {
				if lp.ChunkSize > 0 {
					lw2 = 0x80000000 | uint32(lp.ChunkSize)
				}
				L.qkL2 = lp.UseQKNorm
			} else {
				L.hasAttnTemp = lp.AttnTemp
			}
		}
		L.window = lw2
		if !L.qGate && !lb.shared {
			// combined qkv bias (zeros where absent) so the fused pSABias GEMV epilogue is
			// uniform, sized for the full [Q|K|V] concat pSABias expects. qGate's K‖V is only
			// a 2-way concat (Q is separate — see above), so it dispatches via the no-bias pSA
			// kernel instead (this family is bias-free everywhere anyway: lw.QBias is nil for
			// it same as for a qGate layer, and Qwen35AttnWeights returns no bias either) —
			// L.qkvBias would be the wrong width for it and is simply unused.
			qb, kb, vb := lw.QBias, lw.KBias, lw.VBias
			if qb == nil {
				qb, kb, vb = make([]float32, L.geom.nH*L.geom.hd), make([]float32, L.geom.kvDim), make([]float32, L.geom.kvDim)
			}
			L.qkvBias = NewBufferFloatsOn(mem.LineDense, d, append(append(append([]float32{}, qb...), kb...), vb...))
		}
		// A layer's slots are one pool of 64-row blocks, reached through a table (r.kvTab), so a batched step's one dispatch
		// reaches every row's blocks. attention_prefill_fused reads whole 8-row tiles and masks the ragged remainder after the
		// load; a tile lies inside a block, so that read stays in the block. An int8 cache keeps one f32 scale per position and
		// head beside its one-byte codes, block for block.
		blocks := kvBlocksFor(r.ctxCap)
		if b.kvWinSet == nil {
			b.kvWinSet = kvWindowLayers(m.KVGeometry())
			b.kvWinBlocks = windowPoolBlocks(m) // the plan prices by the same function (decoder.Model.MetalWindowBlocks)
		}
		if b.kvWinSet[l] {
			L.kvg = 1
		} else if L.kvShared {
			L.kvg = r.layers[L.kvSrc].kvg
		}
		if L.kvg == 1 && b.kvWinBlocks > 0 {
			blocks = min(blocks, b.kvWinBlocks) // a bounded window group's pool: its window and retention, not the context
		}
		want := kvLayerWant{kvDim: L.geom.kvDim, nKV: L.geom.nKV, shared: L.kvShared}
		kw, e := kvCheckRows(l, m.LayerBuffers(l), want)
		if e != nil {
			return e
		}
		r.kvNullBytes[l] = kvmgr.BlockRows * kw * r.kvElemBytes()
		if L.kvShared {
			r.kvNullBytes[l] = r.kvNullBytes[L.kvSrc]
		}
		kvBytes := blocks * r.kvNullBytes[l]
		allocSlots := kvSlots
		r.kvContig = true
		if L.kvShared {
			// No cache of its own. Its geometry must be its source's (same attention type, so the same
			// head_dim and KV heads); the buffers are aliased below, once every source exists.
			if sg := r.layers[L.kvSrc].geom; sg == nil || *sg != *L.geom {
				return fmt.Errorf("metal: layer %d shares layer %d's KV but their attention geometries differ", l, L.kvSrc)
			}
			if r.kvI8 {
				r.ks[l], r.vs[l] = r.ks[L.kvSrc], r.vs[L.kvSrc]
			}
			r.kc[l], r.vc[l] = r.kc[L.kvSrc], r.vc[L.kvSrc]
			return nil // buildLayer stores the layer
		}
		r.kvSlotBytes[l] = kvBytes
		r.kc[l] = byteBufOn(mem.LineKV, d, r.kvNullBytes[l]+kvBytes*allocSlots)
		r.vc[l] = byteBufOn(mem.LineKV, d, r.kvNullBytes[l]+kvBytes*allocSlots)
		if r.kvI8 {
			scaleFloats := (1 + blocks*allocSlots) * kvmgr.BlockRows * L.geom.nKV
			r.ks[l] = d.NewBufferLenOn(mem.LineKV, scaleFloats)
			r.vs[l] = d.NewBufferLenOn(mem.LineKV, scaleFloats)
		}
	}
	return nil
}

// allocKVTables sets up the KV slots' block tables over the layers' shared pools (the context the plan priced, which one conversation may
// raise past) and the recurrent-state slots.
func (b *residentBuild) allocKVTables() error {
	m, d, r := b.m, b.d, b.r
	kvSlots := b.kvSlots
	// The resident KV slots (kvSlots: the model's request, clamped to what the memory guard allows, priced at the top of this
	// build; 1 for a family with recurrent state). A slot is its block table over the layers' shared pools, set below.
	switch {
	case kvSlots > 1:
		r.kvSlotBufs = make([]kvSlotBuf, kvSlots)
	case r.kvContig:
		r.kvSlotBufs = make([]kvSlotBuf, 1)
	}
	if slices.ContainsFunc(r.kvNullBytes, func(n int) bool { return n > 0 }) {
		// The pools above hold every slot's share, the context the plan priced; one conversation's cap may then rise past it (kvRaise).
		// The tables start unmapped and take blocks as the slots write (kvWrite).
		slots := max(kvSlots, 1)
		r.kvShareCtx, r.kvShareBlocks = r.ctxCap, kvBlocksFor(r.ctxCap)
		r.ctxCap = kvRaise(m, slots, r.kvShareCtx)
		r.kvTabBlocks = kvBlocksFor(r.ctxCap)
		r.kvTab = NewBufferUint32sOn(mem.LineKV, d, make([]uint32, slots*r.kvTabBlocks))
		r.kvTabU32 = r.kvTab.U32s()
		r.kvRefs = make([]int32, 1+slots*r.kvShareBlocks)
		r.kvOrder = kvBlockOrder(slots*r.kvShareBlocks, false)
		r.kvSlotSt = make([]kvSlotState, slots)
		r.kt = r.kvTab
		r.kvGs = []*kvGroup{&r.kvGroup}
		if slices.ContainsFunc(r.layers, func(L residLayer) bool { return L.kvg == 1 }) {
			// The window group: the sliding layers' own block ids and table, as large as the primary's (KV5-7b holds every position).
			bounded := b.kvWinBlocks > 0 && b.kvWinBlocks < r.kvShareBlocks
			share := r.kvShareBlocks
			if bounded {
				share = b.kvWinBlocks
			}
			w := &kvGroup{kvTabBlocks: r.kvTabBlocks, kvShareBlocks: share, bounded: bounded}
			w.kvTab = NewBufferUint32sOn(mem.LineKV, d, make([]uint32, slots*w.kvTabBlocks))
			w.kvTabU32 = w.kvTab.U32s()
			w.kvRefs = make([]int32, 1+slots*w.kvShareBlocks)
			w.kvOrder = kvBlockOrder(slots*w.kvShareBlocks, true)
			w.kt = w.kvTab
			r.kvWin = w
			r.kvGs = append(r.kvGs, w)
		}
		// KV5-7c: a window group keeps the window and what kvWindowKeep adds behind it, the primary group when every layer slides.
		span, allWindow := kvWindowSpan(m.KVGeometry())
		switch {
		case r.kvWin != nil:
			r.kvWin.win = span
		case allWindow:
			r.kvGroup.win = span
		}
		for _, g := range r.kvGs {
			g.kvBase = make([]int, slots)
		}
		for s := range r.kvSlotBufs {
			r.kvSlotBufs[s].kt = r.kvTab.At(4 * s * r.kvTabBlocks)
			if r.kvWin != nil {
				r.kvSlotBufs[s].ktw = r.kvWin.kvTab.At(4 * s * r.kvWin.kvTabBlocks)
			}
		}
	}
	if err := r.allocRecurrentSlots(m, kvSlots); err != nil {
		return err
	}
	return nil
}

// uploadHead uploads the final norm and the LM head, which stays int8 whatever the body's lane.
func (b *residentBuild) uploadHead() error {
	d, r, w, alias := b.d, b.r, b.w, b.alias
	var err error
	if r.q4 == nil {
		if len(w.FinalNorm) == 0 {
			return fmt.Errorf("metal: FinalNorm is empty")
		}
		r.finalNorm = NewBufferFloatsOn(mem.LineDense, d, w.FinalNorm)
	}
	if r.layerNorm && r.layerNormBias {
		r.finalNormBias = NewBufferFloatsOn(mem.LineDense, d, w.FinalNormBias)
	}
	lm := &w.LMHead
	if lm.Rows() == 0 {
		lm = &w.Embed // tied
		r.lmTied = true
	}
	// The LM head is logit-critical and must stay int8: at int4 it flips the argmax and tanks the cosine (a tied
	// head dots every logit against it), which is why the decoder pins the embedding and LM head at int8 even in
	// int4 mode (decoder/weightmat.go). Worst for a tied head such as Gemma's, 262k x 2560.
	if r.lmW, r.lmS, err = int8BufAOn(mem.LineDense, d, alias, lm); err != nil {
		return err
	}

	return nil
}

// checkWidths sizes the gate|up and down scratch to the widest FFN and declines a model whose projection widths or threadgroup staging the
// SA-GEMV kernels cannot take. It sets b.guDim and b.maxFFNI.
func (b *residentBuild) checkWidths() error {
	d, r := b.d, b.r
	H, I := r.H, r.I
	maxNHhd := b.maxNHhd
	// The gate|up and down scratch must fit the widest FFN width: the dense I, or (for MoE) the
	// larger of the expert and shared-expert intermediate dims.
	guDim, maxFFNI := I, I // maxFFNI: the widest dense FFN (a Gemma 4 E-model's double-wide shared layers)
	for l := range r.layers {
		maxFFNI = max(maxFFNI, r.layers[l].ffnI)
	}
	guDim = maxFFNI
	if r.moe != nil {
		guDim = max(guDim, max(r.moe.inter, r.moe.sharedInter))
	}
	if r.g4moe != nil { // Gemma-4 dense‖MoE: the gate|up/down scratch must fit BOTH the dense branch and the experts
		guDim = max(guDim, max(r.g4moe.denseInter, r.g4moe.moeInter))
	}
	if r.ink != nil {
		guDim = max(guDim, r.ink.moeInter)
	}
	// The SA-GEMV decode kernels (gemv_w4a8_sa, _sa_bias, _sa_resid and the MoE variants) derive the output row
	// from the runtime threadgroup size and, unlike gemv_w4a8_sa_bk, carry no `row >= N` guard. An output width
	// N%8 != 0 therefore makes the tail threadgroup rewrite an already-written row while the true tail rows stay
	// uninitialised scratch: plausible-looking wrong logits, no error. The attention widths (qDim = nH*hd, kvDim =
	// nKV*hd) are structurally %8 (hd is 64 or 128), so the risk is the model-level FFN widths below: decline any
	// that is not a multiple of 8, and the CPU path serves it. The deeper fix (an N parameter and a `row >= N`
	// guard in the SA-family and MoE kernels) would touch every dispatch binding and is not done.
	//
	// Vocab is not checked: it never routes through an SA-family kernel. The LM head is pinned int8 and dispatches
	// only gemv_w8a8_coal (forwardLogits) or gemv_w8a8_amax (ForwardArgmax). gemv_w8a8_coal addresses its row
	// directly via threadgroup_position_in_grid, correct whatever a threadgroup's uniformity. gemv_w8a8_amax uses
	// the same hazardous tgs-derived formula as the SA family, so ForwardArgmax routes a non-%8 vocab around it
	// (full logits plus host argmax) instead of declining the family; GPT-2 (50257) is the first family this
	// reaches.
	bad8 := func(name string, n int) error {
		if n%8 != 0 {
			return fmt.Errorf("metal: %s width %d is not a multiple of 8 — the SA-GEMV kernel would write past its tail; use the CPU path", name, n)
		}
		return nil
	}
	// Include the attention widths too: the fused-QKV projection dispatches (nH*hd + 2*nKV*hd) rows through
	// pSABias, so both the q-width (nH*hd) and the kv-width (nKV*hd), and hence their sum, must be %8. "hd is 64
	// or 128" is not guaranteed for every admitted arch; one with hd%8 != 0 declines instead of corrupting.
	widthChecks := []error{bad8("hidden", H), bad8("intermediate", I)}
	// Check each layer's geom, not the maxima: a two-geom arch (Gemma 4 local/global) whose smaller q or kv width
	// is non-%8 while the larger is %8 would pass a max-only check yet corrupt that layer's SA-GEMV. Duplicate
	// widths across uniform layers are harmless.
	for l := range r.layers {
		if r.layers[l].geom == nil {
			continue // a recurrent or mixer-less layer: no attention geometry at all, L.geom is nil by design
		}
		g := r.layers[l].geom
		widthChecks = append(widthChecks,
			bad8(fmt.Sprintf("layer %d attn q-width (nH·hd)", l), g.nH*g.hd),
			bad8(fmt.Sprintf("layer %d attn kv-width (nKV·hd)", l), g.kvDim))
		if fi := r.layers[l].ffnI; fi != 0 && fi != I {
			widthChecks = append(widthChecks, bad8(fmt.Sprintf("layer %d intermediate", l), fi))
		}
	}
	if r.moe != nil {
		widthChecks = append(widthChecks, bad8("MoE expert intermediate", r.moe.inter), bad8("MoE shared-expert intermediate", r.moe.sharedInter))
	}
	if r.g4moe != nil {
		widthChecks = append(widthChecks, bad8("gemma-4 dense intermediate", r.g4moe.denseInter), bad8("gemma-4 MoE intermediate", r.g4moe.moeInter))
	}
	if r.q4 != nil {
		widthChecks = append(widthChecks, bad8("Qwen4 MoE expert intermediate", r.q4.moeInter))
	}
	for _, e := range widthChecks {
		if e != nil {
			return e
		}
	}
	// The SA-GEMV and MoE kernels stage the contraction row into threadgroup memory (see
	// maxThreadgroupStageBytes). A dispatch whose threadgroup memory exceeds the device tile limit aborts the
	// command buffer, and the host would then read stale logits. Decline here so the caller falls back to CPU.
	// (Mixtral's inter=14336 is 28672 B, already 87% of a 32 KiB budget; inter >= 16384 exceeds it. The dense
	// down-proj is not counted: the staged rows kernel checks its own I-byte fit below, else coal.)
	moeInter, g4Inter := 0, 0
	if r.moe != nil {
		moeInter = r.moe.inter
	}
	if r.g4moe != nil {
		g4Inter = r.g4moe.moeInter
	}
	dnValueDim := 0
	if r.dnet != nil {
		dnValueDim = r.dnet.valueDim
	}
	stageQ := maxNHhd
	if r.ink != nil {
		stageQ = max(stageQ, r.ink.qDim)
		if !r.ink.narrowDown {
			moeInter = max(moeInter, r.ink.moeInter)
		}
	}
	if r.q4 != nil {
		moeInter = max(moeInter, r.q4.moeInter)
	}
	if tg, lim := maxThreadgroupStageBytes(H, stageQ, moeInter, g4Inter, dnValueDim), d.MaxThreadgroupMemoryLength(); tg > lim {
		return fmt.Errorf("metal: threadgroup staging needs %d B (2×K) > device tile-memory max %d B — declining to CPU", tg, lim)
	}
	b.guDim, b.maxFFNI = guDim, maxFFNI
	return nil
}

// selectGemvRows picks the decode GEMVs' rows-per-simdgroup widths where every layer's row count tiles, creates their pipelines, and swaps
// in the int8 twins for the int8 attention and the native int8 lane.
func (b *residentBuild) selectGemvRows() {
	d, r, pipe := b.d, b.r, b.pipe
	H, nH, I := r.H, r.nH, r.I
	maxFFNI := b.maxFFNI
	// The dense decode GEMVs at R rows per simdgroup — 4 for qkv, gate/up and down, 2 for o: the confirmed
	// configuration (docs/measurements/metal-decode-gemv-r18-2026-09-26.md) with qkv moved to 4 by the follow-up
	// (metal-decode-gemv-r18b-2026-09-26.md), whose kernel form changed what the best qkv width is. Each is taken only where every layer's row
	// count fills whole threadgroups (gemvRowsFor), and down only where its K = I bytes of staged activations fit the
	// threadgroup memory; anything else keeps the shipped kernel.
	{
		qkvR := 4
		for _, L := range r.layers {
			if L.geom != nil { // a DeltaNet layer has no attention geometry (and no qkv GEMV)
				rows := nH*L.geom.hd + 2*L.geom.kvDim
				if L.kvShared {
					rows = nH * L.geom.hd // Q only
				}
				qkvR = min(qkvR, gemvRowsFor(rows, 4))
			}
		}
		guR := gemvRowsFor(2*I, 4)
		for _, L := range r.layers { // every dense width must tile at R (halving R keeps the widths already tiled)
			if L.ffnI != 0 {
				guR = gemvRowsFor(2*L.ffnI, guR)
			}
		}
		r.gemvRows.qkv, r.gemvRows.o, r.gemvRows.gu = qkvR, gemvRowsFor(H, 2), guR
		// down stages K = the layer's FFN width of int8 activations: the widest must fit, and every width be %4.
		downOK := maxFFNI <= d.MaxThreadgroupMemoryLength()
		for _, L := range r.layers {
			if fi := max(L.ffnI, I); fi%4 != 0 {
				downOK = false
			}
		}
		if downOK {
			r.gemvRows.down = gemvRowsFor(H, 4)
		}
		rowsPipe := func(base string, R int) Pipeline {
			if R == 0 {
				return Pipeline{}
			}
			return pipe(fmt.Sprintf("%s%d", base, R))
		}
		r.pSABiasRows = rowsPipe("gemv_w4a8_sa_bias_rows", r.gemvRows.qkv)
		r.pSAResidRows = rowsPipe("gemv_w4a8_sa_resid_rows", r.gemvRows.o)
		r.pSARows = rowsPipe("gemv_w4a8_sa_rows", r.gemvRows.gu)
		r.pSABiasRowsAdj = rowsPipe("mc3_gemv_w4a8_sa_bias_rows_adj", r.gemvRows.qkv)
		r.pSARowsAdj = rowsPipe("mc3_gemv_w4a8_sa_rows_adj", r.gemvRows.gu)
		r.pGemvResidStaged = rowsPipe("gemv_w4a8_resid_staged", r.gemvRows.down)
		for _, R := range []int{2, 4} {
			r.gemvExtCoal[R] = pipe(fmt.Sprintf("gemv_w4a8_coal_staged%d", R))
			r.gemvExtSA[R] = pipe(fmt.Sprintf("gemv_w4a8_sa_rows%d", R))
			r.gemvExtResid[R] = pipe(fmt.Sprintf("gemv_w4a8_resid_staged%d", R))
		}
		r.gemvExtTGMax = d.MaxThreadgroupMemoryLength()
	}
	if r.w8Attn {
		// int4mix (slice 4): the attention projections' handles swap to their int8 twins (same arguments, same launch
		// shape); the FFN keeps its int4 kernels and rows-per-simdgroup forms. w8AttnEligible admits only the families whose
		// qkv and o-proj run exactly these two handles.
		r.gemvRows.qkv, r.gemvRows.o = 0, 0
		r.pSABias, r.pSAResid = pipe("gemv_w8a8_sa_bias"), pipe("gemv_w8a8_sa_resid")
		for B := 2; B <= batchMaxSeqs; B++ {
			r.pW8Rows[B] = pipe(fmt.Sprintf("mc3_gemv_w8a8_rows%d", B))
		}
	}
	if r.w8 {
		// Each int8 twin takes its int4 kernel's arguments in the same order at the same launch shape, so swapping
		// the handles is the whole dispatch change. The rows-per-simdgroup kernels keep their widths through their int8 twins
		// where every K is a multiple of 16 (w8RowsOK); the batched step's int4 adjacency kernels never run here.
		rows := r.gemvRows
		r.gemvRows = struct{ qkv, o, gu, down int }{}
		r.pSABiasRowsAdj, r.pSARowsAdj = Pipeline{}, Pipeline{}
		if !w8RowsOffForTest && r.w8RowsOK() {
			r.gemvRows = rows
			rowsPipe := func(base string, R int) Pipeline {
				if R == 0 {
					return Pipeline{}
				}
				return pipe(fmt.Sprintf("%s%d", base, R))
			}
			r.pSABiasRows = rowsPipe("gemv_w8a8_sa_bias_rows", rows.qkv)
			r.pSAResidRows = rowsPipe("gemv_w8a8_sa_resid_rows", rows.o)
			r.pSARows = rowsPipe("gemv_w8a8_sa_rows", rows.gu)
			r.pGemvResidStaged = rowsPipe("gemv_w8a8_body_resid_staged", rows.down)
		}
		r.pGemv, r.pGemvResid, r.pCoalBiasResid = pipe("gemv_w8a8_body"), pipe("gemv_w8a8_body_resid"), pipe("gemv_w8a8_body_resid_bias")
		r.pSA, r.pSABias, r.pSAResid = pipe("gemv_w8a8_sa"), pipe("gemv_w8a8_sa_bias"), pipe("gemv_w8a8_sa_resid")
		r.pSABiasResid = pipe("gemv_w8a8_sa_bias_resid")
		for B := 2; B <= batchMaxSeqs; B++ { // the batched step's projections, B rows per weight read (batch_rows.go)
			r.pW8Rows[B] = pipe(fmt.Sprintf("mc3_gemv_w8a8_rows%d", B))
		}
	}
}

// sizeDecodeScratch sizes the decode shape from the widest layer, allocates its per-token scratch, checks the decode rows against what the
// kernels address, and uploads the model-level rope table and the per-model scalars the encoder reads.
func (b *residentBuild) sizeDecodeScratch() error {
	m, d, r, pipe := b.m, b.d, b.r, b.pipe
	H, nL, nH, I, V := r.H, r.nL, r.nH, r.I, r.V
	addOne, win, guDim := b.addOne, b.win, b.guDim
	maxNHhd, maxKvDim, maxHd, maxAttnFAPartial := b.maxNHhd, b.maxKvDim, b.maxHd, b.maxAttnFAPartial
	if maxNHhd == 0 { // no attention layer (an all-MLA model): the attention scratch below is never dispatched, but sized
		maxNHhd, maxKvDim, maxHd = 4, 4, 4
	}
	// attnFAPartial is independent of context depth (nSplit is capped, not depth-proportional; see
	// canUseAttnFA/attnFASplitFor), so it is sized once here, not per token. It is zero-size on a model this
	// kernel can never engage for (no layer attnFAHeadDimOK admits): canUseAttnFA's hd guard then always declines,
	// so the zero buffer is never dispatched into.
	r.attnFAMaxSplit = attnFAPartialSplits
	// For the group sizes it was graded at (G = 6 and 7), attention_fa's first pass is the block-of-32 kernel
	// attention_fa_blk at the fixed split count attnFABlkSplit (same grid shape, partial layout and combine). G =
	// 2 to 8 take it too while attnFABlkAnyG; every other group size keeps attention_fa and its core-count rule.
	if r.attnFANKV > 0 && m.Weights().Arch.Llama4 == nil {
		switch g := r.nH / r.attnFANKV; {
		case r.layers[r.attnFALayer].geom.hd == 64: // attnFAHeadDimOK admitted hd = 64 only where blk64 exists
			r.pAttnFA = pipe(fmt.Sprintf("attention_fa_blk64_g%d", g))
			r.pAttnFARows = pipe(fmt.Sprintf("mc3_attention_fa_blk64_rows_g%d", g))
			r.attnFABlkSplit = attnFABlkSplit
		case r.layers[r.attnFALayer].geom.hd == 96: // admitted at G = 1 only, under faHD96
			r.pAttnFA = pipe(fmt.Sprintf("attention_fa_blk96_g%d", g))
			r.pAttnFARows = pipe(fmt.Sprintf("mc3_attention_fa_blk96_rows_g%d", g))
			r.attnFABlkSplit = attnFABlkSplit
		case g == 6 || g == 7, attnFABlkAnyG && g >= 2 && g <= 8:
			r.pAttnFA = pipe(fmt.Sprintf("attention_fa_blk_g%d", g))
			r.pAttnFARows = pipe(fmt.Sprintf("mc3_attention_fa_blk_rows_g%d", g))
			r.attnFABlkSplit = attnFABlkSplit
		}
	}
	r.attnFAPartialLen = maxAttnFAPartial
	r.decode = decodeShape{H: H, V: V, I: I, nH: nH, nHhd: maxNHhd, kvDim: maxKvDim, guDim: guDim, faPartial: maxAttnFAPartial,
		q4k: r.q4kLane, attnScale: m.AttnScale(), normEps: m.NormEps(), postNormEps: m.Weights().Arch.PostEps(m.NormEps()), act: uint32(m.BackendView().GatedAct()), addOne: addOne, window: uint32(win),
		gumbelNB: r.gumbelNB, nL: nL, pleP: r.pleP, dnet: r.dnet, kda: r.kda, sconv: r.sconv, mamba: r.mamba, mla: r.mla}
	if r.layerNormBias {
		r.decode.lnHasBias = 1
	}
	if r.qkNormWhole {
		r.decode.qkWholeHD = nH * m.BackendView().Layer(0).HeadDim() // one model-level width: the build declines a non-uniform geometry for it
	}
	if r.attnSink {
		r.decode.attnSink = 1
	}
	r.decode.layers = make([]decodeLayer, len(r.layers))
	seen := map[*attnGeom]bool{}
	for l := range r.layers {
		L := &r.layers[l]
		if L.ffnI == 0 || L.ffnI == I || g4OneFFNWidthForTest { // the seam: planted defect (4)
			L.ffnI = I
		} else {
			r.decode.layers[l].ffnI = L.ffnI
		}
		if g := L.geom; g != nil {
			r.decode.layers[l].attn, r.decode.layers[l].window = true, L.window
			r.decode.qGate = r.decode.qGate || L.qGate
			r.decode.outGateDim = max(r.decode.outGateDim, L.gRows)
			if !seen[g] {
				seen[g] = true
				r.decode.geoms = append(r.decode.geoms, g)
			}
		}
	}
	if r.moe != nil {
		r.decode.families = append(r.decode.families, r.moe.scratch...)
	}
	if r.g4moe != nil {
		r.decode.families = append(r.decode.families, r.g4moe.scratch...)
	}
	if r.ink != nil {
		r.decode.families = append(r.decode.families, r.ink.scratch...)
	}
	if r.q4 != nil {
		r.decode.families = append(r.decode.families, r.q4.scratch...)
	}
	rows := m.MetalDecodeRowWidths()
	if decodeRowsPlantForTest != nil {
		decodeRowsPlantForTest(rows)
	}
	if err := r.decodeRowsCheck(rows); err != nil {
		return err
	}
	for _, sb := range r.decode.buffers(r) {
		sb.set(sb.alloc(d))
	}
	for l := range r.layers {
		if r.decode.layers[l].ffnI == 0 {
			r.layers[l].uFFNI = r.uI
		}
	}
	// Model-level rope table for the (uniform-only) prefill path; decode uses each layer's L.invf.
	// GPT-2 (FeatLearnedPos): no RoPE at all, so this is empty — NewBufferFloats panics on empty;
	// r.invf stays unused (prefillOK is false for a learned-pos family — see prefillFeatures).
	if invf0 := m.BackendView().RopeInvFreq(); len(invf0) > 0 {
		r.invf = NewBufferFloatsOn(mem.LineDense, d, invf0)
	}
	if r.uPostEps == (Buffer{}) {
		r.uPostEps = r.uEps
	}
	if r.dnet != nil && r.uDnONormEps == (Buffer{}) {
		r.uDnONormEps = r.uEps
	}
	r.attnTempBeta, r.attnTempOrigMaxPos = m.BackendView().AttnTempParams()
	if lp := m.Weights().Arch.Llama4; lp != nil && lp.AttnTemp {
		r.attnTempBeta, r.attnTempOrigMaxPos, r.attnTempPosOffset, r.hasPerLayerAttnTemp = lp.AttnScale, lp.FloorScale, 1, true
	}
	// Scale-less v_norm plumbing for K=V layers (Gemma 4 globals): a unit-1.0 weight and the shared zero uniform (uZero, in the
	// decode list) so qk_norm reduces to x·rms·1 on the V slot. Sized to the widest head.
	ones := make([]float32, maxHd)
	for i := range ones {
		ones[i] = 1
	}
	r.vNormUnit = NewBufferFloatsOn(mem.LineDense, d, ones)
	// HF and the CPU apply Gemma 4's scale-less v_norm on EVERY layer that owns its K/V, not only on K=V layers
	// a K=V layer's V slot holds the raw k_proj output, any other's the v_proj output, and both take it.
	r.g4VNorm = m.BackendView().IsGemma4()
	r.finalSoftcap = m.BackendView().FinalLogitSoftcap() // Gemma 4: 30 (host-side softcap); 0 for every other family
	r.embedScale = float32(m.BackendView().EmbedScale()) // Gemma: √hidden; 0 for every non-scaled family
	r.logitsHost = make([]float32, V)
	r.ensureBatchCap(16)

	return nil
}

// pinResidencySet pins a paged MoE's slot pool resident when the OS supports residency sets, and records what it pinned.
func (b *residentBuild) pinResidencySet() {
	m, d, r := b.m, b.d, b.r
	// Residency set (on by default when supported and paged; GOINFER_MOE_RESIDENCY=0 opts out). The paged path
	// submits per layer, and the pread stage CPU-writes the slot buffers each token, dirtying their residency so
	// the driver re-validates them on every phase-2 commit. Pinning the slot pool resident holds it across those
	// writes. Slots only: pinning anything more (weights, KV, scratch) regresses phase 1 in proportion to the
	// pin-set size, read/write-agnostic; pinning helps only the pread-invalidated buffers. Footprint: the slot
	// pool is N x MoE-layers x per-expert-bytes, permanently requested resident, so re-measure the win if N grows
	// or the box is under other load. Capability-gated (macOS 15+); older OSes keep the correct, slower per-submit
	// path. It gates on any paged MoE, generic (moe.go) or Gemma 4 (g4moe): both have pread-invalidated slot
	// buffers.
	paged := (r.g4moe != nil && r.g4moe.paged) || (r.moe != nil && r.moe.paged) || (r.ink != nil && r.ink.paged) || (r.q4 != nil && r.q4.paged)
	if paged && modelKnob(m, "GOINFER_MOE_RESIDENCY") != "0" && ResidencySetsSupported() {
		rs, rerr := d.NewResidencySet()
		if rerr != nil {
			logs.Warnf("metal: residency set unavailable (%v) — per-submit validation stands", rerr)
		} else {
			slots := r.slotBuffers()      // GPU-read-only (CPU-written by pread)
			written := r.writtenBuffers() // GPU-WRITTEN per token: KV cache + intermediates/scratch
			kv := r.kvBuffers()
			scratch := r.scratchBuffers()
			// pinned accumulates exactly what addAll() adds, so r.residencyBufs is the true pinned list in every
			// slot-scoped arm, not just the default (the teardown-consistency gate reads it).
			var pinned []Buffer
			addAll := func(bs []Buffer) {
				for _, b := range bs {
					rs.Add(b)
					pinned = append(pinned, b)
				}
			}
			switch modelKnob(m, "GOINFER_MOE_RESIDENCY_SCOPE") {
			case "slots":
				addAll(slots)
			case "slots+kv": // bisect: does the KV cache cause the phase-1 regression?
				addAll(slots)
				addAll(kv)
			case "slots+scratch": // bisect: do the intermediates cause it?
				addAll(slots)
				addAll(scratch)
			case "readonly", "slots+weights": // diagnostic: pin all buffers EXCEPT the written set
				rs.AddAllDeviceBuffersExcept(d, written) // whole-device: not slot-scoped, pinned stays nil
			case "all": // diagnostic: pin every device buffer (regresses phase 1 — set-size overhead)
				rs.AddAllDeviceBuffers(d) // whole-device: not slot-scoped, pinned stays nil
			default: // SHIP DEFAULT: slots only. The five-arm bisect showed pinning anything BEYOND the
				// pread-invalidated slot buffers regresses phase 1 in proportion to the pinned set size
				// (read/write-agnostic), so slots-only is the sole net win (phase 2 idle 9→0.44 ms/CB).
				addAll(slots)
				_ = kv
				_ = scratch
			}
			r.residencyBufs = pinned
			rs.Commit()
			rs.RequestResidency()
			// Attach the set per encoder, only on phase 2's command buffers (the callers of encodeG4Phase2Paged and
			// encodeMoEExpertsPaged, via Encoder.UseResidencySet, aikit gpu/v0.33.1+), the buffer category that reads it,
			// not at the queue (r.q.AddResidencySet): at the queue it rides on every command buffer, and phase 1 carries
			// the pinned slots in its referenced set though it never touches them.
			r.residency = rs
		}
	}
}

// finish records the weight alias, uploads the m-RoPE axis table, builds the per-layer steps, and allocates the recurrent checkpoint and the
// batched decode step, the last of the build.
func (b *residentBuild) finish() error {
	m, d, r := b.m, b.d, b.r
	r.alias = b.alias
	if line := b.alias.summary(); line != "" {
		logs.InfoText(line)
	}
	// The m-RoPE prefill's per-pair axis table, from the decoder's own layout rule; nil for a model without a
	// three-way m-RoPE section, whose PrefillMRoPELast then declines.
	if g := r.prefillGeom(); g != nil && r.prefillOK {
		if ax := m.BackendView().MRopeAxis(g.half); ax != nil {
			u := make([]uint32, len(ax))
			for i, v := range ax {
				u[i] = uint32(v)
			}
			r.mropeAxis = NewBufferUint32sOn(mem.LineDense, d, u)
		}
	}
	if err := r.buildLayerSteps(m.Program()); err != nil {
		return fmt.Errorf("metal: %w", err)
	}
	r.allocRecurrentCheckpoint(m, b.plan, b.ckptBefore) // the recurrent checkpoint, once the KV and scratch are up (recurrent_checkpoint.go)
	r.buildBatch()                                      // the batched decode step, when this resident can run one (batch.go)
	r.credit = newLiveCredit(r, metalMoESlotsFromEnv(m, b.plan))
	r.shareChainEmbed(m) // last: nothing after it may fail the build
	return nil
}
