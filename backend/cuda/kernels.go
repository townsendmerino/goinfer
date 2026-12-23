//go:build cuda

package cuda

import (
	_ "embed"
	"slices"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
)

// The production decode kernels (NVRTC to PTX, go:embed, driver-JIT via cuModuleLoadDataEx), embedded in a non-test file
// so BuildResident/cudaResident can load them; the standalone bandwidth/parity tests reference the same vars.
//
// Every .ptx below is a build artifact of the .cu of the same name, byte-for-byte reproducible by ./build_ptx.sh (NVRTC
// rather than nvcc). Regenerate, never hand-edit: a .ptx whose .cu is missing is a kernel nobody can review or change.
// Most kernels are their own module on purpose: adding a kernel to an existing .cu regenerates its PTX and risks
// shifting codegen for the kernels the parity gates rest on. moe.ptx, glue.ptx and gemv_fwd.ptx are the audited
// artifacts, pinned at NVRTC 12.6.85 (cuda/testdata/REGEN.md); the others are built at the ambient NVRTC.
//
//go:generate ./build_ptx.sh

// gemvFwdPTX: the LLM-specific forward kernels, kv_store / rope_kv. The generic quantized GEMVs live in aikit/gpu
// (gpu.QuantGEMVPTX, Device.NewQuantGEMV; see backend.go); the name is kept for continuity with the .cu it is built
// from.
//
//go:embed testdata/gemv_fwd.ptx
var gemvFwdPTX []byte

// gemvW8BatchedPTX: gemv_w8a8_batched, the weight-stationary batched GEMV for M=len prefill on int8 bundles.
// Bit-identical to aikit's gemv_w8a8_fwd per output element by construction: int8 is per-row symmetric, so the dot is an
// exact int32 __dp4a sum (reorder-independent) and the scales apply once at the end in the same explicit
// __fmul_rn/__fmaf_rn form.
//
//go:embed testdata/gemv_w8a8_batched.ptx
var gemvW8BatchedPTX []byte

// prefillBatchedPTX: the batched (M=len) glue kernels of the weight-stationary prefill: rmsnorm_quant_batched,
// rope_kv_batched, attn_batched (causal, per-row sliding window), glu_quant_batched, residual_batched. Each is the M=1
// kernel with an M dimension added and the per-row math copied verbatim, so each row is bit-identical to its sequential
// counterpart.
//
//go:embed testdata/prefill_batched.ptx
var prefillBatchedPTX []byte

// decodeSplitKVPTX: the high-occupancy, bit-identical decode attention (splitkv_scores, splitkv_softmax, splitkv_vsum).
// attn_batched(M=1) is split along its independent axes (scores over keys, V-sum over dims), so every order-dependent
// softmax fold stays whole and in order and the result is byte-identical, but fills the SMs.
//
//go:embed testdata/decode_splitkv.ptx
var decodeSplitKVPTX []byte

// prefillSplitKVPTX: the exact batched-prefill attention for a row whose scores do not fit attn_batched's shared memory
// (splitkv_scores_rows, splitkv_softmax_rows, splitkv_vsum_rows): decode's split-KV kernels with the query row on the grid,
// bit-identical to attn_batched row by row.
//
//go:embed testdata/prefill_splitkv.ptx
var prefillSplitKVPTX []byte

// deltaNetPTX: the Gated-DeltaNet decode mixer (delta_conv / delta_gates / delta_norm / delta_rule / delta_gnorm /
// delta_qsplit / delta_attn_gate), loaded only for that family; a load failure declines the resident build. Nothing else
// here carries recurrent state, so the conv and state plumbing are new code, not a reuse.
//
//go:embed testdata/deltanet.ptx
var deltaNetPTX []byte

// shortConvPTX: LFM2/LFM3 gated short-convolution step + head-wise sigmoid attention output gate (shortconv.cu).
//
//go:embed testdata/shortconv.ptx
var shortConvPTX []byte

// gptOssActPTX: glu_quant_gptoss, gpt-oss's clamped interleaved-SwiGLU expert epilogue (per-expert biases, an asymmetric
// clamp, an alpha-scaled sigmoid gate and a +1 on the linear branch). Everything after the activation (max-reduce,
// symmetric int8 quant, packed store) is glu_quant's unchanged, so the down-projection GEMV consumes an identical
// format.
//
//go:embed testdata/gptoss_act.ptx
var gptOssActPTX []byte

// actGroupPTX: per-32 activation quantization for the resident decode path: rmsnorm_quant_g32, quant_vec_g32,
// glu_quant_g32 and the gemv_w4a8_g32 / gemv_w8a8_g32 GEMVs that read one activation scale per 32 elements (actgroup.cu). A per-row model never loads it.
//
//go:embed testdata/actgroup.ptx
var actGroupPTX []byte

// prefillG32PTX: the batched prefill pass's per-32 kernels (prefill_g32.cu), the M-row twins of actgroup.cu's quantizers and
// Q4_K / Q5_K / Q6_K / int8 GEMVs, each bit-identical per row to its decode kernel. Loaded only under per-32 activations.
//
//go:embed testdata/prefill_g32.ptx
var prefillG32PTX []byte

// gemvRNPTX: gemv_w4a8_rn, the register-blocked batched GEMV (RN output rows per warp) that reuses each coalesced
// activation load across RN rows. Bit-identical (per-row facc, one reduce each).
//
//go:embed testdata/gemv_w4a8_rn.ptx
var gemvRNPTX []byte

// gluePTX: the per-token elementwise/attention glue: rmsnorm_quant, quant_vec, rope, attention (GQA online softmax),
// swiglu_quant, residual. The audited trio is pinned at NVRTC 12.6.85 by cuda/testdata/REGEN.md's procedure, which also
// records the per-kernel hash audit.
//
//go:embed testdata/glue.ptx
var gluePTX []byte

// argmaxPTX: argmax_reduce, the greedy-decode reduction, split out of glue.ptx so a kernel fix does not regenerate the
// audited glue kernels. See cuda/argmax.cu.
//
//go:embed testdata/argmax.ptx
var argmaxPTX []byte

// moeFoldPTX: moe_fold_wacc, the rank-order fold of the expert-major MoE prefill: the per-row kernel's one fused
// multiply-add, applied after the experts have run in another order. See cuda/moe_fold.cu.
//
//go:embed testdata/moe_fold.ptx
var moeFoldPTX []byte

// moeRowsPTX: gemv_w4a8_moe_rows and glu_quant_rows, the grouped, bit-exact expert kernels of the expert-major MoE prefill: one launch per expert and
// stage instead of one per (row, rank) pair. See cuda/moe_rows.cu.
//
//go:embed testdata/moe_rows.ptx
var moeRowsPTX []byte

// audioEncoderPTX: audio_gelu_erf (the exact GELU, aikit's contract kernel on the device) and audio_im2col_k3 (the Whisper-style encoder's two Conv1d stems as
// GEMMs). See cuda/audio_encoder.cu.
//
//go:embed testdata/audio_encoder.ptx
var audioEncoderPTX []byte

// gemma4AudioPTX: the Gemma 4 audio tower's own kernels (SiLU, the scaled residual add, the GLU, the causal depthwise conv, the q/k scales
// and the local attention with relative-position keys). See cuda/gemma4_audio.cu.
//
//go:embed testdata/gemma4_audio.ptx
var gemma4AudioPTX []byte

// whisperDecoderPTX: whisper_linear and whisper_attn, the Whisper decoder's projections and attention at a decode step's one query row. See
// cuda/whisper_decoder.cu.
//
//go:embed testdata/whisper_decoder.ptx
var whisperDecoderPTX []byte

// qwenASRFrontPTX: qwenasr_im2col_k3s2 and qwenasr_flatten, the data movement of Qwen3-ASR's three Conv2d as GEMMs. See
// cuda/qwenasr_front.cu.
//
//go:embed testdata/qwenasr_front.ptx
var qwenASRFrontPTX []byte

// topkPTX: topk_compact / topk_finish / topk_z, the device-side bounded top-K the sampled-decode fast path reads instead of the full logits row.
// Built at the ambient NVRTC (12.9.86). See cuda/topk.cu.
//
//go:embed testdata/topk.ptx
var topkPTX []byte

// gumbelPTX: gumbel_stage1/gumbel_stage2, device-side temperature-only sampling by Gumbel-max. Built at the ambient
// NVRTC. See cuda/gumbel.cu.
//
//go:embed testdata/gumbel.ptx
var gumbelPTX []byte

// decodeFAPTX: fa_partial_{64,128,256} / fa_combine, the flash-decode lane (default on; GOINFER_CUDA_FLASH_DECODE=0
// turns it off), loaded only when the lane is requested. Built at the ambient NVRTC (12.9.86). See cuda/decode_fa.cu.
//
//go:embed testdata/decode_fa.ptx
var decodeFAPTX []byte

// loraPTX: lora_delta_down/lora_delta_up, compute-time LoRA. A new kernel pair is
// its own module per cuda/testdata/REGEN.md's rule (new .cu, new .ptx, built at whatever NVRTC is present). See
// cuda/lora.cu.
//
//go:embed testdata/lora.ptx
var loraPTX []byte

// attnBlockPTX: attn_block_full, the DFlash block drafter's non-causal attention over [ctx||block]. A verbatim copy of
// prefill_batched.cu's attn_batched with one line changed (nKeys = startPos+M for every row, not startPos+m+1), because
// the drafter's block is bidirectional where the target's verify is causal. See cuda/attn_block.cu.
//
//go:embed testdata/attn_block.ptx
var attnBlockPTX []byte

// attnImgPrefillPTX: attn_img_batched, Gemma 3's image-block bidirectional prefill attention
// (decoder.ResidentPrefillSubsystem / cuda.PrefillImageLast). A verbatim copy of attn_batched, except that a query row whose
// own position lies inside a caller-supplied [imgStart,imgEnd) range sees the whole block; text before and after stays
// exactly causal (unlike attn_block_full's uniform widening).
//
// Guardrail: the kernel's sliding-window start is derived from the row's plain causal key count, never from the
// image-widened one, matching decoder/kvcache.go's WindowStart/attendHi split, which the CPU reference this kernel must
// match bit for bit also keeps decoupled. Re-coupling it to attn_batched's formula would under-size the shared-memory
// window for a windowed layer whenever an image block starts more than one window-length into the sequence: a
// shared-memory out-of-bounds write, not a clean wrong answer, and invisible on a fixture whose image sits near the
// start of the prompt. Full reasoning: the header of cuda/attn_img_prefill.cu.
//
//go:embed testdata/attn_img_prefill.ptx
var attnImgPrefillPTX []byte

// attnImgPrefillKV16PTX: attn_img_prefill.cu built with the KV cache as f16, bound by kvPTX for an f16 cache. The vision tower binds the
// f32 module: its K and V are its own f32 activations, not the cache.
//
//go:embed testdata/attn_img_prefill_kv16.ptx
var attnImgPrefillKV16PTX []byte

// ropeMRopePrefillPTX: rope_kv_mrope_batched, Qwen2.5-VL's m-RoPE batched-prefill rotation (decoder.ResidentPrefillSubsystem
// / cuda.PrefillMRoPELast). A copy of rope_kv_batched whose rotation angle is a per-row, per-frequency-section lookup:
// frequency index d rotates by pos[comp(d)]*invFreq[d], where comp(d) picks temporal/height/width from the model's
// MRopeSection cumulative boundaries.
//
// Every row needs the per-row lookup, not just image-block rows: decoder/rope.go's mropePositions resumes scalar
// counting after an image block from a value compressed by the merged image grid, not the sequential count
// rope_kv_batched assumes. The KV-cache store index (pos = startPos+m) stays row-sequential; only the rotation angle
// widens, as rope_kv's pos/ropePos split does for decode (cuda/gemv_fwd.cu). See cuda/rope_mrope_prefill.cu.
//
//go:embed testdata/rope_mrope_prefill.ptx
var ropeMRopePrefillPTX []byte

// ropeMRopePrefillKV16PTX: rope_mrope_prefill.cu built with the KV cache as f16, bound by kvPTX for an f16 cache.
//
//go:embed testdata/rope_mrope_prefill_kv16.ptx
var ropeMRopePrefillKV16PTX []byte

// ropePairwisePTX: rope_kv_pw / rope_kv_batched_pw / rope_kv_mrope_batched_pw, the GPT-J pairwise (dims 2d, 2d+1) twins
// of rope_kv / rope_kv_batched / rope_kv_mrope_batched, with the same argument lists and launch geometry, bound in their
// place when decoder.Model.BackendView().PairwiseRoPE() says so. The NeoX kernels rotate (d, d+half), so a pairwise family run
// through them is exact at position 0 and wrong afterwards. Built at NVRTC 12.6.85, the pinned toolchain (the control is
// in docs/measurements/cuda-pairwise-rope-2026-10-01.md). See cuda/rope_pairwise.cu.
//
//go:embed testdata/rope_pairwise.ptx
var ropePairwisePTX []byte

// ropePairwiseKV16PTX: rope_pairwise.cu built with the KV cache as f16 (kvtype.cuh), bound in ropePairwisePTX's place by kvPTX.
//
//go:embed testdata/rope_pairwise_kv16.ptx
var ropePairwiseKV16PTX []byte

// layernormQuantPTX: layernorm_quant_batched / layernorm_f32_batched, LayerNorm (mean and variance, weight and bias) for
// the resident SigLIP vision tower (docs/multimodal.md) and for LayerNorm text families; the primitive next to the
// RMSNorm every other family uses. See cuda/layernorm_quant.cu, cuda/vision_encoder.go.
//
//go:embed testdata/layernorm_quant.ptx
var layernormQuantPTX []byte

// geluQuantPTX: gelu_quant_batched, the resident SigLIP vision tower's plain (non-gated) MLP activation,
// FC2(GELU_tanh(FC1(x))), as opposed to glue.cu's gated glu_quant. See cuda/gelu_quant.cu, cuda/vision_encoder.go.
//
//go:embed testdata/gelu_quant.ptx
var geluQuantPTX []byte

// attnFusedPTX: attn_fused_hd64 / attn_fused_hd96 / attn_fused_hd128, the L2 FlashAttention-style fused prefill attention.
// See cuda/attn_fused.cu.
//
//go:embed testdata/attn_fused.ptx
var attnFusedPTX []byte

// attnFusedBMPTX: tile-shape variants of attn_fused (32-row query tile, 64- or 32-key tile), template parameters of
// cuda/attn_fused_bm.cu. Experiment arms (docs/measurements/attn-fused-tile-PREREGISTERED.md), selected only by
// attnTile.
//
//go:embed testdata/attn_fused_bm.ptx
var attnFusedBMPTX []byte

// attnFusedVitPTX: attn_vit_hd72_bm64 / attn_vit_hd72_bm128, the non-causal fused attention for the SigLIP vision tower
// (hd 72 padded to 80); see cuda/attn_fused_vit.cu and docs/measurements/vision-tower-attn-PREREGISTERED.md.
//
//go:embed testdata/attn_fused_vit.ptx
var attnFusedVitPTX []byte

// towerBasePTX: tower_pos_add / tower_clamp / tower_clamp_copy / tower_rope_axial / tower_mul / tower_scale, the CUDA
// vision-tower base's own kernels, added to aikit's gpu.ViT module.
// Built at NVRTC 12.9.86.
//
//go:embed testdata/tower_base.ptx
var towerBasePTX []byte

// gemmMMAPTX: gemm_w4a8_mma, the L3 tensor-core int4xint8 GEMM with group scales.
//
//go:embed testdata/gemm_w4a8_mma.ptx
var gemmMMAPTX []byte

// gemmG32MMAPTX: gemm_q4k_g32_mma / gemm_q5k_g32_mma / gemm_q6k_g32_mma, the L3 tensor-core s8xs8->s32 MMA GEMMs
// for GGUF K-quant weights with per-32 activation quantization (actG32).
//
//go:embed testdata/gemm_g32_mma.ptx
var gemmG32MMAPTX []byte

// gemmG32ExactPTX: gemm_q4k_g32_exact / gemm_q5k_g32_exact / gemm_q6k_g32_exact / gemm_w8a8_g32_exact, tensor-core GEMMs that equal
// prefill_g32.cu's rows GEMVs bit for bit.
//
//go:embed testdata/gemm_g32_exact.ptx
var gemmG32ExactPTX []byte

// gemmW8PTX: gemm_w8a8_mma, the tensor-core int8xint8 GEMM that equals gemv_w8a8_batched bit for bit.
//
//go:embed testdata/gemm_w8a8_mma.ptx
var gemmW8PTX []byte

// gemmW4ExactPTX: gemm_w4a8_exact, the tensor-core int4xint8 GEMM that equals gemv_w4a8_rn bit for bit.
//
//go:embed testdata/gemm_w4a8_exact.ptx
var gemmW4ExactPTX []byte

// gemmTC80PTX: gemm_w4a8_tc80, gemm_w4a8_mma's sm_80 successor (m16n8k32, staged weights, ldmatrix), in token tiles of 16, 32,
// 48 and 64 rows. compute_80 PTX, unlike the rest of this directory: an older device fails to load it and keeps gemm_w4a8_mma.
//
//go:embed testdata/gemm_w4a8_tc80.ptx
var gemmTC80PTX []byte

// moePTX: sparse mixture-of-experts — moe_route (on-GPU router), gemv_f32_a8 (the f32 router
// projection), gemv_w4a8_moe / _wacc (indexed stacked-expert GEMVs), shared_gate_combine.
//
//go:embed testdata/moe.ptx
var moePTX []byte

// routerF32PTX: gemv_f32_f32, the pure-f32 router projection (no activation quant) for Gemma 4's router. See
// cuda/router_f32.cu.
//
//go:embed testdata/router_f32.ptx
var routerF32PTX []byte

// w4permPTX: w4_nibble_permute, which rewrites an int4 expert slot filled from a .giw mapping from the canonical nibble order into the
// one the int4 GEMVs read. See cuda/w4perm.cu.
//
//go:embed testdata/w4perm.ptx
var w4permPTX []byte

// gemvW4F32PTX: int4-weight GEMVs over f32 activations (gemv_w4f32, gemv_w4f32_moe, gemv_w4f32_moe_wacc) and glu_f32, for
// a decode that does not round its activations to int8. See cuda/gemv_w4f32.cu.
//
//go:embed testdata/gemv_w4f32.ptx
var gemvW4F32PTX []byte

// gemmF32WidePTX: gemm_f32_wide, the towers' f32 projection in 128x128 output tiles. See cuda/gemm_f32_wide.cu.
//
//go:embed testdata/gemm_f32_wide.ptx
var gemmF32WidePTX []byte

// gemmF16TC80PTX: gemm_f16f32_tc80 and attn_f16_hd64_tc80, the towers' projection and attention in f16, for the Whisper encoder of a checkpoint that f16 holds exactly.
// compute_80 PTX: an older device fails to load it and takes gemmF16SM75PTX. See cuda/gemm_f16_tc80.cu.
//
//go:embed testdata/gemm_f16_tc80.ptx
var gemmF16TC80PTX []byte

// gemmF16SM75PTX: gemm_f16_tc80.cu built at compute_75, where its tensor-core product is two m16n8k8.
//
//go:embed testdata/gemm_f16_tc80_sm75.ptx
var gemmF16SM75PTX []byte

// fusedQKVPTX: the fused QKV super-kernel: rmsnorm+quant folded into the Q/K/V GEMV by redundant per-block recompute, removing
// a GridX:1 glue kernel and 3 launches.
//
//go:embed testdata/fused_qkv.ptx
var fusedQKVPTX []byte

// fusedQKVRowsPTX: fused_rms_qkv_rows, fused_rms_qkv with rows-per-warp as a runtime parameter (fewer redundant rmsnorm
// prologues). Built at the ambient NVRTC (12.9.86). See cuda/fused_qkv_rows.cu.
//
//go:embed testdata/fused_qkv_rows.ptx
var fusedQKVRowsPTX []byte

// fusedGURowsPTX: fused_rms_gu_rows, fused_rms_gu with rows-per-warp as a runtime parameter. Built at the ambient NVRTC
// (12.9.86). See cuda/fused_gu_rows.cu.
//
//go:embed testdata/fused_gu_rows.ptx
var fusedGURowsPTX []byte

// mlaPTX: mla_latent_store, mla_head_matvec, mla_q_rope, mla_attn — DeepSeek / Kimi
// Multi-head Latent Attention (MLA) resident decode kernels (FeatMLA).
//
//go:embed testdata/mla.ptx
var mlaPTX []byte

// mlaKV16PTX: mla.cu built with the latent cache as f16 (kvtype.cuh), bound by kvPTX for an f16 cache.
//
//go:embed testdata/mla_kv16.ptx
var mlaKV16PTX []byte

// nibblePosFast, permuteFast and f32tof16 are the int4 layout's bit packers; the layout and the f16 rounding contract
// are documented in package wpack.
func nibblePosFast(i int) int     { return wpack.NibblePos(i) }
func permuteFast(w uint32) uint32 { return wpack.Permute(w) }

// The _kv16 twins: the same sources as the modules above, built with -DKV_F16 (kvtype.cuh), so their K/V cache pointers are __half. The resident
// loads a twin in place of its module when the KV cache is f16 (cudaResident.kvPTX); the f32 modules above are byte-identical to what they were
// before the twins existed.
//
//go:embed testdata/gemv_fwd_kv16.ptx
var gemvFwdKV16PTX []byte

//go:embed testdata/glue_kv16.ptx
var glueKV16PTX []byte

//go:embed testdata/prefill_batched_kv16.ptx
var prefillBatchedKV16PTX []byte

//go:embed testdata/decode_splitkv_kv16.ptx
var decodeSplitKVKV16PTX []byte

//go:embed testdata/prefill_splitkv_kv16.ptx
var prefillSplitKVKV16PTX []byte

//go:embed testdata/decode_fa_kv16.ptx
var decodeFAKV16PTX []byte

//go:embed testdata/attn_fused_kv16.ptx
var attnFusedKV16PTX []byte

//go:embed testdata/attn_fused_bm_kv16.ptx
var attnFusedBMKV16PTX []byte

//go:embed testdata/glue_cap.ptx
var glueCapPTX []byte

//go:embed testdata/glue_kv16_cap.ptx
var glueKV16CapPTX []byte

//go:embed testdata/prefill_batched_cap.ptx
var prefillBatchedCapPTX []byte

//go:embed testdata/prefill_batched_kv16_cap.ptx
var prefillBatchedKV16CapPTX []byte

//go:embed testdata/decode_splitkv_cap.ptx
var decodeSplitKVCapPTX []byte

//go:embed testdata/decode_splitkv_kv16_cap.ptx
var decodeSplitKVKV16CapPTX []byte

// glueKV8PTX: gluePTX built with the KV cache as int8 and per-(position, head) f32 scales (-DKV_I8, kvtype.cuh). Only `attention` reads the cache;
// scoped in docs/measurements/cuda-kv-i8-2026-11/scope.md. Built at the pinned NVRTC 12.6.85 beside the audited glue modules, which stay byte-identical.
//
//go:embed testdata/glue_kv8.ptx
var glueKV8PTX []byte

// prefillBatchedKV8PTX and kv8StorePTX: the int8 cache's batched-prefill attention (prefill_batched.cu built with -DKV_I8) and its quantizing store
// (kv8_store.cu), scoped in docs/measurements/cuda-kv-i8-2026-11/scope.md: built and tested, bound to nothing yet.
//
//go:embed testdata/prefill_batched_kv8.ptx
var prefillBatchedKV8PTX []byte

//go:embed testdata/kv8_store.ptx
var kv8StorePTX []byte

// prefillSplitKVKV8PTX: prefill_splitkv.cu built with -DKV_I8 (the row-batched long-context prefill attention), at the ambient NVRTC like prefill_splitkv.ptx.
//
//go:embed testdata/prefill_splitkv_kv8.ptx
var prefillSplitKVKV8PTX []byte

// decodeSplitKVKV8PTX: decode_splitkv.cu built with -DKV_I8 (the exact long-context decode path), at the ambient NVRTC like decode_splitkv.ptx.
//
//go:embed testdata/decode_splitkv_kv8.ptx
var decodeSplitKVKV8PTX []byte

// decodeFAKV8PTX: decode_fa.cu built with -DKV_I8 (the flash-decode lane's int8 readers), at the ambient NVRTC like decode_fa.ptx.
//
//go:embed testdata/decode_fa_kv8.ptx
var decodeFAKV8PTX []byte

// decodeFACapPTX and decodeFAKV16CapPTX: decode_fa.cu built with -DATTN_SOFTCAP (and -DKV_F16), the flash-decode lane for a model with an
// attention softcap: every fa_partial* kernel takes the cap as its last parameter (withCap). At the ambient NVRTC like decode_fa.ptx.
//
//go:embed testdata/decode_fa_cap.ptx
var decodeFACapPTX []byte

//go:embed testdata/decode_fa_kv16_cap.ptx
var decodeFAKV16CapPTX []byte

// attnFusedKV8PTX and attnFusedBMKV8PTX: the tensor-core prefill tiles (attn_fused.cu, attn_fused_bm.cu) built with -DKV_I8, at the ambient
// NVRTC like their f32 and f16 modules: K and V staged as f16 from the int8 cache and its scales (KV_LDHS), the rest of each tile the f16 build's.
//
//go:embed testdata/attn_fused_kv8.ptx
var attnFusedKV8PTX []byte

//go:embed testdata/attn_fused_bm_kv8.ptx
var attnFusedBMKV8PTX []byte

// gemvFwdKV8PTX: gemv_fwd.cu built with -DKV_I8, at the pinned NVRTC 12.6.85 beside the audited gemv_fwd modules, which stay byte-identical. Its
// rope_kv rotates Q and K in place and stores nothing (KV_ST is a no-op in an int8 build); kv8_store then quantizes the rotated K and the V.
//
//go:embed testdata/gemv_fwd_kv8.ptx
var gemvFwdKV8PTX []byte

// attnPTX is kvPTX for the three modules that hold a kernel a capped layer takes (attention, attn_batched, splitkv_scores): a model with
// an attention softcap loads the variant built with -DATTN_SOFTCAP (cuda/attnscore.cuh), every other model the plain module. There is no
// capped int8 build: on an int8 cache a capped model gets nil, which no load accepts (CUDAKVI8Decline refuses every capped family first).
func (r *cudaResident) attnPTX(f32, kv16, kv8, capF32, capKV16 []byte) []byte {
	if r.attnCap != 0 {
		return r.kvPTX(capF32, capKV16)
	}
	return r.kvPTX8(f32, kv16, kv8)
}

// withCap appends the cap to the argument list of a covered kernel when the model has one: the capped variants take it as their last
// parameter, the plain ones do not.
func (r *cudaResident) withCap(args ...gpu.KernelArg) []gpu.KernelArg {
	if r.attnCap == 0 {
		return args
	}
	return append(slices.Clone(args), gpu.ArgValue(r.attnCap))
}

// mambaPTX: the Mamba-2 decode mixer (mamba_conv, mamba_ssm, mamba_gnorm) for Nemotron-H and Granite-4.0-H, ported from metal/kernels/mamba_kernels_msl.go.
// A module of its own: no existing PTX holds a Mamba kernel. Bound by the Mamba-2 resident builder (cuda/mamba.cu).
//
//go:embed testdata/mamba.ptx
var mambaPTX []byte

// nongatedActPTX: relu2_quant, Nemotron-H's non-gated MLP activation (squared ReLU) fused with the symmetric int8 quantization the down projection reads.
//
//go:embed testdata/nongated_act.ptx
var nongatedActPTX []byte

// inkling2PTX and inkling2KV16PTX: the Inkling 2 decode visit's steps that are not a GEMV (depth mixes, controllers, clip, short
// convolutions, the relative-bias attention over the paged cache, the SITU activation), ported from metal/kernels/inkling2_msl.go. The
// module reads the KV cache, so it has an f16 twin; it has no int8 twin, and an int8 cache fails to load it by name.
//
//go:embed testdata/inkling2.ptx
var inkling2PTX []byte

//go:embed testdata/inkling2_kv16.ptx
var inkling2KV16PTX []byte

// qwen4PTX and qwen4KV16PTX: self-contained Qwen4-MoE decode kernels (4-stream gated residual hyper-connections,
// GDN configurable output-gate norm, QSA partial RoPE + paged KV store + indexer compression/scoring + sparse
// online-softmax attention, PLE signed-sqrt gate + dilated causal conv1d, and indexed W8A8 MoE). Includes
// kvtype.cuh so build_ptx.sh produces both f32 and f16 KV modules.
//
//go:embed testdata/qwen4.ptx
var qwen4PTX []byte

//go:embed testdata/qwen4_kv16.ptx
var qwen4KV16PTX []byte

// nativeMoEPTX: the slot-indexed expert GEMVs and dense GEMVs over all twelve GGUF native low-bit formats (Q2_0, MXFP4,
// NVFP4, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS), with f32 activations and per-expert or scalar output scales;
// their lookup tables are a blob internal/runtime/nativetab builds from aikit (native_experts.go).
//
//go:embed testdata/native_moe.ptx
var nativeMoEPTX []byte

// kvPTX is the module a KV-touching pipeline loads: the f16 twin when the resident's cache is f16, else the f32 module. A module with no
// int8 twin is nil on an int8 cache, so it fails to load rather than reading int8 bytes as floats: an optional module (the tensor-core
// prefill tiles) is then not bound and its fallback runs, a required one fails the build.
func (r *cudaResident) kvPTX(f32, kv16 []byte) []byte {
	return r.kvPTX8(f32, kv16, nil)
}

// kvPTX8 is kvPTX for a module that has an int8 twin (kv8, -DKV_I8): that twin on an int8 cache.
func (r *cudaResident) kvPTX8(f32, kv16, kv8 []byte) []byte {
	switch {
	case r.kvI8:
		return kv8
	case r.kvF16:
		return kv16
	}
	return f32
}
