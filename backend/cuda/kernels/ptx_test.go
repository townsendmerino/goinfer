//go:build cuda

package kernels

import (
	"fmt"
	"os"
	"path/filepath"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
)

type (
	Device       = gpu.Device
	Buffer       = gpu.Buffer
	Pipeline     = gpu.Pipeline
	LaunchConfig = gpu.LaunchConfig
)

var (
	CreateSystemDefaultDevice = gpu.CreateSystemDefaultDevice
	Arg                       = gpu.Arg
)

// The PTX modules the tests load, by the names cuda/kernels.go gives them.
var (
	actGroupPTX              = readPTX("actgroup")
	argmaxPTX                = readPTX("argmax")
	attnBlockPTX             = readPTX("attn_block")
	attnFusedBMKV16PTX       = readPTX("attn_fused_bm_kv16")
	attnFusedBMPTX           = readPTX("attn_fused_bm")
	attnFusedKV16PTX         = readPTX("attn_fused_kv16")
	attnFusedPTX             = readPTX("attn_fused")
	attnFusedVitPTX          = readPTX("attn_fused_vit")
	attnImgPrefillPTX        = readPTX("attn_img_prefill")
	decodeFAKV16PTX          = readPTX("decode_fa_kv16")
	decodeFAPTX              = readPTX("decode_fa")
	decodeFAKV8PTX           = readPTX("decode_fa_kv8")
	decodeFACapPTX           = readPTX("decode_fa_cap")
	decodeFAKV16CapPTX       = readPTX("decode_fa_kv16_cap")
	decodeSplitKVCapPTX      = readPTX("decode_splitkv_cap")
	decodeSplitKVKV16CapPTX  = readPTX("decode_splitkv_kv16_cap")
	decodeSplitKVKV16PTX     = readPTX("decode_splitkv_kv16")
	decodeSplitKVPTX         = readPTX("decode_splitkv")
	decodeSplitKVKV8PTX      = readPTX("decode_splitkv_kv8")
	deltaNetPTX              = readPTX("deltanet")
	fusedQKVPTX              = readPTX("fused_qkv")
	geluQuantPTX             = readPTX("gelu_quant")
	gemmG32MMAPTX            = readPTX("gemm_g32_mma")
	gemmG32ExactPTX          = readPTX("gemm_g32_exact")
	gemmMMAPTX               = readPTX("gemm_w4a8_mma")
	gemmW8PTX                = readPTX("gemm_w8a8_mma")
	gemmW4ExactPTX           = readPTX("gemm_w4a8_exact")
	gemmTC80PTX              = readPTX("gemm_w4a8_tc80")
	gemvFwdPTX               = readPTX("gemv_fwd")
	gemvRNPTX                = readPTX("gemv_w4a8_rn")
	gemvW4F32PTX             = readPTX("gemv_w4f32")
	gemvW8BatchedPTX         = readPTX("gemv_w8a8_batched")
	glueCapPTX               = readPTX("glue_cap")
	glueKV16CapPTX           = readPTX("glue_kv16_cap")
	glueKV16PTX              = readPTX("glue_kv16")
	gluePTX                  = readPTX("glue")
	glueKV8PTX               = readPTX("glue_kv8")
	prefillBatchedKV8PTX     = readPTX("prefill_batched_kv8")
	kv8StorePTX              = readPTX("kv8_store")
	gptOssActPTX             = readPTX("gptoss_act")
	layernormQuantPTX        = readPTX("layernorm_quant")
	mlaPTX                   = readPTX("mla")
	moePTX                   = readPTX("moe")
	moeRowsPTX               = readPTX("moe_rows")
	inkling2PTX              = readPTX("inkling2")
	nativeMoEPTX             = readPTX("native_moe")
	inkling2KV16PTX          = readPTX("inkling2_kv16")
	qwen4PTX                 = readPTX("qwen4")
	qwen4KV16PTX             = readPTX("qwen4_kv16")
	prefillBatchedCapPTX     = readPTX("prefill_batched_cap")
	prefillBatchedKV16CapPTX = readPTX("prefill_batched_kv16_cap")
	prefillBatchedKV16PTX    = readPTX("prefill_batched_kv16")
	prefillBatchedPTX        = readPTX("prefill_batched")
	prefillG32PTX            = readPTX("prefill_g32")
	prefillSplitKVKV16PTX    = readPTX("prefill_splitkv_kv16")
	prefillSplitKVPTX        = readPTX("prefill_splitkv")
	prefillSplitKVKV8PTX     = readPTX("prefill_splitkv_kv8")
	ropeMRopePrefillPTX      = readPTX("rope_mrope_prefill")
	ropePairwisePTX          = readPTX("rope_pairwise")
)

// readPTX reads cuda/testdata/<name>.ptx. The files are committed, so a missing one is a broken checkout and panics
// at init rather than surfacing later as a module-load error inside some test.
func readPTX(name string) []byte {
	b, err := os.ReadFile(filepath.Join("..", "testdata", name+".ptx"))
	if err != nil {
		panic(fmt.Sprintf("cuda/kernels: %v", err))
	}
	return b
}

// moePTXOrOverride returns moe.ptx, or the file GOINFER_MOE_PTX_FILE names: a scratch build at a different MOE_MAX_E,
// so the reservation tests can measure it without regenerating the committed PTX.
func moePTXOrOverride() []byte {
	if p := os.Getenv("GOINFER_MOE_PTX_FILE"); p != "" {
		b, err := os.ReadFile(p)
		if err != nil {
			panic("GOINFER_MOE_PTX_FILE unreadable: " + err.Error())
		}
		return b
	}
	return moePTX
}
