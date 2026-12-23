// Package launchgeom holds the launch geometry the CUDA kernels hard-code, and the functions that derive launch shapes
// from it. Each constant mirrors a #define or template parameter in a .cu source and must change with it. It imports
// only the standard library, so kernel tests can launch the kernels the way package cuda does without reaching decoder.
// The values are pinned by cuda's TestLaunchGeometry_identity.
package launchgeom

import "strings"

// FaWarps is fa_partial's warps per CTA (FA_WARPS in decode_fa.cu): the partial buffer holds nSplit*FaWarps units per
// head.
const FaWarps = 8

// FaMaxRows is the most verify rows one multi-row attention call covers (the partial buffer is sized for it); a longer
// batch is processed in chunks of this many rows.
const FaMaxRows = 16

// AttnFusedBM, AttnFusedThreads and AttnFusedKPAD equal BM, WARPS*32 and KPAD in attn_fused.cu. BN equals BM there, so
// one constant serves both the query tile and the key tile. Below AttnFusedMinRows query rows (one m16n8k8 tile's M)
// the fused kernel stages 64 rows of K/V for a handful of real ones, and attn_batched, also exact, is faster and
// bit-identical.
const (
	AttnFusedBM      = 64
	AttnFusedThreads = 128
	AttnFusedKPAD    = 8
	AttnFusedMinRows = 16
)

// FaRowsPerCTA mirrors FaRows<HD, G>::R in decode_fa.cu: rows handled per CTA, chosen so the R*G*(hd/32) accumulators
// stay near 64 registers. The kernel and this function must agree (the grid's z extent is derived from it);
// TestFlashDecodeRowsBitIdentical fails if they do not, because rows would be skipped.
func FaRowsPerCTA(hd, g int) int {
	raw := 64 / ((hd / 32) * g)
	return min(max(raw, 1), 8)
}

// FaRun is a maximal run of consecutive verify rows that share a chunk partition (equal WinStart and Per), so one
// multi-row launch can serve them and each row still sees exactly the partition the M=1 kernel gives it.
type FaRun struct{ Row0, N, NKeys0, WinStart, Per int }

// FaRowRuns groups rows i=0..m-1, with nKeys_i = n0+i and the layer's sliding window, into runs. Per_i = ceil(span_i / s).
func FaRowRuns(n0, m, window, s int) []FaRun {
	var runs []FaRun
	for i := range m {
		nk := n0 + i
		ws := 0
		if window > 0 && nk > window {
			ws = nk - window
		}
		per := (nk - ws + s - 1) / s
		if k := len(runs) - 1; k >= 0 && runs[k].WinStart == ws && runs[k].Per == per {
			runs[k].N++
			continue
		}
		runs = append(runs, FaRun{Row0: i, N: 1, NKeys0: nk, WinStart: ws, Per: per})
	}
	return runs
}

// ImgBlockMaxNWin widens a layer's causal shared-memory row count (causalMaxNWin) for a bidirectional image block
// [imgStart,imgEnd). cuda's checkPrefillShmemImg and prefillCore's attn_img_batched launch both call it, so the check
// and the allocation cannot drift apart. No block (imgEnd<=imgStart) returns causalMaxNWin. A query row inside the block
// sees keys [max(pos-window+1,0), imgEnd) when windowed and [0, imgEnd) when not (derivation in the header of
// cuda/attn_img_prefill.cu): the widest row is imgEnd when the block starts at or before window-1, else
// imgLen+window-1.
func ImgBlockMaxNWin(causalMaxNWin, window, imgStart, imgEnd int) int {
	if imgEnd <= imgStart {
		return causalMaxNWin
	}
	blockMax := imgEnd
	if window > 0 {
		if imgStart > window-1 {
			blockMax = (imgEnd - imgStart) + window - 1
		}
	}
	return max(causalMaxNWin, blockMax)
}

// ImgBlocksMaxNWin is ImgBlockMaxNWin over several blocks: each row sees at most its own block, so the widest window is
// the widest over the blocks.
func ImgBlocksMaxNWin(causalMaxNWin, window int, blocks [][2]int) int {
	n := causalMaxNWin
	for _, b := range blocks {
		n = max(n, ImgBlockMaxNWin(causalMaxNWin, window, b[0], b[1]))
	}
	return n
}

// GemvRNRows and GemvRNMT equal RN and MT in gemv_w4a8_rn.cu: each warp computes GemvRNRows output rows and keeps
// GemvRNMT accumulators per row. GemvRNThreads is the block size it is launched with. Results are bit-identical for any
// RN; 2 is the profiled optimum at the register and occupancy limit. TestGemvRN_matchesCuDefines holds the two to the .cu.
const (
	GemvRNRows    = 2
	GemvRNMT      = 16
	GemvRNThreads = 256
)

// GemvRNGridX is gemv_w4a8_rn's grid for n output rows: one warp per GemvRNRows rows, GemvRNThreads/32 warps per block.
func GemvRNGridX(n int) int {
	warps := (n + GemvRNRows - 1) / GemvRNRows
	perBlock := GemvRNThreads / 32
	return (warps + perBlock - 1) / perBlock
}

// GemmW4Exact* equal X4M, X4N, X4WARPS*32, X4ASTR and X4WSTR in gemm_w4a8_exact.cu: a block computes a GemmW4ExactBM x
// GemmW4ExactBN output tile with GemmW4ExactThreads threads, staging 32 weight words of each row a step.
// TestGemmW4Exact_matchesCuDefines holds them to the .cu.
const (
	GemmW4ExactBM      = 16
	GemmW4ExactBN      = 32
	GemmW4ExactThreads = 128
	GemmW4ExactAStride = 36
	GemmW4ExactWStride = 12
)

// GemmW4ExactShmem is gemm_w4a8_exact's shared memory in bytes: a step's activations for 32 lanes, its weights for 32 lanes in each
// of the tile's 8-column strips, and four words of scales a column.
func GemmW4ExactShmem() uint32 {
	return 4 * (32*GemmW4ExactAStride + GemmW4ExactBN*4*GemmW4ExactWStride + GemmW4ExactBN*4)
}

// GemmW4ExactGrid is gemm_w4a8_exact's grid for an n-column, m-row output. Its x runs over m, as GemmG32ExactGrid's.
func GemmW4ExactGrid(n, m int) (x, y uint32) {
	return uint32((m + GemmW4ExactBM - 1) / GemmW4ExactBM), uint32((n + GemmW4ExactBN - 1) / GemmW4ExactBN)
}

// KQuantGemvRows equals KQ_ROWS in actgroup.cu: the rows a warp of the standalone native Q5_K and Q6_K GEMVs (gemv_q5k_g32,
// gemv_q6k_g32), A1-G0's pick. TestKQuantGemv_matchesCuDefine
// holds the two together.
const KQuantGemvRows = 1

// KQuantGemvGridX is gemv_q5k_g32 / gemv_q6k_g32's grid for n output rows: 8 warps a 256-thread block, KQuantGemvRows rows a
// warp.
func KQuantGemvGridX(n int) int {
	return (n + 8*KQuantGemvRows - 1) / (8 * KQuantGemvRows)
}

// PrefillG32Rows and PrefillG32MT equal RN and MT in prefill_g32.cu: each warp of a per-32 rows GEMV computes PrefillG32Rows
// output rows over a tile of PrefillG32MT activation rows, 8 warps a 256-thread block. TestPrefillG32_matchesCuDefines holds
// them to the .cu.
const (
	PrefillG32Rows = 2
	PrefillG32MT   = 8
)

// PrefillG32RowsGridX is the per-32 rows GEMVs' grid for n output rows.
func PrefillG32RowsGridX(n int) int {
	return (n + 8*PrefillG32Rows - 1) / (8 * PrefillG32Rows)
}

// GemmMMABM, GemmMMABN, GemmMMAThreads, GemmMMAKStep, GemmMMAAPad and GemmMMAWPad equal GBM, GBN, GWARPS*32, GKSTEP, GAPAD and
// GWPAD in gemm_w4a8_mma.cu: a block computes a GemmMMABM x GemmMMABN output tile with GemmMMAThreads threads, staging GemmMMAKStep K
// elements of both operands per pass, each row padded by its pad's words. TestGemmMMA_matchesCuDefines holds them to the .cu.
const (
	GemmMMABM      = 64
	GemmMMABN      = 64
	GemmMMAThreads = 128
	GemmMMAKStep   = 128
	GemmMMAAPad    = 4
	GemmMMAWPad    = 4
)

// GemmMMAShmem is gemm_w4a8_mma's shared memory in bytes: a pass of activations (a word per 4 elements) and weights (per 8).
func GemmMMAShmem() uint32 {
	return 4 * (GemmMMABM*(GemmMMAKStep/4+GemmMMAAPad) + GemmMMABN*(GemmMMAKStep/8+GemmMMAWPad))
}

// GemmMMAGrid is gemm_w4a8_mma's grid for an n-column, m-row output: one block a GemmMMABN x GemmMMABM tile.
func GemmMMAGrid(n, m int) (x, y uint32) {
	return uint32((n + GemmMMABN - 1) / GemmMMABN), uint32((m + GemmMMABM - 1) / GemmMMABM)
}

// GemmG32MMA* equal G32BM, G32BN, G32WARPS*32, G32KSTEP, G32APAD, G32SPAD, G32SPAD6, G32WPAD and G32W6 in gemm_g32_mma.cu: a block
// computes a GemmG32MMABM x GemmG32MMABN output tile with GemmG32MMAThreads threads, staging one 256-element super-block of
// activations, per-32 scales and sums, and weights per pass. TestGemmG32MMA_matchesCuDefines holds them to the .cu.
const (
	GemmG32MMABM      = 64
	GemmG32MMABN      = 64
	GemmG32MMAThreads = 128
	GemmG32MMAKStep   = 256
	GemmG32MMAAPad    = 4
	GemmG32MMASPad    = 1
	GemmG32MMASPad6   = 2
	GemmG32MMAWPad    = 4
	GemmG32MMAW6      = 48
)

// GemmG32MMAShmem is the shared memory in bytes of gemm_g32_mma.cu's kernel for a weight kind ("q4k", "q5k" or "q6k"): the words of a
// row of activations, scales (Q6_K has no sums) and weights, for 64 rows of each.
func GemmG32MMAShmem(kind string) uint32 {
	act, scales, weights := GemmG32MMAKStep/4+GemmG32MMAAPad, 2*(8+GemmG32MMASPad), GemmG32MMAKStep/8+GemmG32MMAWPad
	if kind == "q6k" {
		scales, weights = 8+GemmG32MMASPad6, GemmG32MMAW6
	}
	return uint32(4 * (GemmG32MMABM*(act+scales) + GemmG32MMABN*weights))
}

// GemmG32MMAGrid is gemm_g32_mma's grid for an n-column, m-row output: one block a GemmG32MMABN x GemmG32MMABM tile.
func GemmG32MMAGrid(n, m int) (x, y uint32) {
	return uint32((n + GemmG32MMABN - 1) / GemmG32MMABN), uint32((m + GemmG32MMABM - 1) / GemmG32MMABM)
}

// GemmG32Exact* equal GXM, GXN, GXWARPS*32, GXASTR and GXWSTR in gemm_g32_exact.cu: a block computes a GemmG32ExactBM x
// GemmG32ExactBN output tile with GemmG32ExactThreads threads. TestGemmG32Exact_matchesCuDefines holds them to the .cu.
const (
	GemmG32ExactBM      = 32
	GemmG32ExactBN      = 64
	GemmG32ExactThreads = 128
	GemmG32ExactAStride = 20
	GemmG32ExactWStride = 12
)

// GemmG32ExactShmem is gemm_g32_exact's shared memory in bytes: GemmG32ExactAStride words a row of M in the tile and
// GemmG32ExactWStride a column of N.
func GemmG32ExactShmem() uint32 {
	return 4 * (GemmG32ExactBM*GemmG32ExactAStride + GemmG32ExactBN*GemmG32ExactWStride)
}

// GemmG32ExactGrid is gemm_g32_exact's grid for an n-column, m-row output. Its x runs over m, unlike the other GEMMs'.
func GemmG32ExactGrid(n, m int) (x, y uint32) {
	return uint32((m + GemmG32ExactBM - 1) / GemmG32ExactBM), uint32((n + GemmG32ExactBN - 1) / GemmG32ExactBN)
}

// GemmW8G32* equal GYM, GYN, GYWARPS*32 and GYSTR in gemm_g32_exact.cu, for gemm_w8a8_g32_exact: a block computes a GemmW8G32BM x
// GemmW8G32BN output tile with GemmW8G32Threads threads, staging 32 words of each row a step.
// TestGemmG32Exact_matchesCuDefines holds them to the .cu.
const (
	GemmW8G32BM      = 16
	GemmW8G32BN      = 32
	GemmW8G32Threads = 128
	GemmW8G32Stride  = 36
)

// GemmW8G32Shmem is gemm_w8a8_g32_exact's shared memory in bytes: a step of both operands' rows.
func GemmW8G32Shmem() uint32 { return 4 * (GemmW8G32BM + GemmW8G32BN) * GemmW8G32Stride }

// GemmW8G32Grid is gemm_w8a8_g32_exact's grid for an n-column, m-row output. Its x runs over m, as GemmG32ExactGrid's.
func GemmW8G32Grid(n, m int) (x, y uint32) {
	return uint32((m + GemmW8G32BM - 1) / GemmW8G32BM), uint32((n + GemmW8G32BN - 1) / GemmW8G32BN)
}

// GemmW8* equal W8BM, W8BN, W8WARPS*32, W8STEP and W8PAD in gemm_w8a8_mma.cu: a block computes a GemmW8BM x GemmW8BN output
// tile with GemmW8Threads threads, staging GemmW8Step words of each row a step. TestGemmW8_matchesCuDefines holds them to the .cu.
const (
	GemmW8BM      = 64
	GemmW8BN      = 64
	GemmW8Threads = 128
	GemmW8Step    = 32
	GemmW8Pad     = 4
)

// GemmW8Shmem is gemm_w8a8_mma's shared memory in bytes: a step of both operands' rows.
func GemmW8Shmem() uint32 { return 4 * (GemmW8BM + GemmW8BN) * (GemmW8Step + GemmW8Pad) }

// GemmW8Grid is gemm_w8a8_mma's grid for an n-column, m-row output.
func GemmW8Grid(n, m int) (x, y uint32) {
	return uint32((n + GemmW8BN - 1) / GemmW8BN), uint32((m + GemmW8BM - 1) / GemmW8BM)
}

// GemmTC80Threads is TC_WARPS*32 in gemm_w4a8_tc80.cu, and GemmTC80BN its 16*TC_WARPS weight rows a block. The kernel comes in
// token tiles of 16, 32, 48 and 64 rows (gemm_w4a8_tc80_bm16 .. _bm64); TestGemmTC80_matchesCuDefines holds both to the .cu.
const (
	GemmTC80Threads = 128
	GemmTC80BN      = 64
)

// GemmTC80Tile is the token tile gemm_w4a8_tc80 runs an m-row pass at: the smallest of 16, 32 and 48 that holds it, else 64,
// with a pass wider than 64 rows run as several 64-row tiles: a 96- or 128-row tile needs ~150 registers a thread, which leaves
// room for one block on an SM.
func GemmTC80Tile(m int) int {
	switch {
	case m <= 16:
		return 16
	case m <= 32:
		return 32
	case m <= 48:
		return 48
	}
	return 64
}

// GemmTC80Grid is gemm_w4a8_tc80's grid for an n-column, m-row output at token tile bm: x over weight rows, y over tokens.
func GemmTC80Grid(n, m, bm int) (x, y uint32) {
	return uint32((n + GemmTC80BN - 1) / GemmTC80BN), uint32((m + bm - 1) / bm)
}

// GumbelThreads is GB_THREADS in gumbel.cu, the block size of gumbel_stage1 and gumbel_stage2; each stage-1 thread covers 4
// vocabulary entries. TestGumbel_matchesCuDefine holds it to the .cu.
const GumbelThreads = 256

// GumbelBlocks is gumbel_stage1's grid for a vocabulary of v entries, and the length of the (key, index) pairs it writes
// for stage 2.
func GumbelBlocks(v int) int { return (v + 4*GumbelThreads - 1) / (4 * GumbelThreads) }

// PTXSourceName is the .cu a shipped module is built from, and whether it is the attention-softcap twin, whose kernels take a
// trailing float attnCap parameter: <k>.ptx, <k>_kv16.ptx (-DKV_F16), <k>_cap.ptx and <k>_kv16_cap.ptx (-DATTN_SOFTCAP), and
// <k>_sm75.ptx (built at compute_75) all come from <k>.cu (build_ptx.sh).
func PTXSourceName(mod string) (src string, capped bool) {
	if s, ok := strings.CutSuffix(mod, "_kv16_cap"); ok {
		return s, true
	}
	if s, ok := strings.CutSuffix(mod, "_cap"); ok {
		return s, true
	}
	if s, ok := strings.CutSuffix(mod, "_kv8"); ok {
		return s, false
	}
	if s, ok := strings.CutSuffix(mod, "_sm75"); ok {
		return s, false
	}
	return strings.TrimSuffix(mod, "_kv16"), false
}
