package launchgeom

import (
	"os"
	"regexp"
	"strconv"
	"testing"
)

// TestGemvRN_matchesCuDefines holds GemvRNRows and GemvRNMT to the #define defaults in gemv_w4a8_rn.cu, so a change to one
// side alone fails here instead of launching the kernel with a grid that skips or repeats rows.
func TestGemvRN_matchesCuDefines(t *testing.T) {
	b, err := os.ReadFile("../../gemv_w4a8_rn.cu")
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]int{"RN": GemvRNRows, "MT": GemvRNMT} {
		m := regexp.MustCompile(`(?m)^#define ` + name + ` (\d+)$`).FindSubmatch(b)
		if m == nil {
			t.Fatalf("gemv_w4a8_rn.cu has no #define %s", name)
		}
		if got, _ := strconv.Atoi(string(m[1])); got != want {
			t.Errorf("gemv_w4a8_rn.cu defines %s %d; launchgeom has %d", name, got, want)
		}
	}
}

// TestKQuantGemv_matchesCuDefine holds KQuantGemvRows to #define KQ_ROWS in actgroup.cu, so a change to one side alone fails
// here instead of launching gemv_q5k_g32 / gemv_q6k_g32 with a grid that skips or repeats rows.
func TestKQuantGemv_matchesCuDefine(t *testing.T) {
	b, err := os.ReadFile("../../actgroup.cu")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`(?m)^#define KQ_ROWS (\d+)$`).FindSubmatch(b)
	if m == nil {
		t.Fatal("actgroup.cu has no #define KQ_ROWS")
	}
	if got, _ := strconv.Atoi(string(m[1])); got != KQuantGemvRows {
		t.Errorf("actgroup.cu defines KQ_ROWS %d; launchgeom has %d", got, KQuantGemvRows)
	}
}

// TestPrefillG32_matchesCuDefines holds PrefillG32Rows and PrefillG32MT to prefill_g32.cu's RN and MT, so a change to one side
// alone fails here instead of launching the per-32 rows GEMVs with a grid that skips or repeats rows.
func TestPrefillG32_matchesCuDefines(t *testing.T) {
	b, err := os.ReadFile("../../prefill_g32.cu")
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]int{"RN": PrefillG32Rows, "MT": PrefillG32MT} {
		m := regexp.MustCompile(`(?m)^#define ` + name + ` (\d+)$`).FindSubmatch(b)
		if m == nil {
			t.Fatalf("prefill_g32.cu has no #define %s", name)
		}
		if got, _ := strconv.Atoi(string(m[1])); got != want {
			t.Errorf("prefill_g32.cu defines %s %d; launchgeom has %d", name, got, want)
		}
	}
}

// TestGemmMMA_matchesCuDefines holds the GemmMMA* tile constants to gemm_w4a8_mma.cu's defines (GemmMMAThreads to GWARPS*32),
// so a change to one side alone fails here instead of launching the kernel with a grid or shared-memory size it does not use.
func TestGemmMMA_matchesCuDefines(t *testing.T) {
	b, err := os.ReadFile("../../gemm_w4a8_mma.cu")
	if err != nil {
		t.Fatal(err)
	}
	// Each define times its unit is the launchgeom value: GWARPS counts warps, so it is compared as GWARPS*32 and a thread
	// count that is not a multiple of 32 cannot match by truncation.
	for name, want := range map[string]struct{ value, unit int }{
		"GBM": {GemmMMABM, 1}, "GBN": {GemmMMABN, 1}, "GWARPS": {GemmMMAThreads, 32}, "GKSTEP": {GemmMMAKStep, 1}, "GAPAD": {GemmMMAAPad, 1}, "GWPAD": {GemmMMAWPad, 1},
	} {
		m := regexp.MustCompile(`(?m)^#define ` + name + ` (\d+)\b`).FindSubmatch(b)
		if m == nil {
			t.Fatalf("gemm_w4a8_mma.cu has no #define %s", name)
		}
		if got, _ := strconv.Atoi(string(m[1])); got*want.unit != want.value {
			t.Errorf("gemm_w4a8_mma.cu defines %s %d (x%d = %d); launchgeom has %d", name, got, want.unit, got*want.unit, want.value)
		}
	}
}

// TestGemmG32MMA_matchesCuDefines holds GemmG32MMA* to gemm_g32_mma.cu's defines.
func TestGemmG32MMA_matchesCuDefines(t *testing.T) {
	b, err := os.ReadFile("../../gemm_g32_mma.cu")
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]struct{ value, unit int }{
		"G32BM": {GemmG32MMABM, 1}, "G32BN": {GemmG32MMABN, 1}, "G32WARPS": {GemmG32MMAThreads, 32},
		"G32KSTEP": {GemmG32MMAKStep, 1}, "G32APAD": {GemmG32MMAAPad, 1}, "G32SPAD": {GemmG32MMASPad, 1},
		"G32SPAD6": {GemmG32MMASPad6, 1}, "G32WPAD": {GemmG32MMAWPad, 1}, "G32W6": {GemmG32MMAW6, 1},
	} {
		m := regexp.MustCompile(`(?m)^#define ` + name + ` (\d+)\b`).FindSubmatch(b)
		if m == nil {
			t.Fatalf("gemm_g32_mma.cu has no #define %s", name)
		}
		if got, _ := strconv.Atoi(string(m[1])); got*want.unit != want.value {
			t.Errorf("gemm_g32_mma.cu defines %s %d (x%d = %d); launchgeom has %d", name, got, want.unit, got*want.unit, want.value)
		}
	}
}

// cuDefines checks each named #define of a .cu, times its unit, against a launchgeom constant.
func cuDefines(t *testing.T, file string, want map[string]struct{ value, unit int }) {
	t.Helper()
	b, err := os.ReadFile("../../" + file)
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range want {
		m := regexp.MustCompile(`(?m)^#define ` + name + ` (\d+)\b`).FindSubmatch(b)
		if m == nil {
			t.Fatalf("%s has no #define %s", file, name)
		}
		if got, _ := strconv.Atoi(string(m[1])); got*want.unit != want.value {
			t.Errorf("%s defines %s %d (x%d = %d); launchgeom has %d", file, name, got, want.unit, got*want.unit, want.value)
		}
	}
}

// TestGemmW4Exact_matchesCuDefines holds GemmW4Exact* to gemm_w4a8_exact.cu's defines.
func TestGemmW4Exact_matchesCuDefines(t *testing.T) {
	cuDefines(t, "gemm_w4a8_exact.cu", map[string]struct{ value, unit int }{
		"X4M": {GemmW4ExactBM, 1}, "X4N": {GemmW4ExactBN, 1}, "X4WARPS": {GemmW4ExactThreads, 32},
		"X4ASTR": {GemmW4ExactAStride, 1}, "X4WSTR": {GemmW4ExactWStride, 1},
	})
}

// TestGemmG32Exact_matchesCuDefines holds GemmG32Exact* and GemmW8G32* to gemm_g32_exact.cu's defines.
func TestGemmG32Exact_matchesCuDefines(t *testing.T) {
	cuDefines(t, "gemm_g32_exact.cu", map[string]struct{ value, unit int }{
		"GXM": {GemmG32ExactBM, 1}, "GXN": {GemmG32ExactBN, 1}, "GXWARPS": {GemmG32ExactThreads, 32},
		"GXASTR": {GemmG32ExactAStride, 1}, "GXWSTR": {GemmG32ExactWStride, 1},
		"GYM": {GemmW8G32BM, 1}, "GYN": {GemmW8G32BN, 1}, "GYWARPS": {GemmW8G32Threads, 32}, "GYSTR": {GemmW8G32Stride, 1},
	})
}

// TestGemmW8_matchesCuDefines holds GemmW8* to gemm_w8a8_mma.cu's defines.
func TestGemmW8_matchesCuDefines(t *testing.T) {
	cuDefines(t, "gemm_w8a8_mma.cu", map[string]struct{ value, unit int }{
		"W8BM": {GemmW8BM, 1}, "W8BN": {GemmW8BN, 1}, "W8WARPS": {GemmW8Threads, 32},
		"W8STEP": {GemmW8Step, 1}, "W8PAD": {GemmW8Pad, 1},
	})
}

// TestGemmTC80_matchesCuDefines holds GemmTC80Threads and GemmTC80BN to gemm_w4a8_tc80.cu's TC_WARPS (32 threads and 16
// weight rows a warp), and GemmTC80Tile's tiles to the kernel's entry points.
func TestGemmTC80_matchesCuDefines(t *testing.T) {
	b, err := os.ReadFile("../../gemm_w4a8_tc80.cu")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`(?m)^#define TC_WARPS (\d+)\b`).FindSubmatch(b)
	if m == nil {
		t.Fatal("gemm_w4a8_tc80.cu has no #define TC_WARPS")
	}
	if w, _ := strconv.Atoi(string(m[1])); w*32 != GemmTC80Threads || w*16 != GemmTC80BN {
		t.Errorf("gemm_w4a8_tc80.cu defines TC_WARPS %d; launchgeom has %d threads, %d rows", w, GemmTC80Threads, GemmTC80BN)
	}
	for _, rows := range []int{1, 16, 17, 32, 33, 48, 49, 64, 65, 128, 512} {
		bm := GemmTC80Tile(rows)
		if !regexp.MustCompile(`__global__ void __launch_bounds__\(TC_WARPS \* 32\) gemm_w4a8_tc80_bm` + strconv.Itoa(bm) + `\(`).Match(b) {
			t.Errorf("GemmTC80Tile(%d) = %d, but gemm_w4a8_tc80.cu emits no gemm_w4a8_tc80_bm%d", rows, bm, bm)
		}
	}
}

// TestGumbel_matchesCuDefine holds GumbelThreads to GB_THREADS in gumbel.cu: the kernels' shared arrays and reductions are
// sized by the define, so a launch with another block size reads or skips entries.
func TestGumbel_matchesCuDefine(t *testing.T) {
	b, err := os.ReadFile("../../gumbel.cu")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`(?m)^#define GB_THREADS (\d+)\b`).FindSubmatch(b)
	if m == nil {
		t.Fatal("gumbel.cu has no #define GB_THREADS")
	}
	if got, _ := strconv.Atoi(string(m[1])); got != GumbelThreads {
		t.Errorf("gumbel.cu defines GB_THREADS %d; launchgeom has GumbelThreads %d", got, GumbelThreads)
	}
}

// TestPTXSourceName_theFourForms: each shipped module form names its base .cu, and only the _cap forms are the softcap twin.
func TestPTXSourceName_theFourForms(t *testing.T) {
	for _, c := range []struct {
		mod, src string
		capped   bool
	}{{"attn_fused", "attn_fused", false}, {"attn_fused_kv16", "attn_fused", false}, {"attn_fused_cap", "attn_fused", true}, {"attn_fused_kv16_cap", "attn_fused", true},
		{"attn_fused_kv8", "attn_fused", false}, {"gemm_f16_tc80_sm75", "gemm_f16_tc80", false}} {
		if src, capped := PTXSourceName(c.mod); src != c.src || capped != c.capped {
			t.Errorf("PTXSourceName(%q) = %q, %v; want %q, %v", c.mod, src, capped, c.src, c.capped)
		}
	}
}
