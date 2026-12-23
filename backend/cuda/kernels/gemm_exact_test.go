//go:build cuda

package kernels

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
)

// exactGemmRig uploads test operands, runs a reference kernel and its tensor-core twin over them and compares every output's bits.
type exactGemmRig struct {
	t      *testing.T
	dev    *gpu.Device
	stream gpu.Queue
}

func newExactGemmRig(t *testing.T) *exactGemmRig {
	t.Helper()
	dev, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	t.Cleanup(dev.ReleaseObjects)
	return &exactGemmRig{t, dev, dev.NewCommandQueue()}
}

func (g *exactGemmRig) pipeline(ptx []byte, name string) gpu.Pipeline {
	g.t.Helper()
	mod, err := g.dev.CompileLibrary(ptx)
	if err != nil {
		g.t.Fatalf("%s: %v", name, err)
	}
	pl, err := g.dev.NewComputePipeline(mod, name)
	if err != nil {
		g.t.Fatalf("%s: %v", name, err)
	}
	return pl
}

// upload32 uploads words or floats into a buffer released with the subtest.
func upload32[T int32 | float32 | byte](t *testing.T, dev *gpu.Device, v []T, size int) gpu.Buffer {
	t.Helper()
	b := dev.MustBuf(len(v)*size, 0, "exact gemm test")
	t.Cleanup(func() { dev.ReleaseBuf(b) })
	if err := gpu.Upload(b, v); err != nil {
		t.Fatal(err)
	}
	return b
}

// sameOutputs launches ref and gemm, each given its own copy of init as dst, and fails on the first output whose bits differ.
func (g *exactGemmRig) sameOutputs(t *testing.T, init []float32, n int, ref, gemm func(dst gpu.Buffer) error) {
	t.Helper()
	var out [2][]float32
	for i, launch := range []func(gpu.Buffer) error{ref, gemm} {
		dst := upload32(t, g.dev, init, 4)
		if err := launch(dst); err != nil {
			t.Fatal(err)
		}
		if err := g.stream.Sync(); err != nil {
			t.Fatal(err)
		}
		out[i] = make([]float32, len(init))
		if err := gpu.Download(dst, out[i]); err != nil {
			t.Fatal(err)
		}
	}
	bad, moved := 0, 0
	for i := range init {
		if math.Float32bits(out[0][i]) != math.Float32bits(out[1][i]) {
			if bad == 0 {
				t.Errorf("output (m=%d, n=%d): reference %v, GEMM %v", i/n, i%n, out[0][i], out[1][i])
			}
			bad++
		}
		if out[0][i] != init[i] {
			moved++
		}
	}
	if bad > 0 {
		t.Errorf("%d of %d outputs differ", bad, len(init))
	}
	if moved < len(init)*9/10 {
		t.Fatalf("VOID: the reference wrote only %d of %d outputs", moved, len(init))
	}
}

// signedCodes fills words with random int8 codes in [-127, 127].
func signedCodes(rng *rand.Rand, words int) []int32 {
	w := make([]int32, words)
	for i := range w {
		var p uint32
		for b := range 4 {
			p |= uint32(uint8(int8(rng.IntN(255)-127))) << (8 * b)
		}
		w[i] = int32(p)
	}
	return w
}

func randFloats(rng *rand.Rand, n int, scale float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = (rng.Float32() - 0.5) * scale
	}
	return v
}

// TestGemmG32Exact_matchesRows: gemm_g32_exact.cu's kernels give their prefill_g32.cu rows GEMV's bits for every output, at M and N
// inside, at and past the 32 x 64 tile, at every count of super-blocks from 1 to 9 (a fold whose lanes have no block, one block
// and two) and at an FFN width, with and without a bias, writing and accumulating.
func TestGemmG32Exact_matchesRows(t *testing.T) {
	g := newExactGemmRig(t)
	type shape struct{ N, nSB, M int }
	shapes := []shape{{64, 12, 32}, {130, 6, 65}, {15, 35, 17}, {200, 12, 100}, {1, 1, 1}, {63, 2, 31}}
	for nSB := 1; nSB <= 9; nSB++ {
		shapes = append(shapes, shape{70, nSB, 33})
	}
	for _, k := range []struct{ kind, ref, gemm string }{
		{"q4k", "gemv_q4k_g32_rows", "gemm_q4k_g32_exact"},
		{"q5k", "gemv_q5k_g32_rows", "gemm_q5k_g32_exact"},
		{"q6k", "gemv_q6k_g32_rows", "gemm_q6k_g32_exact"},
	} {
		ref, gemm := g.pipeline(prefillG32PTX, k.ref), g.pipeline(gemmG32ExactPTX, k.gemm)
		for i, sh := range shapes {
			withBias, accum := i%2 == 1, int32(i/2%2)
			t.Run(fmt.Sprintf("%s/N%d_SB%d_M%d_b%v_a%d", k.kind, sh.N, sh.nSB, sh.M, withBias, accum), func(t *testing.T) {
				rng := rand.New(rand.NewPCG(11, uint64(i)))
				nG := sh.nSB * 8
				codes := signedCodes(rng, sh.M*nG*8)
				scales := make([]float32, sh.M*2*nG) // a row's group scales, then scale times the group's sum of codes (quantG32)
				for m := range sh.M {
					for gr := range nG {
						sum := 0
						for _, w := range codes[(m*nG+gr)*8:][:8] {
							for b := range 4 {
								sum += int(int8(uint32(w) >> (8 * b)))
							}
						}
						s := rng.Float32()*0.04 + 0.005
						scales[m*2*nG+gr], scales[m*2*nG+nG+gr] = s, s*float32(sum)
					}
				}
				w := upload32(t, g.dev, buildSyntheticKQuant(rng, k.kind, sh.N, sh.nSB), 1)
				a, as := upload32(t, g.dev, codes, 4), upload32(t, g.dev, scales, 4)
				bias := gpu.ArgNull()
				if withBias {
					bias = gpu.Arg(upload32(t, g.dev, randFloats(rng, sh.N, 0.5), 4))
				}
				launch := func(pl gpu.Pipeline, cfg gpu.LaunchConfig) func(gpu.Buffer) error {
					return func(dst gpu.Buffer) error {
						return g.stream.Launch(pl, cfg, gpu.Arg(w), gpu.Arg(a), gpu.Arg(as), bias, gpu.ArgValue(int32(sh.N)),
							gpu.ArgValue(int32(sh.nSB)), gpu.ArgValue(int32(sh.M)), gpu.Arg(dst), gpu.ArgValue(accum))
					}
				}
				gx, gy := launchgeom.GemmG32ExactGrid(sh.N, sh.M)
				g.sameOutputs(t, randFloats(rng, sh.M*sh.N, 2), sh.N,
					launch(ref, gpu.LaunchConfig{GridX: uint32(launchgeom.PrefillG32RowsGridX(sh.N)), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}),
					launch(gemm, gpu.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmG32ExactThreads, BlockY: 1, BlockZ: 1,
						SharedMemBytes: launchgeom.GemmG32ExactShmem()}))
			})
		}
	}
}

// TestGemmW8A8_matchesBatched: gemm_w8a8_mma gives gemv_w8a8_batched's bits for every output, at M and N inside, at and past the
// 64 x 64 tile and at widths that end inside a 128-element step, with and without a bias, writing and accumulating.
func TestGemmW8A8_matchesBatched(t *testing.T) {
	g := newExactGemmRig(t)
	ref, gemm := g.pipeline(gemvW8BatchedPTX, "gemv_w8a8_batched"), g.pipeline(gemmW8PTX, "gemm_w8a8_mma")
	for i, sh := range []struct{ N, K, M int }{
		{64, 128, 64}, {130, 896, 65}, {15, 32, 17}, {200, 1536, 128}, {1, 96, 1}, {63, 4864, 16}, {70, 160, 63}, {65, 224, 33},
	} {
		withBias, accum := i%2 == 1, int32(i/2%2)
		t.Run(fmt.Sprintf("N%d_K%d_M%d_b%v_a%d", sh.N, sh.K, sh.M, withBias, accum), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(12, uint64(i)))
			w, a := upload32(t, g.dev, signedCodes(rng, sh.N*sh.K/4), 4), upload32(t, g.dev, signedCodes(rng, sh.M*sh.K/4), 4)
			ws, as := upload32(t, g.dev, randFloats(rng, sh.N, 0.02), 4), upload32(t, g.dev, randFloats(rng, sh.M, 0.05), 4)
			bias := gpu.ArgNull()
			if withBias {
				bias = gpu.Arg(upload32(t, g.dev, randFloats(rng, sh.N, 0.5), 4))
			}
			launch := func(pl gpu.Pipeline, cfg gpu.LaunchConfig) func(gpu.Buffer) error {
				return func(dst gpu.Buffer) error {
					return g.stream.Launch(pl, cfg, gpu.Arg(w), gpu.Arg(a), gpu.Arg(ws), gpu.Arg(as), bias, gpu.ArgValue(int32(sh.N)),
						gpu.ArgValue(int32(sh.K/4)), gpu.ArgValue(int32(sh.M)), gpu.Arg(dst), gpu.ArgValue(accum))
				}
			}
			gx, gy := launchgeom.GemmW8Grid(sh.N, sh.M)
			g.sameOutputs(t, randFloats(rng, sh.M*sh.N, 2), sh.N,
				launch(ref, gpu.LaunchConfig{GridX: uint32((sh.N + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}),
				launch(gemm, gpu.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmW8Threads, BlockY: 1, BlockZ: 1,
					SharedMemBytes: launchgeom.GemmW8Shmem()}))
		})
	}
}

// TestGemmW8G32Exact_matchesRows: gemm_w8a8_g32_exact gives gemv_w8a8_g32_rows' bits for every output, at M and N inside, at and
// past the 16 x 32 tile, at widths that end at each half of a 128-element step, at an FFN width, and with every code at +-127,
// with and without a bias, writing and accumulating.
func TestGemmW8G32Exact_matchesRows(t *testing.T) {
	g := newExactGemmRig(t)
	ref, gemm := g.pipeline(prefillG32PTX, "gemv_w8a8_g32_rows"), g.pipeline(gemmG32ExactPTX, "gemm_w8a8_g32_exact")
	for i, sh := range []struct {
		N, K, M  int
		extremes bool
	}{
		{32, 128, 16, false}, {130, 896, 65, false}, {15, 64, 17, false}, {200, 1152, 100, false}, {1, 192, 1, false}, {31, 4864, 15, false},
		{33, 320, 33, false}, {70, 896, 40, true}, {97, 2112, 31, false}, {64, 960, 48, false},
	} {
		withBias, accum := i%2 == 1, int32(i/2%2)
		t.Run(fmt.Sprintf("N%d_K%d_M%d_b%v_a%d_x%v", sh.N, sh.K, sh.M, withBias, accum, sh.extremes), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(13, uint64(i)))
			codes := func(words int) []int32 {
				w := signedCodes(rng, words)
				if sh.extremes { // a word's four products then share a sign more often than not, up to 4 * 127 * 127
					for j := range w {
						w[j] = int32([]uint32{0x7f7f7f7f, 0x81818181}[rng.IntN(2)])
					}
				}
				return w
			}
			nG := sh.K / 32
			scales := make([]float32, sh.M*2*nG)
			for j := range scales {
				scales[j] = rng.Float32()*0.04 + 0.005
			}
			w, a := upload32(t, g.dev, codes(sh.N*sh.K/4), 4), upload32(t, g.dev, codes(sh.M*sh.K/4), 4)
			ws, as := upload32(t, g.dev, randFloats(rng, sh.N, 0.02), 4), upload32(t, g.dev, scales, 4)
			bias := gpu.ArgNull()
			if withBias {
				bias = gpu.Arg(upload32(t, g.dev, randFloats(rng, sh.N, 0.5), 4))
			}
			launch := func(pl gpu.Pipeline, cfg gpu.LaunchConfig) func(gpu.Buffer) error {
				return func(dst gpu.Buffer) error {
					return g.stream.Launch(pl, cfg, gpu.Arg(w), gpu.Arg(a), gpu.Arg(ws), gpu.Arg(as), bias, gpu.ArgValue(int32(sh.N)),
						gpu.ArgValue(int32(sh.K/4)), gpu.ArgValue(int32(sh.M)), gpu.Arg(dst), gpu.ArgValue(accum))
				}
			}
			gx, gy := launchgeom.GemmW8G32Grid(sh.N, sh.M)
			g.sameOutputs(t, randFloats(rng, sh.M*sh.N, 2), sh.N,
				launch(ref, gpu.LaunchConfig{GridX: uint32(launchgeom.PrefillG32RowsGridX(sh.N)), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}),
				launch(gemm, gpu.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmW8G32Threads, BlockY: 1, BlockZ: 1,
					SharedMemBytes: launchgeom.GemmW8G32Shmem()}))
		})
	}
}

// TestGemmW4Exact_matchesRows: gemm_w4a8_exact gives gemv_w4a8_rn's bits for every output, at M and N inside, at and past the 16 x 32
// tile, at widths that end at each quarter of a 256-element step (a scale row that is no multiple of 4 groups among them), at the FFN
// widths, and with every product of a word at its largest and of one sign, with and without a bias, writing and accumulating.
func TestGemmW4Exact_matchesRows(t *testing.T) {
	g := newExactGemmRig(t)
	ref, gemm := g.pipeline(gemvRNPTX, "gemv_w4a8_rn"), g.pipeline(gemmW4ExactPTX, "gemm_w4a8_exact")
	for i, sh := range []struct {
		N, K, M  int
		extremes bool
	}{
		{32, 256, 16, false}, {130, 896, 65, false}, {15, 32, 17, false}, {200, 1536, 100, false}, {1, 192, 1, false}, {31, 8960, 15, false},
		{33, 160, 33, false}, {70, 1536, 40, true}, {97, 2112, 31, false}, {64, 3584, 8, false}, {40, 320, 9, true}, {34, 512, 48, false},
	} {
		withBias, accum := i%2 == 1, int32(i/2%2)
		t.Run(fmt.Sprintf("N%d_K%d_M%d_b%v_a%d_x%v", sh.N, sh.K, sh.M, withBias, accum, sh.extremes), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(14, uint64(i)))
			codes, words := signedCodes(rng, sh.M*sh.K/4), make([]int32, sh.N*sh.K/8)
			for j := range words {
				words[j] = int32(rng.Uint32())
			}
			if sh.extremes { // nibble 0 is -8 and 15 is 7, so a word's sum reaches 8 * 8 * 127
				for j := range codes {
					codes[j] = int32([]uint32{0x7f7f7f7f, 0x81818181}[rng.IntN(2)])
				}
				for j := range words {
					words[j] = int32([]uint32{0, 0xffffffff}[rng.IntN(2)])
				}
			}
			halves := make([]byte, sh.N*sh.K/32*2)
			for j := 0; j < len(halves); j += 2 {
				h := uint16(0x1c00 + rng.IntN(0x0c00)) // 0.004 to 0.03
				halves[j], halves[j+1] = byte(h), byte(h>>8)
			}
			w, a := upload32(t, g.dev, words, 4), upload32(t, g.dev, codes, 4)
			gs, as := upload32(t, g.dev, halves, 1), upload32(t, g.dev, randFloats(rng, sh.M, 0.05), 4)
			bias := gpu.ArgNull()
			if withBias {
				bias = gpu.Arg(upload32(t, g.dev, randFloats(rng, sh.N, 0.5), 4))
			}
			launch := func(pl gpu.Pipeline, cfg gpu.LaunchConfig) func(gpu.Buffer) error {
				return func(dst gpu.Buffer) error {
					return g.stream.Launch(pl, cfg, gpu.Arg(w), gpu.Arg(a), gpu.Arg(gs), gpu.Arg(as), bias, gpu.ArgValue(int32(sh.N)),
						gpu.ArgValue(int32(sh.K/8)), gpu.ArgValue(int32(sh.K/32)), gpu.ArgValue(int32(sh.M)), gpu.Arg(dst), gpu.ArgValue(accum))
				}
			}
			gx, gy := launchgeom.GemmW4ExactGrid(sh.N, sh.M)
			g.sameOutputs(t, randFloats(rng, sh.M*sh.N, 2), sh.N,
				launch(ref, gpu.LaunchConfig{GridX: uint32(launchgeom.GemvRNGridX(sh.N)), GridY: 1, GridZ: 1, BlockX: launchgeom.GemvRNThreads, BlockY: 1, BlockZ: 1}),
				launch(gemm, gpu.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmW4ExactThreads, BlockY: 1, BlockZ: 1,
					SharedMemBytes: launchgeom.GemmW4ExactShmem()}))
		})
	}
}
