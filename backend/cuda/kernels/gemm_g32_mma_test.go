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

// TestGemmG32MMA_vsExact compares gemm_q4k_g32_mma, gemm_q5k_g32_mma, and gemm_q6k_g32_mma against their
// prefill_g32.cu exact rows twins on synthetic Q4_K, Q5_K, and Q6_K weights (including non-64-multiple M and N,
// bias, and accum=1). Every integer sub-block dot product is exact, so only f32 cross-group re-association differs.
func TestGemmG32MMA_vsExact(t *testing.T) {
	dev, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	defer dev.ReleaseObjects()
	stream := dev.NewCommandQueue()

	refMod, err := dev.CompileLibrary(prefillG32PTX)
	if err != nil {
		t.Fatalf("compile prefill_g32.ptx: %v", err)
	}
	mmaMod, err := dev.CompileLibrary(gemmG32MMAPTX)
	if err != nil {
		t.Fatalf("compile gemm_g32_mma.ptx: %v", err)
	}

	kinds := []struct {
		name     string
		refEntry string
		mmaEntry string
	}{
		{"q4k", "gemv_q4k_g32_rows", "gemm_q4k_g32_mma"},
		{"q5k", "gemv_q5k_g32_rows", "gemm_q5k_g32_mma"},
		{"q6k", "gemv_q6k_g32_rows", "gemm_q6k_g32_mma"},
	}

	shapes := []struct {
		N, K, M int
		bias    bool
		accum   int32
	}{
		{64, 256, 16, false, 0},
		{130, 512, 65, true, 0},
		{192, 1024, 129, true, 1},
	}

	for _, ks := range kinds {
		refPl, err := dev.NewComputePipeline(refMod, ks.refEntry)
		if err != nil {
			t.Fatalf("pipeline %s: %v", ks.refEntry, err)
		}
		mmaPl, err := dev.NewComputePipeline(mmaMod, ks.mmaEntry)
		if err != nil {
			t.Fatalf("pipeline %s: %v", ks.mmaEntry, err)
		}
		for _, sh := range shapes {
			t.Run(fmt.Sprintf("%s/N%d_K%d_M%d_b%v_a%d", ks.name, sh.N, sh.K, sh.M, sh.bias, sh.accum), func(t *testing.T) {
				rng := rand.New(rand.NewPCG(42, uint64(sh.N*1000+sh.K+sh.M)))
				nSB := sh.K / 256
				nG := sh.K / 32

				wBytes := buildSyntheticKQuant(rng, ks.name, sh.N, nSB)
				wBuf := dev.MustBuf(len(wBytes), 0, "w")
				defer dev.ReleaseBuf(wBuf)
				if err := gpu.Upload(wBuf, wBytes); err != nil {
					t.Fatal(err)
				}

				aWords := sh.M * (sh.K / 4)
				aHost := make([]int32, aWords)
				aSHost := make([]float32, sh.M*2*nG)
				for m := range sh.M {
					for g := range nG {
						sc := rng.Float32()*0.04 + 0.005
						sum := int32(0)
						for w := range 8 {
							var packed uint32
							for b := range 4 {
								v := int32(rng.IntN(255) - 127)
								sum += v
								packed |= uint32(v&0xff) << (8 * b)
							}
							aHost[m*(sh.K/4)+g*8+w] = int32(packed)
						}
						aSHost[m*2*nG+g] = sc
						aSHost[m*2*nG+nG+g] = sc * float32(sum)
					}
				}
				aBuf := dev.MustBuf(len(aHost)*4, 0, "a")
				defer dev.ReleaseBuf(aBuf)
				asBuf := dev.MustBuf(len(aSHost)*4, 0, "aS")
				defer dev.ReleaseBuf(asBuf)
				if err := gpu.Upload(aBuf, aHost); err != nil {
					t.Fatal(err)
				}
				if err := gpu.Upload(asBuf, aSHost); err != nil {
					t.Fatal(err)
				}

				biasArg := gpu.ArgNull()
				if sh.bias {
					bHost := make([]float32, sh.N)
					for i := range bHost {
						bHost[i] = (rng.Float32() - 0.5) * 0.5
					}
					bBuf := dev.MustBuf(len(bHost)*4, 0, "bias")
					defer dev.ReleaseBuf(bBuf)
					if err := gpu.Upload(bBuf, bHost); err != nil {
						t.Fatal(err)
					}
					biasArg = gpu.Arg(bBuf)
				}

				initDst := make([]float32, sh.M*sh.N)
				if sh.accum != 0 {
					for i := range initDst {
						initDst[i] = (rng.Float32() - 0.5) * 2.0
					}
				}
				refDst := dev.MustBuf(len(initDst)*4, 0, "refDst")
				defer dev.ReleaseBuf(refDst)
				mmaDst := dev.MustBuf(len(initDst)*4, 0, "mmaDst")
				defer dev.ReleaseBuf(mmaDst)
				if err := gpu.Upload(refDst, initDst); err != nil {
					t.Fatal(err)
				}
				if err := gpu.Upload(mmaDst, initDst); err != nil {
					t.Fatal(err)
				}

				refCfg := gpu.LaunchConfig{GridX: uint32(launchgeom.PrefillG32RowsGridX(sh.N)), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
				if err := stream.Launch(refPl, refCfg, gpu.Arg(wBuf), gpu.Arg(aBuf), gpu.Arg(asBuf), biasArg,
					gpu.ArgValue(int32(sh.N)), gpu.ArgValue(int32(nSB)), gpu.ArgValue(int32(sh.M)),
					gpu.Arg(refDst), gpu.ArgValue(sh.accum)); err != nil {
					t.Fatalf("launch ref: %v", err)
				}

				gx, gy := launchgeom.GemmG32MMAGrid(sh.N, sh.M)
				mmaCfg := gpu.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1,
					BlockX: launchgeom.GemmG32MMAThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.GemmG32MMAShmem(ks.name)}
				if err := stream.Launch(mmaPl, mmaCfg, gpu.Arg(wBuf), gpu.Arg(aBuf), gpu.Arg(asBuf), biasArg,
					gpu.ArgValue(int32(sh.N)), gpu.ArgValue(int32(nSB)), gpu.ArgValue(int32(sh.M)),
					gpu.Arg(mmaDst), gpu.ArgValue(sh.accum)); err != nil {
					t.Fatalf("launch mma: %v", err)
				}
				if err := stream.Sync(); err != nil {
					t.Fatalf("sync: %v", err)
				}

				gotRef := make([]float32, sh.M*sh.N)
				gotMMA := make([]float32, sh.M*sh.N)
				if err := gpu.Download(refDst, gotRef); err != nil {
					t.Fatal(err)
				}
				if err := gpu.Download(mmaDst, gotMMA); err != nil {
					t.Fatal(err)
				}

				var maxAbs, maxMag, dot, na, nb float64
				for i := range gotRef {
					a, b := float64(gotRef[i]), float64(gotMMA[i])
					if math.IsNaN(b) || math.IsInf(b, 0) {
						t.Fatalf("non-finite MMA output at %d: %v (ref=%v)", i, b, a)
					}
					if m := math.Abs(a); m > maxMag {
						maxMag = m
					}
					if d := math.Abs(a - b); d > maxAbs {
						maxAbs = d
					}
					dot += a * b
					na += a * a
					nb += b * b
				}
				cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
				rel := maxAbs / math.Max(maxMag, 1e-12)
				t.Logf("%s N=%d K=%d M=%d: maxAbs=%.3e maxMag=%.3e rel=%.3e cos=%.8f", ks.name, sh.N, sh.K, sh.M, maxAbs, maxMag, rel, cos)
				if cos < 0.999999 || rel > 1e-5 {
					t.Errorf("%s mismatch: rel=%.3e cos=%.8f (want cos>=0.999999, rel<=1e-5)", ks.name, rel, cos)
				}
			})
		}
	}
}

// buildSyntheticKQuant generates random well-formed Q4_K (144 B/blk), Q5_K (176 B/blk), or Q6_K (q6kPlanes) weight bytes.
func buildSyntheticKQuant(rng *rand.Rand, kind string, N, nSB int) []byte {
	f16Small := func() uint16 {
		exp := uint16(7 + rng.IntN(4))
		mant := uint16(rng.IntN(1024))
		return (exp << 10) | mant
	}
	T := N * nSB
	switch kind {
	case "q4k":
		buf := make([]byte, T*144)
		for b := range T {
			off := b * 144
			d, dm := f16Small(), f16Small()
			buf[off+0], buf[off+1] = byte(d), byte(d>>8)
			buf[off+2], buf[off+3] = byte(dm), byte(dm>>8)
			for i := 4; i < 144; i++ {
				buf[off+i] = byte(rng.Uint32())
			}
		}
		return buf
	case "q5k":
		buf := make([]byte, T*176)
		for b := range T {
			off := b * 176
			d, dm := f16Small(), f16Small()
			buf[off+0], buf[off+1] = byte(d), byte(d>>8)
			buf[off+2], buf[off+3] = byte(dm), byte(dm>>8)
			for i := 4; i < 176; i++ {
				buf[off+i] = byte(rng.Uint32())
			}
		}
		return buf
	case "q6k":
		buf := make([]byte, T*210)
		for i := 0; i < 208*T; i++ {
			buf[i] = byte(rng.Uint32())
		}
		for b := range T {
			d := f16Small()
			buf[208*T+2*b] = byte(d)
			buf[208*T+2*b+1] = byte(d >> 8)
		}
		return buf
	default:
		panic("unknown kind " + kind)
	}
}
