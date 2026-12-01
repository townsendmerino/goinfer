package decoder

import (
	"math"
	"math/rand/v2"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

func BenchmarkRMSNorm_Dim896(b *testing.B) {
	const dim = 896
	x := benchFloatSlice(dim, 1)
	weight := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		normact.RMS(x, weight, 1, dim, 1e-6, false)
	}
}

func BenchmarkRMSNorm_Dim2048(b *testing.B) {
	const dim = 2048
	x := benchFloatSlice(dim, 1)
	weight := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		normact.RMS(x, weight, 1, dim, 1e-6, false)
	}
}

func BenchmarkRMSNorm_Dim4096(b *testing.B) {
	const dim = 4096
	x := benchFloatSlice(dim, 1)
	weight := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		normact.RMS(x, weight, 1, dim, 1e-6, false)
	}
}

func BenchmarkLayerNorm_Dim896(b *testing.B) {
	const dim = 896
	x := benchFloatSlice(dim, 1)
	weight := benchFloatSlice(dim, 2)
	bias := benchFloatSlice(dim, 3)
	b.SetBytes(dim * 4)
	for b.Loop() {
		normact.Layer(x, weight, bias, 1, dim, 1e-5)
	}
}

func BenchmarkLayerNorm_Dim2048(b *testing.B) {
	const dim = 2048
	x := benchFloatSlice(dim, 1)
	weight := benchFloatSlice(dim, 2)
	bias := benchFloatSlice(dim, 3)
	b.SetBytes(dim * 4)
	for b.Loop() {
		normact.Layer(x, weight, bias, 1, dim, 1e-5)
	}
}

func BenchmarkRoPE_Heads14_Dim64(b *testing.B) {
	const heads = 14
	const headDim = 64
	const half = headDim / 2
	vec := benchFloatSlice(heads*headDim, 1)
	invFreq := make([]float64, half)
	for i := range invFreq {
		invFreq[i] = 1.0 / float64(10000*(i+1))
	}
	b.SetBytes(heads * headDim * 4)
	for b.Loop() {
		rope.Apply(vec, heads, headDim, 42, invFreq, 1.0)
	}
}

func BenchmarkRoPE_Heads32_Dim128(b *testing.B) {
	const heads = 32
	const headDim = 128
	const half = headDim / 2
	vec := benchFloatSlice(heads*headDim, 1)
	invFreq := make([]float64, half)
	for i := range invFreq {
		invFreq[i] = 1.0 / float64(10000*(i+1))
	}
	b.SetBytes(heads * headDim * 4)
	for b.Loop() {
		rope.Apply(vec, heads, headDim, 42, invFreq, 1.0)
	}
}

func BenchmarkRing_BatchReadLocal_W1024(b *testing.B) {
	const nKV, hd, W = 4, 128, 1024
	kvDim := nKV * hd
	cache := NewKVCache(1, nKV, hd, W, W*2, nil)
	cache.c.EnableRings(W, func(int) bool { return false })
	kRow := make([]float32, kvDim)
	vRow := make([]float32, kvDim)
	for p := range W {
		cache.c.Rings[0].Write(p, kRow, vRow)
	}
	cache.c.Rings[0].Count = W
	newK := make([]float32, kvDim)
	newV := make([]float32, kvDim)
	dstK := make([]float32, W*kvDim)
	dstV := make([]float32, W*kvDim)
	startPos := W + 500 // wrapped around
	b.SetBytes(int64(W * kvDim * 4 * 2))
	for b.Loop() {
		cache.c.BatchReadLocal(0, startPos, 1, newK, newV, dstK, dstV)
	}
}

func BenchmarkRing_CommitBatch_K64_W1024(b *testing.B) {
	const nKV, hd, W, K = 4, 128, 1024, 64
	kvDim := nKV * hd
	cache := NewKVCache(1, nKV, hd, W, W*2, nil)
	cache.c.EnableRings(W, func(int) bool { return false })
	kRow := make([]float32, kvDim)
	vRow := make([]float32, kvDim)
	cache.c.Rings[0].Write(0, kRow, vRow)
	newK := make([]float32, K*kvDim)
	newV := make([]float32, K*kvDim)
	startPos := 500
	b.SetBytes(int64(K * kvDim * 4 * 2))
	for b.Loop() {
		cache.c.CommitBatch(0, startPos, K, newK, newV)
	}
}

func BenchmarkKV_DequantGlobalLayer_N512(b *testing.B) {
	const nKV, hd, N = 4, 128, 512
	kvDim := nKV * hd
	cache := NewKVCache(1, nKV, hd, 0, N, nil)
	cache.c.SetQuant(kvI8, N)
	kRow := make([]float32, kvDim)
	vRow := make([]float32, kvDim)
	for range N {
		cache.Append(0, kRow, vRow)
	}
	dstK := make([]float32, N*kvDim)
	dstV := make([]float32, N*kvDim)
	b.SetBytes(int64(N * kvDim * 4 * 2))
	for b.Loop() {
		cache.c.DequantGlobalLayer(0, kvDim, dstK, dstV)
	}
}

func BenchmarkNgram_Draft_Ctx1024(b *testing.B) {
	const ctxLen = 1024
	ctx := make([]int, ctxLen)
	for i := range ctx {
		ctx[i] = i % 32
	}
	d := &NgramDrafter{MinMatch: 2, MaxMatch: 16}
	for b.Loop() {
		d.Draft(ctx, 4)
	}
}

func BenchmarkArgmax_Vocab32k(b *testing.B) {
	const vocab = 32000
	logits := benchFloatSlice(vocab, 1)
	b.SetBytes(vocab * 4)
	for b.Loop() {
		_ = sampling.Argmax(logits)
	}
}

func BenchmarkArgmax_Vocab128k(b *testing.B) {
	const vocab = 128000
	logits := benchFloatSlice(vocab, 1)
	b.SetBytes(vocab * 4)
	for b.Loop() {
		_ = sampling.Argmax(logits)
	}
}

func BenchmarkSampler_Observe_Greedy(b *testing.B) {
	s := NewSampler(SamplingParams{Temperature: 0})
	i := 0
	for b.Loop() {
		s.Observe(i % 1000)
		i++
	}
}

func BenchmarkNormCopy_Dim2048(b *testing.B) {
	const dim = 2048
	src := benchFloatSlice(dim, 1)
	dst := benchFloatSlice(dim, 2)
	weight := benchFloatSlice(dim, 3)
	b.SetBytes(dim * 4)
	for b.Loop() {
		normact.RMSInto(dst, src, weight, 1, dim, 1e-6, false)
	}
}

func BenchmarkRoPE_Interleaved_Heads32_Dim128(b *testing.B) {
	const heads = 32
	const headDim = 128
	const half = headDim / 2
	vec := benchFloatSlice(heads*headDim, 1)
	invFreq := make([]float64, half)
	for i := range invFreq {
		invFreq[i] = 1.0 / float64(10000*(i+1))
	}
	b.SetBytes(heads * headDim * 4)
	for b.Loop() {
		rope.ApplyInterleaved(vec, heads, headDim, 42, invFreq, 1.0)
	}
}

func BenchmarkForwardN_NormPrefill_K512_Dim2048(b *testing.B) {
	const K = 512
	const dim = 2048
	h := benchFloatSlice(K*dim, 1)
	norm := make([]float32, K*dim)
	weight := benchFloatSlice(dim, 2)
	b.SetBytes(K * dim * 4)
	for b.Loop() {
		for r := range K {
			normact.RMSInto(norm[r*dim:(r+1)*dim], h[r*dim:(r+1)*dim], weight, 1, dim, 1e-6, false)
		}
	}
}

func BenchmarkAttendQuery_Heads32_K512_Dim128(b *testing.B) {
	const nH = 32
	const nKV = 8
	const hd = 128
	const nKeys = 512
	arch := &darch.Architecture{
		NumHeads:   nH,
		NumKVHeads: nKV,
		HeadDim:    hd,
		AttnScale:  1.0 / math.Sqrt(float64(hd)),
	}
	cache := NewKVCache(1, nKV, hd, 0, nKeys, nil)
	k := benchFloatSlice(nKV*hd, 2)
	v := benchFloatSlice(nKV*hd, 3)
	for range nKeys {
		cache.Append(0, k, v)
	}
	q := benchFloatSlice(nH*hd, 1)
	ctx := make([]float32, nH*hd)
	scores := make([]float32, nKeys)

	b.SetBytes(int64(nKeys * hd * 4 * nH))
	for b.Loop() {
		attendQuery(q, ctx, scores, cache, 0, nKeys, true, arch)
	}
}

func benchFloatSlice(n int, seed int64) []float32 {
	r := rand.New(rand.NewPCG(uint64(seed), 0))
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(r.NormFloat64())
	}
	return s
}
