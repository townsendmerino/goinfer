package cpuengine

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/linalg"
	"github.com/townsendmerino/aikit/mmap"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/paging"
)

// poolPagedExperts builds n int4 experts (gate, up, down, each [dim, dim]) over an mmap'd file twice: ref aliases the mapping
// and is never paged; live is managed by a pool-mode ExpertPager with slots owned buffers.
func poolPagedExperts(t *testing.T, n, dim, slots int) (ref, live []archparts.ExpertWeights, pager *paging.ExpertPager, pool *paging.ExpertBufferPool) {
	t.Helper()
	const group = 32
	field := dim * dim / 2
	path := filepath.Join(t.TempDir(), "experts.bin")
	rng := rand.New(rand.NewPCG(7, 9))
	buf := make([]byte, n*3*field)
	for i := range buf {
		buf[i] = byte(rng.Uint32())
	}
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	mapping, err := mmap.MapReadOnly(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mmap.Unmap(mapping) })
	wrap := func(off int, s []uint16) linalg.WeightMat {
		wm, ok := linalg.WrapInt4(mapping[off:off+field], s, dim, dim, group, linalg.LayoutCanonical)
		if !ok {
			t.Fatal("WrapInt4 refused the fixture")
		}
		return wm
	}
	ref, live = make([]archparts.ExpertWeights, n), make([]archparts.ExpertWeights, n)
	for e := range n {
		for f, dst := range []func(*archparts.ExpertWeights) *linalg.WeightMat{
			func(x *archparts.ExpertWeights) *linalg.WeightMat { return &x.Gate },
			func(x *archparts.ExpertWeights) *linalg.WeightMat { return &x.Up },
			func(x *archparts.ExpertWeights) *linalg.WeightMat { return &x.Down },
		} {
			sc := make([]float32, dim*dim/group)
			for i := range sc {
				sc[i] = rng.Float32()*0.05 + 0.01
			}
			s16 := linalg.F32ToF16Scales(sc)
			*dst(&ref[e]) = wrap((3*e+f)*field, s16)
			*dst(&live[e]) = wrap((3*e+f)*field, s16)
		}
	}
	base := uintptr(unsafe.Pointer(&mapping[0]))
	end := base + uintptr(len(mapping))
	members := make([]paging.PoolMember, n)
	for e := range n {
		var fields []paging.ExpertField
		for _, wm := range []*linalg.WeightMat{&live[e].Gate, &live[e].Up, &live[e].Down} {
			f, ok := paging.BuildExpertField(wm, base, end)
			if !ok {
				t.Fatal("BuildExpertField refused the fixture")
			}
			fields = append(fields, f)
		}
		members[e] = paging.PoolMember{Key: unsafe.Pointer(&live[e]), Fields: fields}
	}
	pool, err = paging.NewExpertBufferPool(path, members, int64(3*field*slots), slots)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = pool.Close() })
	return ref, live, paging.NewTestExpertPager(nil, pool, nil), pool
}

// TestMoEWith_poolPagerConcurrentStreams runs each family's own MoE FFN (the ones that do not go through moeMLP) from four
// goroutines at once over a pool-mode pager with fewer slots than the streams route between them. Every call must equal the
// pager-less forward: a pool slot is refilled in place, so the FFN must hold the pager's lock across its touch and its reads.
// gpt-oss runs on the same routed-expert shape as the other two.
func TestMoEWith_poolPagerConcurrentStreams(t *testing.T) {
	const nExperts, topK, dim, slots = 6, 2, 64, 2
	families := []struct {
		name string
		run  func(e *Engine, lw *darch.LayerWeights, h []float32) []float32
	}{
		{"nemotron", func(e *Engine, lw *darch.LayerWeights, h []float32) []float32 {
			return e.nemotronMoEWith(h, lw, &darch.MoEConfig{NumExperts: nExperts, TopK: topK, IntermediateDim: dim, NormTopKProb: true}, dim)
		}},
		{"llama4", func(e *Engine, lw *darch.LayerWeights, h []float32) []float32 {
			out := make([]float32, dim)
			e.llama4MoEWith(h, out, lw, &darch.MoEConfig{NumExperts: nExperts, TopK: topK, IntermediateDim: dim, SharedIntermediateDim: dim}, dim)
			return out
		}},
		{"gptoss", func(e *Engine, lw *darch.LayerWeights, h []float32) []float32 {
			p := &ffnParams{Form: ffnGptOss, MoE: darch.MoEConfig{NumExperts: nExperts, TopK: topK, IntermediateDim: dim}, Alpha: 1.702, Limit: 7}
			out, err := e.GptOssMoEWith(h, lw, p, dim, nil)
			if err != nil {
				t.Error(err)
			}
			return out
		}},
	}
	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			refExp, liveExp, pager, pool := poolPagedExperts(t, nExperts, dim, slots)
			rng := rand.New(rand.NewPCG(3, 4))
			f32 := func(n int) []float32 {
				s := make([]float32, n)
				for i := range s {
					s[i] = rng.Float32()*2 - 1
				}
				return s
			}
			router := f32(nExperts * dim)
			shared := archparts.ExpertWeights{Gate: linalg.WrapF32(f32(dim*dim), dim, dim), Up: linalg.WrapF32(f32(dim*dim), dim, dim), Down: linalg.WrapF32(f32(dim*dim), dim, dim)}
			ref := &darch.LayerWeights{Router: linalg.WrapF32(router, nExperts, dim), Experts: refExp, SharedExpert: shared}
			live := &darch.LayerWeights{Router: linalg.WrapF32(router, nExperts, dim), Experts: liveExp, SharedExpert: shared}
			refEng, liveEng := &Engine{Be: testCPUBackend{}}, &Engine{Be: testCPUBackend{}, Pager: pager}

			const nInputs, streams, iters = 16, 4, 200
			inputs, want := make([][]float32, nInputs), make([][]float32, nInputs)
			for i := range inputs {
				inputs[i] = f32(dim)
				want[i] = slices.Clone(fam.run(refEng, ref, inputs[i]))
			}
			var wg sync.WaitGroup
			var mu sync.Mutex
			wrong := 0
			for s := range streams {
				wg.Go(func() {
					r := rand.New(rand.NewPCG(uint64(s), 1))
					for range iters {
						i := r.IntN(nInputs)
						if got := fam.run(liveEng, live, inputs[i]); !slices.Equal(got, want[i]) {
							mu.Lock()
							wrong++
							mu.Unlock()
						}
					}
				})
			}
			wg.Wait()
			if _, _, ev := pool.Stats(); ev == 0 {
				t.Fatal("no pool evictions: slot reuse was not exercised")
			}
			if wrong > 0 {
				t.Errorf("%d of %d concurrent calls returned output computed from another expert's weights", wrong, streams*iters)
			}
		})
	}
}
