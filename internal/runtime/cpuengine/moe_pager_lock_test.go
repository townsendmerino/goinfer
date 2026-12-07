package cpuengine

import (
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// slotPager is a pool-mode expert pager in miniature, as paging.ExpertBufferPool behaves: a fixed set of owned slot buffers,
// a miss copies the expert's bytes into the least recently used slot and repoints the expert's WeightMats at it, so a slot's
// bytes change under any reader the pager's lock does not exclude. Touch locks only its own bookkeeping; Lock and Unlock are
// the read lock a caller holds across Touch and its matmuls (ExpertPager).
type slotPager struct {
	mu, readMu sync.Mutex
	dim, group int
	src        map[unsafe.Pointer]*[3]linalg.WeightMat // each expert's source (the mapping), by its key
	slots      [][]byte
	owner      []unsafe.Pointer // the expert a slot holds; slot order is LRU first
	evictions  int
}

func (p *slotPager) Lock()   { p.readMu.Lock() }
func (p *slotPager) Unlock() { p.readMu.Unlock() }

func (p *slotPager) Touch(key unsafe.Pointer) {
	p.mu.Lock()
	defer p.mu.Unlock()
	i := slices.Index(p.owner, key)
	if i < 0 {
		i = 0 // the least recently used slot
		if p.owner[i] != nil {
			p.evictions++
		}
		ex, field := (*archparts.ExpertWeights)(key), len(p.slots[i])/3
		for f, dst := range []*linalg.WeightMat{&ex.Gate, &ex.Up, &ex.Down} {
			q, s, _, _ := p.src[key][f].Int4F16()
			buf := p.slots[i][f*field : (f+1)*field]
			copy(buf, q)
			*dst, _ = linalg.WrapInt4(buf, s, p.dim, p.dim, p.group, linalg.LayoutCanonical)
		}
		p.owner[i] = key
	}
	slot, k := p.slots[i], p.owner[i] // move slot i to the most recently used end
	p.slots, p.owner = append(slices.Delete(p.slots, i, i+1), slot), append(slices.Delete(p.owner, i, i+1), k)
}

// slotPagedExperts builds n int4 experts (gate, up, down, each [dim, dim]) twice: ref reads its source bytes directly and is
// never paged; live is managed by a slotPager with the given number of slots.
func slotPagedExperts(t *testing.T, n, dim, slots int) (ref, live []archparts.ExpertWeights, pager *slotPager) {
	t.Helper()
	const group = 32
	field := dim * dim / 2
	rng := rand.New(rand.NewPCG(7, 9))
	pager = &slotPager{dim: dim, group: group, src: map[unsafe.Pointer]*[3]linalg.WeightMat{}, owner: make([]unsafe.Pointer, slots)}
	for range slots {
		pager.slots = append(pager.slots, make([]byte, 3*field))
	}
	ref, live = make([]archparts.ExpertWeights, n), make([]archparts.ExpertWeights, n)
	for e := range n {
		var src [3]linalg.WeightMat
		for f := range src {
			q := make([]byte, field)
			for i := range q {
				q[i] = byte(rng.Uint32())
			}
			sc := make([]float32, dim*dim/group)
			for i := range sc {
				sc[i] = rng.Float32()*0.05 + 0.01
			}
			wm, ok := linalg.WrapInt4(q, linalg.F32ToF16Scales(sc), dim, dim, group, linalg.LayoutCanonical)
			if !ok {
				t.Fatal("WrapInt4 refused the fixture")
			}
			src[f] = wm
		}
		ref[e] = archparts.ExpertWeights{Gate: src[0], Up: src[1], Down: src[2]}
		live[e] = ref[e]
		pager.src[unsafe.Pointer(&live[e])] = &src
	}
	return ref, live, pager
}

// TestMoEWith_poolPagerConcurrentStreams runs the MoE FFNs that do not go through moeMLP (Nemotron, Llama 4, gpt-oss) from four
// goroutines at once over a pool-mode pager with fewer slots than the streams route between them. Every call must equal the
// pager-less forward: a pool slot is refilled in place, so the FFN must hold the pager's lock across its touch and its reads.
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
			refExp, liveExp, pager := slotPagedExperts(t, nExperts, dim, slots)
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
			if pager.evictions == 0 {
				t.Fatal("no pool evictions: slot reuse was not exercised")
			}
			if wrong > 0 {
				t.Errorf("%d of %d concurrent calls returned output computed from another expert's weights", wrong, streams*iters)
			}
		})
	}
}
