package decoder

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/mmap"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/paging"
)

// TestExpertPager_mmapStreamsMatchSingleStream runs the Nemotron 3 Nano, Llama 4 and gpt-oss MoE FFNs from four goroutines at
// once over a real mmap-mode pager whose budget holds one expert, so nearly every touch evicts another expert's pages while
// other streams may be reading them. The experts are int4 weights aliasing a read-only file mapping, as a .giw load under
// --stream-weights builds them. In mmap mode the pager's Lock does not exclude (ExpertPager.Lock); every concurrent call must
// still equal the single-stream, pager-less output. Run it under -race.
func TestExpertPager_mmapStreamsMatchSingleStream(t *testing.T) {
	const nExperts, topK, dim, group, page = 6, 2, 64, 32, 4096
	const field = dim * dim / 2 // one int4 [dim, dim] projection, padded to its own page in the file
	rng := rand.New(rand.NewPCG(11, 12))
	buf := make([]byte, nExperts*3*page)
	for i := range buf {
		buf[i] = byte(rng.Uint32())
	}
	path := filepath.Join(t.TempDir(), "experts.bin")
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	mapping, err := mmap.MapReadOnly(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mmap.Unmap(mapping) })

	f32 := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = rng.Float32()*2 - 1
		}
		return s
	}
	experts := make([]archparts.ExpertWeights, nExperts)
	for e := range experts {
		var w [3]linalg.WeightMat
		for f := range w {
			off := (e*3 + f) * page
			sc := make([]float32, dim*dim/group)
			for i := range sc {
				sc[i] = rng.Float32()*0.05 + 0.01
			}
			w[f] = wrapInt4F32(mapping[off:off+field], sc, dim, dim, group)
		}
		experts[e] = archparts.ExpertWeights{Gate: w[0], Up: w[1], Down: w[2]}
	}
	newPager := func() *paging.ExpertPager {
		cache := mmap.NewSpanCacheWithPolicy[unsafe.Pointer](3*page, mmap.EvictLeastRecent)
		for e := range experts {
			cache.Add(unsafe.Pointer(&experts[e]), [][]byte{mapping[e*3*page : (e+1)*3*page]})
		}
		return paging.NewTestExpertPager(cache, nil, processFaultCounts)
	}
	shared := archparts.ExpertWeights{Gate: linalg.WrapF32(f32(dim*dim), dim, dim), Up: linalg.WrapF32(f32(dim*dim), dim, dim), Down: linalg.WrapF32(f32(dim*dim), dim, dim)}
	lw := &darch.LayerWeights{Router: linalg.WrapF32(f32(nExperts*dim), nExperts, dim), RouterBias: make([]float32, nExperts), Experts: experts, SharedExpert: shared}

	families := []struct {
		name string
		arch *darch.Architecture
		run  func(m *Model, arch *darch.Architecture, h []float32) []float32
	}{
		{"nemotron", &darch.Architecture{HiddenDim: dim, MoE: &MoEConfig{NumExperts: nExperts, TopK: topK, IntermediateDim: dim, NormTopKProb: true, RouterSigmoid: true, RoutedScale: 1}},
			func(m *Model, arch *darch.Architecture, h []float32) []float32 {
				return m.nemotronMoE(h, lw, arch, dim)
			}},
		{"llama4", &darch.Architecture{HiddenDim: dim, MoE: &MoEConfig{NumExperts: nExperts, TopK: topK, IntermediateDim: dim, SharedIntermediateDim: dim}},
			func(m *Model, arch *darch.Architecture, h []float32) []float32 {
				out := make([]float32, dim)
				m.llama4MoE(h, out, lw, arch)
				return out
			}},
		{"gptoss", &darch.Architecture{HiddenDim: dim, MoE: &MoEConfig{NumExperts: nExperts, TopK: topK, IntermediateDim: dim}, GPTOSS: &archparts.GPTOSSParams{SwigluAlpha: 1.702, SwigluLimit: 7}},
			func(m *Model, arch *darch.Architecture, h []float32) []float32 {
				out, err := m.gptOssMoE(h, lw, arch)
				if err != nil {
					t.Error(err)
				}
				return out
			}},
	}
	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			ref := &Model{be: &cpuBackend{}, w: &darch.Weights{Arch: fam.arch}}
			pager := newPager()
			live := &Model{be: &cpuBackend{}, w: &darch.Weights{Arch: fam.arch}, pager: pager}
			const nInputs, streams, iters = 16, 4, 100
			inputs, want := make([][]float32, nInputs), make([][]float32, nInputs)
			for i := range inputs {
				inputs[i] = f32(dim)
				want[i] = slices.Clone(fam.run(ref, fam.arch, inputs[i]))
			}
			var wg sync.WaitGroup
			var mu sync.Mutex
			wrong := 0
			for s := range streams {
				wg.Go(func() {
					r := rand.New(rand.NewPCG(uint64(s), 2))
					for range iters {
						i := r.IntN(nInputs)
						if got := fam.run(live, fam.arch, inputs[i]); !slices.Equal(got, want[i]) {
							mu.Lock()
							wrong++
							mu.Unlock()
						}
					}
				})
			}
			wg.Wait()
			if _, _, evictions := pager.Stats(); evictions == 0 {
				t.Fatal("no evictions: the budget did not force pages out under the streams")
			}
			if wrong > 0 {
				t.Errorf("%d of %d concurrent calls differ from the single-stream output", wrong, streams*iters)
			}
		})
	}
}
