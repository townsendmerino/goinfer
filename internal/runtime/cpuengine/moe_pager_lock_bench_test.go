package cpuengine

import (
	"math/rand/v2"
	"slices"
	"sort"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// mmapStandIn is an mmap-mode pager's locking in miniature: Touch updates LRU bookkeeping under its own mutex and moves no
// bytes; Lock and Unlock take the read lock only when lockReads is set.
type mmapStandIn struct {
	mu, readMu sync.Mutex
	lockReads  bool
	lru        []unsafe.Pointer
}

func (p *mmapStandIn) Lock() {
	if p.lockReads {
		p.readMu.Lock()
	}
}

func (p *mmapStandIn) Unlock() {
	if p.lockReads {
		p.readMu.Unlock()
	}
}

func (p *mmapStandIn) Touch(key unsafe.Pointer) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if i := slices.Index(p.lru, key); i >= 0 {
		p.lru = slices.Delete(p.lru, i, i+1)
	}
	p.lru = append(p.lru, key)
}

func int4Mat(rng *rand.Rand, rows, cols int) linalg.WeightMat {
	const group = 32
	q := make([]byte, rows*cols/2)
	for i := range q {
		q[i] = byte(rng.Uint32())
	}
	sc := make([]float32, rows*cols/group)
	for i := range sc {
		sc[i] = rng.Float32()*0.02 + 0.001
	}
	wm, ok := linalg.WrapInt4(q, linalg.F32ToF16Scales(sc), rows, cols, group, linalg.LayoutCanonical)
	if !ok {
		panic("WrapInt4 refused the fixture")
	}
	return wm
}

// BenchmarkMoEPagerLock_mmapStreams times Nemotron 3 Nano's routed FFN shape (hidden 2688, expert width 1856, top-6, a
// 3712-wide shared expert, int4) from concurrent streams over an mmap-mode stand-in pager, with the read lock held across
// the FFN and without it, in alternating-order pairs. It ignores b.N: run it with -benchtime=1x.
func BenchmarkMoEPagerLock_mmapStreams(b *testing.B) {
	const hidden, inter, shared, nExperts, topK, calls, pairs = 2688, 1856, 3712, 16, 6, 48, 30
	rng := rand.New(rand.NewPCG(5, 6))
	lw := &darch.LayerWeights{Router: int4Mat(rng, nExperts, hidden), Experts: make([]archparts.ExpertWeights, nExperts)}
	for e := range lw.Experts {
		lw.Experts[e] = archparts.ExpertWeights{Up: int4Mat(rng, inter, hidden), Down: int4Mat(rng, hidden, inter)}
	}
	lw.SharedExpert = archparts.ExpertWeights{Up: int4Mat(rng, shared, hidden), Down: int4Mat(rng, hidden, shared)}
	moe := &darch.MoEConfig{NumExperts: nExperts, TopK: topK, IntermediateDim: inter, SharedIntermediateDim: shared, NormTopKProb: true}
	inputs := make([][]float32, 64)
	for i := range inputs {
		inputs[i] = make([]float32, hidden)
		for j := range inputs[i] {
			inputs[i][j] = rng.Float32()*2 - 1
		}
	}
	run := func(streams int, lockReads bool) time.Duration {
		e := &Engine{Be: testCPUBackend{}, Pager: &mmapStandIn{lockReads: lockReads}}
		var wg sync.WaitGroup
		start := time.Now()
		for s := range streams {
			wg.Go(func() {
				for i := range calls {
					e.nemotronMoEWith(inputs[(s*calls+i)%len(inputs)], lw, moe, hidden)
				}
			})
		}
		wg.Wait()
		return time.Since(start)
	}
	run(2, true) // warm the caches and the worker pool
	for _, streams := range []int{1, 2, 4} {
		var ratios []float64
		faster := 0
		var ls, ns []time.Duration
		for p := range pairs {
			var l, n time.Duration
			if p%2 == 0 {
				l = run(streams, true)
				n = run(streams, false)
			} else {
				n = run(streams, false)
				l = run(streams, true)
			}
			ls, ns = append(ls, l), append(ns, n)
			ratios = append(ratios, float64(l)/float64(n))
			if n < l {
				faster++
			}
		}
		sort.Float64s(ratios)
		slices.Sort(ls)
		slices.Sort(ns)
		med := (ratios[pairs/2-1] + ratios[pairs/2]) / 2
		b.Logf("streams=%d calls/stream=%d: locked median %v, unlocked median %v, median locked/unlocked %.3f (min %.3f, max %.3f), unlocked faster in %d of %d pairs",
			streams, calls, ls[pairs/2], ns[pairs/2], med, ratios[0], ratios[pairs-1], faster, pairs)
	}
}
