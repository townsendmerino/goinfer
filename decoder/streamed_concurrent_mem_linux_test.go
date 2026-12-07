package decoder

import (
	"encoding/binary"
	"os"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/mmap"
)

// scMappedBytes counts the bytes of spans this process has mapped right now: pages whose /proc/self/pagemap entry is
// present. That is what MADV_DONTNEED takes away and a read faults back, so it is the pager's real resident cost; mincore
// would instead report the file's page cache, which a pager never empties.
func scMappedBytes(f *os.File, spans [][]byte) int64 {
	ps := uintptr(os.Getpagesize())
	var n int64
	var buf []byte
	for _, s := range spans {
		if len(s) == 0 {
			continue
		}
		lo := uintptr(unsafe.Pointer(&s[0])) / ps
		hi := (uintptr(unsafe.Pointer(&s[0])) + uintptr(len(s)) + ps - 1) / ps
		if need := int(hi-lo) * 8; cap(buf) < need {
			buf = make([]byte, need)
		} else {
			buf = buf[:need]
		}
		if _, err := f.ReadAt(buf, int64(lo*8)); err != nil {
			return -1
		}
		for i := 0; i < len(buf); i += 8 {
			if binary.LittleEndian.Uint64(buf[i:])&(1<<63) != 0 {
				n += int64(ps)
			}
		}
	}
	return n
}

// scMeasure runs n streams of maxTok tokens at once on m while sampling the pager's mapped span bytes, and returns the
// peak and the bytes still mapped once every stream has finished.
func scMeasure(t *testing.T, m *Model, n, maxTok int) (peak, after int64) {
	t.Helper()
	f, err := os.Open("/proc/self/pagemap")
	if err != nil {
		t.Skipf("no pagemap: %v", err)
	}
	defer f.Close()
	spans := scPagedSpans(m)
	// Start from nothing mapped: the load reads the whole mapping once (its integrity check), which no pager releases.
	for _, s := range spans {
		_ = mmap.Advise(s, false)
	}
	if b := scMappedBytes(f, spans); b != 0 {
		t.Fatalf("%d span bytes still mapped after DONTNEED", b)
	}
	var stop atomic.Bool
	var wg sync.WaitGroup
	wg.Go(func() {
		for !stop.Load() {
			if b := scMappedBytes(f, spans); b > peak {
				peak = b
			}
		}
	})
	scRun(t, m, scPrompts(n), maxTok, n > 1)
	stop.Store(true)
	wg.Wait()
	after = scMappedBytes(f, spans)
	return max(peak, after), after
}

// TestStreamedConcurrent_mappedWeightBytes measures what bounds a streamed model's mapped weight bytes with N streams at
// once, at a 1-byte weight cache (the pager's floor): the peak of the pager's spans mapped into this process while N
// generations run. Each layer-pager stream holds its own window and prefetch, one layer another stream released under
// it, and up to a large folio (2 MiB) mapped whole past each end; the pread pool's mapping use does not grow with N;
// mmap mode's is logged (it can reach every expert). Experts and layers are several MiB: the kernel maps a file's large
// folios whole on a fault, so a member smaller than a folio shares pages with its neighbours and no pager releases it
// alone.
func TestStreamedConcurrent_mappedWeightBytes(t *testing.T) {
	const maxTok, folio = 32, 2 << 20
	for _, c := range scCases() {
		c.shape.hidden, c.shape.inter = 512, 2048
		if c.shape.experts == 0 {
			c.shape.layers = 24
		}
		t.Run(c.name, func(t *testing.T) {
			giwPath := scFixture(t, c.shape)
			var alone int64
			for _, n := range []int{1, 2, 4} {
				m, err := Load(giwPath, c.opts)
				if err != nil {
					t.Fatal(err)
				}
				total := scTotal(scPagedSpans(m))
				unit, budget := scUnit(m)
				peak, after := scMeasure(t, m, n, maxTok)
				t.Logf("%s N=%d: peak mapped %d (%.2f units of %d; pager budget %d), after %d, paged total %d",
					c.name, n, peak, float64(peak)/float64(unit), unit, budget, after, total)
				if peak > total {
					t.Errorf("N=%d: peak %d over the %d paged bytes", n, peak, total)
				}
				switch {
				case m.layerPager != nil:
					p := m.layerPager
					if bound := int64(n) * (int64(p.Window()+p.Ahead()+1)*unit + 2*folio); peak > bound {
						t.Errorf("N=%d: peak %d over %d streams' windows (%d)", n, peak, n, bound)
					}
				case m.pager.PoolMode():
					if n == 1 {
						alone = peak
					} else if peak > alone+folio {
						t.Errorf("N=%d: pool mode mapped %d, %d alone", n, peak, alone)
					}
				}
				m.Close()
			}
		})
	}
}

// scTotal sums the spans' bytes.
func scTotal(spans [][]byte) int64 {
	var n int64
	for _, s := range spans {
		n += int64(len(s))
	}
	return n
}

// scUnit is the pager's unit of residency (an expert's or a layer's span bytes, the largest) and its budget in bytes
// (the layer pager's is its window plus the prefetch, in layers).
func scUnit(m *Model) (unit, budget int64) {
	if m.layerPager != nil {
		for _, l := range m.layerPager.Spans() {
			unit = max(unit, scTotal(l))
		}
		return unit, int64(m.layerPager.Window()+m.layerPager.Ahead()) * unit
	}
	spans := scPagedSpans(m)
	return 3 * int64(len(spans[0])), m.pager.Budget()
}
