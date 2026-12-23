//go:build gpu

package kernels

import (
	"math"
	"math/rand"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// TestMapRead_twoGoroutines runs matmuls with their readbacks from two goroutines on one Context, as the generation that holds the resident and
// the staged matmuls of one that lost the claim do. Either goroutine's Poll may collect the other's finished map, so a readback that reads its
// status right after its own Poll can find the callback not run yet. Every call must succeed and give the bits the same call gives alone.
func TestMapRead_twoGoroutines(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()
	const long = 2 * time.Second // a readback that does not wait for its own callback fails well inside this on Metal and on Vulkan
	rng := rand.New(rand.NewSource(11))
	type job struct {
		run  *GEMVRunner
		aq   []int8
		as   float32
		want []float32
	}
	jobs := make([]job, 2)
	for i, n := range []int{256, 1024} { // unequal rows, so the two loops drift past each other
		const k = 256
		q, sc := linalg.QuantizeRowsInt8(randF(rng, n*k), n, k)
		rm, err := c.UploadW8A8(q, sc, n, k)
		if err != nil {
			t.Fatal(err)
		}
		defer rm.Close()
		r, err := c.NewGEMVRunner(rm)
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		aq, as := linalg.QuantizeRowsInt8(randF(rng, k), 1, k)
		want, err := r.Run(aq, as[0])
		if err != nil {
			t.Fatal(err)
		}
		jobs[i] = job{r, aq, as[0], want}
	}
	stop := make(chan struct{})
	defer close(stop)
	for range runtime.GOMAXPROCS(0) { // a staged forward's CPU kernels: a callback run on the other goroutine's thread waits for a P
		go func() {
			for x := 1.0; ; x = math.Sqrt(x + 1) {
				select {
				case <-stop:
					return
				default:
				}
			}
		}()
	}
	var wg sync.WaitGroup
	for id, j := range jobs {
		wg.Go(func() {
			for it, t0 := 0, time.Now(); time.Since(t0) < long; it++ {
				got, err := j.run.Run(j.aq, j.as)
				if err != nil {
					t.Errorf("goroutine %d, call %d: %v", id, it, err)
					return
				}
				for i := range got {
					if math.Float32bits(got[i]) != math.Float32bits(j.want[i]) {
						t.Errorf("goroutine %d, call %d: row %d = %g, alone it is %g", id, it, i, got[i], j.want[i])
						return
					}
				}
			}
		})
	}
	wg.Wait()
}
