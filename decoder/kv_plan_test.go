package decoder

import (
	"context"
	"fmt"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"
)

// TestG40KV_decodeWithinBudgetNeverRegrows is G40's KV gate (a): through Session.Generate, serve's route, whose cache starts with no capacity, a chunked prefill reserves
// the prompt plus max_tokens, so decoding up to the budget grows no KV layer. It holds for the f32 and the int8 cache.
// Planting a reserve of the prompt alone must turn it red (gate (c)).
func TestG40KV_decodeWithinBudgetNeverRegrows(t *testing.T) {
	for _, kvq := range []string{"", "i8"} {
		t.Run("kv="+kvq, func(t *testing.T) {
			m, err := Load(filepath.Join("..", "testdata", "llama-tiny"), Options{KVQuant: kvq})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			prevC, prevHook := cpuengine.PrefillChunkRows, cpuengine.PrefillChunkDone
			defer func() { cpuengine.PrefillChunkRows, cpuengine.PrefillChunkDone = prevC, prevHook }()
			cpuengine.PrefillChunkRows = 256
			var atPrefillEnd int64
			chunks := 0
			cpuengine.PrefillChunkDone = func(chunk int) {
				if chunk >= 0 {
					chunks++
				}
				atPrefillEnd = cpuengine.KVRegrows.Load()
			}
			_, _, _, _, _, _, vocab := m.Dims()
			prompt := make([]int, 1000)
			for i := range prompt {
				prompt[i] = (i*7919 + 13) % vocab
			}
			const budget = 300
			s := m.NewSession(0)
			out, g := s.Generate(context.Background(), prompt, budget, SamplingParams{})
			n := 0
			for range out {
				n++
			}
			if err := g.Err(); err != nil {
				t.Fatalf("generate: %v", err)
			}
			if chunks < 2 {
				t.Fatalf("the prefill ran in %d chunk(s): the gate needs a chunked prefill", chunks)
			}
			// A rounding slack of up to a few dozen rows could hide a missing reserve; the decode has to run past it.
			if n < 100 {
				t.Fatalf("generation stopped after %d tokens: too few to cross the reserve's rounding slack, so the gate cannot see a missing reserve", n)
			}
			if d := cpuengine.KVRegrows.Load() - atPrefillEnd; d != 0 {
				t.Errorf("decoding %d tokens within a budget of %d grew a KV layer %d time(s): the prefill did not reserve the budget", n, budget, d)
			}
			fmt.Fprintf(os.Stderr, "[g40-kv] kv=%q: %d chunks, %d tokens decoded, regrows during decode %d\n", kvq, chunks, n, cpuengine.KVRegrows.Load()-atPrefillEnd)
		})
	}
}

// processMemory is the process's resident memory as the OS counts it: footprint(1)'s phys_footprint on macOS, VmRSS on
// Linux, and -1 where neither is available.
func processMemory() int64 {
	switch runtime.GOOS {
	case "darwin":
		o, err := exec.Command("footprint", "-p", strconv.Itoa(os.Getpid())).Output()
		if err != nil {
			return -1
		}
		mm := regexp.MustCompile(`Footprint: ([\d.]+) (KB|MB|GB)`).FindSubmatch(o)
		if mm == nil {
			return -1
		}
		v, _ := strconv.ParseFloat(string(mm[1]), 64)
		return int64(v * map[string]float64{"KB": 1 << 10, "MB": 1 << 20, "GB": 1 << 30}[string(mm[2])])
	case "linux":
		b, err := os.ReadFile("/proc/self/status")
		if err != nil {
			return -1
		}
		mm := regexp.MustCompile(`VmRSS:\s+(\d+) kB`).FindSubmatch(b)
		if mm == nil {
			return -1
		}
		v, _ := strconv.ParseInt(string(mm[1]), 10, 64)
		return v << 10
	}
	return -1
}

// TestG40KV_forcedRegrowReleases is G40's KV gate (b): on the 0.5B's KV geometry (24 layers, 2 KV heads of 64, f32), a
// cache planned for 20,189 rows and filled to its capacity takes one row more. Every layer grows by the policy, the old arrays are dropped,
// and memory returns to the OS: afterwards the live heap and the process's memory (processMemory) are within the grown KV
// plus a margin (16 MiB live, 64 MiB process) over their readings before the cache existed. No forward pass runs. Where the
// OS gives no reading (Windows), and under the race detector, only the live-heap bound is read.
func TestG40KV_forcedRegrowReleases(t *testing.T) {
	const layers, nKV, hd, rows = 24, 2, 64, 20189
	live := func() int64 {
		runtime.GC()
		var s runtime.MemStats
		runtime.ReadMemStats(&s)
		return int64(s.HeapAlloc)
	}
	fp := processMemory
	releaseHostMemory()
	liveBase, fpBase := live(), fp()
	c := NewKVCache(layers, nKV, hd, 0, 0, nil)
	c.c.PlanRequest(rows, 0, 32768)
	row := make([]float32, nKV*hd)
	app := func(n int) {
		for range n {
			for l := range layers {
				c.Append(l, row, row)
			}
		}
	}
	app(2048)
	c.c.ReserveRows(c.c.PlanRows - c.Pos())
	app(rows - 2048)
	app(cap(c.c.KeysBuf[0])/(nKV*hd) - c.Pos()) // the reserve's rounding slack: still no growth
	before := cpuengine.KVRegrows.Load()
	app(1) // past the capacity: a forced regrow of every layer
	if d := cpuengine.KVRegrows.Load() - before; d != layers {
		t.Fatalf("one row past the plan grew %d layers, want %d", d, layers)
	}
	var capBytes int64
	for l := range layers {
		capBytes += 4 * int64(cap(c.c.KeysBuf[l])+cap(c.c.ValsBuf[l]))
	}
	time.Sleep(2 * time.Second)
	liveAfter, fpAfter := live()-liveBase, fp()
	const MiB = 1 << 20
	fmt.Fprintf(os.Stderr, "[g40-kv] forced regrow: KV capacity %.1f MiB (%d rows); live heap over base %.1f MiB (bound +16); footprint %.1f -> %.1f MiB (bound base + KV + 64)\n",
		float64(capBytes)/MiB, cap(c.c.KeysBuf[0])/(nKV*hd), float64(liveAfter)/MiB, float64(fpBase)/MiB, float64(fpAfter)/MiB)
	if liveAfter > capBytes+16*MiB {
		t.Errorf("live heap %d bytes over its base after the regrow; the grown KV is %d: the old arrays are still referenced", liveAfter, capBytes)
	}
	if raceDetector {
		t.Logf("under the race detector the process's memory carries shadow memory a release cannot return: the second bound is not read here; the live-heap bound above holds")
		return
	}
	if fpBase < 0 || fpAfter < 0 {
		if runtime.GOOS == "darwin" || runtime.GOOS == "linux" {
			t.Fatalf("the process's memory is unreadable on %s: the gate cannot read its second bound", runtime.GOOS)
		}
		t.Logf("no process-memory reading on %s: the footprint bound is not read here; the live-heap bound above holds", runtime.GOOS)
		return
	}
	if fpAfter > fpBase+capBytes+64*MiB {
		t.Errorf("footprint %d bytes after the regrow, over base %d + KV %d + 64 MiB: the old arrays' memory was not returned", fpAfter, fpBase, capBytes)
	}
	runtime.KeepAlive(c)
}

// TestGenerate_kvReserveBoundedByContext: Model.Generate's host KV cache is made for the prompt and its budget capped at the
// row ceiling, so a large maxTokens reserves no rows the model cannot reach. A generation that outgrows the capped hint
// regrows and emits the same tokens as one made with the uncapped hint (same prompt, same seed).
func TestGenerate_kvReserveBoundedByContext(t *testing.T) {
	m, _ := tinyLlamaModel(t)
	a := m.w.Arch
	window := m.kvRowCeiling()
	if window <= 0 {
		t.Fatal("the fixture has no row ceiling; the test cannot bound anything")
	}
	for _, c := range []struct{ prompt, maxTokens, ceiling, want int }{
		{3, 1 << 40, window, window}, {3, 10, window, 13}, {3, -5, window, 3}, {200, 50, window, 200}, {3, 1 << 20, 0, 3 + 1<<20},
	} {
		if got := kvReserveRows(c.prompt, c.maxTokens, c.ceiling); got != c.want {
			t.Errorf("kvReserveRows(%d, %d, %d) = %d, want %d", c.prompt, c.maxTokens, c.ceiling, got, c.want)
		}
	}
	all := make([]int, a.VocabSize) // every id stops: the decode emits nothing, so only the reservation is measured
	for i := range all {
		all[i] = i
	}
	alloc := func(maxTokens int) uint64 {
		var before, after runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&before)
		ch, g := m.Generate(context.Background(), []int{1, 2, 3}, maxTokens, SamplingParams{StopIDs: all})
		for range ch {
		}
		if err := g.Err(); err != nil {
			t.Fatal(err)
		}
		runtime.ReadMemStats(&after)
		return after.TotalAlloc - before.TotalAlloc
	}
	row := uint64(a.NumLayers * 2 * a.NumKVHeads * a.HeadDim * 4)
	if small, big := alloc(window), alloc(1<<20); big > small+4*uint64(window)*row {
		t.Errorf("maxTokens=1<<20 allocated %d bytes against %d at the ceiling (%d rows of %d bytes)", big, small, window, row)
	}

	// Past the ceiling: the capped cache regrows; the tokens must equal a cache made with the uncapped hint.
	prompt, maxTokens := []int{1, 2, 3, 4, 5}, window+40
	sp := SamplingParams{Temperature: 0.9, Seed: 7}
	got := gen(t, func() (<-chan int, *Generation) { return m.Generate(context.Background(), prompt, maxTokens, sp) })
	want := gen(t, func() (<-chan int, *Generation) {
		out, g := make(chan int), &Generation{}
		m.runGen(context.Background(), out, g, nil, func(ctx context.Context) {
			uncapped := func() *KVCache { return m.NewCache(len(prompt) + maxTokens) }
			m.generateInto(ctx, out, g, nil, uncapped, prompt, 0, maxTokens, sp, nil)
		})
		return out, g
	})
	if len(got) <= window-len(prompt) {
		t.Fatalf("the generation stopped after %d tokens, inside the hint; it does not exercise the regrow", len(got))
	}
	if !slices.Equal(got, want) {
		t.Errorf("tokens past the capped hint differ from the uncapped cache's:\n got %v\nwant %v", got, want)
	}
}
