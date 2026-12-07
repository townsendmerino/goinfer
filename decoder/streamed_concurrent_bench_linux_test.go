package decoder

import (
	"flag"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// scBenchGIW turns TestStreamedConcurrent_throughput on: the dense model its layer-pager case streams. The MoE cases use a
// synthetic FFN-shaped checkpoint.
var scBenchGIW = flag.String("sc.bench", "", "dense .giw, or a .gguf it transcodes at int8int8, for TestStreamedConcurrent_throughput (empty: skip)")

// scHostLoad reads the 1-minute load average and MemAvailable, for the heavy-load void rule.
func scHostLoad() (load1 float64, availBytes int64) {
	if b, err := os.ReadFile("/proc/loadavg"); err == nil {
		load1, _ = strconv.ParseFloat(strings.Fields(string(b))[0], 64)
	}
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		for line := range strings.SplitSeq(string(b), "\n") {
			if rest, ok := strings.CutPrefix(line, "MemAvailable:"); ok {
				kb, _ := strconv.ParseInt(strings.Fields(rest)[0], 10, 64)
				availBytes = kb << 10
			}
		}
	}
	return load1, availBytes
}

// TestStreamedConcurrent_throughput times two generations run one after the other (N=1) against the same two run at once
// (N=2) on a model that streams its weights, per pager and mode, interleaved A B B A over ten pairs, and logs total
// tokens per second per cell, each pair's ratio, the median and how many pairs were faster. A cell started with the
// 1-minute load average above half the cores, or under 3 GB available, is void and re-run.
func TestStreamedConcurrent_throughput(t *testing.T) {
	if *scBenchGIW == "" {
		t.Skip("set -sc.bench=<dense .giw or .gguf> to time concurrent streams")
	}
	dense := *scBenchGIW
	if strings.HasSuffix(dense, ".gguf") {
		dense = ogGIW(t, dense, "int8int8")
	}
	moe := scShape{layers: 8, experts: 8, topK: 2, hidden: 1024, inter: 1536}
	moeGIW := scFixture(t, moe)
	cases := []struct {
		name string
		path string
		opts Options
	}{
		{"expert pager mmap", moeGIW, Options{StreamWeights: true, MoEPager: "mmap", AcceptSlowMoE: true}},
		{"expert pager pool", moeGIW, Options{StreamWeights: true, MoEPager: "pool", AcceptSlowMoE: true}},
		{"layer pager", dense, Options{StreamWeights: true}},
	}
	const pairs, maxTok = 10, 48
	voidLoad := float64(runtime.NumCPU()) / 2
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			// A quarter of the paged bytes: the pager evicts throughout, as on a model larger than its cache.
			probe, err := Load(c.path, withBudget(c.opts, 1))
			if err != nil {
				t.Fatal(err)
			}
			budget := max(scTotal(scPagedSpans(probe))/4, 1)
			probe.Close()
			m, err := Load(c.path, withBudget(c.opts, budget))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			prompts := scPrompts(2)
			scRun(t, m, prompts, 4, false) // warm the code paths and the file's page cache
			cell := func(concurrent bool) float64 {
				for {
					load, avail := scHostLoad()
					if load > voidLoad || avail < 3<<30 {
						t.Logf("VOID cell (concurrent=%v): load %.2f, available %.1f GB", concurrent, load, float64(avail)/(1<<30))
						time.Sleep(15 * time.Second)
						continue
					}
					t0 := time.Now()
					out := scRun(t, m, prompts, maxTok, concurrent)
					d := time.Since(t0)
					n := len(out[0]) + len(out[1])
					t.Logf("cell concurrent=%v: %d tokens in %v = %.2f tok/s (load %.2f, available %.1f GB)",
						concurrent, n, d.Round(time.Millisecond), float64(n)/d.Seconds(), load, float64(avail)/(1<<30))
					return float64(n) / d.Seconds()
				}
			}
			var ratios []float64
			faster := 0
			for i := range pairs {
				var a, b float64
				if i%2 == 0 { // A B
					a, b = cell(false), cell(true)
				} else { // B A
					b, a = cell(true), cell(false)
				}
				ratios = append(ratios, b/a)
				if b > a {
					faster++
				}
			}
			s := slices.Sorted(slices.Values(ratios))
			med := (s[len(s)/2-1] + s[len(s)/2]) / 2
			t.Logf("RESULT %s (budget %d of %d paged bytes): N=2 over N=1 total tok/s, median %.3fx, %d/%d pairs faster, ratios %s",
				c.name, budget, scTotal(scPagedSpans(m)), med, faster, pairs, scFmtRatios(ratios))
		})
	}
}

func withBudget(o Options, b int64) Options {
	o.WeightCacheBytes = b
	return o
}

func scFmtRatios(r []float64) string {
	parts := make([]string, len(r))
	for i, v := range r {
		parts[i] = fmt.Sprintf("%.3f", v)
	}
	return strings.Join(parts, " ")
}
