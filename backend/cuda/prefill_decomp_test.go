//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"encoding/binary"
	"flag"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

var (
	decompKV      = flag.String("decomp.kv", "", "optional -kv flag passed to loadLikeServe (for example, i8 or f16)")
	decompCtx     = flag.Int("decomp.ctx", 0, "optional -ctx override passed to loadLikeServe")
	decompAppend  = flag.Int("decomp.append", 0, "optional append window timed at startPos = N-append when N > append")
	decompSplitKV = flag.Bool("decomp.splitkv", false, "route every exact-attention span to the row-batched kernels, to price them below attn_batched's bound")
	decompPairs   = flag.String("decomp.pairs", "", "one exact lever to A/B in this process: ten interleaved pairs (off on on off) of a cold prefill of the first depth, read by the bit-identical speed rule")
	decompPeakOK  = flag.Bool("decomp.peakok", false, "with -decomp.pairs: a higher peak live scratch with the lever on is logged, not failed (the owner accepted it; the record cites where)")
	decompOff     = flag.String("decomp.off", "", "comma list of exact levers to switch off for an A/B in one binary: fold (query-head-folded split-KV attention), depth (the folded kernels below attn_batched's bound), route (the batched MoE router)")
)

type decompTraceCounts struct {
	launches     int
	syncUploads  int
	syncUploadB  int64
	asyncUploads int
	asyncUploadB int64
	downloads    int
	downloadB    int64
	allocs       int
	allocB       int64
	peakLiveB    int64 // the most device bytes allocated during the pass and not yet freed at one time: the pass's peak scratch
	moeHits      uint64
	moeMisses    uint64
	fastAttn     int
	exactAttn    int
	fastGemm     int
	splitAttn    int    // prefillSplitKVAttn row groups (three launches each): the exact attention past the single-launch key bound
	foldAttn     int    // the row groups among them on the query-head-folded kernels
	logitsHash   uint64 // FNV-64a of the pass's last-row logits bits: equal across two arms of an exact lever
}

// TestPrefillDecomp splits batched-prefill time into GEMV / attention / recurrence / glue / MoE FFN (and an expert-major
// MoE FFN into route / admit / expert / fold / shared), along with attention launches by kernel, transfer counts,
// expert-cache admissions, and VmHWM/VmSwap, for cold prompts and optional warm-prefix appends.
// Category boundaries are stream syncs (r.prof), so the category sum runs slightly above pipelined wall time.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' -run TestPrefillDecomp -v ./backend/cuda/
func TestPrefillDecomp(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads a 1.5B model)")
	}
	name := "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
	if v := os.Getenv("GOINFER_DECOMP_MODEL"); v != "" {
		name = v
	}
	path := name
	if !strings.Contains(name, "/") {
		path = modelPath(name)
	}
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	quant := "int4"
	if v := os.Getenv("GOINFER_DECOMP_QUANT"); v != "" {
		quant = v
	}
	depths := []int{128, 512, 2048}
	if v := os.Getenv("GOINFER_DECOMP_K"); v != "" {
		depths = depths[:0]
		for f := range strings.SplitSeq(v, ",") {
			if k, err := strconv.Atoi(strings.TrimSpace(f)); err == nil && k > 0 {
				depths = append(depths, k)
			}
		}
	}
	if len(depths) == 0 {
		t.Fatal("GOINFER_DECOMP_K produced no depths")
	}

	flags := []string{"-backend", "cuda", "-quant", quant}
	if *decompKV != "" {
		flags = append(flags, "-kv", *decompKV)
	}
	ctxLen := *decompCtx
	if os.Getenv("GOINFER_DECOMP_MOECACHE") != "" {
		if ctxLen <= 0 {
			ctxLen = 8192
		}
		if v, err := strconv.Atoi(os.Getenv("GOINFER_DECOMP_CTX")); err == nil && v > 0 {
			ctxLen = v
		}
		ctxLen = max(ctxLen, slices.Max(depths)+64)
		flags = append(flags, "-moe-cache-experts", "-ctx", strconv.Itoa(ctxLen))
	} else if ctxLen > 0 {
		flags = append(flags, "-ctx", strconv.Itoa(max(ctxLen, slices.Max(depths)+64)))
	} else if maxK := slices.Max(depths); maxK+64 > 4096 {
		flags = append(flags, "-ctx", strconv.Itoa(maxK+64))
	}

	mc, err := loadLikeServe(t, path, flags...)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	rf := mustResident(t, mc)
	if *decompSplitKV {
		prefillSplitKVForceForTest = true
		t.Cleanup(func() { prefillSplitKVForceForTest = false })
	}
	for f := range strings.SplitSeq(*decompOff, ",") {
		if f = strings.TrimSpace(f); f != "" {
			decompSetLever(t, rf, f, true)
		}
	}
	batched, why := rf.PrefillPath()
	hwm0, swap0 := readDecompProcMemMiB()
	t.Logf("model=%s decode=%q batched=%v path=%q passRows=%d fastFloor=%d cacheExperts=%v cacheSlots=%d off=%q splitkvForced=%v VmHWM=%.1fMiB VmSwap=%.1fMiB",
		name, mc.DecodePath(), batched, why, rf.prefillPassRows(), rf.FastPrefillFloor(), rf.cacheExperts, rf.cacheSlots, *decompOff, *decompSplitKV, hwm0, swap0)

	_, _, _, _, _, _, vocab := mc.Dims()
	maxK := slices.Max(depths)
	embs := make([][]float32, maxK)
	var s uint32 = uint32(maxK*2654435761 + 1)
	for i := range embs {
		s = s*1664525 + 1013904223
		embs[i] = slices.Clone(mc.EmbedResidentForTest(int(s>>8) % max(vocab-1, 1)))
	}

	t.Logf("%-16s %10s %10s %10s %10s %10s %10s %8s", "cell", "gemv", "attn", "rec", "glue", "moeFFN", "catSum", "moeFFN%")
	runs := 3
	if v, err := strconv.Atoi(os.Getenv("GOINFER_DECOMP_RUNS")); err == nil && v > 0 {
		runs = v
	}
	if *decompPairs != "" {
		runDecompPairs(t, rf, *decompPairs, embs[:depths[0]])
		return
	}
	for _, n := range depths {
		runDecompCell(t, rf, fmt.Sprintf("cold N=%d", n), embs[:n], nil, 0, runs)
		if app := *decompAppend; app > 0 && n > app {
			prefix := n - app
			runDecompCell(t, rf, fmt.Sprintf("app %d@%d", app, prefix), embs[prefix:n], embs[:prefix], prefix, runs)
		}
	}
}

// decompSetLever switches one exact lever off (or back on) on a loaded resident.
func decompSetLever(t *testing.T, rf *cudaResident, lever string, off bool) {
	t.Helper()
	switch lever {
	case "fold":
		rf.psFold.off = off
	case "depth":
		rf.psFold.boundOnly = off
	case "route":
		rf.routeRowsOff = off
	default:
		t.Fatalf("unknown lever %q", lever)
	}
}

// runDecompPairs times ten interleaved pairs of one cold prefill with lever off and on (off on on off), after one untimed
// run of each arm, and reads them by the bit-identical speed rule: equal logits in every cell, a traced pass's peak live
// scratch not higher with the lever on, and the lever faster in nine pairs of ten. Each cell prints the 1-minute load
// average at its start; a cell started above 8.0 is void and fails the run rather than being averaged.
func runDecompPairs(t *testing.T, rf *cudaResident, lever string, rows [][]float32) {
	t.Helper()
	ctx := context.Background()
	hash := func(logits []float32) uint64 {
		h := fnv.New64a()
		var b [4]byte
		for _, v := range logits {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			h.Write(b[:])
		}
		return h.Sum64()
	}
	cell := func(off bool) (time.Duration, uint64, float64) {
		decompSetLever(t, rf, lever, off)
		defer decompSetLever(t, rf, lever, false)
		var load float64
		if b, e := os.ReadFile("/proc/loadavg"); e == nil {
			fmt.Sscanf(string(b), "%f", &load)
		}
		rf.Reset()
		t0 := time.Now()
		logits, e := rf.PrefillLast(ctx, rows, 0)
		if e != nil {
			t.Fatalf("pairs %s off=%v: %v", lever, off, e)
		}
		return time.Since(t0), hash(logits), load
	}
	_, want, _ := cell(true)
	if _, h, _ := cell(false); h != want {
		t.Fatalf("pairs %s: logits differ with the lever on (%016x) and off (%016x)", lever, h, want)
	}
	var peak [2]int64
	for i, off := range []bool{true, false} {
		// a subtest, so the trace hook is gone before the timed cells
		t.Run(fmt.Sprintf("peak_off=%v", off), func(t *testing.T) {
			decompSetLever(t, rf, lever, off)
			rf.Reset()
			peak[i] = traceDecompPass(t, rf, rows, 0).peakLiveB
			decompSetLever(t, rf, lever, false)
		})
	}
	const pairs = 10
	faster, ratios := 0, make([]float64, 0, pairs)
	for i := range pairs {
		var w [2]time.Duration // off, on
		order := []bool{true, false}
		if i%2 == 1 {
			order = []bool{false, true}
		}
		for _, off := range order {
			d, h, load := cell(off)
			if h != want {
				t.Fatalf("pairs %s pair %d off=%v: logits %016x, want %016x", lever, i+1, off, h, want)
			}
			if load > 8.0 {
				t.Fatalf("pairs %s pair %d off=%v: VOID, started at load %.2f", lever, i+1, off, load)
			}
			k := 1
			if off {
				k = 0
			}
			w[k] = d
			fmt.Fprintf(os.Stderr, "[pairs] %s pair %d off=%v: %.3f s (load %.2f)\n", lever, i+1, off, d.Seconds(), load)
		}
		if w[1] < w[0] {
			faster++
		}
		ratios = append(ratios, w[0].Seconds()/w[1].Seconds())
		t.Logf("pair %2d: off %.3f s on %.3f s ratio %.3f", i+1, w[0].Seconds(), w[1].Seconds(), w[0].Seconds()/w[1].Seconds())
	}
	slices.Sort(ratios)
	t.Logf("pairs %s, cold N=%d: on faster in %d of %d, median off/on %.3f (min %.3f max %.3f); logits %016x in every cell; peak live scratch off %.2f MiB on %.2f MiB",
		lever, len(rows), faster, pairs, (ratios[pairs/2-1]+ratios[pairs/2])/2, ratios[0], ratios[pairs-1], want,
		float64(peak[0])/(1<<20), float64(peak[1])/(1<<20))
	if faster < 9 {
		t.Errorf("pairs %s: faster in %d of %d, under the rule's nine", lever, faster, pairs)
	}
	if peak[1] > peak[0] {
		if !*decompPeakOK {
			t.Errorf("pairs %s: peak live scratch is higher with the lever on (%d bytes against %d)", lever, peak[1], peak[0])
		} else {
			t.Logf("pairs %s: peak live scratch is higher with the lever on (%d bytes against %d); -decomp.peakok says the owner accepted it", lever, peak[1], peak[0])
		}
	}
}

func runDecompCell(t *testing.T, rf *cudaResident, label string, rows, prefix [][]float32, startPos, runs int) {
	t.Helper()
	ctx := context.Background()
	n := len(rows)
	prepare := func() {
		rf.Reset()
		if len(prefix) > 0 {
			if _, e := rf.PrefillLast(ctx, prefix, 0); e != nil {
				t.Fatalf("%s prefix (%d): %v", label, len(prefix), e)
			}
		}
	}

	// Warm once for JIT and steady allocations, then record median unprofiled wall time across runs.
	prepare()
	if _, e := rf.PrefillLast(ctx, rows, startPos); e != nil {
		t.Fatalf("warm %s: %v", label, e)
	}
	walls := make([]time.Duration, runs)
	for i := range runs {
		prepare()
		w0 := time.Now()
		if _, e := rf.PrefillLast(ctx, rows, startPos); e != nil {
			t.Fatalf("wall %s run %d: %v", label, i, e)
		}
		walls[i] = time.Since(w0)
	}
	slices.Sort(walls)
	wall := walls[len(walls)/2]
	fmt.Fprintf(os.Stderr, "[decomp] %s unprofiled median %v (%.1f tok/s); %d profiled run(s) next\n",
		label, wall.Round(time.Millisecond), float64(n)/wall.Seconds(), runs)
	t.Logf("%s unprofiled wall %v (%.1f tok/s, %.2f ms/token)",
		label, wall.Round(time.Millisecond), float64(n)/wall.Seconds(), 1000*wall.Seconds()/float64(n))

	var tc decompTraceCounts
	t.Run(strings.ReplaceAll(label, " ", "_"), func(t *testing.T) {
		prepare()
		tc = traceDecompPass(t, rf, rows, startPos)
	})

	var best prefillProf
	bestSum := time.Duration(1<<62 - 1)
	for range runs {
		prepare()
		rf.prof = &prefillProf{}
		_, e := rf.PrefillLast(ctx, rows, startPos)
		p := rf.prof
		rf.prof = nil
		if e != nil {
			t.Fatalf("prof %s: %v", label, e)
		}
		sum := p.gemv + p.attn + p.rec + p.glue + p.moe
		if sum < bestSum {
			best, bestSum = *p, sum
		}
	}
	sum := best.gemv + best.attn + best.rec + best.glue + best.moe
	hwm, swap := readDecompProcMemMiB()
	pct := func(d time.Duration) float64 {
		if sum <= 0 {
			return 0
		}
		return 100 * float64(d) / float64(sum)
	}
	fmt.Fprintf(os.Stderr, "[decomp] %s profiled: gemv %v attn %v rec %v glue %v moeFFN %v (sum %v)\n",
		label, best.gemv, best.attn, best.rec, best.glue, best.moe, sum)
	t.Logf("%-16s %10v %10v %10v %10v %10v %10v %7.1f%%  (attn %.1f%% rec %.1f%%)",
		label, best.gemv, best.attn, best.rec, best.glue, best.moe, sum,
		pct(best.moe), pct(best.attn), pct(best.rec))
	if mp := best.moePart; mp != ([moeProfParts]time.Duration{}) {
		var parts time.Duration
		for _, d := range mp {
			parts += d
		}
		fmt.Fprintf(os.Stderr, "[decomp] %s moeFFN parts: route %v admit %v expert %v fold %v shared %v (sum %v of moeFFN %v)\n",
			label, mp[moeRoutePart], mp[moeAdmitPart], mp[moeExpertPart], mp[moeFoldPart], mp[moeSharedPart], parts, best.moe)
		t.Logf("%-16s moeFFN parts: route %v admit %v expert %v fold %v shared %v (sum %v of moeFFN %v)",
			label, mp[moeRoutePart], mp[moeAdmitPart], mp[moeExpertPart], mp[moeFoldPart], mp[moeSharedPart], parts, best.moe)
	}
	t.Logf("%-16s ops: launches=%d (fastGemm=%d fastAttn=%d exactAttn=%d splitAttnGroups=%d folded=%d) syncUp=%d(%.2fMiB) asyncUp=%d(%.2fMiB) down=%d(%.2fMiB) alloc=%d(%.2fMiB) peakLive=%.2fMiB moeHits=%d moeMisses=%d logits=%016x VmHWM=%.1fMiB VmSwap=%.1fMiB",
		label, tc.launches, tc.fastGemm, tc.fastAttn, tc.exactAttn, tc.splitAttn, tc.foldAttn,
		tc.syncUploads, float64(tc.syncUploadB)/(1<<20),
		tc.asyncUploads, float64(tc.asyncUploadB)/(1<<20),
		tc.downloads, float64(tc.downloadB)/(1<<20),
		tc.allocs, float64(tc.allocB)/(1<<20), float64(tc.peakLiveB)/(1<<20),
		tc.moeHits, tc.moeMisses, tc.logitsHash, hwm, swap)
}

func traceDecompPass(t *testing.T, rf *cudaResident, rows [][]float32, startPos int) decompTraceCounts {
	t.Helper()
	for i := range rf.layers {
		if c := rf.layers[i].expCache; c != nil {
			c.ResetStats()
		}
	}
	fa0, ea0, fg0, ps0, pf0 := rf.fastAttnLaunches, rf.exactAttnLaunches, rf.fastGemmLaunches, rf.psLaunches, rf.psFold.launches
	var tc decompTraceCounts
	live := map[uint64]int64{} // device pointer -> bytes, for buffers allocated during the pass
	var liveB int64
	testgate.SetForTest(t, &gpu.TraceForTest, func(ev gpu.TraceEvent) {
		switch ev.Op {
		case gpu.TraceLaunch:
			tc.launches++
		case gpu.TraceUpload:
			tc.syncUploads++
			tc.syncUploadB += int64(ev.Bytes)
		case gpu.TraceUploadAsync:
			tc.asyncUploads++
			tc.asyncUploadB += int64(ev.Bytes)
		case gpu.TraceDownload:
			tc.downloads++
			tc.downloadB += int64(ev.Bytes)
		case gpu.TraceAlloc:
			tc.allocs++
			tc.allocB += int64(ev.Bytes)
			live[ev.Dst] = int64(ev.Bytes)
			liveB += int64(ev.Bytes)
			tc.peakLiveB = max(tc.peakLiveB, liveB)
		case gpu.TraceFree:
			liveB -= live[ev.Dst] // zero for a buffer allocated before the pass
			delete(live, ev.Dst)
		}
	})
	logits, e := rf.PrefillLast(context.Background(), rows, startPos)
	if e != nil {
		t.Fatalf("trace prefill: %v", e)
	}
	h := fnv.New64a()
	for _, v := range logits {
		_ = binary.Write(h, binary.LittleEndian, math.Float32bits(v))
	}
	tc.logitsHash = h.Sum64()
	tc.fastAttn = rf.fastAttnLaunches - fa0
	tc.exactAttn = rf.exactAttnLaunches - ea0
	tc.fastGemm = rf.fastGemmLaunches - fg0
	tc.splitAttn = rf.psLaunches - ps0
	tc.foldAttn = rf.psFold.launches - pf0
	for i := range rf.layers {
		if c := rf.layers[i].expCache; c != nil {
			tc.moeHits += c.Hits()
			tc.moeMisses += c.Misses()
		}
	}
	return tc
}

func readDecompProcMemMiB() (hwmMiB, swapMiB float64) {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, 0
	}
	for line := range strings.SplitSeq(string(b), "\n") {
		switch {
		case strings.HasPrefix(line, "VmHWM:"):
			hwmMiB = parseDecompKiB(line) / 1024
		case strings.HasPrefix(line, "VmSwap:"):
			swapMiB = parseDecompKiB(line) / 1024
		}
	}
	return hwmMiB, swapMiB
}

func parseDecompKiB(line string) float64 {
	fields := strings.Fields(line)
	if len(fields) < 2 {
		return 0
	}
	v, _ := strconv.ParseFloat(fields[1], 64)
	return v
}

// pf4Depths are the lengths the PF4 probe reads the last row's logits at, as one prompt prefilled in appended pieces.
var pf4Depths = []int{2048, 8192, 16384, 24576}

// TestPF4_fastGemmProbe reads how far the tensor-core GEMM moves a recurrent MoE model's prefill logits from the exact
// kernels', on real text, to 24,576 tokens: every batched projection on it (all), and with the DeltaNet input projections
// kept exact (scoped). The routed and shared experts stay exact in both. A probe for the owner's decision, not a gate:
// the rule it prints is docs/measurements/pf4-cuda-35b-gemm-probe-2026-12-09/README.md's. It runs only with PF4_REAL=1.
func TestPF4_fastGemmProbe(t *testing.T) {
	testgate.RequireHeavy(t)
	if os.Getenv("PF4_REAL") == "" {
		t.Skip("set PF4_REAL=1")
	}
	path, gguf := modelPath("qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw"), modelPath("qwen3.6-35b-a3b-q4_k_m.gguf")
	requireDeviceAndFile(t, path)
	requireDeviceAndFile(t, gguf)
	nMax := pf4Depths[len(pf4Depths)-1]
	mc, err := loadLikeServe(t, path, "-moe-cache-experts", "-ctx", "32768")
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	rf := mustResident(t, mc)
	if !rf.fastGemm || !rf.recurrent() {
		t.Fatalf("fastGemm=%v recurrent=%v: the probe reads the fast GEMM on a recurrent model", rf.fastGemm, rf.recurrent())
	}
	_, _, _, _, _, _, vocab := mc.Dims()
	tokens := kv0TextTokens(t, gguf)(vocab)
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Minute)
	defer cancel()
	start := time.Now()
	read := func(seed int, name string, mode int, embs [][]float32) (logits [][]float32, launches int) {
		rf.fastGemmProbe = mode
		defer func() { rf.fastGemmProbe = 0 }()
		rf.Reset()
		l0, prev := rf.fastGemmLaunches, 0
		for _, d := range pf4Depths {
			t0 := time.Now()
			out, e := rf.PrefillLast(ctx, embs[prev:d], prev)
			if e != nil {
				t.Fatalf("seed %d %s rows [%d, %d): %v", seed, name, prev, d, e)
			}
			logits = append(logits, slices.Clone(out))
			fmt.Fprintf(os.Stderr, "[pf4] seed %d %-6s rows [%5d, %5d): %.2f s (%.2f ms/token); run %.0f s\n",
				seed, name, prev, d, time.Since(t0).Seconds(), 1000*time.Since(t0).Seconds()/float64(d-prev), time.Since(start).Seconds())
			prev = d
		}
		return logits, rf.fastGemmLaunches - l0
	}
	pass, ambiguous := map[string]bool{"all": true, "scoped": true}, map[string]bool{}
	for _, seed := range []int{4242, 9001} {
		ids := tokens(nMax, seed)
		embs := make([][]float32, len(ids))
		for i, id := range ids {
			embs[i] = slices.Clone(mc.EmbedResidentForTest(id))
		}
		want, n0 := read(seed, "exact", 0, embs)
		if n0 != 0 {
			t.Fatalf("seed %d: the exact arm launched %d tensor-core GEMMs: it is not the reference", seed, n0)
		}
		for _, arm := range []struct {
			name string
			mode int
		}{{"all", fastGemmProbeAll}, {"scoped", fastGemmProbeScoped}} {
			got, n := read(seed, arm.name, arm.mode, embs)
			if n == 0 {
				t.Fatalf("seed %d %s: no tensor-core GEMM launch: the arm did not run the path the probe reads", seed, arm.name)
			}
			for i, d := range pf4Depths {
				cos, same := kv0Cosine(got[i], want[i]), kv0Argmax(got[i]) == kv0Argmax(want[i])
				ld, worst := kv0LogitsDiff(want[i], got[i])
				verdict := "PASS"
				switch {
				case cos < 0.99 || !same:
					verdict, pass[arm.name] = "FAIL", false
				case cos < 0.992:
					verdict, ambiguous[arm.name] = "AMBIGUOUS", true
				}
				fmt.Fprintf(os.Stderr, "[pf4] seed %d %-6s depth %5d: %d tensor-core launches in the arm; logits differing %d of %d (worst %.3g); cosine %.6f, argmax equal %v: %s\n",
					seed, arm.name, d, n, ld, len(got[i]), worst, cos, same, verdict)
			}
		}
	}
	for _, name := range []string{"all", "scoped"} {
		switch {
		case !pass[name]:
			t.Logf("PF4 probe %s: FAIL (a cell under cosine 0.99 or with a different argmax)", name)
		case ambiguous[name]:
			t.Logf("PF4 probe %s: AMBIGUOUS (no cell under 0.99, at least one under 0.992)", name)
		default:
			t.Logf("PF4 probe %s: PASS (every cell at cosine 0.992 or better with equal argmax)", name)
		}
	}
}
