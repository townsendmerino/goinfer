//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"encoding/binary"
	"flag"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/fidelity"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

var (
	decompKV      = flag.String("decomp.kv", "", "optional -kv flag passed to loadLikeServe (for example, i8 or f16)")
	decompCtx     = flag.Int("decomp.ctx", 0, "optional -ctx override passed to loadLikeServe")
	decompAppend  = flag.Int("decomp.append", 0, "optional append window timed at startPos = N-append when N > append")
	decompSplitKV = flag.Bool("decomp.splitkv", false, "route every exact-attention span to the row-batched kernels, to price them below attn_batched's bound")
	decompPairs   = flag.String("decomp.pairs", "", "one exact lever to A/B in this process: ten interleaved pairs (off on on off) of a cold prefill of the first depth, read by the bit-identical speed rule")
	decompPeakOK  = flag.Bool("decomp.peakok", false, "with -decomp.pairs: a higher peak live scratch with the lever on is logged, not failed (the owner accepted it; the record cites where)")
	decompSlots   = flag.Int("decomp.slots", 0, "optional -moe-cache-slots passed to loadLikeServe: fewer expert slots leave room for a wider pass")
	decompNoCold  = flag.Bool("decomp.nocold", false, "with -decomp.append: time only the append cell, not the cold prefill of the whole depth")
	decompRounds  = flag.Int("decomp.rounds", 0, "with -decomp.append: time the append cell in this many interleaved rounds instead of runDecompCell's blocks (see runDecompRounds)")
	decompAB      = flag.String("decomp.ab", "", "with -decomp.append: a non-exact lever timed against the served path on the append cell in ten A B B A pairs (hd256: the opt-in hd 256 fused attention), see runDecompAB")
	decompABPairs = flag.Int("decomp.abpairs", 10, "with -decomp.ab: the number of pairs (the registered cells use ten; fewer is a smoke run)")
	decompOff     = flag.String("decomp.off", "", "comma list of exact levers to switch off for an A/B in one binary: fold (query-head-folded split-KV attention), depth (the folded kernels below attn_batched's bound), route (the batched MoE router), dma (the expert copies queued under the launches)")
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
		if *decompSlots > 0 {
			flags = append(flags, "-moe-cache-slots", strconv.Itoa(*decompSlots))
		}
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
		testgate.SetForTest(t, &prefillSplitKVForceForTest, true)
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
		app := *decompAppend
		if !*decompNoCold || app <= 0 || n <= app {
			runDecompCell(t, rf, fmt.Sprintf("cold N=%d", n), embs[:n], nil, 0, runs)
		}
		if app > 0 && n > app {
			prefix := n - app
			label := fmt.Sprintf("app %d@%d", app, prefix)
			if *decompAB != "" {
				runDecompAB(t, rf, *decompAB, label, embs[prefix:n], embs[:prefix], prefix)
			} else if *decompRounds > 0 {
				runDecompRounds(t, rf, label, embs[prefix:n], embs[:prefix], prefix, *decompRounds)
			} else {
				runDecompCell(t, rf, label, embs[prefix:n], embs[:prefix], prefix, runs)
			}
		}
	}
}

// runDecompRounds times one append cell in interleaved rounds, each on a freshly prefilled prefix: an unprofiled pass (U),
// a category-only profiled pass (C: stream syncs at category boundaries and none inside the MoE FFN, so the expert DMA
// overlaps the expert launches as in U and moeFFN counts it once), and, in odd rounds, the fully lapped profiled pass (F:
// MoE sub-parts, with every expert miss serialized). It prints one [round] line per pass, with the 1-minute load average
// and MemAvailable read before the pass's prefix prefill and the FNV-64a of its last-row logits, which must agree across
// every pass. A pass started above load 8.0 or under 2 GiB available is void: it is printed as such and re-run in place, up
// to three times. One untimed pass and one traced pass come first.
func runDecompRounds(t *testing.T, rf *cudaResident, label string, rows, prefix [][]float32, startPos, rounds int) {
	t.Helper()
	ctx := context.Background()
	hostState := func() (load, availGiB float64) {
		if b, e := os.ReadFile("/proc/loadavg"); e == nil {
			fmt.Sscanf(string(b), "%f", &load)
		}
		if b, e := os.ReadFile("/proc/meminfo"); e == nil {
			for line := range strings.SplitSeq(string(b), "\n") {
				if strings.HasPrefix(line, "MemAvailable:") {
					availGiB = parseDecompKiB(line) / (1 << 20)
				}
			}
		}
		return load, availGiB
	}
	hash := func(logits []float32) uint64 {
		h := fnv.New64a()
		var b [4]byte
		for _, v := range logits {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			h.Write(b[:])
		}
		return h.Sum64()
	}
	pass := func(prof *prefillProf) (time.Duration, uint64, float64, float64) {
		load, avail := hostState()
		rf.Reset()
		if len(prefix) > 0 {
			if _, e := rf.PrefillLast(ctx, prefix, 0); e != nil {
				t.Fatalf("%s prefix (%d): %v", label, len(prefix), e)
			}
		}
		rf.prof = prof
		t0 := time.Now()
		logits, e := rf.PrefillLast(ctx, rows, startPos)
		d := time.Since(t0)
		rf.prof = nil
		if e != nil {
			t.Fatalf("%s: %v", label, e)
		}
		return d, hash(logits), load, avail
	}
	_, want, _, _ := pass(nil)
	var tc decompTraceCounts
	t.Run(strings.ReplaceAll(label, " ", "_")+"_trace", func(t *testing.T) {
		rf.Reset()
		if len(prefix) > 0 {
			if _, e := rf.PrefillLast(ctx, prefix, 0); e != nil {
				t.Fatalf("%s prefix: %v", label, e)
			}
		}
		tc = traceDecompPass(t, rf, rows, startPos)
	})
	t.Logf("%s ops: launches=%d (fastAttn=%d exactAttn=%d splitAttnGroups=%d folded=%d) asyncUp=%d(%.2fMiB) moeHits=%d moeMisses=%d peakLive=%.2fMiB logits=%016x",
		label, tc.launches, tc.fastAttn, tc.exactAttn, tc.splitAttn, tc.foldAttn, tc.asyncUploads, float64(tc.asyncUploadB)/(1<<20),
		tc.moeHits, tc.moeMisses, float64(tc.peakLiveB)/(1<<20), tc.logitsHash)
	sec := func(d time.Duration) float64 { return d.Seconds() }
	for i := 1; i <= rounds; i++ {
		kinds := []string{"U", "C"}
		if i%2 == 1 {
			kinds = append(kinds, "F")
		}
		for _, k := range kinds {
			var p *prefillProf
			switch k {
			case "C":
				p = &prefillProf{noParts: true}
			case "F":
				p = &prefillProf{}
			}
			d, h, load, avail := pass(p)
			for try := 0; (load > 8.0 || avail < 2) && try < 3; try++ {
				fmt.Fprintf(os.Stderr, "[round] %s round=%d kind=%s load=%.2f availGiB=%.1f wall=%.3f VOID (re-run in place)\n", label, i, k, load, avail, sec(d))
				if p != nil {
					*p = prefillProf{noParts: p.noParts}
				}
				d, h, load, avail = pass(p)
			}
			if h != want {
				t.Fatalf("%s round %d %s: logits %016x, want %016x", label, i, k, h, want)
			}
			line := fmt.Sprintf("[round] %s round=%d kind=%s load=%.2f availGiB=%.1f wall=%.3f", label, i, k, load, avail, sec(d))
			if p != nil {
				line += fmt.Sprintf(" gemv=%.3f attn=%.3f rec=%.3f glue=%.3f moe=%.3f catSum=%.3f",
					sec(p.gemv), sec(p.attn), sec(p.rec), sec(p.glue), sec(p.moe), sec(p.gemv+p.attn+p.rec+p.glue+p.moe))
			}
			if k == "F" {
				mp := p.moePart
				line += fmt.Sprintf(" route=%.3f admit=%.3f expert=%.3f fold=%.3f shared=%.3f",
					sec(mp[moeRoutePart]), sec(mp[moeAdmitPart]), sec(mp[moeExpertPart]), sec(mp[moeFoldPart]), sec(mp[moeSharedPart]))
			}
			if load > 8.0 || avail < 2 {
				line += " VOID"
			}
			fmt.Fprintln(os.Stderr, line)
		}
	}
	hwm, swap := readDecompProcMemMiB()
	t.Logf("%s rounds done: logits %016x in every pass; VmHWM=%.1fMiB VmSwap=%.1fMiB", label, want, hwm, swap)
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
	case "dma":
		rf.prefillDMAOff = off
	case "g4pf5b":
		rf.moeRowsOff = off
		rf.routeRowsOff = off
		rf.prefillDMAOff = off
		rf.g4BatchOff = off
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

// runDecompAB times one append cell with a non-exact lever off (A, the served path) and on (B) in ten pairs, A B then B A
// alternately, after one untimed pass of each arm and one traced pass of each. Every pass prefills the prefix from Reset with
// the lever off, so both arms enter the append with the same KV, recurrent state and expert cache, and only the append is
// timed. Each arm's logits must hash alike in every pass. A pass started above load 8.0 or under 2 GiB MemAvailable is void,
// printed and re-run in place up to three times. The lever's arm must launch the fused attention and, on a recurrent model,
// no tensor-core GEMM; the served arm must launch neither.
func runDecompAB(t *testing.T, rf *cudaResident, lever, label string, rows, prefix [][]float32, startPos int) {
	t.Helper()
	if lever != "hd256" {
		t.Fatalf("unknown -decomp.ab lever %q", lever)
	}
	ctx := context.Background()
	setArm := func(on bool) { rf.fastAttn256 = on }
	defer setArm(false)
	hostState := func() (load, availGiB float64) {
		if b, e := os.ReadFile("/proc/loadavg"); e == nil {
			fmt.Sscanf(string(b), "%f", &load)
		}
		if b, e := os.ReadFile("/proc/meminfo"); e == nil {
			for line := range strings.SplitSeq(string(b), "\n") {
				if strings.HasPrefix(line, "MemAvailable:") {
					availGiB = parseDecompKiB(line) / (1 << 20)
				}
			}
		}
		return load, availGiB
	}
	prefill := func() {
		setArm(false)
		rf.Reset()
		if _, e := rf.PrefillLast(ctx, prefix, 0); e != nil {
			t.Fatalf("%s prefix (%d): %v", label, len(prefix), e)
		}
	}
	pass := func(on bool) (time.Duration, []float32, float64, float64) {
		load, avail := hostState()
		prefill()
		setArm(on)
		t0 := time.Now()
		logits, e := rf.PrefillLast(ctx, rows, startPos)
		d := time.Since(t0)
		setArm(false)
		if e != nil {
			t.Fatalf("%s on=%v: %v", label, on, e)
		}
		return d, slices.Clone(logits), load, avail
	}
	hash := func(logits []float32) uint64 {
		h := fnv.New64a()
		var b [4]byte
		for _, v := range logits {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			h.Write(b[:])
		}
		return h.Sum64()
	}
	_, la, _, _ := pass(false)
	_, lb, _, _ := pass(true)
	want := [2]uint64{hash(la), hash(lb)}
	fmt.Fprintf(os.Stderr, "[ab] %s %s: B against A on this cell's last row (reported, not graded here): cosine %.6f, argmax equal %v\n",
		label, lever, kv0Cosine(lb, la), kv0Argmax(lb) == kv0Argmax(la))
	var peak [2]int64
	for i, on := range []bool{false, true} {
		t.Run(fmt.Sprintf("%s_trace_on=%v", strings.ReplaceAll(label, " ", "_"), on), func(t *testing.T) {
			prefill()
			setArm(on)
			defer setArm(false)
			tc := traceDecompPass(t, rf, rows, startPos)
			peak[i] = tc.peakLiveB
			t.Logf("%s on=%v ops: launches=%d fastAttn=%d exactAttn=%d splitAttnGroups=%d folded=%d fastGemm=%d moeHits=%d moeMisses=%d peakLive=%.2fMiB logits=%016x",
				label, on, tc.launches, tc.fastAttn, tc.exactAttn, tc.splitAttn, tc.foldAttn, tc.fastGemm, tc.moeHits, tc.moeMisses, float64(tc.peakLiveB)/(1<<20), tc.logitsHash)
			switch {
			case on && tc.fastAttn == 0:
				t.Fatalf("%s: the lever's arm launched no fused attention: it does not time the path it names", label)
			case !on && tc.fastAttn != 0:
				t.Fatalf("%s: the served arm launched %d fused attentions", label, tc.fastAttn)
			case rf.recurrent() && tc.fastGemm != 0:
				t.Fatalf("%s on=%v: %d tensor-core GEMMs on a recurrent model", label, on, tc.fastGemm)
			}
		})
	}
	pairs := max(1, *decompABPairs)
	faster, ratios := 0, make([]float64, 0, pairs)
	for i := range pairs {
		var w [2]time.Duration
		order := []bool{false, true}
		if i%2 == 1 {
			order = []bool{true, false}
		}
		for _, on := range order {
			k := 0
			if on {
				k = 1
			}
			d, lg, load, avail := pass(on)
			for try := 0; (load > 8.0 || avail < 2) && try < 3; try++ {
				fmt.Fprintf(os.Stderr, "[ab] %s pair %d on=%v load=%.2f availGiB=%.1f wall=%.3f VOID (re-run in place)\n", label, i+1, on, load, avail, d.Seconds())
				d, lg, load, avail = pass(on)
			}
			if h := hash(lg); h != want[k] {
				t.Fatalf("%s pair %d on=%v: logits %016x, want %016x", label, i+1, on, h, want[k])
			}
			void := ""
			if load > 8.0 || avail < 2 {
				void = " VOID"
			}
			w[k] = d
			fmt.Fprintf(os.Stderr, "[ab] %s pair %d on=%v load=%.2f availGiB=%.1f wall=%.3f%s\n", label, i+1, on, load, avail, d.Seconds(), void)
		}
		if w[1] < w[0] {
			faster++
		}
		ratios = append(ratios, w[0].Seconds()/w[1].Seconds())
		t.Logf("pair %2d: A %.3f s B %.3f s A/B %.3f", i+1, w[0].Seconds(), w[1].Seconds(), w[0].Seconds()/w[1].Seconds())
	}
	slices.Sort(ratios)
	t.Logf("ab %s, %s: B faster in %d of %d, median A/B %.3f (min %.3f max %.3f); logits A %016x B %016x in every pass; peak live scratch A %.2f MiB B %.2f MiB",
		lever, label, faster, pairs, (ratios[(pairs-1)/2]+ratios[pairs/2])/2, ratios[0], ratios[pairs-1], want[0], want[1],
		float64(peak[0])/(1<<20), float64(peak[1])/(1<<20))
}

// pt14Depths are the fidelity cells' prompt lengths: each prompt is prefilled in pieces ending at these, so each piece after
// the first continues the arm's own KV and recurrent state.
var pt14Depths = []int{2048, 8192, 16384, 24576}

// TestPT14_hd256Fidelity reads the opt-in hd 256 fused attention's fidelity on Qwen3.6-35B-A3B against the served path
// (docs/measurements/pt14-hd256-2026-12-14/README.md): two real-text prompts, the last row's logits at each of pt14Depths,
// cosine and argmax per cell by G46's bar, and 16 greedy decode tokens after the last piece, reported. The served arm must
// launch no fused attention, the lever's arm must launch it and, the model being recurrent, no tensor-core GEMM.
func TestPT14_hd256Fidelity(t *testing.T) {
	testgate.RequireHeavy(t)
	if os.Getenv("PT14_REAL") == "" {
		t.Skip("set PT14_REAL=1")
	}
	path, gguf := modelPath("qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw"), modelPath("qwen3.6-35b-a3b-q4_k_m.gguf")
	requireDeviceAndFile(t, path)
	requireDeviceAndFile(t, gguf)
	nMax := pt14Depths[len(pt14Depths)-1]
	mc, err := loadLikeServe(t, path, "-moe-cache-experts", "-ctx", "32768")
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	rf := mustResident(t, mc)
	if !rf.recurrent() || !rf.fastAttn || rf.bAttnFused256 == (Pipeline{}) || rf.kvI8 {
		t.Fatalf("recurrent=%v fastAttn=%v hd256 loaded=%v kvI8=%v: the test reads the hd 256 fused attention on the served recurrent model",
			rf.recurrent(), rf.fastAttn, rf.bAttnFused256 != (Pipeline{}), rf.kvI8)
	}
	_, _, _, _, _, _, vocab := mc.Dims()
	tokens := kv0TextTokens(t, gguf)(vocab)
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Minute)
	defer cancel()
	start := time.Now()
	const decodeN = 16
	read := func(seed int, on bool, embs [][]float32) (logits [][]float32, toks []int, fa, fg int) {
		rf.fastAttn256 = on
		defer func() { rf.fastAttn256 = false }()
		rf.Reset()
		fa0, fg0, prev := rf.fastAttnLaunches, rf.fastGemmLaunches, 0
		for _, d := range pt14Depths {
			t0 := time.Now()
			out, e := rf.PrefillLast(ctx, embs[prev:d], prev)
			if e != nil {
				t.Fatalf("seed %d on=%v rows [%d, %d): %v", seed, on, prev, d, e)
			}
			logits = append(logits, slices.Clone(out))
			fmt.Fprintf(os.Stderr, "[pt14] seed %d on=%-5v rows [%5d, %5d): %.2f s (%.2f ms/token); run %.0f s\n",
				seed, on, prev, d, time.Since(t0).Seconds(), 1000*time.Since(t0).Seconds()/float64(d-prev), time.Since(start).Seconds())
			prev = d
		}
		fa, fg = rf.fastAttnLaunches-fa0, rf.fastGemmLaunches-fg0
		tok := kv0Argmax(logits[len(logits)-1])
		for k := range decodeN {
			toks = append(toks, tok)
			out, e := rf.Forward(mc.EmbedResidentForTest(tok), nMax+k)
			if e != nil {
				t.Fatalf("seed %d on=%v decode %d: %v", seed, on, k, e)
			}
			tok = kv0Argmax(out)
		}
		return logits, toks, fa, fg
	}
	pass, ambiguous := true, false
	for _, seed := range []int{4242, 9001} {
		ids := tokens(nMax, seed)
		embs := make([][]float32, len(ids))
		for i, id := range ids {
			embs[i] = slices.Clone(mc.EmbedResidentForTest(id))
		}
		want, wantToks, fa0, _ := read(seed, false, embs)
		if fa0 != 0 {
			t.Fatalf("seed %d: the served arm launched %d fused attentions: it is not the reference", seed, fa0)
		}
		got, gotToks, fa, fg := read(seed, true, embs)
		if fa == 0 || fg != 0 {
			t.Fatalf("seed %d: the lever's arm launched %d fused attentions and %d tensor-core GEMMs; it must launch the first and none of the second", seed, fa, fg)
		}
		for i, d := range pt14Depths {
			cos, same := kv0Cosine(got[i], want[i]), kv0Argmax(got[i]) == kv0Argmax(want[i])
			ld, worst := kv0LogitsDiff(want[i], got[i])
			verdict := "PASS"
			switch {
			case cos < 0.99 || !same:
				verdict, pass = "FAIL", false
			case cos < 0.992:
				verdict, ambiguous = "AMBIGUOUS", true
			}
			fmt.Fprintf(os.Stderr, "[pt14] seed %d depth %5d: %d fused launches in the arm; logits differing %d of %d (worst %.3g); cosine %.6f, argmax equal %v: %s\n",
				seed, d, fa, ld, len(got[i]), worst, cos, same, verdict)
		}
		agree := 0
		for agree < decodeN && gotToks[agree] == wantToks[agree] {
			agree++
		}
		fmt.Fprintf(os.Stderr, "[pt14] seed %d decode after %d: the first %d of %d greedy tokens agree (reported, not graded)\n", seed, nMax, agree, decodeN)
	}
	switch {
	case !pass:
		t.Logf("PT14 hd256 fidelity: FAIL (a cell under cosine 0.99 or with a different argmax)")
	case ambiguous:
		t.Logf("PT14 hd256 fidelity: AMBIGUOUS (no cell under 0.99, at least one under 0.992)")
	default:
		t.Logf("PT14 hd256 fidelity: PASS (every cell at cosine 0.992 or better with equal argmax)")
	}
}

// TestPT14_hd256LayerDiff differences attn_fused_hd256 against the exact attention per layer on the inputs the fused pass
// itself produced (PT14_REAL=1): after each fused launch it runs attn_batched (the exact path's bits) on the same query and
// KV cache and compares the two contexts per (row, head), per half of the head, and per 64-row query tile. Same inputs, so
// any difference is the kernel's and nothing upstream amplifies it. Prompt 4242 at 2,048 tokens, the record's worst cell.
func TestPT14_hd256LayerDiff(t *testing.T) {
	testgate.RequireHeavy(t)
	if os.Getenv("PT14_REAL") == "" {
		t.Skip("set PT14_REAL=1")
	}
	path, gguf := modelPath("qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw"), modelPath("qwen3.6-35b-a3b-q4_k_m.gguf")
	requireDeviceAndFile(t, path)
	requireDeviceAndFile(t, gguf)
	n := 2048
	if v, err := strconv.Atoi(os.Getenv("PT14_DIFF_N")); err == nil && v > 0 {
		n = v
	}
	mc, err := loadLikeServe(t, path, "-moe-cache-experts", "-ctx", "32768")
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	rf := mustResident(t, mc)
	_, _, _, _, _, _, vocab := mc.Dims()
	ids := kv0TextTokens(t, gguf)(vocab)(n, 4242)
	embs := make([][]float32, len(ids))
	for i, id := range ids {
		embs[i] = slices.Clone(mc.EmbedResidentForTest(id))
	}
	type halfStat struct{ maxRel, worstCos float64 }
	calls := 0
	worstAll := 1.0
	testgate.SetForTest(t, &attnFused256DiffForTest, func(r *cudaResident, l, startPos, M int, qB, ctxB Buffer) error {
		calls++
		Ly := &r.layers[l]
		nH, hd := r.nH, Ly.hd
		qDim := nH * hd
		exB := r.tf(M * qDim)
		defer r.dev.ReleaseBuf(exB)
		if e := pt14LaunchExact(r, l, startPos, M, qB, exB); e != nil {
			return e
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		ex, fu, q := make([]float32, M*qDim), make([]float32, M*qDim), make([]float32, M*qDim)
		if e := gpu.Download(exB, ex); e != nil {
			return e
		}
		if e := gpu.Download(ctxB, fu); e != nil {
			return e
		}
		if e := gpu.Download(qB, q); e != nil {
			return e
		}
		var qmax float64
		for _, v := range q {
			qmax = math.Max(qmax, math.Abs(float64(v)))
		}
		var halves [2]halfStat
		halves[0].worstCos, halves[1].worstCos = 1, 1
		worstCos, worstAt, below := 1.0, "", 0
		tileWorst := make([]float64, (M+63)/64)
		for i := range tileWorst {
			tileWorst[i] = 1
		}
		for m := range M {
			for h := range nH {
				off := m*qDim + h*hd
				var dot, na, nb float64
				var hs [2][3]float64 // per half: dot, |a|^2, |b|^2
				var amax, dmax [2]float64
				for d := range hd {
					a, b := float64(ex[off+d]), float64(fu[off+d])
					k := d * 2 / hd
					dot += a * b
					na += a * a
					nb += b * b
					hs[k][0] += a * b
					hs[k][1] += a * a
					hs[k][2] += b * b
					amax[k] = math.Max(amax[k], math.Abs(a))
					dmax[k] = math.Max(dmax[k], math.Abs(a-b))
				}
				if na == 0 || nb == 0 {
					continue
				}
				c := dot / math.Sqrt(na*nb)
				if c < worstCos {
					worstCos, worstAt = c, fmt.Sprintf("m=%d h=%d", startPos+m, h)
				}
				if c < 0.9999 {
					below++
				}
				tileWorst[m/64] = math.Min(tileWorst[m/64], c)
				for k := range 2 {
					if hs[k][1] > 0 && hs[k][2] > 0 {
						halves[k].worstCos = math.Min(halves[k].worstCos, hs[k][0]/math.Sqrt(hs[k][1]*hs[k][2]))
					}
					if amax[k] > 0 {
						halves[k].maxRel = math.Max(halves[k].maxRel, dmax[k]/amax[k])
					}
				}
			}
		}
		worstAll = math.Min(worstAll, worstCos)
		wt, wtc := 0, 1.0
		for i, c := range tileWorst {
			if c < wtc {
				wt, wtc = i, c
			}
		}
		fmt.Fprintf(os.Stderr, "[diff] layer %2d pass@%5d M=%d |q|max=%.1f: worst cosine %.6f (%s), rows*heads under 0.9999: %d of %d; half0 worst cos %.6f maxrel %.2e; half1 worst cos %.6f maxrel %.2e; worst tile %d (%.6f)\n",
			l, startPos, M, qmax, worstCos, worstAt, below, M*nH, halves[0].worstCos, halves[0].maxRel, halves[1].worstCos, halves[1].maxRel, wt, wtc)
		return nil
	})
	rf.fastAttn256 = true
	defer func() { rf.fastAttn256 = false }()
	rf.Reset()
	if _, err := rf.PrefillLast(context.Background(), embs, 0); err != nil {
		t.Fatalf("prefill: %v", err)
	}
	if calls == 0 {
		t.Fatal("no hd 256 fused launch: the diff ran nothing")
	}
	t.Logf("PT14 layer diff: %d fused launches compared; worst per-(row, head) cosine against attn_batched on the same inputs %.6f", calls, worstAll)
}

// pt14LaunchExact runs attn_batched, the exact attention, on layer l's query buffer and KV cache into out.
func pt14LaunchExact(r *cudaResident, l, startPos, M int, qB, out Buffer) error {
	Ly := &r.layers[l]
	args := []gpu.KernelArg{Arg(qB), Arg(r.kvK(l)), Arg(r.kvV(l)), Arg(r.kvT(l)), gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)),
		gpu.ArgValue(int32(Ly.hd)), gpu.ArgValue(int32(startPos)), gpu.ArgValue(r.attnScale), gpu.ArgValue(Ly.window), gpu.ArgValue(int32(M)),
		Arg(out), r.sinkArg(l)}
	return r.launch(r.bAttn, LaunchConfig{GridX: uint32(r.nH), GridY: uint32(M), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1,
		SharedMemBytes: uint32((startPos + M + 128) * 4)}, r.kvScaled(l, r.withCap(args...)...)...)
}

// TestPT14_sensitivity reads how far the 35B's last-row logits move under a known perturbation of attention alone
// (PT14_REAL=1), beside the two fused kernels, at 2,048 tokens where the served exact path is attn_batched bit for bit. Each
// perturbed arm overwrites every hd 256 fused launch's output: with attn_batched's output times (1 + eps*g), g a fixed-seed
// standard normal per element, or keeps attn_fused_hd256's. All are compared with the served exact arm.
func TestPT14_sensitivity(t *testing.T) {
	testgate.RequireHeavy(t)
	if os.Getenv("PT14_REAL") == "" {
		t.Skip("set PT14_REAL=1")
	}
	path, gguf := modelPath("qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw"), modelPath("qwen3.6-35b-a3b-q4_k_m.gguf")
	requireDeviceAndFile(t, path)
	requireDeviceAndFile(t, gguf)
	mc, err := loadLikeServe(t, path, "-moe-cache-experts", "-ctx", "32768")
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	rf := mustResident(t, mc)
	_, _, _, _, _, _, vocab := mc.Dims()
	tokens := kv0TextTokens(t, gguf)(vocab)
	const n = 2048
	for _, seed := range []int{4242, 9001} {
		ids := tokens(n, seed)
		embs := make([][]float32, len(ids))
		for i, id := range ids {
			embs[i] = slices.Clone(mc.EmbedResidentForTest(id))
		}
		run := func(fused bool, hook func(r *cudaResident, l, startPos, M int, q, ctx Buffer) error) []float32 {
			attnFused256DiffForTest = hook
			rf.fastAttn256 = fused
			defer func() { attnFused256DiffForTest, rf.fastAttn256 = nil, false }()
			rf.Reset()
			fa0 := rf.fastAttnLaunches
			out, e := rf.PrefillLast(context.Background(), embs, 0)
			if e != nil {
				t.Fatalf("prefill: %v", e)
			}
			if fused && rf.fastAttnLaunches == fa0 {
				t.Fatal("no fused launch: the arm perturbed nothing")
			}
			return slices.Clone(out)
		}
		served := run(false, nil)
		rep := func(name string, got []float32) {
			ld, worst := kv0LogitsDiff(served, got)
			fmt.Fprintf(os.Stderr, "[sens] seed %d n %d %-32s cosine %.6f argmax equal %v; %d logits differ, worst |d| %.4f\n",
				seed, n, name, kv0Cosine(got, served), kv0Argmax(got) == kv0Argmax(served), ld, worst)
		}
		rep("served repeat", run(false, nil))
		rep("exact swap (eps 0)", run(true, func(r *cudaResident, l, startPos, M int, q, ctx Buffer) error {
			return pt14LaunchExact(r, l, startPos, M, q, ctx)
		}))
		for _, eps := range []float64{1e-7, 1e-6, 1e-5} {
			rng := rand.New(rand.NewPCG(uint64(seed), 7))
			rep(fmt.Sprintf("exact x (1 + %.0e g)", eps), run(true, func(r *cudaResident, l, startPos, M int, q, ctx Buffer) error {
				if e := pt14LaunchExact(r, l, startPos, M, q, ctx); e != nil {
					return e
				}
				if e := r.stream.Sync(); e != nil {
					return e
				}
				v := make([]float32, M*r.nH*r.layers[l].hd)
				if e := gpu.Download(ctx, v); e != nil {
					return e
				}
				for i := range v {
					v[i] *= float32(1 + eps*rng.NormFloat64())
				}
				return gpu.Upload(ctx, v)
			}))
		}
		rep("attn_fused_hd256", run(true, nil))
	}
}

// TestPT14_refProbe prices a CPU reference for a PT14 fidelity gate (PT14_REF=<safetensors dir>): the checkpoint loaded
// weight-only int8 with f32 activations and the exact attention (GOINFER_CPU_FAST_ATTENTION=0 in the environment), then one
// batched prefill of each length in PT14_REF_N (default 512,2048), timed, with the process's peak resident memory.
func TestPT14_refProbe(t *testing.T) {
	testgate.RequireHeavy(t)
	dir := os.Getenv("PT14_REF")
	if dir == "" {
		t.Skip("set PT14_REF")
	}
	gguf := modelPath("qwen3.6-35b-a3b-q4_k_m.gguf")
	t0 := time.Now()
	m, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int8", DirectLoad: true})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	fmt.Fprintf(os.Stderr, "[ref] load %.1f s; %s\n", time.Since(t0).Seconds(), pt14VmHWM())
	_, _, _, _, _, _, vocab := m.Dims()
	tokens := kv0TextTokens(t, gguf)(vocab)
	ns := []int{512, 2048}
	if v := os.Getenv("PT14_REF_N"); v != "" {
		ns = ns[:0]
		for _, f := range strings.Split(v, ",") {
			n, err := strconv.Atoi(f)
			if err != nil {
				t.Fatalf("PT14_REF_N: %v", err)
			}
			ns = append(ns, n)
		}
	}
	for _, n := range ns {
		ids := tokens(n, 4242)
		t1 := time.Now()
		out, err := m.PrefillLogitsForTest(context.Background(), ids, m.NewCache(n+64))
		if err != nil {
			t.Fatalf("prefill %d: %v", n, err)
		}
		s := time.Since(t1).Seconds()
		fmt.Fprintf(os.Stderr, "[ref] prefill %5d tokens: %.1f s (%.1f tokens/s), argmax %d; %s\n", n, s, float64(n)/s, kv0Argmax(out), pt14VmHWM())
	}
}

func pt14VmHWM() string {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return err.Error()
	}
	var parts []string
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, "VmHWM:") || strings.HasPrefix(l, "VmRSS:") || strings.HasPrefix(l, "VmSwap:") {
			parts = append(parts, strings.Join(strings.Fields(l), " "))
		}
	}
	return strings.Join(parts, ", ")
}

// pt14Corpora returns two token streams, the repository's non-test Go source and its docs' Markdown, each its files in path
// order, encoded until it holds at least need tokens.
func pt14Corpora(t *testing.T, ggufPath string, need int) [2][]int {
	tk, err := tokenizer.LoadGGUF(ggufPath)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	var out [2][]int
	for ci, pick := range []func(string) bool{
		func(p string) bool {
			return strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") && !strings.Contains(p, "testdata/")
		},
		func(p string) bool { return strings.HasPrefix(p, "docs/") && strings.HasSuffix(p, ".md") },
	} {
		var files []string
		if err := filepath.WalkDir("../..", func(p string, d os.DirEntry, err error) error {
			rel := "/" + strings.TrimPrefix(p, "../../")
			if err == nil && !d.IsDir() && pick(rel[1:]) && !strings.Contains(rel, "/.") {
				files = append(files, p)
			}
			return err
		}); err != nil {
			t.Fatal(err)
		}
		slices.Sort(files)
		var sb strings.Builder
		for _, f := range files {
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			sb.Write(b)
			if sb.Len() >= 200_000 {
				ids, err := tk.Encode(sb.String(), false)
				if err != nil {
					t.Fatalf("encode: %v", err)
				}
				out[ci] = append(out[ci], ids...)
				sb.Reset()
				if len(out[ci]) >= need {
					break
				}
			}
		}
		if len(out[ci]) < need {
			t.Fatalf("corpus %d holds %d tokens, need %d", ci, len(out[ci]), need)
		}
	}
	return out
}

// TestPT14_gate is the PT14 fidelity gate (docs/measurements/pt14f-hd256-gate-2026-12-14/README.md registers it): the served
// prefill (the exact arm) against GOINFER_CUDA_FAST_PREFILL=hd256's attn_fused_hd256 (the candidate) on Qwen3.6-35B-A3B,
// both scored against the text's own next tokens. Each prompt is a disjoint window of the repository's Go source or docs:
// K tokens prefilled, then the next PT14_POS tokens teacher-forced by decode from the arm's own state, each position
// recording whether the arm's argmax is the true token and the true token's negative log-likelihood (fidelity.Position's
// KL against a one-hot reference). PT14_GATE=pilot|gate, PT14_GATE_OUT=<dir>, PT14_GATE_N prompts a cell, PT14_GATE_K the
// cells' K. Pilot windows come from each corpus's end and gate windows from its start, so the two sets share no text.
func TestPT14_gate(t *testing.T) {
	testgate.RequireHeavy(t)
	mode, outDir := os.Getenv("PT14_GATE"), os.Getenv("PT14_GATE_OUT")
	if mode == "" {
		t.Skip("set PT14_GATE=pilot|gate and PT14_GATE_OUT")
	}
	if (mode != "pilot" && mode != "gate") || outDir == "" {
		t.Fatalf("PT14_GATE=%q PT14_GATE_OUT=%q", mode, outDir)
	}
	envInt := func(k string, def int) int {
		if v, err := strconv.Atoi(os.Getenv(k)); err == nil && v > 0 {
			return v
		}
		return def
	}
	n, nPos := envInt("PT14_GATE_N", 2), envInt("PT14_POS", 32)
	ks := []int{8192, 24576}
	if v := os.Getenv("PT14_GATE_K"); v != "" {
		ks = ks[:0]
		for _, f := range strings.Split(v, ",") {
			k, err := strconv.Atoi(f)
			if err != nil {
				t.Fatal(err)
			}
			ks = append(ks, k)
		}
	}
	path, gguf := modelPath("qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw"), modelPath("qwen3.6-35b-a3b-q4_k_m.gguf")
	requireDeviceAndFile(t, path)
	requireDeviceAndFile(t, gguf)
	need := 0
	for _, k := range ks {
		need += (n + 1) / 2 * (k + nPos)
	}
	corp := pt14Corpora(t, gguf, need)
	// Windows: corpus i%2 for prompt i, consecutive and disjoint within a corpus across both cells.
	var cursor [2]int
	window := func(ci, l int) []int {
		c := corp[ci]
		var w []int
		if mode == "gate" {
			w = c[cursor[ci] : cursor[ci]+l]
		} else {
			w = c[len(c)-cursor[ci]-l : len(c)-cursor[ci]]
		}
		cursor[ci] += l
		return w
	}
	type promptW struct {
		id  string
		ids []int
	}
	cellsW := make([][]promptW, len(ks))
	var all [][]int
	for i, k := range ks {
		for p := range n {
			ci := p % 2
			w := window(ci, k+nPos)
			cellsW[i] = append(cellsW[i], promptW{fmt.Sprintf("k%d/%s%d", k, [2]string{"go", "md"}[ci], p/2), w})
			all = append(all, w)
		}
	}
	fmt.Fprintf(os.Stderr, "[gate] mode %s, cells %v, %d prompts a cell, %d positions a prompt, prompt-set hash %s\n",
		mode, ks, n, nPos, fidelity.PromptSetHash(all))

	mc, err := loadLikeServe(t, path, "-moe-cache-experts", "-ctx", "32768")
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	rf := mustResident(t, mc)
	if !rf.recurrent() || !rf.fastAttn || rf.bAttnFused256 == (Pipeline{}) || rf.kvI8 {
		t.Fatalf("recurrent=%v fastAttn=%v hd256 loaded=%v kvI8=%v", rf.recurrent(), rf.fastAttn, rf.bAttnFused256 != (Pipeline{}), rf.kvI8)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Hour)
	defer cancel()
	start := time.Now()
	score := func(logits []float32, target int) fidelity.Position {
		mx := math.Inf(-1)
		for _, v := range logits {
			mx = math.Max(mx, float64(v))
		}
		var sum float64
		for _, v := range logits {
			sum += math.Exp(float64(v) - mx)
		}
		return fidelity.Position{Agree: kv0Argmax(logits) == target, KL: mx + math.Log(sum) - float64(logits[target])}
	}
	arm := func(on bool, ids []int, embs [][]float32, k int) ([]fidelity.Position, []int) {
		rf.fastAttn256 = on
		defer func() { rf.fastAttn256 = false }()
		rf.Reset()
		fa0 := rf.fastAttnLaunches
		logits, e := rf.PrefillLast(ctx, embs[:k], 0)
		if e != nil {
			t.Fatalf("prefill: %v", e)
		}
		if fa := rf.fastAttnLaunches - fa0; (fa > 0) != on {
			t.Fatalf("arm on=%v launched %d fused attentions", on, fa)
		}
		var ps []fidelity.Position
		var am []int
		for j := range nPos {
			ps = append(ps, score(logits, ids[k+j]))
			am = append(am, kv0Argmax(logits))
			if j+1 < nPos {
				if logits, e = rf.Forward(embs[k+j], k+j); e != nil {
					t.Fatalf("decode %d: %v", j, e)
				}
				logits = slices.Clone(logits)
			}
		}
		return ps, am
	}
	var cells []fidelity.Cell
	done, total := 0, len(ks)*n
	for i, k := range ks {
		cell := fidelity.Cell{Name: fmt.Sprintf("k%d", k)}
		for p, pw := range cellsW[i] {
			embs := make([][]float32, len(pw.ids))
			for j, id := range pw.ids {
				embs[j] = slices.Clone(mc.EmbedResidentForTest(id))
			}
			var ex, ca []fidelity.Position
			var amE, amC []int
			if p%2 == 0 {
				ex, amE = arm(false, pw.ids, embs, k)
				ca, amC = arm(true, pw.ids, embs, k)
			} else {
				ca, amC = arm(true, pw.ids, embs, k)
				ex, amE = arm(false, pw.ids, embs, k)
			}
			cell.Prompts = append(cell.Prompts, fidelity.Prompt{ID: pw.id, Candidate: ca, Exact: ex})
			same, agE, agC := 0, 0, 0
			var nllE, nllC float64
			for j := range nPos {
				if amE[j] == amC[j] {
					same++
				}
				agE, agC = agE+int(b2i(ex[j].Agree)), agC+int(b2i(ca[j].Agree))
				nllE, nllC = nllE+ex[j].KL, nllC+ca[j].KL
			}
			done++
			el := time.Since(start)
			fmt.Fprintf(os.Stderr, "[gate] %d/%d %s: agree exact %d candidate %d of %d; mean NLL exact %.4f candidate %.4f; arms' argmax equal %d of %d; %.0f s elapsed, ~%.0f s left\n",
				done, total, pw.id, agE, agC, nPos, nllE/float64(nPos), nllC/float64(nPos), same, nPos, el.Seconds(),
				el.Seconds()/float64(done)*float64(total-done))
		}
		cells = append(cells, cell)
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(outDir, mode+"-positions.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if err := fidelity.WritePositions(f, cells); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	crit := fidelity.Criteria{AgreeMarginPts: 1, KLMargin: 0.02, Alpha: 0.05} // the registration's margins
	v, err := fidelity.NonInferior(cells, crit)
	if err != nil {
		t.Fatalf("grade: %v", err)
	}
	for _, c := range cells {
		s := v.PerCell[c.Name]
		fmt.Fprintf(os.Stderr, "[gate] cell %s: %d prompts, agreement candidate %.2f%% exact %.2f%% (difference %.2f, lower bound %.2f); mean NLL candidate %.5f exact %.5f (ratio %.5f, upper bound %.5f)\n",
			c.Name, s.Prompts, s.AgreeCandPct, s.AgreeExactPct, s.AgreeDiffPts, s.AgreeDiffLCB, s.MeanKLCand, s.MeanKLExact, s.KLRatio, s.KLRatioUCB)
	}
	p := v.Pooled
	fmt.Fprintf(os.Stderr, "[gate] pooled: %d prompts, %d positions, agreement difference %.3f (lower bound %.3f), NLL ratio %.5f (upper bound %.5f), discordant positions %d\n",
		p.Prompts, p.Positions, p.AgreeDiffPts, p.AgreeDiffLCB, p.KLRatio, p.KLRatioUCB, p.DiscordantPositions)
	verdict := "FAIL"
	switch {
	case v.Pass:
		verdict = "PASS"
	case p.AgreeDiffLCB > -2*crit.AgreeMarginPts && p.KLRatioUCB <= 1+2*crit.KLMargin:
		verdict = "AMBIGUOUS"
	}
	if mode == "pilot" {
		fmt.Fprintf(os.Stderr, "[gate] pilot reading (not a verdict): %s %v\n", verdict, v.Reasons)
		return
	}
	fmt.Fprintf(os.Stderr, "[gate] VERDICT %s %v\n", verdict, v.Reasons)
}
