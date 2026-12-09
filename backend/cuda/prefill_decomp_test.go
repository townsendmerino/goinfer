//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"encoding/binary"
	"flag"
	"fmt"
	"hash/crc32"
	"hash/fnv"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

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
	decompStress  = flag.Int("decomp.stress", 0, "race hunt: this many cold prefills of the first depth with the levers as set, each logits hash compared with a waited-upload run's")
	decompSlow    = flag.Int("decomp.slow", 0, "race hunt: extra launches of each expert's gate||up GEMV, so the compute stream lags the copies")
	decompDMAMode = flag.Int("decomp.dmamode", 0, "race hunt: 1 host-side pfUse wait, 2 no stage, 3 stream sync before the run's frees, 4 host-sync each copy, 5 scales through the stage, 6 scales last, 7 both")
	decompRunHash = flag.Bool("decomp.runhash", false, "race hunt: hash every row of the residual after each expert-major run, and on the first run of a cell that differs from the waited-upload run print the rows, their common experts and those experts' admits")
	decompVerify  = flag.Bool("decomp.dmaverify", false, "race hunt: compare every slot a run filled with its source at the run's end")
	decompPeakOK  = flag.Bool("decomp.peakok", false, "with -decomp.pairs: a higher peak live scratch with the lever on is logged, not failed (the owner accepted it; the record cites where)")
	decompSlots   = flag.Int("decomp.slots", 0, "optional -moe-cache-slots passed to loadLikeServe: fewer expert slots leave room for a wider pass")
	decompOff     = flag.String("decomp.off", "", "comma list of exact levers to switch off for an A/B in one binary: fold (query-head-folded split-KV attention), depth (the folded kernels below attn_batched's bound), route (the batched MoE router), dma (the expert copies queued under the launches), tile (the grouped expert GEMV with four weight rows a warp)")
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
	if *decompStress > 0 {
		rows := embs[:depths[0]]
		hash := func(logits []float32) uint64 {
			h := fnv.New64a()
			var b [4]byte
			for _, v := range logits {
				binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
				h.Write(b[:])
			}
			return h.Sum64()
		}
		run := func() (uint64, time.Duration) {
			rf.Reset()
			t0 := time.Now()
			logits, e := rf.PrefillLast(context.Background(), rows, 0)
			if e != nil {
				t.Fatalf("stress: %v", e)
			}
			return hash(logits), time.Since(t0)
		}
		was := rf.prefillDMAOff
		rf.prefillDMAOff = true
		want, _ := run()
		if h, _ := run(); h != want {
			t.Fatalf("stress: two waited-upload runs differ (%016x, %016x)", want, h)
		}
		rf.prefillDMAOff = was
		rf.pfDMAMode = *decompDMAMode
		rf.pfSlow = *decompSlow
		bad := 0
		if *decompVerify {
			rf.pfDMAVerify = func(l, slot int, e uint32, what string, at int) {
				bad++
				fmt.Fprintf(os.Stderr, "[stress] VERIFY layer %d slot %d expert %d: %s at element %d\n", l, slot, e, what, at)
			}
		}
		var ref [][]uint32 // per expert-major run of a cell, the CRC of each residual row after it
		var runNo, cellNo int
		var cellBad bool
		if *decompRunHash {
			tab := crc32.MakeTable(crc32.Castagnoli)
			var buf []float32
			record := true
			rf.pfRunHook = func(l, M int, xB Buffer, hostIdx []uint32, admits []pfAdmit) {
				k := runNo
				runNo++
				if !record && cellBad {
					return
				}
				h := rf.hidden
				if cap(buf) < M*h {
					buf = make([]float32, M*h)
				}
				buf = buf[:M*h]
				if e := gpu.Download(xB, buf); e != nil {
					t.Fatalf("runhash: %v", e)
				}
				crcs := make([]uint32, M)
				for i := range M {
					crcs[i] = crc32.Checksum(unsafe.Slice((*byte)(unsafe.Pointer(&buf[i*h])), 4*h), tab)
				}
				if record {
					ref = append(ref, crcs)
					return
				}
				if k >= len(ref) || len(ref[k]) != M {
					cellBad = true
					fmt.Fprintf(os.Stderr, "[runhash] cell %d run %d layer %d: %d rows, the waited cell had no such run\n", cellNo, k, l, M)
					return
				}
				var bad []int
				for i := range M {
					if crcs[i] != ref[k][i] {
						bad = append(bad, i)
					}
				}
				if len(bad) == 0 {
					return
				}
				cellBad = true
				topK := rf.topK
				common := map[uint32]int{}
				for _, m := range bad {
					for j := range topK {
						common[hostIdx[m*topK+j]]++
					}
				}
				hits, waited, maxPairs := 0, 0, 0
				pos := map[uint32]int{}
				for i, a := range admits {
					pos[a.e] = i
					if a.hit {
						hits++
					}
					if a.waited {
						waited++
					}
					maxPairs = max(maxPairs, a.pairs)
				}
				fmt.Fprintf(os.Stderr, "[runhash] cell %d run %d layer %d M=%d: %d rows differ (first %v); run: %d admits, %d hits, %d copies that waited for a reader, widest expert %d pairs\n",
					cellNo, k, l, M, len(bad), bad[:min(len(bad), 12)], len(admits), hits, waited, maxPairs)
				type cand struct {
					e uint32
					n int
				}
				var cs []cand
				for e, n := range common {
					cs = append(cs, cand{e, n})
				}
				slices.SortFunc(cs, func(a, b cand) int { return b.n - a.n })
				for _, c := range cs[:min(len(cs), 4)] {
					i, ok := pos[c.e]
					if !ok {
						continue
					}
					a := admits[i]
					prev, next := "none", "none"
					for q := i - 1; q >= 0; q-- {
						if admits[q].slot == a.slot {
							prev = fmt.Sprintf("expert %d at admit %d (hit=%v, %d pairs)", admits[q].e, q, admits[q].hit, admits[q].pairs)
							break
						}
					}
					for q := i + 1; q < len(admits); q++ {
						if admits[q].slot == a.slot {
							next = fmt.Sprintf("expert %d at admit %d (waited=%v, %d pairs)", admits[q].e, q, admits[q].waited, admits[q].pairs)
							break
						}
					}
					fmt.Fprintf(os.Stderr, "[runhash]   expert %d is in %d of the %d differing rows and has %d pairs: admit %d of %d, slot %d, hit=%v, waited=%v; the slot's user before: %s; after: %s\n",
						c.e, c.n, len(bad), a.pairs, i, len(admits), a.slot, a.hit, a.waited, prev, next)
				}
			}
			was := rf.prefillDMAOff
			rf.prefillDMAOff = true
			if h, _ := run(); h != want {
				t.Fatalf("runhash: the recording waited-upload run differs (%016x, want %016x)", h, want)
			}
			rf.prefillDMAOff = was
			record = false
			fmt.Fprintf(os.Stderr, "[runhash] recorded %d runs of the waited cell\n", len(ref))
		}
		differ, t0 := 0, time.Now()
		var wall time.Duration
		for i := range *decompStress {
			runNo, cellNo, cellBad = 0, i+1, false
			h, d := run()
			wall += d
			if h != want {
				differ++
				fmt.Fprintf(os.Stderr, "[stress] cell %d DIFFERS: %016x, want %016x\n", i+1, h, want)
			}
			if (i+1)%10 == 0 {
				fmt.Fprintf(os.Stderr, "[stress] %d of %d cells done, %d differ, %d slot mismatches, elapsed %.0f s\n", i+1, *decompStress, differ, bad, time.Since(t0).Seconds())
			}
		}
		t.Logf("stress mode=%d slow=%d off=%q slots=%d N=%d: %d of %d cells differ from the waited-upload logits; %d slot mismatches; mean cell %.3f s",
			*decompDMAMode, *decompSlow, *decompOff, rf.cacheSlots, len(rows), differ, *decompStress, bad, wall.Seconds()/float64(*decompStress))
		return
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
	case "dma":
		rf.prefillDMAOff = off
	case "tile":
		rf.moeTileOff = off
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
