//go:build cuda && goinfer_testhooks

package cuda

import (
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestMoEStreamingDecodeProfile reads the decode-side C′ DMA share (M=1: no rows to bucket by
// expert) using GOINFER_MOE_CACHE_PROF's existing stall/host/dma split, to check whether the
// "genuine H2D/compute overlap" condition "Revisit if"
// has fired. Synthetic embeddings (EmbedResidentForTest), not a real prompt — a DMA-timing profile
// does not need real tokens, only real routing (the model's own trained router still decides which
// experts, from an in-vocab embedding).
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' ./cuda/ -run TestMoEStreamingDecodeProfile -v -timeout 20m
func TestMoEStreamingDecodeProfile(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("GOINFER_HEAVY_TESTS unset — real 26B decode")
	}
	path := os.Getenv("GOINFER_GEMMA4_26B_GIW")
	if path == "" {
		home, _ := os.UserHomeDir()
		path = filepath.Join(home, "models", "gemma4-26b-int4.giw")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no 26B .giw at %s: %v", path, err)
	}
	t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "1")
	t.Setenv("GOINFER_MOE_CACHE_PROF", "1")

	t0 := time.Now()
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	rf := m.ResidentForwardForTest()
	if rf == nil {
		t.Fatal("cuda resident DECLINED the 26B with C′ on")
	}
	r := rf.(*cudaResident)
	if !r.cacheExperts {
		t.Fatal("C′ expert staging is OFF")
	}
	t.Logf("loaded 26B .giw in %s, cacheSlots=%d", time.Since(t0).Round(time.Second), r.cacheSlots)

	_, _, _, _, _, _, vocab := m.Dims()
	const nNew = 48
	var s uint32 = 24601
	next := func() int {
		s = s*1664525 + 1013904223
		return int(s>>8) % (vocab - 1)
	}
	pos := 0
	genStart := time.Now()
	id := next()
	for i := range nNew {
		emb := m.EmbedResidentForTest(id)
		nextID, err := r.ForwardArgmax(emb, pos)
		if err != nil {
			t.Fatalf("step %d: %v", i, err)
		}
		id = nextID
		pos++
	}
	genDur := time.Since(genStart)

	rate := float64(nNew) / genDur.Seconds()
	hits, misses := r.CacheStatsForTest()
	hitRate := 0.0
	if hits+misses > 0 {
		hitRate = float64(hits) / float64(hits+misses)
	}
	t.Logf("generated %d tokens in %s (%.2f tok/s), C′ hit rate %.1f%% (%d hits / %d misses)",
		nNew, genDur.Round(time.Millisecond), rate, hitRate*100, hits, misses)
	if stall, host, dma, calls := r.CacheProfForTest(); calls > 0 {
		tot := stall + host + dma
		perTok := time.Duration(int64(tot) / int64(nNew))
		t.Logf("C′ round trip over %d layer-calls: stall %s (%.1f%%) | host %s (%.1f%%) | dma %s (%.1f%%) "+
			"= %s of %s generation (%.1f%%), %s/token",
			calls, stall.Round(time.Microsecond), 100*float64(stall)/float64(tot),
			host.Round(time.Microsecond), 100*float64(host)/float64(tot),
			dma.Round(time.Microsecond), 100*float64(dma)/float64(tot),
			tot.Round(time.Millisecond), genDur.Round(time.Millisecond), 100*float64(tot)/float64(genDur),
			perTok.Round(time.Microsecond))
		t.Logf("dma-of-total-token time: %.1f%%", 100*float64(dma)/float64(genDur))
	}
	// Per-class split of the same token (sync-bounded, so every class carries its launch latency
	// and the sum is slightly over the unprofiled token). Then the overlap ceilings
	// (docs/measurements/moe-streaming-decode-overlap-ceiling-2026-09-22.md):
	//   C1 = min(dense, dma)          — only the dense branch runs under the miss DMA
	//   C2 = min(dense+segC, dma)     — plus the hit-expert prefix of segC, rank order kept
	//   S  = clear + stall            — host syncs a stream-ordered design removes outright
	// Kill without building if C2+S < 5% of the token; otherwise the build's own bar applies.
	attn, dense, router, clear, rt, segC, head := r.DecodeClassProfForTest()
	if sum := attn + dense + router + clear + rt + segC + head; sum > 0 {
		per := func(d time.Duration) string {
			return fmt.Sprintf("%s/tok (%.1f%%)", (d / nNew).Round(time.Microsecond), 100*float64(d)/float64(sum))
		}
		t.Logf("decode classes over %d tokens (sum %s/tok vs %s/tok wall):", nNew, (sum / nNew).Round(time.Microsecond), (genDur / nNew).Round(time.Microsecond))
		t.Logf("  attn   %s", per(attn))
		t.Logf("  dense  %s", per(dense))
		t.Logf("  router %s", per(router))
		t.Logf("  clear  %s", per(clear))
		t.Logf("  rt     %s  (loadRoutedExperts: stall+host+dma)", per(rt))
		t.Logf("  segC   %s", per(segC))
		t.Logf("  head   %s", per(head))
		stall, _, dma, _ := r.CacheProfForTest()
		minD := func(a, b time.Duration) time.Duration {
			if a < b {
				return a
			}
			return b
		}
		c1, c2, s := minD(dense, dma), minD(dense+segC, dma), clear+stall
		t.Logf("overlap ceilings: C1(dense only) %s/tok = %.1f%% | C2(dense+segC prefix) %s/tok = %.1f%% | S(removable syncs) %s/tok = %.1f%% | C2+S = %.1f%%",
			(c1 / nNew).Round(time.Microsecond), 100*float64(c1)/float64(sum),
			(c2 / nNew).Round(time.Microsecond), 100*float64(c2)/float64(sum),
			(s / nNew).Round(time.Microsecond), 100*float64(s)/float64(sum),
			100*float64(c2+s)/float64(sum))
	}
}

// The MX harness (goinfer-notes, tasks/task-moe-expert-ideas-2026-11.md) prices four ideas for an MoE model bigger than the card
// against this build's own decode: TestMXCostMap splits a decode token into expert transfers, expert compute and the rest, and
// times a speculative verify of M rows; TestMXRouteTrace writes the routing trace and the trunk features the offline replay and
// the MTP acceptance read (scripts/mx_route_replay.py and scripts/mx_mtp_accept.py, removed; git history). Both load the model the way serve does with
// -moe-cache-experts, print each cell's box state as it starts, and stream progress to stderr.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 30m -tags 'cuda goinfer_testhooks' -run '^TestMXCostMap$' -v ./cuda/
//
// GOINFER_MX_MODEL names the .giw under ~/models (default qwen3.6-35b-a3b-int4.giw), GOINFER_MX_TOKENIZER its tokenizer.json,
// GOINFER_MX_CTX the context (default 32768), GOINFER_MX_OUT the output directory.

func mxEnv(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

type mxRig struct {
	mc   *decoder.Model
	r    *cudaResident
	tk   *tokenizer.Tokenizer
	tmpl *chat.Template
	eos  map[int]bool
	out  string
}

func mxLoad(t *testing.T) *mxRig {
	t.Helper()
	testgate.RequireHeavy(t)
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	home, _ := os.UserHomeDir()
	path := modelPath(mxEnv("GOINFER_MX_MODEL", "qwen3.6-35b-a3b-int4.giw"))
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	tkPath := mxEnv("GOINFER_MX_TOKENIZER", filepath.Join(home, "models", "qwen3.6-35b-a3b", "tokenizer.json"))
	tk, err := tokenizer.Load(tkPath)
	if err != nil {
		t.Fatalf("tokenizer %s: %v", tkPath, err)
	}
	tmpl, err := chat.Detect(chat.Meta{ChatTemplate: tk.ChatTemplate(), HasToken: tk.Has})
	if err != nil {
		t.Fatalf("chat template: %v", err)
	}
	tmpl = tmpl.WithThinking(chat.ThinkOff)
	eos := map[int]bool{}
	for _, p := range []string{"<|im_end|>", "<|endoftext|>"} {
		if id, ok := tk.TokenID(p); ok {
			eos[id] = true
		}
	}
	out := mxEnv("GOINFER_MX_OUT", filepath.Join(home, "goinfer-bench", "mx-logs"))
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(os.Stderr, "[mx] loading %s (%s)\n", path, boxState())
	t0 := time.Now()
	mc, err := loadLikeServe(t, path, "-backend", "cuda", "-moe-cache-experts", "-ctx", mxEnv("GOINFER_MX_CTX", "32768"))
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { mc.Close() })
	r, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok || !r.cacheExperts {
		t.Fatal("the C′ resident did not engage")
	}
	fmt.Fprintf(os.Stderr, "[mx] loaded in %v: %d expert slots per layer, overlap %v, %d layers, top-%d of %d (%s)\n",
		time.Since(t0).Round(time.Millisecond), r.cacheSlots, r.overlap, r.nLayers, r.topK, r.nE, boxState())
	return &mxRig{mc: mc, r: r, tk: tk, tmpl: tmpl, eos: eos, out: out}
}

func (g *mxRig) encode(t *testing.T, user string) []int {
	t.Helper()
	ids, err := g.tk.Encode(g.tmpl.Render("", []chat.Turn{{Role: "user", Content: user}}), false)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	return ids
}

func (g *mxRig) embs(ids []int) [][]float32 {
	e := make([][]float32, len(ids))
	for i, id := range ids {
		e[i] = slices.Clone(g.mc.EmbedResidentForTest(id))
	}
	return e
}

func hostArgmax(v []float32) int {
	best, bi := float32(math.Inf(-1)), 0
	for i, x := range v {
		if x > best {
			best, bi = x, i
		}
	}
	return bi
}

// prefill runs the prompt from position 0 and returns the first generated token.
func (g *mxRig) prefill(t *testing.T, ids []int) int {
	t.Helper()
	logits, err := g.r.PrefillLast(context.Background(), g.embs(ids), 0)
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}
	return hostArgmax(logits)
}

// load1 is the 1-minute load average; the void rule is half the core count.
func load1() float64 {
	b, _ := os.ReadFile("/proc/loadavg")
	f := strings.Fields(string(b))
	if len(f) == 0 {
		return 0
	}
	v, _ := strconv.ParseFloat(f[0], 64)
	return v
}

const mxVoidLoad = 8.0 // half of the CUDA box's 16 cores

// mxDepthPrompt is a chat prompt of about want tokens: an instruction over a prefix of a fixed repo document.
func (g *mxRig) mxDepthPrompt(t *testing.T, want int) []int {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "..", "docs", "completed", "task-moe-streaming.md"))
	if err != nil {
		t.Fatal(err)
	}
	text := string(src)
	n := len(text)
	for range 12 {
		ids := g.encode(t, "Summarize the following engineering notes as a numbered list of findings.\n\n"+text[:n])
		if len(ids) <= want && len(ids) >= want-8 {
			return ids
		}
		n = int(float64(n) * float64(want-4) / float64(len(ids)))
		if n > len(text) {
			n = len(text)
		}
	}
	t.Fatalf("no prompt of about %d tokens", want)
	return nil
}

type mxCell struct {
	arm          string
	depth, toks  int
	wall         time.Duration
	hits, misses uint64
	gen          []int
	void         bool
	box          string
}

// TestMXCostMap is MX0: at depth 128 and 2048, a decode of mxDecodeN greedy tokens in three arms on one loaded model. "on" is the
// shipped decode (the miss DMA overlapped), "off" the draining one (every miss copied while the card waits), "prof" the draining
// one with the sync-bounded class profiler. on and off run A B B A twice per depth; prof runs twice per depth. Then the verify
// cost: at depth 128, speculative rounds of M = K+1 rows drafted by an oracle (the greedy continuation, so every row is accepted)
// through the recurrent fold path, K in 1, 2, 3, 5, 7 and back.
func TestMXCostMap(t *testing.T) {
	g := mxLoad(t)
	r := g.r
	const mxDecodeN = 64
	type res struct{ cells []mxCell }
	byDepth := map[int]*res{}
	run := func(ids []int, depth int, arm string) mxCell {
		for try := 0; ; try++ {
			c := mxCell{arm: arm, depth: depth, box: boxState()}
			c.void = load1() > mxVoidLoad
			fmt.Fprintf(os.Stderr, "[mx0] cell depth=%d arm=%s start: %s%s\n", depth, arm, c.box, map[bool]string{true: " VOID (load)", false: ""}[c.void])
			r.SetOverlapForTest(arm == "on")
			r.SetCacheProfForTest(false)
			tok := g.prefill(t, ids)
			if arm == "prof" {
				r.ResetDecodeProfForTest()
				r.SetCacheProfForTest(true)
			}
			h0, m0 := r.CacheStatsForTest()
			pos := len(ids)
			c.gen = []int{tok}
			w := time.Now()
			for range mxDecodeN {
				nxt, err := r.ForwardArgmax(slices.Clone(g.mc.EmbedResidentForTest(tok)), pos)
				if err != nil {
					t.Fatalf("decode: %v", err)
				}
				pos++
				tok = nxt
				c.gen = append(c.gen, tok)
			}
			c.wall = time.Since(w)
			r.SetCacheProfForTest(false)
			h1, m1 := r.CacheStatsForTest()
			c.hits, c.misses, c.toks = h1-h0, m1-m0, mxDecodeN
			per := c.wall / time.Duration(mxDecodeN)
			fmt.Fprintf(os.Stderr, "[mx0] cell depth=%d arm=%s: %d tokens %v, %.3f ms/tok (%.2f tok/s), hits %d misses %d (%.2f%% hit, %.2f misses/tok)\n",
				depth, arm, mxDecodeN, c.wall.Round(time.Millisecond), float64(per.Microseconds())/1000, float64(mxDecodeN)/c.wall.Seconds(),
				c.hits, c.misses, 100*float64(c.hits)/float64(c.hits+c.misses), float64(c.misses)/float64(mxDecodeN))
			if arm == "prof" {
				stall, host, dma, calls := r.CacheProfForTest()
				pre, rt, routed, shared, head := r.RoutedClassProfForTest()
				wB, sB, wC, _ := r.UploadProfForTest()
				n := time.Duration(mxDecodeN)
				ms := func(d time.Duration) string { return fmt.Sprintf("%.3f", float64((d/n).Microseconds())/1000) }
				sum := pre + rt + routed + shared + head
				fmt.Fprintf(os.Stderr, "[mx0] PROF depth=%d ms/tok: pre %s rt %s routed %s shared %s head %s | sum %s vs wall %s | rt = stall %s host %s dma %s over %d calls | dma bytes %.1f MB/tok in %d expert copies (%.3f MB each)\n",
					depth, ms(pre), ms(rt), ms(routed), ms(shared), ms(head), ms(sum), ms(c.wall), ms(stall), ms(host), ms(dma), calls,
					float64(wB+sB)/1e6/float64(mxDecodeN), wC, float64(wB+sB)/1e6/math.Max(1, float64(wC)))
			}
			if !c.void || try >= 3 {
				return c
			}
			fmt.Fprintf(os.Stderr, "[mx0] VOID cell depth=%d arm=%s (load %.2f > %.1f): listed, re-run after 30 s\n", depth, arm, load1(), mxVoidLoad)
			time.Sleep(30 * time.Second)
		}
	}
	for _, depth := range []int{128, 2048} {
		ids := g.mxDepthPrompt(t, depth)
		sum := sha256.Sum256(fmt.Appendf(nil, "%v", ids))
		fmt.Fprintf(os.Stderr, "[mx0] depth %d: prompt of %d tokens, ids sha256 %x\n", depth, len(ids), sum[:8])
		rs := &res{}
		byDepth[depth] = rs
		run(ids, len(ids), "on") // warm-up, discarded
		for _, arm := range []string{"on", "off", "off", "on", "prof", "on", "off", "off", "on", "prof"} {
			rs.cells = append(rs.cells, run(ids, len(ids), arm))
		}
		for _, c := range rs.cells[1:] {
			if !slices.Equal(c.gen, rs.cells[0].gen) {
				t.Errorf("depth %d: arm %s generated a different sequence than arm %s", depth, c.arm, rs.cells[0].arm)
			}
		}
		// paired: each on cell with its adjacent off cell, in order (on,off) (off,on) twice
		var ratios []float64
		var on, off []time.Duration
		for _, c := range rs.cells {
			switch c.arm {
			case "on":
				on = append(on, c.wall)
			case "off":
				off = append(off, c.wall)
			}
		}
		for i := range min(len(on), len(off)) {
			ratios = append(ratios, off[i].Seconds()/on[i].Seconds())
		}
		fmt.Fprintf(os.Stderr, "[mx0] depth %d: off/on per pair %v\n", depth, ratios)
	}

	// The verify cost at depth 128, through the fold path a block drafter verifies with.
	ids := g.mxDepthPrompt(t, 128)
	ref := byDepth[128].cells[0].gen
	const rows = 8
	if e := r.PrepareRecurrentSpec(rows); e != nil || r.RecurrentSpecRows() < rows {
		fmt.Fprintf(os.Stderr, "[mx0] recurrent spec arena declined (%v, rows %d): resizing the expert cache with 256 MB reserved\n", e, r.RecurrentSpecRows())
		slots, err := r.ResizeExpertCache(256 << 20)
		if err != nil {
			t.Fatalf("resize: %v", err)
		}
		if e := r.PrepareRecurrentSpec(rows); e != nil || r.RecurrentSpecRows() < rows {
			t.Fatalf("recurrent spec arena: %v (rows %d) after resizing to %d slots", e, r.RecurrentSpecRows(), slots)
		}
	}
	fmt.Fprintf(os.Stderr, "[mx0] verify: arena %d rows, %d bytes, %d expert slots per layer\n", r.RecurrentSpecRows(), r.RecurrentSpecBytes(), r.cacheSlots)
	r.SetOverlapForTest(true)
	verifyCell := func(K int) {
		box := boxState()
		fmt.Fprintf(os.Stderr, "[mx0] verify K=%d start: %s%s\n", K, box, map[bool]string{true: " VOID (load)", false: ""}[load1() > mxVoidLoad])
		first := g.prefill(t, ids)
		if first != ref[0] {
			t.Fatalf("verify K=%d: prefill token %d, reference %d", K, first, ref[0])
		}
		pos, i := len(ids), 0 // ref[i] is the token at pos
		var wall time.Duration
		nRounds, nTok := 0, 0
		h0, m0 := r.CacheStatsForTest()
		for i+K+1 < len(ref) {
			vin := g.embs(ref[i : i+K+1])
			w := time.Now()
			tgt, err := r.VerifyLastNArgmax(vin, pos)
			if err != nil {
				t.Fatalf("verify: %v", err)
			}
			acc := 0
			for j := range K {
				if tgt[j] != ref[i+1+j] {
					break
				}
				acc = j + 1
			}
			if err := r.FoldVerified(1 + acc); err != nil {
				t.Fatalf("fold: %v", err)
			}
			wall += time.Since(w)
			if acc < K {
				fmt.Fprintf(os.Stderr, "[mx0] verify K=%d round %d: the oracle draft was rejected at row %d (target %d, reference %d)\n", K, nRounds, acc+1, tgt[acc], ref[i+1+acc])
			}
			nRounds++
			nTok += 1 + acc
			pos += 1 + acc
			i += 1 + acc
		}
		if err := r.FlushFold(); err != nil {
			t.Fatalf("flush: %v", err)
		}
		h1, m1 := r.CacheStatsForTest()
		fmt.Fprintf(os.Stderr, "[mx0] VERIFY K=%d M=%d: %d rounds, %d tokens, %.3f ms/round, %.3f ms/token, %.2f misses/round (%.2f%% hit)\n",
			K, K+1, nRounds, nTok, float64(wall.Microseconds())/1000/float64(nRounds), float64(wall.Microseconds())/1000/float64(nTok),
			float64(m1-m0)/float64(nRounds), 100*float64(h1-h0)/float64(h1-h0+m1-m0))
	}
	run(ids, len(ids), "on")
	for _, K := range []int{1, 2, 3, 5, 7, 7, 5, 3, 2, 1} {
		verifyCell(K)
	}
	run(ids, len(ids), "on")
}

// mxPrompts is the fixed MX1 prompt set: eight code, eight math or reasoning, eight chat or writing. Split A is the even
// indices, split B the odd ones; the replay ranks experts on one split and reads coverage on the other.
var mxPrompts = []struct{ suite, text string }{
	{"code", "Write a Go function that parses an HTTP Range header (bytes=start-end, with open-ended and suffix forms) into a slice of ranges, with error handling, and explain each branch."},
	{"code", "Implement an LRU cache in Python with O(1) get and put, using a dict and a doubly linked list. Include type hints and a short test."},
	{"code", "Write a C function that reverses a singly linked list in place, then a second version that reverses it in groups of k nodes. Comment the pointer moves."},
	{"code", "Explain, with a Rust code example, how to share a mutable counter between threads safely, and compare Mutex, RwLock and atomics for this job."},
	{"code", "Write a SQL schema for a library: books, authors (many to many), members and loans, with the constraints, then three queries: overdue loans, top authors, members with no loans."},
	{"code", "Write a bash script that finds the ten largest files under a directory, prints their sizes in human units, and skips anything under .git. Explain each flag."},
	{"code", "Implement binary search over a sorted array in JavaScript, then adapt it to find the first index whose value is at least a target. Show the loop invariant."},
	{"code", "Write a TypeScript React component for a debounced search box that calls an async fetch function and shows loading, error and result states."},
	{"math", "Prove that the square root of 2 is irrational, then explain step by step why the same argument shows the square root of any prime is irrational."},
	{"math", "A train leaves at 9:00 going 80 km/h; a second leaves the same station at 10:30 going 120 km/h on the same track. When and where does the second catch the first? Show the algebra."},
	{"math", "Compute the derivative of f(x) = x^3 sin(x) e^(2x) using the product rule, simplify it, and evaluate it at x = 0 and x = pi."},
	{"math", "Explain how to solve a system of three linear equations with Gaussian elimination, using 2x + y - z = 8, -3x - y + 2z = -11, -2x + y + 2z = -3 as the worked example."},
	{"math", "What is the expected number of rolls of a fair six-sided die until every face has appeared at least once? Derive it with the coupon collector argument."},
	{"math", "Find all integer solutions of x^2 - y^2 = 45, explaining the factoring method and why it finds every solution."},
	{"math", "Explain Bayes' theorem with a medical test example: 1% prevalence, 95% sensitivity, 90% specificity. Compute the probability of disease after a positive test."},
	{"math", "Sum the series 1/(n(n+1)) from n = 1 to infinity using partial fractions and telescoping, and then do the same for 1/(n(n+2))."},
	{"chat", "I am planning a three-day trip to Kyoto in autumn. Suggest an itinerary with temples, food and a day trip, and say what to book in advance."},
	{"chat", "Write a short story, about four paragraphs, about a lighthouse keeper who finds a message in a bottle addressed to someone who died a century ago."},
	{"chat", "Explain to a high school student how vaccines train the immune system, covering antigens, B cells, T cells and memory cells."},
	{"chat", "Draft a polite but firm email to a landlord asking for a broken heater to be repaired within the week, mentioning the dates it was reported."},
	{"chat", "Compare renting and buying a home for someone who may move in five years. Lay out the costs, the risks and a simple way to decide."},
	{"chat", "Summarize the causes of the French Revolution in a few paragraphs: the fiscal crisis, the estates, Enlightenment ideas and the events of 1789."},
	{"chat", "Give me a week of simple vegetarian dinners for two, with a shopping list grouped by aisle and tips for reusing leftovers."},
	{"chat", "Explain how a refrigerator moves heat out of its interior, step by step through the refrigeration cycle, in plain language."},
}

const mxGenN = 128

type mxTracePrompt struct {
	ID          int    `json:"id"`
	Split       string `json:"split"`
	Suite       string `json:"suite"`
	PromptIDs   []int  `json:"prompt_ids"`
	GenIDs      []int  `json:"gen_ids"` // GenIDs[0] comes from the prefill; GenIDs[k+1] from decode forward k
	RoutesB64   string `json:"routes_b64"`
	RouteTokens int    `json:"route_tokens"` // decode forwards traced (rows of routes)
	EOSAt       int    `json:"eos_at"`       // index into GenIDs of the first EOS, -1 if none
	Hits        uint64 `json:"decode_hits"`
	Misses      uint64 `json:"decode_misses"`
	FeatureRows int    `json:"feature_rows"`
	FeatureFile string `json:"feature_file"`
}

// TestMXRouteTrace is MX1 and MX3's capture: for each of mxPrompts, a greedy decode of mxGenN tokens with the routing of every
// decode forward recorded (layer by layer, the top-k expert ids in rank order), then the trunk's pre-final-norm residual at every
// position of prompt plus continuation (ResidualAll), for the MTP head. Writes route-trace.json.gz and features/p<id>.f32 under
// GOINFER_MX_OUT/mx1.
func TestMXRouteTrace(t *testing.T) {
	g := mxLoad(t)
	r := g.r
	dir := filepath.Join(g.out, "mx1")
	if err := os.MkdirAll(filepath.Join(dir, "features"), 0o755); err != nil {
		t.Fatal(err)
	}
	r.SetOverlapForTest(true)
	L, K := r.nLayers, r.topK
	var cur []byte // this forward's [L][K]
	seen := 0
	hook := func(layer int, ids []uint32) {
		for j, id := range ids {
			cur[layer*K+j] = byte(id)
		}
		seen++
	}
	defer r.SetRouteRecordForTest(nil)
	var out []mxTracePrompt
	t0 := time.Now()
	for i, p := range mxPrompts {
		ids := g.encode(t, p.text)
		tp := mxTracePrompt{ID: i, Split: map[bool]string{true: "A", false: "B"}[i%2 == 0], Suite: p.suite, PromptIDs: ids, EOSAt: -1}
		r.SetRouteRecordForTest(nil)
		tok := g.prefill(t, ids)
		r.SetRouteRecordForTest(hook)
		tp.GenIDs = []int{tok}
		routes := make([]byte, 0, mxGenN*L*K)
		h0, m0 := r.CacheStatsForTest()
		pos := len(ids)
		for k := range mxGenN {
			cur = make([]byte, L*K)
			seen = 0
			nxt, err := r.ForwardArgmax(slices.Clone(g.mc.EmbedResidentForTest(tok)), pos)
			if err != nil {
				t.Fatalf("prompt %d decode %d: %v", i, k, err)
			}
			if seen != L {
				t.Fatalf("prompt %d decode %d: %d routed layers recorded, want %d", i, k, seen, L)
			}
			routes = append(routes, cur...)
			pos++
			tok = nxt
			tp.GenIDs = append(tp.GenIDs, tok)
			if g.eos[tok] {
				tp.EOSAt = len(tp.GenIDs) - 1
				break
			}
		}
		h1, m1 := r.CacheStatsForTest()
		tp.Hits, tp.Misses = h1-h0, m1-m0
		tp.RouteTokens = len(routes) / (L * K)
		tp.RoutesB64 = base64.StdEncoding.EncodeToString(routes)
		// Features: the residual after the last layer at every position whose successor is known.
		r.SetRouteRecordForTest(nil)
		seq := append(slices.Clone(ids), tp.GenIDs[:len(tp.GenIDs)-1]...)
		resid, err := r.ResidualAll(context.Background(), g.embs(seq), 0)
		if err != nil {
			t.Fatalf("prompt %d residual: %v", i, err)
		}
		buf := make([]byte, 0, len(resid)*len(resid[0])*4)
		for _, row := range resid {
			for _, v := range row {
				buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
			}
		}
		tp.FeatureRows = len(resid)
		tp.FeatureFile = fmt.Sprintf("features/p%02d.f32", i)
		if err := os.WriteFile(filepath.Join(dir, tp.FeatureFile), buf, 0o644); err != nil {
			t.Fatal(err)
		}
		out = append(out, tp)
		el := time.Since(t0)
		fmt.Fprintf(os.Stderr, "[mx1] prompt %d/%d (%s, %s): %d prompt tokens, %d generated (eos at %d), %d traced, decode hit %.2f%%, %d feature rows; elapsed %v, about %v left (%s)\n",
			i+1, len(mxPrompts), p.suite, tp.Split, len(ids), len(tp.GenIDs), tp.EOSAt, tp.RouteTokens,
			100*float64(tp.Hits)/float64(tp.Hits+tp.Misses), tp.FeatureRows, el.Round(time.Second),
			(el / time.Duration(i+1) * time.Duration(len(mxPrompts)-i-1)).Round(time.Second), boxState())
	}
	meta := map[string]any{
		"model": mxEnv("GOINFER_MX_MODEL", "qwen3.6-35b-a3b-int4.giw"), "layers": L, "top_k": K, "experts": r.nE,
		"slots_per_layer": r.cacheSlots, "gen_n": mxGenN, "hidden": r.hidden, "prompts": out,
		"routes_layout":   "uint8 [route_tokens][layers][top_k], rank order; row k is the decode forward of gen_ids[k]",
		"features_layout": "little-endian f32 [feature_rows][hidden]; row i is the residual after the last layer, before the final norm, at position i of prompt_ids+gen_ids",
	}
	f, err := os.Create(filepath.Join(dir, "route-trace.json.gz"))
	if err != nil {
		t.Fatal(err)
	}
	zw := gzip.NewWriter(f)
	if err := json.NewEncoder(zw).Encode(meta); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(os.Stderr, "[mx1] wrote %s (%d prompts) in %v\n", filepath.Join(dir, "route-trace.json.gz"), len(out), time.Since(t0).Round(time.Second))
}

// TestMXFit is the fit check before the MX runs: the same load, its plan printed, nothing run.
func TestMXFit(t *testing.T) {
	g := mxLoad(t)
	fmt.Fprintf(os.Stderr, "[mx] fit: loaded, %d slots per layer, recurrent spec rows %d\n", g.r.cacheSlots, g.r.RecurrentSpecRows())
}

// The IS0 harness (goinfer-notes, tasks/task-inkling2-small-card-2026-12.md §1) reads a real Inkling 2 checkpoint loaded the way
// serve loads it with -direct-load -quant int4 [-backend cuda -moe-cache-experts [-moe-cache-slots N]]: decode cells of
// GOINFER_INK0_COMPLETIONS greedy completions x 64 tokens at depth 128, one warm-up first, each cell printing its box state at
// the start and marked VOID above the load bar. Exploratory readings, not a published number.
//
//	go test -c -tags 'cuda goinfer_testhooks' -o ink0.test ./backend/cuda/
//	cd backend/cuda && GOINFER_HEAVY_TESTS=1 GOINFER_INK0_MODEL=$HOME/models/<dir>/<file>.gguf ../../ink0.test -test.v -test.run '^TestInk0CUDA$' -test.timeout 60m
//
// GOINFER_INK0_MODEL is the .gguf; the tests skip without it, so the heavy tier never runs them. GOINFER_INK0_OUT is the output
// directory (default ~/goinfer-bench/ink0), GOINFER_INK0_SLOTS a -moe-cache-slots value (0: serve's default), GOINFER_INK0_PHASES
// a comma list of correct, gen, cells, prof, trace (default all), GOINFER_INK0_TRACE_TOKENS the routing trace's decoded tokens.
// GOINFER_INK0_LOAD=sidecar drops -direct-load, so the load opens (and first builds) serve's sidecar .giw; GOINFER_INK0_UNPINNED=1
// adds -moe-experts-unpinned on CUDA. Either one is named in the output tag. GOINFER_INK0_KV_DEFAULT=serve turns on CUDA's auto f16 KV
// as serve ships it (this test binary runs with it off), so a load with no GOINFER_INK0_KV takes serve's default KV.
// GOINFER_INK0_NATIVE=1 sets Options.NativeExperts (IS3 P2's N arms).

const (
	ink0DecodeN = 64
	ink0Depth   = 128
)

func ink0Env(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

func ink0EnvInt(t *testing.T, name string, def int) int {
	v := ink0Env(name, strconv.Itoa(def))
	n, err := strconv.Atoi(v)
	if err != nil {
		t.Fatalf("%s=%q: %v", name, v, err)
	}
	return n
}

func ink0Phase(name string) bool {
	ph := ink0Env("GOINFER_INK0_PHASES", "correct,gen,cells,prof,trace")
	return slices.Contains(strings.Split(ph, ","), name)
}

type ink0Rig struct {
	res   *modelload.Result
	mc    *decoder.Model
	tmpl  *chat.Template
	eos   map[int]bool
	stops []int
	out   string
	tag   string
}

func ink0Load(t *testing.T, backend string) *ink0Rig {
	t.Helper()
	testgate.RequireHeavy(t)
	home, _ := os.UserHomeDir()
	path := os.Getenv("GOINFER_INK0_MODEL")
	if path == "" {
		t.Skip("GOINFER_INK0_MODEL unset: the IS0 harness is a by-hand measurement, not a gate")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	direct := ink0Env("GOINFER_INK0_LOAD", "direct") != "sidecar"
	flags := []string{"-backend", backend, "-quant", "int4"}
	tag := backend
	if direct {
		flags = append(flags, "-direct-load")
	}
	if backend == "cuda" {
		if err := gc.Init(); err != nil {
			t.Skipf("cuInit: %v", err)
		}
		flags = append(flags, "-moe-cache-experts")
		if s := ink0EnvInt(t, "GOINFER_INK0_SLOTS", 0); s > 0 {
			flags = append(flags, "-moe-cache-slots", strconv.Itoa(s))
			tag = fmt.Sprintf("cuda-slots%d", s)
		}
		if ink0Env("GOINFER_INK0_UNPINNED", "") == "1" {
			flags = append(flags, "-moe-experts-unpinned")
			tag += "-unpinned"
		}
	}
	if !direct {
		tag += "-giw"
	}
	opts := serveOptions(t, flags...)
	requireServeShaped(t, t, opts, flags...)
	if kv := ink0Env("GOINFER_INK0_KV", ""); kv != "" { // GOINFER_INK0_KV is a -kv-precision value, named in the output tag
		opts.KVPrecision = kv
		tag += "-kv" + kv
	}
	if ink0Env("GOINFER_INK0_NATIVE", "") == "1" { // Options.NativeExperts, which no serve flag carries yet
		opts.NativeExperts = true
		tag += "-native"
	}
	if ink0Env("GOINFER_INK0_KV_DEFAULT", "") == "serve" {
		kvF16Auto.Store(true)
		t.Cleanup(func() { kvF16Auto.Store(false) })
		tag += "-kvserve"
	}
	out := ink0Env("GOINFER_INK0_OUT", filepath.Join(home, "goinfer-bench", "ink0"))
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(os.Stderr, "[ink0] loading %s flags %v (%s)\n", path, flags, boxState())
	t0 := time.Now()
	res, err := modelload.Load(context.Background(), modelload.Request{Spec: path, Opts: opts, DirectLoad: direct, ExplicitQuant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { res.Model.Close() })
	fmt.Fprintf(os.Stderr, "[ink0] loaded %s in %v (decoder.Load %v), quant %s, resident KV %q (%s)\n", res.LoadPath, time.Since(t0).Round(time.Millisecond), res.LoadTime.Round(time.Millisecond), res.Opts.Quant, res.Model.ResidentKVPrecision(), boxState())
	tmpl, err := chat.Detect(chat.Meta{ChatTemplate: res.Tokenizer.ChatTemplate(), HasToken: res.Tokenizer.Has})
	if err != nil {
		t.Fatalf("chat template: %v", err)
	}
	stops := tmpl.StopIDs(res.Tokenizer)
	eos := map[int]bool{}
	for _, id := range stops {
		eos[id] = true
	}
	fmt.Fprintf(os.Stderr, "[ink0] chat template stop ids %v\n", stops)
	return &ink0Rig{res: res, mc: res.Model, tmpl: tmpl, eos: eos, stops: stops, out: out, tag: tag}
}

func (g *ink0Rig) encode(t *testing.T, user string) []int {
	t.Helper()
	ids, err := g.res.Tokenizer.Encode(g.tmpl.Render("", []chat.Turn{{Role: "user", Content: user}}), false)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	return ids
}

// depthPrompt is a chat prompt of want-8..want tokens: an instruction over a prefix of a fixed repo document.
func (g *ink0Rig) depthPrompt(t *testing.T, want int) []int {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "..", "docs", "completed", "task-moe-streaming.md"))
	if err != nil {
		t.Fatal(err)
	}
	text := string(src)
	n := len(text)
	for range 12 {
		ids := g.encode(t, "Summarize the following engineering notes as a numbered list of findings.\n\n"+text[:n])
		if len(ids) <= want && len(ids) >= want-8 {
			return ids
		}
		n = min(len(text), int(float64(n)*float64(want-4)/float64(len(ids))))
	}
	t.Fatalf("no prompt of about %d tokens", want)
	return nil
}

func (g *ink0Rig) writeJSON(t *testing.T, name string, v any) {
	t.Helper()
	b, err := json.MarshalIndent(v, "", " ")
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(g.out, name)
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(os.Stderr, "[ink0] wrote %s\n", p)
}

// genCell is one greedy completion through decoder.Model.Generate (serve's path, sampler included): the first token comes
// from the prefill, and decode is timed from its arrival to the last token's.
type genCell struct {
	Gen      []int   `json:"gen"`
	PrefillS float64 `json:"prefill_s"`
	DecodeS  float64 `json:"decode_s"`
	DecodeN  int     `json:"decode_n"`
	TokS     float64 `json:"tok_s"`
	Box      string  `json:"box"`
	Void     bool    `json:"void"`
}

func (g *ink0Rig) generate(t *testing.T, ids []int, n int) genCell {
	t.Helper()
	c := genCell{Box: boxState(), Void: load1() > mxVoidLoad}
	t0 := time.Now()
	ch, gen := g.mc.Generate(context.Background(), ids, n, decoder.SamplingParams{StopIDs: g.stops})
	var t1, tl time.Time
	for id := range ch {
		if len(c.Gen) == 0 {
			t1 = time.Now()
		}
		tl = time.Now()
		c.Gen = append(c.Gen, id)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("generate: %v", err)
	}
	c.PrefillS = t1.Sub(t0).Seconds()
	c.DecodeN = len(c.Gen) - 1
	c.DecodeS = tl.Sub(t1).Seconds()
	if c.DecodeN > 0 {
		c.TokS = float64(c.DecodeN) / c.DecodeS
	}
	return c
}

// correctAndGen runs the correctness completion (prompt 0 of mxPrompts, 64 greedy tokens) and, with phase gen, the
// Generate-path decode cells at depth 128. Both arms (CPU and CUDA) run it, so the two are the same instrument.
func (g *ink0Rig) correctAndGen(t *testing.T) {
	if ink0Phase("correct") {
		ids := g.encode(t, mxPrompts[0].text)
		c := g.generate(t, ids, ink0DecodeN)
		fmt.Fprintf(os.Stderr, "[ink0] correctness (%s): %d prompt tokens, %d generated: %v\n", g.tag, len(ids), len(c.Gen), c.Gen)
		text, _ := g.res.Tokenizer.Decode(c.Gen)
		g.writeJSON(t, "correct-"+g.tag+".json", map[string]any{"prompt": mxPrompts[0].text, "prompt_ids": ids, "gen_ids": c.Gen, "text": text})
	}
	if !ink0Phase("gen") {
		return
	}
	ids := g.depthPrompt(t, ink0Depth)
	n := ink0EnvInt(t, "GOINFER_INK0_COMPLETIONS", 8)
	var cells []genCell
	for i := range n + 1 {
		c := g.generate(t, ids, ink0DecodeN+1)
		fmt.Fprintf(os.Stderr, "[ink0] gen cell %d/%d (%s, depth %d)%s: start %s; prefill %.2f s, %d decode tokens in %.3f s = %.3f tok/s\n",
			i, n, g.tag, len(ids), map[bool]string{true: " WARM-UP", false: ""}[i == 0], c.Box, c.PrefillS, c.DecodeN, c.DecodeS, c.TokS)
		if c.Void {
			fmt.Fprintf(os.Stderr, "[ink0] VOID gen cell %d (load above %.1f)\n", i, mxVoidLoad)
		}
		cells = append(cells, c)
	}
	var rates []float64
	for _, c := range cells[1:] {
		if !c.Void {
			rates = append(rates, c.TokS)
		}
	}
	sort.Float64s(rates)
	med := 0.0
	if len(rates) > 0 {
		med = rates[len(rates)/2]
		if len(rates)%2 == 0 {
			med = (rates[len(rates)/2-1] + rates[len(rates)/2]) / 2
		}
	}
	fmt.Fprintf(os.Stderr, "[ink0] GEN %s depth %d: median %.3f tok/s over %d non-void cells, sorted %v\n", g.tag, len(ids), med, len(rates), rates)
	g.writeJSON(t, "gen-"+g.tag+".json", map[string]any{"depth": len(ids), "prompt_ids": ids, "cells": cells, "median_tok_s": med})
}

// TestInk0CPU is the do-nothing arm: the same file at int4 on the CPU, the correctness completion and the Generate cells.
func TestInk0CPU(t *testing.T) {
	g := ink0Load(t, "cpu")
	g.correctAndGen(t)
}

type ink0DecodeCell struct {
	Gen              []int   `json:"gen"`
	WallS            float64 `json:"wall_s"`
	TokS             float64 `json:"tok_s"`
	Hits             uint64  `json:"hits"`
	Misses           uint64  `json:"misses"`
	Launches, Syncs  int64   `json:"-"`
	LaunchesPerTok   float64 `json:"launches_per_tok"`
	SyncsPerTok      float64 `json:"syncs_per_tok"`
	Box              string  `json:"box"`
	Void             bool    `json:"void"`
	Arm              string  `json:"arm"`
	ProfStallMsTok   float64 `json:"prof_stall_ms_tok,omitempty"`
	ProfHostMsTok    float64 `json:"prof_host_ms_tok,omitempty"`
	ProfDMAMsTok     float64 `json:"prof_dma_ms_tok,omitempty"`
	ProfCopies       int     `json:"prof_expert_copies,omitempty"`
	ProfBytes        int64   `json:"prof_bytes,omitempty"`
	ProfUsPerExpert  float64 `json:"prof_dma_us_per_expert,omitempty"`
	ProfMBPerExpert  float64 `json:"prof_mb_per_expert,omitempty"`
	ProfUsPerMiss    float64 `json:"prof_dma_us_per_miss,omitempty"`
	ProfMBPerMiss    float64 `json:"prof_mb_per_miss,omitempty"`
	PerPhysMissesTok []float64
}

// ink0Prefill resets the sequence and runs the prompt token by token (Inkling 2's CUDA prefill is sequential), returning the
// first generated token.
func ink0Prefill(t *testing.T, g *ink0Rig, r *cudaResident, ids []int) int {
	t.Helper()
	r.Reset()
	tok := 0
	for pos, id := range ids {
		nxt, err := r.ForwardArgmax(slices.Clone(g.mc.EmbedResidentForTest(id)), pos)
		if err != nil {
			t.Fatalf("prefill pos %d: %v", pos, err)
		}
		tok = nxt
	}
	return tok
}

func ink0Decode(t *testing.T, g *ink0Rig, r *cudaResident, ids []int, arm string, prof bool) ink0DecodeCell {
	t.Helper()
	c := ink0DecodeCell{Arm: arm, Box: boxState(), Void: load1() > mxVoidLoad}
	r.SetOverlapForTest(arm != "drain")
	r.SetCacheProfForTest(false)
	tok := ink0Prefill(t, g, r, ids)
	if prof {
		r.ResetDecodeProfForTest()
		r.SetCacheProfForTest(true)
	}
	h0, m0 := r.CacheStatsForTest()
	_, pm0 := r.PerLayerCacheStatsForTest()
	l0, w0 := r.dev.Activity()
	pos := len(ids)
	c.Gen = []int{tok}
	w := time.Now()
	for range ink0DecodeN {
		nxt, err := r.ForwardArgmax(slices.Clone(g.mc.EmbedResidentForTest(tok)), pos)
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		pos++
		tok = nxt
		c.Gen = append(c.Gen, tok)
	}
	c.WallS = time.Since(w).Seconds()
	l1, w1 := r.dev.Activity()
	r.SetCacheProfForTest(false)
	h1, m1 := r.CacheStatsForTest()
	_, pm1 := r.PerLayerCacheStatsForTest()
	c.Hits, c.Misses = h1-h0, m1-m0
	c.Launches, c.Syncs = l1-l0, w1-w0
	c.TokS = ink0DecodeN / c.WallS
	c.LaunchesPerTok, c.SyncsPerTok = float64(c.Launches)/ink0DecodeN, float64(c.Syncs)/ink0DecodeN
	for i := range pm1 {
		if d := pm1[i] - pm0[i]; d > 0 || r.layers[i].expCache != nil {
			c.PerPhysMissesTok = append(c.PerPhysMissesTok, float64(d)/ink0DecodeN)
		}
	}
	if prof {
		stall, host, dma, _ := r.CacheProfForTest()
		wB, sB, wC, _ := r.UploadProfForTest()
		ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 / ink0DecodeN }
		c.ProfStallMsTok, c.ProfHostMsTok, c.ProfDMAMsTok = ms(stall), ms(host), ms(dma)
		c.ProfCopies, c.ProfBytes = int(wC), int64(wB+sB)
		if c.Misses > 0 {
			c.ProfUsPerMiss = float64(dma.Microseconds()) / float64(c.Misses)
			c.ProfMBPerMiss = float64(wB+sB) / 1e6 / float64(c.Misses)
		}
		if wC > 0 {
			c.ProfUsPerExpert = float64(dma.Microseconds()) / float64(wC)
			c.ProfMBPerExpert = float64(wB+sB) / 1e6 / float64(wC)
		}
	}
	return c
}

// TestInk0CUDA loads the checkpoint on CUDA with the C' expert cache and runs the phases GOINFER_INK0_PHASES names.
func TestInk0CUDA(t *testing.T) {
	g := ink0Load(t, "cuda")
	r, ok := g.mc.ResidentForwardForTest().(*cudaResident)
	if !ok || !r.cacheExperts || r.ink == nil {
		t.Fatalf("the C' Inkling 2 resident did not engage (ok %v)", ok)
	}
	nPhys := 0
	for i := range r.layers {
		if r.layers[i].expCache != nil {
			nPhys++
		}
	}
	if l, ok := r.dev.Leaser().(*deviceLedger); ok {
		u := l.Usage()
		var lines []string
		for k, v := range u.ByLine {
			lines = append(lines, fmt.Sprintf("%s=%.3f GiB", k, float64(v)/(1<<30)))
		}
		sort.Strings(lines)
		var tiers []string
		for k, v := range u.ByTier {
			tiers = append(tiers, fmt.Sprintf("%v=%.3f GiB", k, float64(v)/(1<<30)))
		}
		sort.Strings(tiers)
		fmt.Fprintf(os.Stderr, "[ink0] ledger by line: %s\n[ink0] ledger by tier: %s\n", strings.Join(lines, " "), strings.Join(tiers, " "))
		g.writeJSON(t, "ledger-"+g.tag+".json", map[string]any{"by_line": u.ByLine, "by_tier": fmt.Sprint(u.ByTier)})
	}
	fmt.Fprintf(os.Stderr, "[ink0] resident: %d visits, %d physical layers with an expert cache, %d slots per physical layer, top-%d of %d experts, hidden %d, overlap %v\n",
		r.nLayers, nPhys, r.cacheSlots, r.topK, r.nE, r.hidden, r.overlap)

	g.correctAndGen(t)

	if ink0Phase("cells") {
		ids := g.depthPrompt(t, ink0Depth)
		n := ink0EnvInt(t, "GOINFER_INK0_COMPLETIONS", 8)
		var cells []ink0DecodeCell
		for i := range n + 1 {
			c := ink0Decode(t, g, r, ids, "on", false)
			fmt.Fprintf(os.Stderr, "[ink0] cell %d/%d (%s, depth %d)%s: start %s; %d tokens %.3f s = %.3f tok/s, hits %d misses %d (%.2f%% hit, %.2f misses/tok), %.1f launches/tok, %.2f host syncs/tok\n",
				i, n, g.tag, len(ids), map[bool]string{true: " WARM-UP", false: ""}[i == 0], c.Box, ink0DecodeN, c.WallS, c.TokS, c.Hits, c.Misses,
				100*float64(c.Hits)/float64(max(1, c.Hits+c.Misses)), float64(c.Misses)/ink0DecodeN, c.LaunchesPerTok, c.SyncsPerTok)
			if c.Void {
				fmt.Fprintf(os.Stderr, "[ink0] VOID cell %d (load above %.1f)\n", i, mxVoidLoad)
			}
			cells = append(cells, c)
		}
		for _, c := range cells[1:] {
			if !slices.Equal(c.Gen, cells[0].Gen) {
				t.Errorf("a decode cell generated a different sequence than the warm-up")
			}
		}
		fmt.Fprintf(os.Stderr, "[ink0] per-physical-layer misses/token (last cell): %.2f\n", cells[len(cells)-1].PerPhysMissesTok)
		g.writeJSON(t, "cells-"+g.tag+".json", map[string]any{"depth": len(ids), "prompt_ids": ids, "slots": r.cacheSlots, "cells": cells})
	}

	if ink0Phase("prof") {
		ids := g.depthPrompt(t, ink0Depth)
		var cells []ink0DecodeCell
		for range 2 {
			c := ink0Decode(t, g, r, ids, "drain", true)
			fmt.Fprintf(os.Stderr, "[ink0] PROF (draining, sync-bounded) %s: start %s; %.3f tok/s; ms/tok stall %.3f host %.3f dma %.3f; %d weight copies (%.3f MB, %.1f us DMA each); per missed expert %.3f MB, %.1f us DMA; %.2f misses/tok\n",
				g.tag, c.Box, c.TokS, c.ProfStallMsTok, c.ProfHostMsTok, c.ProfDMAMsTok, c.ProfCopies, c.ProfMBPerExpert, c.ProfUsPerExpert, c.ProfMBPerMiss, c.ProfUsPerMiss, float64(c.Misses)/ink0DecodeN)
			cells = append(cells, c)
		}
		g.writeJSON(t, "prof-"+g.tag+".json", cells)
		r.SetOverlapForTest(true)
	}

	if ink0Phase("trace") {
		ink0Trace(t, g, r)
	}
}

type ink0TracePrompt struct {
	ID          int    `json:"id"`
	Suite       string `json:"suite"`
	PromptIDs   []int  `json:"prompt_ids"`
	GenIDs      []int  `json:"gen_ids"`
	RoutesB64   string `json:"routes_b64"`
	RouteTokens int    `json:"route_tokens"`
	EOSAt       int    `json:"eos_at"`
	Hits        uint64 `json:"decode_hits"`
	Misses      uint64 `json:"decode_misses"`
}

// ink0Trace records, for every decode forward, every visit's routed expert ids in rank order (the C' hook fires once per
// visit, in visit order, with the visit that owns the physical layer's cache), over mxPrompts in order until the trace holds
// GOINFER_INK0_TRACE_TOKENS decoded tokens. Writes route-trace-<tag>.json.gz.
func ink0Trace(t *testing.T, g *ink0Rig, r *cudaResident) {
	want := ink0EnvInt(t, "GOINFER_INK0_TRACE_TOKENS", 2000)
	perPrompt := ink0EnvInt(t, "GOINFER_INK0_TRACE_PER_PROMPT", 256)
	V, K := r.nLayers, r.topK
	if r.nE > 256 {
		t.Fatalf("%d experts do not fit the uint8 trace", r.nE)
	}
	visitPhys := make([]int, V)
	visitOwner := make([]int, V)
	for l := range V {
		visitPhys[l] = r.ink.params.visits[l].phys
		visitOwner[l] = r.layers[l].ink.phys.ownerVisit
	}
	var cur []byte
	var owners []int
	hook := func(layer int, ids []uint32) {
		owners = append(owners, layer)
		for _, id := range ids {
			cur = append(cur, byte(id))
		}
	}
	defer r.SetRouteRecordForTest(nil)
	r.SetOverlapForTest(true)
	var out []ink0TracePrompt
	total := 0
	t0 := time.Now()
	// GOINFER_INK0_TRACE_ORDER=suites (the default) takes the prompts code, math, chat in turn; sequential takes mxPrompts in order.
	order := make([]int, len(mxPrompts))
	for i := range order {
		order[i] = i
		if ink0Env("GOINFER_INK0_TRACE_ORDER", "suites") == "suites" {
			order[i] = (i%3)*(len(mxPrompts)/3) + i/3
		}
	}
	for _, i := range order {
		if total >= want {
			break
		}
		p := mxPrompts[i]
		ids := g.encode(t, p.text)
		tp := ink0TracePrompt{ID: i, Suite: p.suite, PromptIDs: ids, EOSAt: -1}
		r.SetRouteRecordForTest(nil)
		tok := ink0Prefill(t, g, r, ids)
		r.SetRouteRecordForTest(hook)
		tp.GenIDs = []int{tok}
		var routes []byte
		h0, m0 := r.CacheStatsForTest()
		pos := len(ids)
		for k := 0; k < perPrompt && total+tp.RouteTokens < want; k++ {
			cur, owners = cur[:0], owners[:0]
			nxt, err := r.ForwardArgmax(slices.Clone(g.mc.EmbedResidentForTest(tok)), pos)
			if err != nil {
				t.Fatalf("prompt %d decode %d: %v", i, k, err)
			}
			if len(owners) != V || len(cur) != V*K {
				t.Fatalf("prompt %d decode %d: %d visits recorded (%d ids), want %d", i, k, len(owners), len(cur), V)
			}
			for l := range V {
				if owners[l] != visitOwner[l] {
					t.Fatalf("visit %d recorded the cache of visit %d, want %d", l, owners[l], visitOwner[l])
				}
			}
			routes = append(routes, cur...)
			tp.RouteTokens++
			pos++
			tok = nxt
			tp.GenIDs = append(tp.GenIDs, tok)
			if g.eos[tok] {
				tp.EOSAt = len(tp.GenIDs) - 1
				break
			}
		}
		h1, m1 := r.CacheStatsForTest()
		tp.Hits, tp.Misses = h1-h0, m1-m0
		tp.RoutesB64 = base64.StdEncoding.EncodeToString(routes)
		total += tp.RouteTokens
		out = append(out, tp)
		fmt.Fprintf(os.Stderr, "[ink0] trace prompt %d (%s): %d prompt tokens, %d traced (eos at %d), hit %.2f%%; %d of %d traced, elapsed %v (%s)\n",
			i, p.suite, len(ids), tp.RouteTokens, tp.EOSAt, 100*float64(tp.Hits)/float64(max(1, tp.Hits+tp.Misses)), total, want,
			time.Since(t0).Round(time.Second), boxState())
	}
	meta := map[string]any{
		"model": filepath.Base(os.Getenv("GOINFER_INK0_MODEL")), "quant": "int4", "backend": "cuda",
		"layers": V, "top_k": K, "experts": r.nE, "slots_per_layer": r.cacheSlots, "hidden": r.hidden,
		"visit_phys": visitPhys, "visit_cache_owner": visitOwner, "prompts": out,
		"routes_layout": "uint8 [route_tokens][layers=visits][top_k], rank order; row k is the decode forward of gen_ids[k]; " +
			"visits sharing visit_phys share one expert cache (owned by visit_cache_owner)",
	}
	f, err := os.Create(filepath.Join(g.out, "route-trace-"+g.tag+".json.gz"))
	if err != nil {
		t.Fatal(err)
	}
	zw := gzip.NewWriter(f)
	if err := json.NewEncoder(zw).Encode(meta); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(os.Stderr, "[ink0] wrote %s: %d prompts, %d traced tokens in %v\n", f.Name(), len(out), total, time.Since(t0).Round(time.Second))
}

// TestInk2KV16Gate is IS2 Part B's f16 KV gate for a real Inkling 2 checkpoint (goinfer-notes,
// measurements/inkling2-small-card-2026-12/is2b-kv16-registration.md): GOINFER_INK2_KV=f32 writes the reference (prefill each depth
// prompt, then 64 greedy positions, full logits saved); GOINFER_INK2_KV=f16 replays the reference's tokens teacher-forced and scores
// argmax flips and KL(p_f32 || p_f16) per position, running prompt 0 twice for the A/A check. A by-hand measurement: it skips without
// GOINFER_INK0_MODEL.
//
//	cd backend/cuda && GOINFER_HEAVY_TESTS=1 GOINFER_INK0_MODEL=<.gguf> GOINFER_INK2_KV=f32 ../../ink0.test -test.v -test.run '^TestInk2KV16Gate$' -test.timeout 90m
func TestInk2KV16Gate(t *testing.T) {
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_INK0_MODEL")
	if path == "" {
		t.Skip("GOINFER_INK0_MODEL unset: the IS2 f16 KV gate is a by-hand measurement, not a gate the suite runs")
	}
	kv := ink0Env("GOINFER_INK2_KV", "")
	if kv != "f32" && kv != "f16" {
		t.Fatalf("GOINFER_INK2_KV=%q: want f32 (the reference) or f16", kv)
	}
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	home, _ := os.UserHomeDir()
	out := ink0Env("GOINFER_INK0_OUT", filepath.Join(home, "goinfer-bench", "ink2", "kv16gate"))
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	nPrompts, depth := ink0EnvInt(t, "GOINFER_INK2_PROMPTS", 4), ink0EnvInt(t, "GOINFER_INK2_DEPTH", 3900)
	flags := []string{"-backend", "cuda", "-quant", "int4", "-direct-load", "-moe-cache-experts", "-moe-cache-slots", "38", "-kv", kv}
	opts := serveOptions(t, flags...)
	requireServeShaped(t, t, opts, flags...)
	fmt.Fprintf(os.Stderr, "[ink2kv] loading %s flags %v (%s)\n", path, flags, boxState())
	res, err := modelload.Load(context.Background(), modelload.Request{Spec: path, Opts: opts, DirectLoad: true, ExplicitQuant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer res.Model.Close()
	mc := res.Model
	r, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok || r.ink == nil || !r.cacheExperts {
		t.Fatalf("the C' Inkling 2 resident did not engage (ok %v)", ok)
	}
	if r.kvF16 != (kv == "f16") {
		t.Fatalf("VOID (precondition 1): asked for %s KV, the resident holds f16=%v", kv, r.kvF16)
	}
	var kvBytes int64
	if l, ok := r.dev.Leaser().(*deviceLedger); ok {
		kvBytes = l.Usage().ByLine["kv"]
	}
	p := r.ink.params
	fmt.Fprintf(os.Stderr, "[ink2kv] %s KV: ledger kv %d bytes (%.3f GiB); K rows L2-clipped to %g (|k| <= %g), V unit-RMS over hd %d (|v| <= %.2f); f16 max 65504\n",
		kv, kvBytes, float64(kvBytes)/(1<<30), p.qkClip, p.qkClip, p.hd, math.Sqrt(float64(p.hd)))
	// The ledger's kv line also scales with the pool the plan sized from free VRAM (slots, cap), so the per-position bytes are what
	// halve under f16; the registration's precondition 1 reads both.
	poolRows := int64(r.kvPools[kvGroupFull].Blocks()) * kvBlock
	var perPos int64
	for l := range r.layers {
		if Ly := &r.layers[l]; !Ly.noKV() && !Ly.kvShared {
			perPos += 2 * int64(Ly.kvDim) * int64(r.kvElem(l))
		}
	}
	fmt.Fprintf(os.Stderr, "[ink2kv] %s KV pool: %d conversation slots, cap %d, share %d positions, full pool %d rows (null block included), windowed %v; %d bytes per position over the KV layers\n",
		kv, r.kvSlotsN, r.ctxCap, r.kvShareCtx, poolRows, r.kvWin, perPos)
	if os.Getenv("GOINFER_INK2_PROBE") == "1" {
		return
	}

	tmpl, err := chat.Detect(chat.Meta{ChatTemplate: res.Tokenizer.ChatTemplate(), HasToken: res.Tokenizer.Has})
	if err != nil {
		t.Fatalf("chat template: %v", err)
	}
	docs := []string{"task-moe-streaming.md", "task-subsystems-2026-10.md", "task-forward-architecture-2026-10.md", "audit-2026-09-10.md"}
	if nPrompts > len(docs) {
		t.Fatalf("GOINFER_INK2_PROMPTS=%d: %d documents", nPrompts, len(docs))
	}
	prompt := func(doc string) []int {
		src, err := os.ReadFile(filepath.Join("..", "..", "docs", "completed", doc))
		if err != nil {
			t.Fatal(err)
		}
		text := string(src)
		n := min(len(text), depth*4)
		for range 16 {
			ids, err := res.Tokenizer.Encode(tmpl.Render("", []chat.Turn{{Role: "user", Content: "Summarize the following engineering notes as a numbered list of findings.\n\n" + text[:n]}}), false)
			if err != nil {
				t.Fatalf("encode: %v", err)
			}
			if len(ids) <= depth && len(ids) >= depth-8 {
				return ids
			}
			n = min(len(text), int(float64(n)*float64(depth-4)/float64(len(ids))))
		}
		t.Fatalf("%s: no prompt of %d-%d tokens", doc, depth-8, depth)
		return nil
	}
	const nPos = 64
	t0 := time.Now()
	// run prefills ids and returns the logits at the 64 positions after it: the greedy continuation when feed is nil, else feed's tokens.
	run := func(label string, ids, feed []int) (rows [][]float32, toks []int) {
		r.Reset()
		w := time.Now()
		for pos, id := range ids[:len(ids)-1] {
			if _, err := r.ForwardArgmax(slices.Clone(mc.EmbedResidentForTest(id)), pos); err != nil {
				t.Fatalf("%s: prefill pos %d: %v", label, pos, err)
			}
			if pos > 0 && pos%1000 == 0 {
				el := time.Since(w).Seconds()
				fmt.Fprintf(os.Stderr, "[ink2kv] %s: prefill %d/%d, %.0f s, about %.0f s left in this prompt\n", label, pos, len(ids), el, el/float64(pos)*float64(len(ids)-pos))
			}
		}
		pos, id := len(ids)-1, ids[len(ids)-1]
		for i := range nPos {
			lg, err := r.Forward(slices.Clone(mc.EmbedResidentForTest(id)), pos)
			if err != nil {
				t.Fatalf("%s: pos %d: %v", label, pos, err)
			}
			rows = append(rows, slices.Clone(lg))
			if feed != nil {
				id = feed[i]
			} else {
				id = hostArgmax(lg)
			}
			toks = append(toks, id)
			pos++
		}
		fmt.Fprintf(os.Stderr, "[ink2kv] %s: %d prompt tokens + %d positions in %.0f s (run total %.0f s)\n", label, len(ids), nPos, time.Since(w).Seconds(), time.Since(t0).Seconds())
		return rows, toks
	}
	refPath := func(i int) string { return filepath.Join(out, fmt.Sprintf("ref-p%d.bin.gz", i)) }
	type refFile struct {
		Doc    string `json:"doc"`
		Prompt []int  `json:"prompt"`
		Tokens []int  `json:"tokens"`
		Vocab  int    `json:"vocab"`
	}
	if kv == "f32" {
		for i, doc := range docs[:nPrompts] {
			ids := prompt(doc)
			rows, toks := run(fmt.Sprintf("ref %d/%d (%s)", i+1, nPrompts, doc), ids, nil)
			f, err := os.Create(refPath(i))
			if err != nil {
				t.Fatal(err)
			}
			zw := gzip.NewWriter(f)
			for _, row := range rows {
				if err := binary.Write(zw, binary.LittleEndian, row); err != nil {
					t.Fatal(err)
				}
			}
			if err := zw.Close(); err != nil {
				t.Fatal(err)
			}
			f.Close()
			b, _ := json.Marshal(refFile{Doc: doc, Prompt: ids, Tokens: toks, Vocab: len(rows[0])})
			if err := os.WriteFile(filepath.Join(out, fmt.Sprintf("ref-p%d.json", i)), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		b, _ := json.Marshal(map[string]any{"kv": kv, "ledger_kv_bytes": kvBytes, "qk_clip": p.qkClip, "hd": p.hd, "flags": flags})
		if err := os.WriteFile(filepath.Join(out, "ref-meta.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}

	// The f16 arm: score against the reference.
	logSoftmax := func(v []float32) []float64 {
		m := math.Inf(-1)
		for _, x := range v {
			m = math.Max(m, float64(x))
		}
		var s float64
		for _, x := range v {
			s += math.Exp(float64(x) - m)
		}
		ls := m + math.Log(s)
		o := make([]float64, len(v))
		for i, x := range v {
			o[i] = float64(x) - ls
		}
		return o
	}
	kl := func(ref, got []float32) float64 {
		lp, lq := logSoftmax(ref), logSoftmax(got)
		var d float64
		for i := range lp {
			if pi := math.Exp(lp[i]); pi > 0 {
				d += pi * (lp[i] - lq[i])
			}
		}
		return d
	}
	type promptScore struct {
		Doc     string    `json:"doc"`
		Depth   int       `json:"depth"`
		Flips   int       `json:"flips"`
		MeanKL  float64   `json:"mean_kl"`
		KL      []float64 `json:"kl"`
		FlipAt  []int     `json:"flip_at"`
		Differs int       `json:"positions_differing"`
	}
	var scores []promptScore
	var aaOK bool
	var flips, differAll int
	var klSum float64
	vacuous := false
	for i := range nPrompts {
		var ref refFile
		b, err := os.ReadFile(filepath.Join(out, fmt.Sprintf("ref-p%d.json", i)))
		if err != nil {
			t.Fatalf("no reference for prompt %d (run GOINFER_INK2_KV=f32 first): %v", i, err)
		}
		if err := json.Unmarshal(b, &ref); err != nil {
			t.Fatal(err)
		}
		f, err := os.Open(refPath(i))
		if err != nil {
			t.Fatal(err)
		}
		zr, err := gzip.NewReader(f)
		if err != nil {
			t.Fatal(err)
		}
		refRows := make([][]float32, nPos)
		for k := range refRows {
			refRows[k] = make([]float32, ref.Vocab)
			if err := binary.Read(zr, binary.LittleEndian, refRows[k]); err != nil {
				t.Fatal(err)
			}
		}
		f.Close()
		rows, _ := run(fmt.Sprintf("f16 %d/%d (%s)", i+1, nPrompts, ref.Doc), ref.Prompt, ref.Tokens)
		if i == 0 {
			again, _ := run("f16 A/A repeat of prompt 1", ref.Prompt, ref.Tokens)
			aaOK = true
			for k := range rows {
				for v := range rows[k] {
					if math.Float32bits(rows[k][v]) != math.Float32bits(again[k][v]) {
						aaOK = false
					}
				}
			}
		}
		s := promptScore{Doc: ref.Doc, Depth: len(ref.Prompt)}
		for k := range rows {
			d := kl(refRows[k], rows[k])
			s.KL = append(s.KL, d)
			s.MeanKL += d / nPos
			klSum += d
			if hostArgmax(rows[k]) != hostArgmax(refRows[k]) {
				s.Flips++
				s.FlipAt = append(s.FlipAt, k)
			}
			if !slices.Equal(rows[k], refRows[k]) {
				s.Differs++
			}
		}
		if s.Differs == 0 {
			vacuous = true
		}
		flips += s.Flips
		differAll += s.Differs
		fmt.Fprintf(os.Stderr, "[ink2kv] prompt %d (%s, depth %d): flips %d/%d at %v, mean KL %.6f nats, %d/%d positions differ\n",
			i+1, s.Doc, s.Depth, s.Flips, nPos, s.FlipAt, s.MeanKL, s.Differs, nPos)
		scores = append(scores, s)
	}
	meanKL := klSum / float64(nPrompts*nPos)
	verdict := func(v, pass, fail float64) string {
		switch {
		case v <= pass:
			return "PASS"
		case v > fail:
			return "FAIL"
		}
		return "parked"
	}
	// The registered rule: flips <= 7 of 256 PASS, >= 13 FAIL; mean KL <= 0.005 PASS, > 0.010 FAIL; scaled to the prompts run.
	scale := float64(nPrompts*nPos) / 256
	a, c := verdict(float64(flips), 7*scale, 12*scale), verdict(meanKL, 0.005, 0.010)
	overall := "parked"
	switch {
	case a == "FAIL" || c == "FAIL":
		overall = "FAIL"
	case a == "PASS" && c == "PASS":
		overall = "PASS"
	}
	if vacuous || !aaOK {
		overall = "VOID"
	}
	fmt.Fprintf(os.Stderr, "[ink2kv] VERDICT %s: (a) flips %d of %d -> %s; (b) mean KL %.6f nats -> %s; A/A bit-identical %v; every prompt differs %v; ledger kv %d bytes\n",
		overall, flips, nPrompts*nPos, a, meanKL, c, aaOK, !vacuous, kvBytes)
	b, _ := json.MarshalIndent(map[string]any{"verdict": overall, "flips": flips, "positions": nPrompts * nPos, "flips_verdict": a, "mean_kl": meanKL,
		"kl_verdict": c, "aa_bit_identical": aaOK, "vacuous": vacuous, "ledger_kv_bytes_f16": kvBytes, "prompts": scores, "flags": flags,
		"qk_clip": p.qkClip, "hd": p.hd, "positions_differing": differAll}, "", " ")
	if err := os.WriteFile(filepath.Join(out, "verdict.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
}
