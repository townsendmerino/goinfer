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
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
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
// the MTP acceptance read (scripts/mx_route_replay.py, scripts/mx_mtp_accept.py). Both load the model the way serve does with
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
