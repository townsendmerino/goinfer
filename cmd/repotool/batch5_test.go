package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"math/rand"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// =============================================================================
// mem-darwin tests (port of scripts/test_mem_darwin.py)
// =============================================================================

const testVMStatSample = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    21329.
Pages active:                                 291538.
Pages inactive:                               272009.
Pages speculative:                             19195.
Pages throttled:                                   0.
Pages wired down:                             152356.
Pages purgeable:                               62696.
File-backed pages:                            211908.
Anonymous pages:                              370834.
Pages stored in compressor:                   596961.
Pages occupied by compressor:                 252621.
`

var testServeLogLines = strings.Split(`swap guard (load): armed for /m.giw: system swap +512 MB over baseline (the per-process reader is not armed: macOS has no per-process swap figure)
loading /m.giw
  fit: 2 KV slots at a 32768-token cap hold 1.8 GB KV (weights 1.1 GB, budget 5.0 GB, 3.3 GB left for a request's own prefill)
  KV plan: 2 conversations x 32768 positions (4 asked for; --ctx 32768)
  session reuse: on the GPU cache, 2 conversations kept resident; a memory guard may keep fewer
swap guard: armed — system swap +512 MB over baseline (the per-process reader is not armed: macOS has no per-process swap figure)
listening on 127.0.0.1:18297
swap guard: baseline 1.23 GB (system swap)
swap guard: TRIPPED — system swap grew 0.95 GB over baseline (2.18 GB used now); refusing new requests until it recovers`, "\n")

// TestFakeServeHelper runs a tiny HTTP server as a subprocess for TestMemDarwin.
func TestFakeServeHelper(t *testing.T) {
	if os.Getenv("REPOTOOL_FAKE_SERVE") != "1" {
		return
	}
	var args []string
	for i, a := range os.Args {
		if a == "--" {
			args = os.Args[i+1:]
			break
		}
	}
	addr := ""
	for i := 0; i < len(args)-1; i++ {
		if args[i] == "-addr" {
			addr = args[i+1]
		}
	}
	recPath := os.Getenv("FAKE_SERVE_RECORD")
	appendRec := func(v any) {
		if recPath == "" {
			return
		}
		f, err := os.OpenFile(recPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err == nil {
			b, _ := json.Marshal(v)
			_, _ = f.Write(append(b, '\n'))
			_ = f.Close()
		}
	}
	appendRec(map[string]any{"started": args})
	if os.Getenv("FAKE_SERVE_EXIT") != "" {
		fmt.Println("fit: refused: this machine currently has 1.0 GB of memory available")
		os.Exit(3)
	}
	fmt.Println("swap guard (load): armed for m: system swap +512 MB over baseline")
	fmt.Println("  fit: 2 KV slots at a 32768-token cap hold 1.8 GB KV (weights 1.1 GB, budget 5.0 GB)")
	fmt.Println("  KV plan: 2 conversations x 32768 positions")

	// A request whose prompt starts with FAKE_SERVE_HANG_PROMPT is never answered, and every other one gets the 503. It is
	// picked by prompt, not arrival order: a client can give up on a request before this server has counted it.
	hangPrompt := os.Getenv("FAKE_SERVE_HANG_PROMPT")

	var mu sync.Mutex
	reqCount := 0
	reqDelayS := 0.25
	if v := os.Getenv("FAKE_SERVE_REQ_S"); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			reqDelayS = f
		}
	}
	refuseAfter, _ := time.ParseDuration(os.Getenv("FAKE_SERVE_503_AFTER")) // unset: at once

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body struct {
			Messages []struct {
				Content any `json:"content"`
			} `json:"messages"`
		}
		_ = json.Unmarshal(raw, &body)
		c := ""
		if len(body.Messages) > 0 {
			if s, ok := body.Messages[0].Content.(string); ok {
				c = s
			} else {
				b, _ := json.Marshal(body.Messages[0].Content)
				c = string(b)
			}
		}
		h := fnv.New64a()
		_, _ = h.Write([]byte(c))
		head := c
		if len(head) > 80 {
			head = head[:80]
		}
		appendRec(map[string]any{"len": len(c), "head": head, "hash": h.Sum64()})

		mu.Lock()
		reqCount++
		n := reqCount
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		const tripped = "swap guard: TRIPPED — system swap grew 0.95 GB over baseline (2.18 GB used now)"
		switch {
		case hangPrompt != "" && strings.HasPrefix(c, hangPrompt):
			fmt.Println(tripped)
			<-r.Context().Done() // only the client giving up ends it
		case hangPrompt == "" && n == 1:
			fmt.Println(tripped)
			time.Sleep(time.Duration(reqDelayS * float64(time.Second)))
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"goinfer"}}],"usage":{"prompt_tokens":20189}}`))
		default:
			time.Sleep(refuseAfter)
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":"halted","reason":"swap guard tripped"}`))
		}
	})

	_ = http.ListenAndServe(addr, mux)
	os.Exit(0)
}

type fakeMDBox struct {
	mu   sync.Mutex
	swap *float64
	load float64
	n    int
}

func newFakeMDBox(swap *float64, load float64) *fakeMDBox {
	return &fakeMDBox{swap: swap, load: load}
}

func f64ptr(v float64) *float64 { return &v }

func (b *fakeMDBox) Loadavg() []float64 { return []float64{b.load, 2.0, 2.5} }
func (b *fakeMDBox) SwapUsedMiB() *float64 {
	return b.swap
}
func (b *fakeMDBox) Pages() map[string]float64 {
	b.mu.Lock()
	b.n++
	n := b.n
	b.mu.Unlock()
	return map[string]float64{
		"wired_MiB":       2000.0 + float64(10*n),
		"file_backed_MiB": 3000.0 + float64(n),
		"free_MiB":        500.0,
		"compressor_MiB":  100.0,
	}
}
func (b *fakeMDBox) Hostmem(args ...string) string {
	if len(args) > 0 && args[0] == "-pid" {
		return fmt.Sprintf("resident 100 internal 50 compressed %d compressed_peak %d phys_footprint %d",
			1<<20, 2<<20, 2453<<20)
	}
	if len(args) == 1 && args[0] == "-v" {
		return "physical 16.00 GiB, available 7.51 (level 50%); reclaimable 2.57 (free 0.07, file-backed 2.48)"
	}
	if len(args) == 1 && args[0] == "-mb" {
		return "7690"
	}
	if len(args) == 2 && args[0] == "-reclaimable" && args[1] == "-mb" {
		return "2631"
	}
	return ""
}

func mdFreePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}

func TestMemDarwin(t *testing.T) {
	var textBuilder strings.Builder
	for i := 0; i < 400; i++ {
		fmt.Fprintf(&textBuilder, "line %d of the prompt\n", i)
	}
	sampleText := textBuilder.String()

	t.Run("parsers", func(t *testing.T) {
		got := mdParseVMStat(testVMStatSample)
		if got == nil || got["wired_MiB"] != mdRound1(152356*16384.0/mdMiB) || got["file_backed_MiB"] != mdRound1(211908*16384.0/mdMiB) {
			t.Fatalf("vm_stat = %+v", got)
		}
		if mdParseVMStat(strings.ReplaceAll(testVMStatSample, "File-backed pages", "File pages")) != nil {
			t.Fatal("expected nil on missing field")
		}
		if mdParseVMStat("") != nil {
			t.Fatal("expected nil on empty")
		}
		la := mdParseLoadavg("{ 3.66 4.16 4.05 }\n")
		if len(la) != 3 || la[0] != 3.66 || la[1] != 4.16 || la[2] != 4.05 {
			t.Fatalf("loadavg = %v", la)
		}
		if mdParseLoadavg("") != nil {
			t.Fatal("expected nil loadavg")
		}
		sw := mdParseSwapUsedMiB("total = 2048.00M  used = 733.25M  free = 1314.75M  (encrypted)")
		if sw == nil || *sw != 733.25 {
			t.Fatalf("swap = %v", sw)
		}
		if mdParseSwapUsedMiB("") != nil {
			t.Fatal("expected nil swap")
		}
		tk := mdParseTask("resident 1 internal 2 compressed 3 compressed_peak 4 phys_footprint 5")
		if tk["resident"] != 1 || tk["phys_footprint"] != 5 {
			t.Fatalf("task = %+v", tk)
		}
		if v := mdIntOrNone("7690\n"); v == nil || *v != 7690 {
			t.Fatalf("int = %v", v)
		}
		if mdIntOrNone("") != nil {
			t.Fatal("expected nil int")
		}
		gl := mdGuardLines(testServeLogLines)
		if len(gl) != 6 || !strings.HasPrefix(gl[0], "swap guard (load): armed") || !strings.HasPrefix(gl[len(gl)-1], "swap guard: TRIPPED") {
			t.Fatalf("guard lines = %v", gl)
		}
		sp := mdSecondPrompt(sampleText)
		if len(sp) != len(sampleText)+2 || sp[:100] == sampleText[:100] {
			t.Fatal("second prompt invariant violated")
		}
		if mdStartRefusal(newFakeMDBox(f64ptr(1200), 1.5), 2048, 4) != "" {
			t.Fatal("expected no refusal")
		}
		if !strings.Contains(mdStartRefusal(newFakeMDBox(f64ptr(3000), 1.5), 2048, 4), "system swap 3000") {
			t.Fatal("expected swap refusal")
		}
		if !strings.Contains(mdStartRefusal(newFakeMDBox(f64ptr(1200), 6.6), 2048, 4), "load1 6.6") {
			t.Fatal("expected load refusal")
		}
		if mdStartRefusal(newFakeMDBox(f64ptr(3000), 6.6), -1, -1) != "" {
			t.Fatal("negative limits should waive")
		}
		if !strings.Contains(mdStartRefusal(newFakeMDBox(nil, 1.5), 2048, 4), "system swap None") {
			t.Fatal("unreadable swap should refuse")
		}
	})

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	serveCmd := []string{exe, "-test.run=^TestFakeServeHelper$", "--"}

	runCell := func(t *testing.T, name string, reqTimeout, req2Timeout time.Duration) (map[string]any, string) {
		t.Helper()
		dir := t.TempDir()
		recPath := filepath.Join(dir, "record.jsonl")
		t.Setenv("REPOTOOL_FAKE_SERVE", "1")
		t.Setenv("FAKE_SERVE_RECORD", recPath)
		outDir := filepath.Join(dir, "out")
		_ = os.MkdirAll(outDir, 0o755)
		var logBuf bytes.Buffer
		rec := mdRunCell(mdCellOpts{
			name:        name,
			serveCmd:    serveCmd,
			box:         newFakeMDBox(f64ptr(1200), 1.5),
			text:        sampleText,
			port:        mdFreePort(t),
			outDir:      outDir,
			gap:         200 * time.Millisecond,
			interval:    50 * time.Millisecond,
			reqTimeout:  reqTimeout,
			req2Timeout: req2Timeout,
			settle:      50 * time.Millisecond,
			modelPath:   "/m.giw",
			extra:       []string{"-ctx", "32768"},
			logOut:      &logBuf,
		})
		return rec, recPath
	}

	readBodies := func(t *testing.T, recPath string) []map[string]any {
		t.Helper()
		raw, err := os.ReadFile(recPath)
		if err != nil {
			t.Fatal(err)
		}
		var out []map[string]any
		for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
			if strings.Contains(ln, `"len"`) {
				var m map[string]any
				_ = json.Unmarshal([]byte(ln), &m)
				out = append(out, m)
			}
		}
		return out
	}

	t.Run("cellRecordsRequestsGuardLinesAndDeltas", func(t *testing.T) {
		t.Setenv("FAKE_SERVE_EXIT", "")
		t.Setenv("FAKE_SERVE_REQ_S", "0.25")
		rec, recPath := runCell(t, "metal:1.5b", 15*time.Second, 0)
		r1 := rec["request1"].(map[string]any)
		r2 := rec["request2"].(map[string]any)
		if r1["status"] != 200 || r2["status"] != 503 {
			t.Fatalf("statuses: r1=%+v r2=%+v", r1, r2)
		}
		if !strings.Contains(r2["body"].(string), "halted") {
			t.Fatalf("r2 body = %v", r2["body"])
		}
		if rec["server_alive_after"] != true {
			t.Fatal("expected server_alive_after=true")
		}
		bodies := readBodies(t, recPath)
		if len(bodies) != 2 || int(bodies[0]["len"].(float64))+2 != int(bodies[1]["len"].(float64)) {
			t.Fatalf("bodies = %+v", bodies)
		}
		if bodies[0]["head"] == bodies[1]["head"] {
			t.Fatal("request 2 must have different prefix")
		}
		pts := rec["points"].([]map[string]any)
		if len(pts) != 5 || pts[0]["label"] != "before" || pts[4]["label"] != "after request 2" {
			t.Fatalf("points = %+v", pts)
		}
		peaks := rec["peaks"].(map[string]any)
		if peaks["phys_footprint_MiB"] != int64(2453) || peaks["compressed_peak_MiB"] != int64(2) {
			t.Fatalf("peaks = %+v", peaks)
		}
		gl := rec["guard_lines"].([]map[string]any)
		stampRe := regexp.MustCompile(`^\d\d:\d\d:\d\d$`)
		tripped := 0
		for _, g := range gl {
			if strings.Contains(g["line"].(string), "TRIPPED") {
				tripped++
				if !stampRe.MatchString(g["t"].(string)) {
					t.Fatalf("bad guard timestamp: %v", g["t"])
				}
			}
		}
		if tripped != 1 {
			t.Fatalf("expected 1 TRIPPED guard line, got %d (%+v)", tripped, gl)
		}
	})

	t.Run("requestPastTimeoutRecordedAsHang", func(t *testing.T) {
		t.Setenv("FAKE_SERVE_EXIT", "")
		// Request 1 is never answered, so it times out however fast the machine is. Request 2's 503 comes later than request
		// 1's budget allows, and its own budget only has to catch a real hang.
		firstLine, _, _ := strings.Cut(sampleText, "\n")
		t.Setenv("FAKE_SERVE_HANG_PROMPT", firstLine)
		t.Setenv("FAKE_SERVE_503_AFTER", "500ms")
		rec, _ := runCell(t, "metal:1.5b", 300*time.Millisecond, time.Minute)
		r1 := rec["request1"].(map[string]any)
		r2 := rec["request2"].(map[string]any)
		if r1["status"] != nil || !strings.Contains(strings.ToLower(r1["error"].(string)), "deadline") && !strings.Contains(strings.ToLower(r1["error"].(string)), "timeout") {
			t.Fatalf("expected timeout in r1, got %+v", r1)
		}
		if r2["status"] != 503 {
			t.Fatalf("expected r2=503, got %+v", r2)
		}
	})

	t.Run("serverExitRecordedAsVoidWithLog", func(t *testing.T) {
		t.Setenv("FAKE_SERVE_EXIT", "1")
		rec, _ := runCell(t, "metal:1.5b", 10*time.Second, 0)
		if !strings.Contains(rec["void"].(string), "did not come up (exit 3)") {
			t.Fatalf("void = %v", rec["void"])
		}
		tail := strings.Join(rec["log_tail"].([]string), "\n")
		if !strings.Contains(tail, "1.0 GB of memory available") {
			t.Fatalf("log_tail = %s", tail)
		}
	})

	t.Run("towerCellSendsTwoDifferentImages", func(t *testing.T) {
		t.Setenv("FAKE_SERVE_EXIT", "")
		t.Setenv("FAKE_SERVE_REQ_S", "0.1")
		rec, recPath := runCell(t, "tower:qwen3vl-2b", 15*time.Second, 0)
		r1 := rec["request1"].(map[string]any)
		r2 := rec["request2"].(map[string]any)
		if r1["status"] != 200 || r2["status"] != 503 {
			t.Fatalf("r1=%+v r2=%+v", r1, r2)
		}
		bodies := readBodies(t, recPath)
		if len(bodies) != 2 || bodies[0]["hash"] == bodies[1]["hash"] || !strings.Contains(bodies[0]["head"].(string), "image_url") {
			t.Fatalf("tower bodies = %+v", bodies)
		}
	})

	t.Run("startRuleRefusesBeforeLoading", func(t *testing.T) {
		dir := t.TempDir()
		outDir := filepath.Join(dir, "out")
		var outBuf, errBuf bytes.Buffer
		rc := runMemDarwinWith(
			[]string{"--serve", "/nonexistent-serve", "--out", outDir, "--repo", ccRepoRoot(), "--cell", "metal:1.5b"},
			newFakeMDBox(f64ptr(3000), 1.5),
			&outBuf,
			&errBuf,
		)
		if rc != mdRetryRC {
			t.Fatalf("expected rc=%d, got %d (%s)", mdRetryRC, rc, errBuf.String())
		}
		raw, err := os.ReadFile(filepath.Join(outDir, "cell-metal-1.5b.json"))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(raw), "system swap 3000") {
			t.Fatalf("refused json = %s", raw)
		}
	})
}

// =============================================================================
// power tests (port of scripts/test_power.py)
// =============================================================================

func approxEq(t *testing.T, got, want, tol float64, label string) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Fatalf("%s: got %.10f, want %.10f (tol %g)", label, got, want, tol)
	}
}

func runPowerTest(args ...string) (int, string, string) {
	var out, errOut bytes.Buffer
	rc := runPowerWith(args, &out, &errOut)
	return rc, out.String(), errOut.String()
}

func TestPower_distributionsAndTextbook(t *testing.T) {
	approxEq(t, powerZ(0.975), 1.959964, 1e-6, "z(0.975)")
	approxEq(t, powerZ(0.8), 0.841621, 1e-6, "z(0.8)")

	for _, tc := range []struct {
		df   int
		want float64
	}{{1, 12.7062}, {2, 4.3027}, {5, 2.5706}, {10, 2.2281}, {30, 2.0423}} {
		approxEq(t, powerTPPF(0.975, tc.df), tc.want, 1e-4, fmt.Sprintf("t_ppf(0.975,%d)", tc.df))
	}
	approxEq(t, powerTPPF(0.8, 10), 0.8791, 1e-4, "t_ppf(0.8,10)")

	for _, df := range []int{1, 3, 10, 50} {
		approxEq(t, powerNCTSF(2.0, df, 0.0), 1.0-powerTCDF(2.0, df), 1e-7, fmt.Sprintf("nct_sf(2,%d,0)", df))
	}

	k := math.Pow(1.959964+0.841621, 2)
	approxEq(t, powerNNormal(1.0, 1.0, 0.05, 0.8, true, false), k, 1e-3, "n_normal paired d=1")
	approxEq(t, powerNNormal(1.0, 0.5, 0.05, 0.8, true, false), 31.395, 1e-2, "n_normal paired d=0.5")
	approxEq(t, powerNNormal(1.0, 0.5, 0.05, 0.8, false, false), 62.791, 1e-2, "n_normal unpaired d=0.5")
	approxEq(t, powerNNormal(1.0, 1.0, 0.05, 0.8, true, true), 6.1826, 1e-3, "n_normal one-sided d=1")

	for _, tc := range []struct {
		d      float64
		paired bool
		want   int
	}{
		{0.5, true, 34}, {0.8, true, 15}, {0.2, true, 199},
		{0.5, false, 64}, {0.8, false, 26}, {0.2, false, 394},
	} {
		n, _, ok := powerSolveN(1.0, tc.d, 0.05, 0.8, tc.paired, false, 0)
		if !ok || n != tc.want {
			t.Fatalf("d=%g paired=%v: got (%d,%v), want %d", tc.d, tc.paired, n, ok, tc.want)
		}
	}
	approxEq(t, powerAt(34, 1.0, 0.5, 0.05, true, false), 0.8078, 1e-3, "powerAt(34)")
	approxEq(t, powerAt(64, 1.0, 0.5, 0.05, false, false), 0.8015, 1e-3, "powerAt(64)")

	rc, out, _ := runPowerTest("served-decode", "x/y/z/d1", "--bar", "0.97", "--paired", "--sd", "0.01")
	n, _, _ := powerSolveN(0.01, math.Log(1.0/0.97), 0.05, 0.8, true, false, 0)
	if rc != 0 || !strings.Contains(out, fmt.Sprintf("N = %d paired blocks", n)) {
		t.Fatalf("rc=%d out=%s", rc, out)
	}
}

func TestPower_evaluationAndECE(t *testing.T) {
	approxEq(t, powerBinomialSE(0.9, 400), 0.015, 1e-6, "binomial_se")
	if got := powerBinomialN(0.9, 0.015, nil); got != 400 {
		t.Fatalf("binomial_n = %d, want 400", got)
	}
	rc, out, _ := runPowerTest("binomial", "--p", "0.9", "--half-width", "0.015")
	if rc != 0 || !strings.Contains(out, "N = 400 for it to be one SE") || !strings.Contains(out, "N = 1537 for it to be the 95% half-width") {
		t.Fatalf("rc=%d out=%s", rc, out)
	}
	rc, out, _ = runPowerTest("binomial", "--p", "0.9", "--n", "400")
	if rc != 0 || !strings.Contains(out, "SE = 0.0150 (1.50 points)") || !strings.Contains(out, "half-width = 0.0294 (2.94 points)") {
		t.Fatalf("rc=%d out=%s", rc, out)
	}

	rc, out, _ = runPowerTest("binomial", "--p", "0.9", "--stratum", "9767:400", "--stratum", "3219:400", "--stratum", "72:72")
	if rc != 0 || !strings.Contains(out, "SE of the weighted proportion = 0.0118") {
		t.Fatalf("rc=%d out=%s", rc, out)
	}

	p, b, n := 0.9, 15, 872
	want := math.Sqrt(2/math.Pi) * math.Sqrt(p*(1-p)*float64(b)/float64(n))
	approxEq(t, powerECEFloor(p, b, n), want, 1e-12, "ece_floor")
	nf := powerECEN(p, b, 0.02)
	if powerECEFloor(p, b, nf) > 0.02 || powerECEFloor(p, b, nf-1) <= 0.02 {
		t.Fatalf("ece_n=%d bounds failed", nf)
	}
	lo, hi := powerECESDBounds(p, n)
	if lo >= hi {
		t.Fatalf("lo=%g >= hi=%g", lo, hi)
	}

	// Monte Carlo check for ECE floor.
	rng := rand.New(rand.NewSource(20260928))
	mcP, mcB, mcN, reps := 0.9, 4, 800, 400
	per := mcN / mcB
	tot := 0.0
	for r := 0; r < reps; r++ {
		e := 0.0
		for bi := 0; bi < mcB; bi++ {
			hits := 0
			for i := 0; i < per; i++ {
				if rng.Float64() < mcP {
					hits++
				}
			}
			e += (float64(per) / float64(mcN)) * math.Abs(float64(hits)/float64(per)-mcP)
		}
		tot += e
	}
	mc := tot / float64(reps)
	fl := powerECEFloor(mcP, mcB, mcN)
	approxEq(t, mc, fl, 0.1*fl, "ece monte carlo")
}

func TestPower_cannotResolveAndRegistry(t *testing.T) {
	rc, out, _ := runPowerTest("served-decode", "x/y/z/d1", "--bar", "0.97", "--paired", "--sd", "0.01", "--floor", "0.035")
	if rc != powerExitUnresolvable || !strings.Contains(out, "CANNOT RESOLVE at any N") {
		t.Fatalf("rc=%d out=%s", rc, out)
	}
	rc, out, _ = runPowerTest("served-decode", "x/y/z/d1", "--bar", "0.99", "--paired", "--sd", "0.05", "--max-n", "12")
	if rc != powerExitUnresolvable || !strings.Contains(out, "CANNOT RESOLVE at a feasible N (max N 12") {
		t.Fatalf("rc=%d out=%s", rc, out)
	}
	rc1, out1, _ := runPowerTest("served-decode", "x/y/z/d1", "--bar", "0.97", "--paired", "--sd", "0.01", "--floor", "0.016")
	rc2, out2, _ := runPowerTest("served-decode", "x/y/z/d1", "--bar", "0.97", "--paired", "--sd", "0.01", "--floor", "0.016", "--worst-case")
	if rc1 != 0 || rc2 != powerExitUnresolvable {
		t.Fatalf("worst-case: rc1=%d (%s) rc2=%d (%s)", rc1, out1, rc2, out2)
	}

	// Custom scratch registry tests.
	regPath := filepath.Join(t.TempDir(), "reg.json")
	regJSON := `{
		"instruments": {"served-decode": {"max_n": 20}, "inproc-kernel": {"max_n": 60}},
		"entries": [
			{"id": "aa-pooled", "instrument": "served-decode",
			 "cell": {"machine": "nobara", "backend": "cuda", "model": "*", "depth": "*"},
			 "provenance": "direct-aa", "sd": 0.008, "sd_kind": "paired_log_ratio", "floor": 0.0, "n": 20,
			 "statistic": "RMS", "unit": "block", "estimator": "rms_log_about_0",
			 "values": [1.008, 0.992], "source": [{"path": "x.md", "line": 1}]},
			{"id": "inf-7b", "instrument": "served-decode",
			 "cell": {"machine": "nobara", "backend": "cuda", "model": "7B", "depth": "d128"},
			 "provenance": "model-inference", "sd": 0.004, "sd_kind": "arm_log_level", "floor": 0.0, "n": 14,
			 "statistic": "components", "unit": "cell", "source": [{"commit": "abc"}]},
			{"id": "bits", "instrument": "inproc-kernel",
			 "cell": {"machine": "mac", "backend": "metal", "model": "*", "depth": "*"},
			 "provenance": "floor-only", "sd": null, "statistic": "bit-identical", "source": []}
		]
	}`
	_ = os.WriteFile(regPath, []byte(regJSON), 0o644)

	rc, out, errStr := runPowerTest("--registry", regPath, "served-decode", "mac/cpu/7B/d128", "--bar", "0.97", "--paired")
	if rc != powerExitUsage || !strings.Contains(errStr, "registry miss") || out != "" {
		t.Fatalf("miss: rc=%d out=%q err=%q", rc, out, errStr)
	}
	rc, _, errStr = runPowerTest("--registry", regPath, "inproc-kernel", "mac/metal/1.5B/d128", "--bar", "0.97", "--paired")
	if rc != powerExitUsage || !strings.Contains(errStr, "floor-only entries cover it: bits") {
		t.Fatalf("floor-only: rc=%d err=%q", rc, errStr)
	}
	rc, _, errStr = runPowerTest("--registry", regPath, "served-nothing", "a/b/c/d", "--bar", "0.97")
	if rc != powerExitUsage || !strings.Contains(errStr, "unknown instrument") {
		t.Fatalf("unknown inst: rc=%d err=%q", rc, errStr)
	}
	rc, _, errStr = runPowerTest("--registry", regPath, "served-decode", "nobara/cuda/0.5B/d128", "--bar", "0.97")
	if rc != powerExitUsage || !strings.Contains(errStr, "paired statistic") {
		t.Fatalf("unpaired: rc=%d err=%q", rc, errStr)
	}
	reg, err := powerLoadRegistry(regPath)
	if err != nil {
		t.Fatal(err)
	}
	q, _ := powerParseCell("nobara/cuda/7B/d128")
	e, others, err := powerLookup(reg, "served-decode", q, "")
	if err != nil || e.ID != "aa-pooled" || len(others) != 1 || others[0].ID != "inf-7b" {
		t.Fatalf("lookup: e=%s others=%+v err=%v", e.ID, others, err)
	}
	sd, _, err := powerEntrySD(others[0], true)
	if err != nil {
		t.Fatal(err)
	}
	approxEq(t, sd, 0.004*math.Sqrt2, 1e-12, "arm_log_level paired sd")
}

func TestPower_committedRegistryAndFidelity(t *testing.T) {
	rc, out, errStr := runPowerTest("verify")
	if rc != 0 {
		t.Fatalf("verify failed: rc=%d out=%s err=%s", rc, out, errStr)
	}
	regPath := filepath.Join(ccRepoRoot(), "docs", "measurements", "noise-registry.json")
	reg, err := powerLoadRegistry(regPath)
	if err != nil {
		t.Fatal(err)
	}
	seen := make(map[string]bool)
	recomputed := 0
	for _, e := range reg.Entries {
		if seen[e.ID] {
			t.Fatalf("duplicate entry id %q", e.ID)
		}
		seen[e.ID] = true
		if _, ok := reg.Instruments[e.Instrument]; !ok {
			t.Fatalf("%s: unknown instrument %q", e.ID, e.Instrument)
		}
		if _, ok := powerProvenanceRank[e.Provenance]; !ok {
			t.Fatalf("%s: unknown provenance %q", e.ID, e.Provenance)
		}
		if len(e.Source) == 0 || e.Statistic == "" {
			t.Fatalf("%s: missing source or statistic", e.ID)
		}
		if e.SD != nil {
			if e.SDKind != "paired_log_ratio" && e.SDKind != "arm_log_level" {
				t.Fatalf("%s: bad sd_kind %q", e.ID, e.SDKind)
			}
			if *e.SD <= 0 {
				t.Fatalf("%s: sd <= 0", e.ID)
			}
		}
		if r, err := powerRecomputeSD(e); err != nil {
			t.Fatalf("%s: %v", e.ID, err)
		} else if r != nil {
			recomputed++
			approxEq(t, *r, *e.SD, 5e-5, e.ID)
		}
	}
	if recomputed <= 5 {
		t.Fatalf("expected > 5 recomputable entries, got %d", recomputed)
	}

	// Fidelity & worstcase subcommands.
	rc, out, _ = runPowerTest("worstcase", "--rate", "0.10")
	if rc != 0 || !strings.Contains(out, "29 prompts") {
		t.Fatalf("worstcase rate: rc=%d out=%s", rc, out)
	}
	rc, out, _ = runPowerTest("worstcase", "--prompts", "10")
	if rc != 0 || !strings.Contains(out, "0.259") {
		t.Fatalf("worstcase prompts: rc=%d out=%s", rc, out)
	}
	rc, out, _ = runPowerTest("fidelity", "--agree-sd", "3.0", "--kl-cv", "0.15")
	nAgree, _, _ := powerSolveN(3.0, 1.0, 0.05, 0.8, true, true, 400)
	nKL, _, _ := powerSolveN(0.15, 0.10, 0.05, 0.8, true, true, 400)
	if rc != 0 || !strings.Contains(out, fmt.Sprintf("agreement  margin 1pts: %d prompts", nAgree)) ||
		!strings.Contains(out, fmt.Sprintf("KL ratio   margin 0.1: %d prompts", nKL)) ||
		!strings.Contains(out, fmt.Sprintf("prompts for the gate: %d pooled", max(nAgree, nKL))) {
		t.Fatalf("fidelity: rc=%d out=%s", rc, out)
	}
	rc, out, _ = runPowerTest("fidelity", "--agree-sd", "40", "--kl-cv", "0.1", "--max-prompts", "50")
	if !strings.Contains(out, "cannot resolve within 50 prompts") {
		t.Fatalf("fidelity unresolvable: rc=%d out=%s", rc, out)
	}

	posFile := filepath.Join(t.TempDir(), "pos.jsonl")
	var lines []string
	for _, tc := range []struct {
		pid         string
		cand, exact [2]bool
		kc, ke      [2]float64
	}{
		{"p0", [2]bool{true, true}, [2]bool{true, false}, [2]float64{0.02, 0.02}, [2]float64{0.01, 0.01}},
		{"p1", [2]bool{true, false}, [2]bool{false, true}, [2]float64{0.03, 0.03}, [2]float64{0.03, 0.03}},
	} {
		for i := 0; i < 2; i++ {
			b1, _ := json.Marshal(map[string]any{"cell": "c", "prompt": tc.pid, "pos": i, "arm": "candidate", "agree": tc.cand[i], "hard_flip": false, "kl": tc.kc[i]})
			b2, _ := json.Marshal(map[string]any{"cell": "c", "prompt": tc.pid, "pos": i, "arm": "exact", "agree": tc.exact[i], "hard_flip": false, "kl": tc.ke[i]})
			lines = append(lines, string(b1), string(b2))
		}
	}
	_ = os.WriteFile(posFile, []byte(strings.Join(lines, "\n")+"\n"), 0o644)
	sd, cv, nP, err := powerFidelitySpreads(posFile)
	if err != nil || nP != 2 {
		t.Fatalf("spreads: err=%v n=%d", err, nP)
	}
	approxEq(t, sd, math.Sqrt(25*25+25*25), 1e-9, "agree sd")
	r0, r1 := 0.02-1.25*0.01, 0.03-1.25*0.03
	rm := (r0 + r1) / 2
	wantCV := math.Sqrt((r0-rm)*(r0-rm)+(r1-rm)*(r1-rm)) / 0.02
	approxEq(t, cv, wantCV, 1e-9, "kl cv")
}
