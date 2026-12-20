package serveapp

import (
	"fmt"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func bannerLine(lines []string, prefix string) string {
	for _, l := range lines {
		if strings.HasPrefix(l, prefix) {
			return l
		}
	}
	return ""
}

// TestBanner_sessionReuseMatchesTheDecodePath: the banner may claim prefix reuse ONLY when the server would
// actually use it. decoder.Generate engages the resident DecodeRunner only when there is no session commit and
// no prefix reuse (loadedModel.drive): the resident KV lives on the GPU and a session's prefix cache is
// CPU-side, so a resident model re-prefills every turn whatever --kv-sessions says. A banner reporting
// "session reuse: on" there would tell an agent-loop author the opposite of what their latency will do.
func TestBanner_sessionReuseMatchesTheDecodePath(t *testing.T) {
	for _, tc := range []struct {
		name       string
		resident   bool
		reuseOff   bool // GOINFER_NO_RESIDENT_REUSE
		kvSessions int
		wantReuse  bool
		kvSlots    int  // resident KV slots allocated (MC1); 0/1 = one conversation
		byDefault  bool // -kv-sessions not given (E-P09: Metal keeps 2 then)
	}{
		// A resident model reuses the most recent conversation's prefix on the device (decoder/resident_reuse.go);
		// the CPU session LRU does not apply to it, so --kv-sessions does not change the answer.
		{"resident, sessions configured", true, false, 4, true, 0, false},
		{"resident, sessions off", true, false, 0, true, 0, false},
		{"resident, resident reuse switched off", true, true, 4, false, 0, false},
		{"staged, sessions configured", false, false, 4, true, 0, false},
		{"staged, sessions off", false, false, 0, false, 0, false},
		{"resident, 4 KV slots", true, false, 4, true, 4, false},
		{"resident, 4 asked, guard allowed 2", true, false, 4, true, 2, false},
		{"resident, -kv-sessions not given, Metal's default 2", true, false, 4, true, 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lines := modelBannerFrom(bannerFacts{Resident: tc.resident, ResidentReuseOff: tc.reuseOff, HasTemplate: true, KVSlots: tc.kvSlots, DecodePath: "metal-resident (int4)"}, config{kvSessions: tc.kvSessions, kvSessionsSet: !tc.byDefault})
			line := bannerLine(lines, "session reuse:")
			if line == "" {
				t.Fatal("no session-reuse line in the banner")
			}
			saysOn := !strings.Contains(line, "OFF")
			if saysOn != tc.wantReuse {
				t.Errorf("banner says %q, want reuse=%v", line, tc.wantReuse)
			}
			// On the resident path reuse is ONE conversation; the line must say so, or an operator
			// running several agents expects the LRU's behaviour and gets full re-prefills.
			if tc.resident && tc.wantReuse && tc.kvSlots <= 1 && (!strings.Contains(line, "one conversation") || !strings.Contains(line, "re-prefills")) {
				t.Errorf("resident reuse must say it covers one conversation and what switching costs, got %q", line)
			}
			// With several resident KV slots (MC1) it must say how many, and name the clamp when the guard allowed fewer.
			if tc.resident && tc.kvSlots > 1 {
				if !strings.Contains(line, fmt.Sprintf("%d conversations", tc.kvSlots)) {
					t.Errorf("resident with %d KV slots must say so, got %q", tc.kvSlots, line)
				}
				if tc.kvSessions > tc.kvSlots && !tc.byDefault && !strings.Contains(line, fmt.Sprintf("allowed %d", tc.kvSlots)) {
					t.Errorf("a clamped slot count must be named, got %q", line)
				}
				// Fewer slots than -kv-sessions' default, with the flag not given: the line must not blame the memory guard
				// alone, and must say how to ask for more.
				if tc.byDefault && tc.kvSessions > tc.kvSlots && (!strings.Contains(line, "by default") || !strings.Contains(line, fmt.Sprintf("--kv-sessions %d asks", tc.kvSessions))) {
					t.Errorf("a default slot count must say it is the default and how to ask for more, got %q", line)
				}
			}
			// Off for a reason the user did not type as a flag: the line must name it.
			if tc.resident && tc.reuseOff && !strings.Contains(line, "GOINFER_NO_RESIDENT_REUSE") {
				t.Errorf("resident reuse OFF must name why, got %q", line)
			}
		})
	}
}

// TestBanner_reportsResolvedNotRequested: the decode/prefill lines must carry what the model
// actually resolved to, not what was asked for. These fall back SILENTLY, which is the whole
// reason they are printed.
func TestBanner_reportsResolvedNotRequested(t *testing.T) {
	f := bannerFacts{DecodePath: "cpu (int4)", PrefillPath: "sequential — no batched prefill", HasTemplate: true}
	lines := modelBannerFrom(f, config{load: loadflags.Flags{Backend: "cuda"}}) // asked for cuda, resolved to cpu
	if got := bannerLine(lines, "decode path:"); !strings.Contains(got, "cpu (int4)") {
		t.Errorf("decode line must report the RESOLVED path, got %q", got)
	}
	if strings.Contains(strings.Join(lines, "\n"), "cuda") {
		t.Error("the banner must not echo the REQUESTED backend — that is the fallback this line exists to expose")
	}
}

// TestBanner_contextAndKV: the two numbers that decide whether a harness's turn fits, and
// whether the KV is lossy. The context is the RESOLVED limit, never the request: "backend default"
// told a user nothing, and printing a -ctx above the model's maximum reported a limit that did not exist.
func TestBanner_contextAndKV(t *testing.T) {
	for _, tc := range []struct {
		name        string
		window, max int
		ctx         int
		kv          string
		want        []string
		notWant     []string
		resKV       string // the resident runner's own KV precision ("" = not resident)
	}{
		{"no -ctx, resident cap below the model maximum", 8192, 40960, 0, "", []string{"context: 8192 tokens (backend default; model maximum 40960 — raise with --ctx)", "KV f32"}, []string{"backend default ·"}, ""},
		{"no -ctx, model maximum binds", 32768, 32768, 0, "", []string{"context: 32768 tokens (model maximum)"}, []string{"backend default"}, ""},
		{"-ctx below the model maximum", 4096, 40960, 4096, "f32", []string{"context: 4096 tokens (--ctx; model maximum 40960)", "KV f32"}, nil, ""},
		{"-ctx above the model maximum", 8192, 8192, 100000, "f16", []string{"context: 8192 tokens (model maximum; --ctx 100000 is above it)", "KV f16", "lossy"}, []string{"100000 tokens"}, ""},
		{"-ctx equal to the model maximum", 65536, 65536, 65536, "i8", []string{"context: 65536 tokens (model maximum)", "KV i8", "lossy"}, nil, ""},
		{"unknown", 0, 0, 0, "", []string{"context: unknown"}, nil, ""},
		// -kv auto is the flag's default, not a request: off the resident path the cache is f32, and it is not lossy.
		{"no resident, the default -kv auto", 32768, 32768, 0, "auto", []string{"KV f32"}, []string{"KV auto", "lossy"}, ""},
		// Metal's auto is f16: the banner reports what runs and what was requested. (An explicit -kv f32 on Metal refuses the load.)
		{"metal resident, no -kv", 4096, 32768, 0, "", []string{"KV f16 (requested auto"}, []string{"KV f32", "lossy"}, "f16"},
		{"resident, -kv i8 requested and applied", 4096, 32768, 0, "i8", []string{"KV i8 (requested i8, lossy)"}, nil, "i8"},
	} {
		req := tc.kv
		if req == "" {
			req = "auto"
		}
		rep := decoder.KVPrecisionReport{Cache: "resident", Requested: req, Delivered: tc.resKV}
		if tc.resKV == "" { // off the resident path, the CPU cache's own precision: the request, where the family allows it
			rep = decoder.KVPrecisionReport{Cache: "cpu", Requested: req, Delivered: "f32"}
			if tc.kv == "f16" || tc.kv == "i8" || tc.kv == "f32" {
				rep.Delivered = tc.kv
			}
		}
		if rep.Requested != rep.Delivered {
			rep.Reason = "auto's pick"
		}
		lines := modelBannerFrom(bannerFacts{HasTemplate: true, CtxWindow: tc.window, MaxPositions: tc.max, KV: []decoder.KVPrecisionReport{rep}}, config{load: loadflags.Flags{Ctx: tc.ctx, KV: tc.kv}})
		got := bannerLine(lines, "context:")
		for _, want := range tc.want {
			if !strings.Contains(got, want) {
				t.Errorf("%s: line %q missing %q", tc.name, got, want)
			}
		}
		for _, bad := range tc.notWant {
			if strings.Contains(got, bad) {
				t.Errorf("%s: line %q must not contain %q", tc.name, got, bad)
			}
		}
	}
}

// TestBanner_contextIsTheEnforcedWindow ties the banner to the limit itself, through the real
// factsOf on a loaded model: the number printed is contextWindow's — the same one prepare enforces
// and /v1/models publishes — not a value re-derived from flags.
func TestBanner_contextIsTheEnforcedWindow(t *testing.T) {
	_, lm := tinyServed(t)
	f := factsOf(lm)
	want := lm.contextWindow(lm.adapter == "")
	if want <= 0 || f.CtxWindow != want || f.MaxPositions != lm.model.Config().MaxPositions {
		t.Fatalf("factsOf: ctxWindow=%d maxPositions=%d, want %d / %d", f.CtxWindow, f.MaxPositions, want, lm.model.Config().MaxPositions)
	}
	got := bannerLine(modelBanner(lm, config{}), "context:")
	if !strings.Contains(got, fmt.Sprintf("context: %d tokens", want)) {
		t.Errorf("banner context line %q does not state the enforced window %d", got, want)
	}
	// On cpu the resident cap does not exist, so window == MaxPositions and a factsOf that read MaxPositions
	// directly would pass the check above. The GPU case, where they differ, is held by the source: factsOf must
	// take the window from contextWindow, and the load path must hand the banner the -ctx THIS model resolved (a
	// per-model ctx= override wins).
	src, err := os.ReadFile("banner.go")
	if err != nil {
		t.Fatal(err)
	}
	facts := string(src)[strings.Index(string(src), "func factsOf("):]
	if !strings.Contains(facts[:strings.Index(facts, "\n}\n")], "f.CtxWindow = lm.contextWindow(lm.adapter == \"\")") {
		t.Error("factsOf no longer takes ctxWindow from lm.contextWindow — the banner can drift from the enforced limit")
	}
	loadSrc, err := os.ReadFile("model_load.go")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(loadSrc), "bannerCfg.load.Ctx = opts.ResidentContext") {
		t.Error("the load path no longer passes the model's resolved -ctx to the banner — a per-model ctx= would be misreported")
	}
}

// TestBanner_toolSupportIsNotAssumed: M-20 (gemma-4's parse-only tool form) is exactly the
// case a harness must know about BEFORE it sends a named tool_choice and gets a 400.
func TestBanner_toolSupportIsNotAssumed(t *testing.T) {
	on := bannerLine(modelBannerFrom(bannerFacts{HasTemplate: true, ToolCallForm: true}, config{}), "features:")
	if !strings.Contains(on, "tools (constrainable") {
		t.Errorf("a constrainable template should advertise tools, got %q", on)
	}
	off := bannerLine(modelBannerFrom(bannerFacts{HasTemplate: true, ToolCallForm: false}, config{}), "features:")
	if !strings.Contains(off, "parse-only") {
		t.Errorf("a non-constrainable template must NOT claim plain tool support, got %q", off)
	}
	none := bannerLine(modelBannerFrom(bannerFacts{HasTemplate: false}, config{}), "features:")
	if !strings.Contains(none, "raw completion") {
		t.Errorf("no template must be stated, got %q", none)
	}
}

// TestServerBanner_routesMatchRegistration: the routes line must list the web routes exactly
// when -web registered them. Route lists drift from route registration; that is the M-07
// class applied to the one document every user reads.
func TestServerBanner_routesMatchRegistration(t *testing.T) {
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{"m": {}}}}
	withWeb := strings.Join(serverBanner(s, config{web: true}), "\n")
	if !strings.Contains(withWeb, "(web UI)") {
		t.Error("-web must appear in the routes line")
	}
	if strings.Contains(withWeb, "web UI: off") {
		t.Error("with -web on, the 'off' hint must not print")
	}
	without := strings.Join(serverBanner(s, config{}), "\n")
	if strings.Contains(without, "(web UI)") {
		t.Error("without -web the route must NOT be advertised — it returns 404")
	}
	if !strings.Contains(without, "-web enables") {
		t.Error("without -web, say how to turn it on")
	}
	if !strings.Contains(without, "request log: off (-log-requests") {
		t.Error("without -log-requests, say how to turn the per-request line on")
	}
	if logged := strings.Join(serverBanner(s, config{logRequests: true}), "\n"); strings.Contains(logged, "request log: off") {
		t.Error("with -log-requests on, the 'off' hint must not print")
	}
	// With no generative model loaded, the chat routes ARE registered (a model can be loaded later —
	// TestServe_generationRoutesExistWithoutAStartupModel), so they are listed, with the condition.
	empty := strings.Join(serverBanner(&server{}, config{}), "\n")
	if !strings.Contains(empty, "/v1/chat/completions") || !strings.Contains(empty, "after a model is loaded") {
		t.Errorf("no model yet: the chat routes are registered and answer once a model loads — list them with that condition:\n%s", empty)
	}
	if strings.Contains(withWeb, "after a model is loaded") {
		t.Error("with a model loaded, the routes line must not carry the not-yet-loaded condition")
	}
}

// TestBanner_concurrency: the banner says how many generations run at once, names a -kv-sessions cap, and says why a
// model runs one when -max-concurrent asked for more (MC3c).
func TestBanner_concurrency(t *testing.T) {
	for _, tc := range []struct {
		name       string
		concurrent int
		cfg        config
		want       string // substring; "" = no concurrency line
	}{
		{"default", 1, config{}, ""},
		{"four", 4, config{maxConcurrent: 4, kvSessions: 4}, "4 generations at once"},
		{"capped", 2, config{maxConcurrent: 4, kvSessions: 2}, "capped by --kv-sessions 2"},
		{"asked, not eligible", 1, config{maxConcurrent: 4, kvSessions: 4}, "applies to CPU models"},
		{"resident, batched", 4, config{maxConcurrent: 4, kvSessions: 4}, "resident KV slot, decode tokens batched"},
		{"resident, batched, chunked prefill", 4, config{maxConcurrent: 4, kvSessions: 4, prefillChunk: 512}, "prefills in 512-token chunks"},
		{"resident, capped by slots", 2, config{maxConcurrent: 4, kvSessions: 2}, "capped by the 2 resident KV slots"},
		{"resident, cannot batch", 1, config{maxConcurrent: 4, kvSessions: 4}, "needs a resident that batches decode"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resident := strings.HasPrefix(tc.name, "resident")
			f := bannerFacts{HasTemplate: true, Concurrent: tc.concurrent, Resident: resident, KVSlots: tc.cfg.kvSessions}
			if l := bannerLine(modelBannerFrom(f, tc.cfg), "concurrency:"); l != "" {
				t.Errorf("the load-time banner printed %q — concurrency is decided after load (setConcurrency)", l)
			}
			line := concurrencyLine(f, tc.cfg)
			if tc.want == "" {
				if line != "" {
					t.Errorf("unexpected concurrency line %q", line)
				}
				return
			}
			if !strings.Contains(line, tc.want) {
				t.Errorf("concurrency line %q, want it to contain %q", line, tc.want)
			}
		})
	}
}

// TestConcurrencyLine_cpuBatch pins the banner's MC3c step-2 wording: a CPU model whose concurrent generations batch
// their decode tokens says so and names -cpu-batch; one left on independent workers under -cpu-batch auto says why.
func TestConcurrencyLine_cpuBatch(t *testing.T) {
	batched := concurrencyLine(bannerFacts{Concurrent: 4, CPUBatched: true}, config{maxConcurrent: 4, kvSessions: 4})
	if !strings.Contains(batched, "decode tokens batched on the CPU") || !strings.Contains(batched, "-cpu-batch") {
		t.Errorf("batched CPU model: %q", batched)
	}
	workers := concurrencyLine(bannerFacts{Concurrent: 4}, config{maxConcurrent: 4, kvSessions: 4, cpuBatch: decoder.CPUBatchAuto})
	if !strings.Contains(workers, "independent workers") || strings.Contains(workers, "batched on the CPU") {
		t.Errorf("CPU model on the workers under auto: %q", workers)
	}
	off := concurrencyLine(bannerFacts{Concurrent: 4}, config{maxConcurrent: 4, kvSessions: 4, cpuBatch: decoder.CPUBatchOff})
	if strings.Contains(off, "independent workers") || strings.Contains(off, "batched") {
		t.Errorf("-cpu-batch off: %q (want step 1's line unchanged)", off)
	}
}

// R20: on the CPU path the context figure is the model's whole maximum and the "fit:" KV cost is a ceiling, not memory held; the banner says so beside the
// figures, and — when a GPU backend declined — that a GPU-resident load would have capped it. Neither note appears for a resident model, nor where the window
// is below the model's maximum.
func TestBanner_cpuContextIsACeiling(t *testing.T) {
	const note = "the CPU path has no --ctx cap: KV is allocated per request, so this is a ceiling, not memory held"
	base := bannerFacts{HasTemplate: true, CtxWindow: 262144, MaxPositions: 262144, FitKnown: true, FitCtx: 262144, FitKVBytes: 10 << 30, FitWeightBytes: 13 << 30, FitBudgetBytes: 25 << 30}
	line := func(f bannerFacts, prefix string) string { return bannerLine(modelBannerFrom(f, config{}), prefix) }

	cpu := line(base, "context:")
	if !strings.Contains(cpu, "262144 tokens (model maximum)") || !strings.Contains(cpu, note) || strings.Contains(cpu, "declined") {
		t.Errorf("plain CPU load: %q", cpu)
	}
	if fit := line(base, "fit:"); !strings.Contains(fit, "a ceiling, reached only by a request that fills the window") {
		t.Errorf("CPU fit line: %q", fit)
	}

	declined := base
	declined.ResidentDecline = "cuda: device allocation failed"
	d := line(declined, "context:")
	if !strings.Contains(d, note) || !strings.Contains(d, "a GPU-resident load caps it with --ctx, but this model declined one (see decode path)") {
		t.Errorf("CPU fallback after a decline: %q", d)
	}

	res := base
	res.Resident = true
	if got := line(res, "context:"); strings.Contains(got, "CPU path") || strings.Contains(line(res, "fit:"), "ceiling") {
		t.Errorf("a resident model got the CPU note: %q / %q", got, line(res, "fit:"))
	}
	below := base
	below.CtxWindow, below.FitCtx = 8192, 8192
	if got := line(below, "context:"); strings.Contains(got, "CPU path") || strings.Contains(line(below, "fit:"), "ceiling") {
		t.Errorf("a window below the model maximum got the CPU note: %q", got)
	}
}

// Through the caller: factsOf reads the decline off a real model whose backend declined residency, so the note's second half is not a constant of the test.
func TestFactsOf_carriesTheResidentDecline(t *testing.T) {
	p := filepath.Join("../../../testdata/glm-tiny.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no committed tiny fixture at %s", p)
	}
	name := "fake-declines-r20"
	decoder.RegisterBackend(name, func() (decoder.Backend, error) {
		cpu, err := decoder.NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		return &decliningBackend{Backend: cpu}, nil
	})
	m, err := decoder.Load(p, decoder.Options{Backend: name, Quant: "int8int8"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	lm := &loadedModel{modelIdentity: modelIdentity{name: "declined", model: m}}
	f := factsOf(lm)
	if f.Resident || !strings.Contains(f.ResidentDecline, "no card in this test") {
		t.Fatalf("factsOf: resident=%v residentDecline=%q, want the backend's own reason", f.Resident, f.ResidentDecline)
	}
	if got := bannerLine(modelBanner(lm, config{}), "context:"); !strings.Contains(got, "this model declined one") {
		t.Errorf("the banner of a model that declined residency: %q", got)
	}
}

// Through the real banner: a context pin past the model's own window, on a load whose GPU backend declined, is priced at the window,
// as the load-time guard prices it. The fit: line is read off modelBanner of a real model, and compared with the same model loaded
// with no pin (priced at its maximum).
func TestBanner_fitLineAfterADeclineIsClampedToTheModelWindow(t *testing.T) {
	p := filepath.Join("../../../testdata/glm-tiny.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no committed tiny fixture at %s", p)
	}
	name := "fake-declines-n26"
	decoder.RegisterBackend(name, func() (decoder.Backend, error) {
		cpu, err := decoder.NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		return &decliningBackend{Backend: cpu}, nil
	})
	load := func(pin int) *loadedModel {
		m, err := decoder.Load(p, decoder.Options{Backend: name, Quant: "int8int8", ResidentContext: pin})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = m.Close() })
		return &loadedModel{modelIdentity: modelIdentity{name: "declined", model: m}}
	}
	unpinned := load(0)
	window := unpinned.model.Config().MaxPositions
	if window <= 0 {
		t.Skip("the fixture declares no window")
	}
	want := factsOf(unpinned)
	if !want.FitKnown || want.FitCtx != window {
		t.Fatalf("unpinned decline: fitKnown=%v fitCtx=%d, want the window %d", want.FitKnown, want.FitCtx, window)
	}
	pinned := load(window * 8)
	got := factsOf(pinned)
	if !got.FitKnown || got.FitCtx != window || got.FitKVBytes != want.FitKVBytes {
		t.Errorf("a pin of %d past the window %d after a decline: fit ctx %d, KV %d bytes; want ctx %d, KV %d", window*8, window, got.FitCtx, got.FitKVBytes, window, want.FitKVBytes)
	}
	if line := bannerLine(modelBanner(pinned, config{}), "fit:"); !strings.Contains(line, fmt.Sprintf("fit: %d-token cap", window)) {
		t.Errorf("the banner's fit line prices a context other than the window %d: %q", window, line)
	}
}

// A plain CPU load is not a decline: the CPU was the choice. decoder sets ResidentDecline for it too ("backend
// does not implement residency (… the CPU backend)"), so the banner must not report that as a GPU load that
// fell through.
func TestFactsOf_aPlainCPULoadDeclinedNothing(t *testing.T) {
	_, lm := tinyServed(t) // decoder.Load with Backend "cpu"
	if lm.model.ResidentDecline() == "" {
		t.Skip("decoder no longer records a decline for a CPU load, so this guard has nothing to guard against")
	}
	f := factsOf(lm)
	if f.ResidentDecline != "" {
		t.Errorf("factsOf reports a decline for a plain CPU load: %q", f.ResidentDecline)
	}
	got := bannerLine(modelBanner(lm, config{}), "context:")
	if strings.Contains(got, "declined") {
		t.Errorf("the banner of a plain CPU load claims a decline: %q", got)
	}
	if !strings.Contains(got, "the CPU path has no --ctx cap") {
		t.Errorf("the banner of a plain CPU load lost the ceiling note: %q", got)
	}
}

type decliningBackend struct{ decoder.Backend }

func (b *decliningBackend) BuildResident(m *decoder.Model) (decoder.ResidentForward, bool, error) {
	return nil, false, decoder.DeclineResident("no card in this test")
}

// TestKVPlanLine pins S18's "KV plan" line: the resolved slots and positions, and the reasons the banner can state when the plan is less than was asked for.
func TestKVPlanLine(t *testing.T) {
	for _, tc := range []struct {
		name     string
		f        bannerFacts
		cfg      config
		want     string // "" = no line
		wantNone bool
	}{
		{"a tower held 2.4 GB back and the card allowed 2 of 4 (Gemma 3 4B on the 8 GB card, float32 tower)",
			bannerFacts{Resident: true, KVSlots: 2, CtxWindow: 4096, DecodePath: "cuda-resident (int4)", TowerReserve: 2_400_000_000}, config{kvSessions: 4},
			"KV plan: 2 conversations x 4096 positions (4 asked for; 2.24 GiB held back for the vision tower)", false},
		{"one slot", bannerFacts{Resident: true, KVSlots: 1, CtxWindow: 4096, DecodePath: "cuda-resident (int4)", TowerReserve: 959_000_000}, config{kvSessions: 4},
			"KV plan: 1 conversation x 4096 positions (4 asked for; 0.89 GiB held back for the vision tower)", false},
		{"nothing reduced, no tower: no parenthesis", bannerFacts{Resident: true, KVSlots: 4, CtxWindow: 5057, DecodePath: "cuda-resident (int4)"}, config{kvSessions: 4},
			"KV plan: 4 conversations x 5057 positions", false},
		{"an explicit -ctx is named", bannerFacts{Resident: true, KVSlots: 2, CtxWindow: 8192, DecodePath: "cuda-resident (int4)"}, config{kvSessions: 4, load: loadflags.Flags{Ctx: 8192}},
			"KV plan: 2 conversations x 8192 positions (4 asked for; --ctx 8192)", false},
		{"a shared pool one conversation can use past its share (the 7B on the 8 GB card)",
			bannerFacts{Resident: true, KVSlots: 4, CtxWindow: 32768, KVPool: 48128, KVShare: 12032, DecodePath: "cuda-resident (int4)"}, config{kvSessions: 4},
			"KV plan: a 48128-position pool for 4 conversations; each is guaranteed 12032, and one can use up to 32768", false},
		{"a pool whose cap is its share reads as before", bannerFacts{Resident: true, KVSlots: 2, CtxWindow: 8192, KVPool: 16384, KVShare: 8192, DecodePath: "cuda-resident (int4)"},
			config{kvSessions: 4, load: loadflags.Flags{Ctx: 8192}}, "KV plan: 2 conversations x 8192 positions (4 asked for; --ctx 8192)", false},
		{"not resident: no line", bannerFacts{KVSlots: 0, CtxWindow: 4096, DecodePath: "cpu (int4)"}, config{kvSessions: 4}, "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := bannerLine(modelBannerFrom(tc.f, tc.cfg), "KV plan:")
			if tc.wantNone {
				if got != "" {
					t.Errorf("a KV plan line on a non-resident model: %q", got)
				}
				return
			}
			if got != tc.want {
				t.Errorf("KV plan line = %q, want %q", got, tc.want)
			}
		})
	}
}

// The session-reuse line names Metal only for a Metal decode path, not for a CUDA card's granted count.
func TestBanner_sessionReuseNamesMetalOnlyOnMetal(t *testing.T) {
	cfg := config{kvSessions: 4}
	cuda := bannerLine(modelBannerFrom(bannerFacts{Resident: true, HasTemplate: true, KVSlots: 2, DecodePath: "cuda-resident (int4)"}, cfg), "session reuse:")
	if strings.Contains(cuda, "Metal") || !strings.Contains(cuda, "the default asks for 4 and the memory guard allowed 2") {
		t.Errorf("CUDA session-reuse line = %q", cuda)
	}
	metal := bannerLine(modelBannerFrom(bannerFacts{Resident: true, HasTemplate: true, KVSlots: 2, DecodePath: "metal-resident (int4)"}, cfg), "session reuse:")
	if !strings.Contains(metal, "Metal keeps 2 by default") {
		t.Errorf("Metal session-reuse line = %q", metal)
	}
}

// A config that declares no maximum (Gemma 3's) must not have the resident capacity called the model maximum.
func TestBanner_contextWhenTheModelDeclaresNoMaximum(t *testing.T) {
	unpinned := bannerLine(modelBannerFrom(bannerFacts{HasTemplate: true, CtxWindow: 4096, MaxPositions: 0}, config{}), "context:")
	if strings.Contains(unpinned, "model maximum") || !strings.Contains(unpinned, "declares no maximum") || !strings.Contains(unpinned, "raise with --ctx") {
		t.Errorf("unpinned: %q", unpinned)
	}
	pinned := bannerLine(modelBannerFrom(bannerFacts{HasTemplate: true, CtxWindow: 8192, MaxPositions: 0}, config{load: loadflags.Flags{Ctx: 8192}}), "context:")
	if strings.Contains(pinned, "model maximum") || !strings.Contains(pinned, "--ctx") {
		t.Errorf("pinned: %q", pinned)
	}
}

// The head table's precision is on the banner: the same checkpoint is a different model under a different
// table, and the default differs by backend (--embed-int4). Two halves: the line itself from the facts, and
// the facts from a real load with the flag both ways.
func TestBanner_headTable(t *testing.T) {
	for _, c := range []struct{ kind, want string }{
		{"int4", "head table: int4 (--embed-int4; --embed-int4=false pins int8)"},
		{"int8", "head table: int8"},
	} {
		got := bannerLine(modelBannerFrom(bannerFacts{DecodePath: "cpu (int4)", HeadTable: c.kind}, config{}), "head table:")
		if got != c.want {
			t.Errorf("head table %q: banner line %q, want %q", c.kind, got, c.want)
		}
	}
	if got := bannerLine(modelBannerFrom(bannerFacts{DecodePath: "cpu (int4)"}, config{}), "head table:"); got != "" {
		t.Errorf("an unknown head table printed a line: %q", got)
	}
}

func TestFactsOf_headTableFollowsEmbedInt4(t *testing.T) {
	p := filepath.Join("../../../testdata/glm-tiny.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no committed tiny fixture at %s", p)
	}
	for _, embed4 := range []bool{true, false} {
		m, err := decoder.Load(p, decoder.Options{Backend: "cpu", Quant: "int4", EmbedInt4: embed4})
		if err != nil {
			t.Fatalf("load (embed-int4 %v): %v", embed4, err)
		}
		f := factsOf(&loadedModel{modelIdentity: modelIdentity{name: "tiny", model: m}})
		_ = m.Close()
		want := "int8"
		if embed4 {
			want = "int4"
		}
		if f.HeadTable != want {
			t.Errorf("EmbedInt4=%v: facts report head table %q, want %q", embed4, f.HeadTable, want)
		}
	}
}

// TestBanner_f16KVDecline: a CUDA load whose auto resolved to f32 says why on the context line, next to the precision that runs. (An explicit
// -kv f16 the family cannot hold refuses the load: decoder.KVRefusal.)
func TestBanner_f16KVDecline(t *testing.T) {
	why := "sliding-window attention (the windowed KV ring) has no f16 form"
	lines := modelBannerFrom(bannerFacts{HasTemplate: true, CtxWindow: 4096, MaxPositions: 32768,
		KV: []decoder.KVPrecisionReport{{Cache: "resident", Requested: "auto", Delivered: "f32", Reason: why}}}, config{load: loadflags.Flags{KV: "auto"}})
	got := bannerLine(lines, "context:")
	for _, want := range []string{"KV f32", "requested auto: sliding-window attention"} {
		if !strings.Contains(got, want) {
			t.Errorf("line %q missing %q", got, want)
		}
	}
	if strings.Contains(got, "lossy") {
		t.Errorf("line %q calls an f32 cache lossy", got)
	}
}

// TestBanner_contextSaysWhyAndWarnsAHarness: when no -ctx set the context, the line gives the backend's own reason in
// place of "backend default"; under harnessCtx on a resident model a second line says whether a coding agent's first
// request fits and what the --ctx that holds a session costs across this load's KV slots. An explicit --ctx is still
// warned (the operator chose it, the harness did not), a context of harnessCtx or more is not, and neither is the CPU
// path, whose window is the model's own.
func TestBanner_contextSaysWhyAndWarnsAHarness(t *testing.T) {
	const gib = int64(1) << 30
	for _, tc := range []struct {
		name    string
		f       bannerFacts
		ctx     int // the requested -ctx
		ctxWant string
		harness []string // substrings of the harness line; nil = no such line
	}{
		{"grown by the fit: no warning",
			bannerFacts{Resident: true, CtxWindow: 16384, MaxPositions: 32768, CtxNote: "fit: 2 slots, 1.9 GB KV", KVSlots: 2, HarnessKVBytes: gib}, 0,
			"context: 16384 tokens (fit: 2 slots, 1.9 GB KV; model maximum 32768 — raise with --ctx)", nil},
		{"paged MoE keeps the default: the first request is refused",
			bannerFacts{Resident: true, CtxWindow: 4096, MaxPositions: 131072, CtxNote: "paged MoE keeps the default", KVSlots: 2, HarnessKVBytes: gib}, 0,
			"context: 4096 tokens (paged MoE keeps the default; model maximum 131072 — raise with --ctx)",
			[]string{"harness: 4096 tokens is short for a coding agent", "about 11k tokens (opencode: 11137)", "will be refused (context_length_exceeded)", "--ctx 16384 holds it for 2.00 GiB of KV (2 slots)"}},
		{"shrunk to 12000: fits, with little room",
			bannerFacts{Resident: true, CtxWindow: 12000, MaxPositions: 32768, CtxNote: "fit: 2 slots, 1.4 GB KV", KVSlots: 1, HarnessKVBytes: gib / 2}, 0,
			"context: 12000 tokens (fit: 2 slots, 1.4 GB KV; model maximum 32768 — raise with --ctx)",
			[]string{"which leaves 863 for the session", "--ctx 16384 holds it for 0.50 GiB of KV (1 slot)"}},
		{"no note from the backend: the old words",
			bannerFacts{Resident: true, CtxWindow: 8192, MaxPositions: 40960, KVSlots: 4, HarnessKVBytes: gib}, 0,
			"context: 8192 tokens (backend default; model maximum 40960 — raise with --ctx)",
			[]string{"will be refused", "4.00 GiB of KV (4 slots)"}},
		{"an explicit --ctx 4096 is warned too",
			bannerFacts{Resident: true, CtxWindow: 4096, MaxPositions: 32768, KVSlots: 2, HarnessKVBytes: gib}, 4096,
			"context: 4096 tokens (--ctx; model maximum 32768)", []string{"will be refused", "--ctx 16384 holds it"}},
		{"the model's own window is the limit",
			bannerFacts{Resident: true, CtxWindow: 8192, MaxPositions: 8192, KVSlots: 2, HarnessKVBytes: gib}, 0,
			"context: 8192 tokens (model maximum)", []string{"will be refused", "the model's own maximum is 8192, so --ctx cannot raise it to 16384"}},
		{"the CPU path: no resident context to warn about",
			bannerFacts{CtxWindow: 4096, MaxPositions: 4096}, 0, "context: 4096 tokens (model maximum)", nil},
	} {
		tc.f.HasTemplate = true
		lines := modelBannerFrom(tc.f, config{load: loadflags.Flags{Ctx: tc.ctx}})
		if got := bannerLine(lines, "context:"); !strings.HasPrefix(got, tc.ctxWant) {
			t.Errorf("%s: context line %q, want it to start %q", tc.name, got, tc.ctxWant)
		}
		got := bannerLine(lines, "harness:")
		if got != harnessLine(tc.f) {
			t.Errorf("%s: harnessLine = %q, want %q", tc.name, harnessLine(tc.f), got)
		}
		if (got != "") != (tc.harness != nil) {
			t.Errorf("%s: harness line %q, want one: %v", tc.name, got, tc.harness != nil)
		}
		for _, want := range tc.harness {
			if !strings.Contains(got, want) {
				t.Errorf("%s: harness line %q missing %q", tc.name, got, want)
			}
		}
	}
}

// TestBanner_cpuKVBothCaches: a resident load whose adapter's session path takes the CPU cache prints both caches, each with what was
// requested and what it holds.
func TestBanner_cpuKVBothCaches(t *testing.T) {
	f := bannerFacts{HasTemplate: true, CtxWindow: 4096, MaxPositions: 4096, KV: []decoder.KVPrecisionReport{
		{Cache: "resident", Requested: "i8", Delivered: "i8"}, {Cache: "cpu", Requested: "i8", Delivered: "i8"}}}
	got := bannerLine(modelBannerFrom(f, config{load: loadflags.Flags{KV: "i8"}}), "context:")
	if !strings.Contains(got, "· KV i8 (requested i8, lossy) · CPU KV i8 (requested i8, lossy)") {
		t.Errorf("both caches printed %q", got)
	}
}

// TestBanner_kvPoolLine is KV4's §5.16 pool banner: a resident's shared KV pool is
// named in tokens and block size, with its precision, device bytes, groups, sharing scope and what one conversation can use.
func TestBanner_kvPoolLine(t *testing.T) {
	pool := decoder.KVPoolDetail{Positions: 58000, Guaranteed: 14500, BlockRows: 64, Groups: []string{"full"}, Precision: "f16", Bytes: 3_543_348_019}
	facts := func(f bannerFacts) bannerFacts {
		f.Resident, f.DecodePath = true, "cuda-resident (int4)"
		f.KVPool, f.KVShare = f.KVPoolDetail.Positions, f.KVPoolDetail.Guaranteed
		return f
	}
	window := decoder.KVPoolDetail{Positions: 8192, Guaranteed: 4096, BlockRows: 64, WindowRows: 1216, Groups: []string{"sliding window"}, Precision: "f32", Bytes: 3_834_880}
	for _, tc := range []struct {
		name, want, plan string
		f                bannerFacts
	}{
		{name: "one conversation can use all of it", f: bannerFacts{KVSlots: 4, CtxWindow: 58000, KVPoolDetail: pool, KVShareState: "on"},
			want: "KV pool: 58,000 tokens in blocks of 64 (f16, 3.30 GiB; group: full); a prompt can take another conversation's KV rows; one conversation can use all of it.",
			plan: "KV plan: a 58000-position pool for 4 conversations; each is guaranteed 14500, and one can use up to 58000"},
		{name: "one slot: nothing to share with", f: bannerFacts{KVSlots: 1, CtxWindow: 58000, KVPoolDetail: pool, KVShareState: "none", KVShareWhy: "one KV slot"},
			want: "KV pool: 58,000 tokens in blocks of 64 (f16, 3.30 GiB; group: full); no conversation takes another's KV rows (one KV slot); one conversation can use all of it."},
		{name: "resident reuse off", f: bannerFacts{KVSlots: 4, CtxWindow: 58000, KVPoolDetail: pool, KVShareState: "off", KVShareWhy: "GOINFER_NO_RESIDENT_REUSE"},
			want: "KV pool: 58,000 tokens in blocks of 64 (f16, 3.30 GiB; group: full); no conversation takes another's KV rows (GOINFER_NO_RESIDENT_REUSE); one conversation can use all of it."},
		{name: "a cap below the pool, sharing off, both groups", f: bannerFacts{KVSlots: 4, CtxWindow: 32768, KVShareState: "off", KVShareWhy: "--kv-share off",
			KVPoolDetail: decoder.KVPoolDetail{Positions: 48128, Guaranteed: 12032, BlockRows: 64, WindowRows: 1216, Groups: []string{"full", "sliding window"}, Precision: "f32", Bytes: 1 << 30}},
			want: "KV pool: 48,128 tokens in blocks of 64 (f32, 1.00 GiB; groups: full, sliding window, whose sliding-window layers keep a conversation's newest 1,216 rows); no conversation takes another's KV rows (--kv-share off); one conversation can use up to 32,768 of them."},
		{name: "a pure sliding-window pool: named, in MB, never all one conversation's, and the pool no smaller than a share", f: bannerFacts{KVSlots: 2, CtxWindow: 8192, KVShareState: "on", KVPoolDetail: window},
			want: "KV pool: 8,192 tokens in blocks of 64 (f32, 3.7 MiB; group: sliding window, whose sliding-window layers keep a conversation's newest 1,216 rows); a prompt can take another conversation's KV rows; one conversation can use up to 8,192 of them.",
			plan: "KV plan: a 8192-position pool for 2 conversations; each is guaranteed 4096, and one can use up to 8192"},
		{name: "no pool: no line", f: bannerFacts{KVSlots: 1, CtxWindow: 4096}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lines := modelBannerFrom(facts(tc.f), config{kvSessions: tc.f.KVSlots})
			if got := bannerLine(lines, "KV pool:"); got != tc.want {
				t.Errorf("KV pool line\n got %q\nwant %q", got, tc.want)
			}
			if got := bannerLine(lines, "KV plan:"); tc.plan != "" && got != tc.plan {
				t.Errorf("KV plan line\n got %q\nwant %q", got, tc.plan)
			}
		})
	}
}

// TestBanner_kvI8CostIsCUDAs: the measured int8 cost is CUDA's (kvI8Cost), so the banner prints it only for a CUDA resident's int8 cache. A
// CPU cache, a Metal resident and a CPU cache beside a CUDA resident print "lossy" alone.
func TestBanner_kvI8CostIsCUDAs(t *testing.T) {
	i8 := func(cache string) decoder.KVPrecisionReport {
		return decoder.KVPrecisionReport{Cache: cache, Requested: "i8", Delivered: "i8"}
	}
	for _, tc := range []struct {
		name, decodePath string
		kv               []decoder.KVPrecisionReport
		want, notWant    []string
	}{
		{"cuda resident", "cuda-resident (int4)", []decoder.KVPrecisionReport{i8("resident")},
			[]string{"KV i8 (requested i8, lossy: " + kvI8Cost + ")"}, nil},
		{"metal resident", "metal-resident (int4)", []decoder.KVPrecisionReport{i8("resident")},
			[]string{"KV i8 (requested i8, lossy)"}, []string{kvI8Cost}},
		{"webgpu resident", "webgpu-resident (int8)", []decoder.KVPrecisionReport{i8("resident")},
			[]string{"KV i8 (requested i8, lossy)"}, []string{kvI8Cost}},
		{"cpu", "cpu (int4)", []decoder.KVPrecisionReport{i8("cpu")},
			[]string{"KV i8 (requested i8, lossy)"}, []string{kvI8Cost}},
		{"cuda resident and its cpu cache", "cuda-resident (int4)", []decoder.KVPrecisionReport{i8("resident"), i8("cpu")},
			[]string{"· KV i8 (requested i8, lossy: " + kvI8Cost + ") · CPU KV i8 (requested i8, lossy)"}, nil},
	} {
		got := bannerLine(modelBannerFrom(bannerFacts{HasTemplate: true, CtxWindow: 4096, MaxPositions: 4096, DecodePath: tc.decodePath, KV: tc.kv},
			config{load: loadflags.Flags{KV: "i8"}}), "context:")
		for _, w := range tc.want {
			if !strings.Contains(got, w) {
				t.Errorf("%s: line %q lacks %q", tc.name, got, w)
			}
		}
		for _, w := range tc.notWant {
			if strings.Contains(got, w) {
				t.Errorf("%s: line %q prints CUDA's measured int8 cost", tc.name, got)
			}
		}
	}
}

// The "fit:" line prices the KV a resident holds: with two or more slots, the pool every slot's blocks take (the resident's own
// account, decoder.Model.ResidentKVPool), not one conversation's cap, and the room left for a prefill is the budget less all of it.
// A one-slot resident and the CPU path keep the one-cap figure.
func TestBanner_fitLinePricesEveryResidentSlot(t *testing.T) {
	f := bannerFacts{HasTemplate: true, Resident: true, KVSlots: 2, CtxWindow: 2048, MaxPositions: 4096, FitKnown: true, FitCtx: 2048,
		FitKVBytes: 792 << 20, FitWeightBytes: 2680 << 20, FitBudgetBytes: 7884 << 20,
		KVPoolDetail: decoder.KVPoolDetail{Positions: 4096, Guaranteed: 2048, BlockRows: 64, Precision: "f16", Bytes: 1560 << 20}}
	line := func(f bannerFacts) string { return bannerLine(modelBannerFrom(f, config{}), "fit:") }

	want := fmt.Sprintf("fit: 2 KV slots at a 2048-token cap hold %s KV (weights %s, budget %s, %s left for a request's own prefill)",
		mem.GiB(1560<<20), mem.GiB(2680<<20), mem.GiB(7884<<20), mem.GiB((7884-1560)<<20))
	if got := line(f); got != want {
		t.Errorf("two resident slots:\n got %q\nwant %q", got, want)
	}
	one := f
	one.KVSlots, one.KVPoolDetail.Positions, one.KVPoolDetail.Bytes = 1, 2048, 792<<20
	if got := line(one); !strings.HasPrefix(got, "fit: 2048-token cap needs 0.77 GiB KV (") {
		t.Errorf("one resident slot: %q, want the cap's own figure", got)
	}
}

// TestBanner_sessionReuseSaysHowFarACPUTurnGoesBack: a windowed or recurrent model's CPU line says what a turn that does not
// repeat the last one reuses; a model that can go back anywhere has the plain line.
func TestBanner_sessionReuseSaysHowFarACPUTurnGoesBack(t *testing.T) {
	for _, tc := range []struct {
		name string
		r    decoder.SessionRewind
		want []string
	}{
		{"no window", decoder.SessionRewind{Fits: true}, []string{"session reuse: on (4 conversations kept prefilled)"}},
		{"window", decoder.SessionRewind{Window: 128, Bytes: 3 << 20, Fits: true}, []string{"session reuse: on (4 ", "128-token window", "end of its last prompt", "3.0 MiB"}},
		{"window, no room", decoder.SessionRewind{Window: 2047, Bytes: 2 << 30}, []string{"2047-token window", "read whole", "2.00 GiB", "does not fit"}},
		{"recurrent", decoder.SessionRewind{Recurrent: true, Window: 8, Fits: true}, []string{"session reuse: on (4 ", "read whole", "recurrent"}},
	} {
		line := bannerLine(modelBannerFrom(bannerFacts{HasTemplate: true, DecodePath: "cpu (int4)", Rewind: tc.r}, config{kvSessions: 4}), "session reuse:")
		for _, w := range tc.want {
			if !strings.Contains(line, w) {
				t.Errorf("%s: %q lacks %q", tc.name, line, w)
			}
		}
	}
}
