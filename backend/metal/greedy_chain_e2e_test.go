//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestGreedyChain_generateMatchesFullLogits is C-B01 through the decoder: greedy Generate on Metal with the chain
// (ResidentDecodeSubsystem, the default where it is exact) against the same request with the chain off (greedyChainOff:
// the full-logits ForwardEmbPipe path production ran before). One generation of 90 tokens, past the chain's pool drain;
// then two turns, the second's prompt the first's prompt and reply plus three tokens, so the resident reuses the
// prefix and the forward the chain queued past turn one's last token must not leak into turn two. (A Session is not
// the multi-turn path on a resident: a plain session decodes on the CPU path, session.go.) The chain must have served
// every turn's tokens, or the comparison is of a path with itself.
//
// Tied and untied heads both, and an untied head whose device embedding table does not fit: the chain must then decline
// (decode keeps the full-logits path, the tokens unchanged) rather than allocate past the memory guard.
func TestGreedyChain_generateMatchesFullLogits(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	for _, c := range []struct {
		name         string
		tied, noRoom bool
	}{{"tied", true, false}, {"untied", false, false}, {"untied-no-room", false, true}} {
		t.Run(c.name, func(t *testing.T) { greedyChainGenerate(t, c.tied, c.noRoom, decoder.SamplingParams{}) })
	}
}

// TestSampleChain_generateMatchesForwardSample is C-P02 through the decoder: temperature-only sampling on Metal with the
// sampled chain (ResidentDecodeSubsystem) against the same request with it off, where every token is ForwardSample's draw.
// The same generations as the greedy test, at temperature 0.9 with a fixed seed: the tokens must be equal, every token
// device-drawn on both arms, and all of the chain arm's served by the chain.
func TestSampleChain_generateMatchesForwardSample(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	sp := decoder.SamplingParams{Temperature: 0.9, Seed: 11}
	for _, c := range []struct {
		name string
		tied bool
	}{{"tied", true}, {"untied", false}} {
		t.Run(c.name, func(t *testing.T) { greedyChainGenerate(t, c.tied, false, sp) })
	}
}

func greedyChainGenerate(t *testing.T, tied, noRoom bool, sp decoder.SamplingParams) {
	path := writeMC3FixtureTied(t, 4096, tied)
	prompt := make([]int, 24)
	for i := range prompt {
		prompt[i] = (i*613 + 101) % mfVocab
	}
	type out struct {
		one, turn1, turn2 []int
		served, reused    int
		deviceSampled     int
	}
	run := func(off bool) out {
		greedyChainOff = off
		defer func() { greedyChainOff = false }()
		m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 1024, ResidentKVSlots: 1})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		defer m.Close()
		a, ok := m.ResidentForwardForTest().(*metalResident)
		if !ok {
			t.Fatalf("no metal resident: %s", m.ResidentDecline())
		}
		if noRoom && !off {
			live := metalLiveAvailable
			metalLiveAvailable = func() int64 { return 1 << 20 } // 1 MB free: the table cannot fit
			defer func() { metalLiveAvailable = live }()
		}
		ctx := context.Background()
		var o out
		gen := func(p []int, n int) []int {
			ch, g := m.Generate(ctx, p, n, sp)
			var ids []int
			for id := range ch {
				ids = append(ids, id)
			}
			if err := g.Err(); err != nil {
				t.Fatalf("generate: %v", err)
			}
			o.reused = g.PrefillReused
			o.deviceSampled += g.DeviceSampled
			return ids
		}
		o.one = gen(prompt, 90)
		o.turn1 = gen(prompt, 30)
		ext := append(append(slices.Clone(prompt), o.turn1...), 777, 778, 779)
		o.turn2 = gen(ext, 30)
		o.served = a.r.chainServed
		return o
	}
	ref, got := run(true), run(false)
	t.Logf("tied %v, no room %v: chain served %d tokens (off: %d); one %d tokens, turns %d + %d; turn two reused %d of %d prompt tokens (off: %d)",
		tied, noRoom, got.served, ref.served, len(got.one), len(got.turn1), len(got.turn2), got.reused, len(prompt)+30+3, ref.reused)
	if ref.served != 0 {
		t.Fatalf("greedyChainOff still served %d tokens", ref.served)
	}
	if noRoom {
		if got.served != 0 {
			t.Fatalf("the chain served %d tokens with no room for its embedding table: it should have declined", got.served)
		}
	} else if want := 90 + 30 + 30; got.served < want-3 { // each generation's first token comes from its prompt's logits
		t.Fatalf("the chain served %d tokens of the three generations' %d: it did not serve them all", got.served, want)
	}
	if got.reused == 0 || got.reused != ref.reused {
		t.Fatalf("turn two reused %d prompt tokens with the chain, %d without: the test needs the resident's prefix reuse on both", got.reused, ref.reused)
	}
	if sp.Temperature > 0 {
		// Every decode token is a device draw on both arms (the first of each generation is the prompt's, host-drawn).
		if want := 90 + 30 + 30 - 3; got.deviceSampled < want || ref.deviceSampled < want {
			t.Fatalf("device-drawn tokens: %d with the chain, %d without, want >= %d on both: a sampled arm left the device draw",
				got.deviceSampled, ref.deviceSampled, want)
		}
	}
	if !slices.Equal(got.one, ref.one) {
		t.Fatalf("one generation: the chain's tokens %v differ from the full-logits path's %v", got.one, ref.one)
	}
	if !slices.Equal(got.turn1, ref.turn1) || !slices.Equal(got.turn2, ref.turn2) {
		t.Fatalf("two turns: the chain's turns %v / %v differ from the full-logits path's %v / %v", got.turn1, got.turn2, ref.turn1, ref.turn2)
	}
}

// TestHLR_gatedChainMatchesTodaysPath is HL-R2 (docs/measurements/hl-2026-11/registration.md): greedy Generate on Metal under a gated
// processor, with the chain against greedyChainOff (today's path: ForwardArgmax while the gate is closed, Forward while it is open).
// The gate opens twice and, on every third open step, the processor bans the row's argmax, so the host's pick differs from the
// device's. The tokens must be equal, and the processor must run on the same steps. With the chain on, it serves exactly the closed
// steps: every emitted token's forward less the open steps' (the decode loop also asks for the forward after the last token), so an
// open step that stayed on the chain, or a closed one that missed it, changes the count. Cells: the committed fixture, and the 0.5B and 1.5B bench checkpoints from ~/models (the 1.5B as its Metal .giw).
func TestHLR_gatedChainMatchesTodaysPath(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	home, _ := os.UserHomeDir()
	text := func(n int) []int {
		p := make([]int, n)
		for i := range p {
			p[i] = 1000 + (i*37+5)%15000
		}
		return p
	}
	for _, c := range []struct {
		name, path string
		prompt     []int
	}{
		{"fixture", mc3ChainFixture, mc3ChainPrompt(5, 24)},
		{"0.5b", filepath.Join(home, "models", "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"), text(48)},
		{"1.5b", filepath.Join(home, "models", "qwen2.5-coder-1.5b-instruct-q4_k_m.int4.metal.v19.giw"), text(48)},
	} {
		t.Run(c.name, func(t *testing.T) { hlrCell(t, c.path, c.prompt) })
	}
}

func hlrCell(t *testing.T, path string, prompt []int) {
	if _, err := os.Stat(path); err != nil {
		t.Skipf("%s: %v", path, err)
	}
	const n = 64
	open := func(gen []int) bool { l := len(gen); return (l >= 5 && l < 12) || (l >= 30 && l < 40) }
	type arm struct {
		ids         []int
		calls, bans int
		served      int
	}
	run := func(off bool) arm {
		greedyChainOff = off
		defer func() { greedyChainOff = false }()
		m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 1024, ResidentKVSlots: 1})
		if err != nil {
			t.Fatalf("load %s: %v", path, err)
		}
		defer m.Close()
		a, ok := m.ResidentForwardForTest().(*metalResident)
		if !ok {
			t.Fatalf("no metal resident: %s", m.ResidentDecline())
		}
		if !off && !a.GreedyChainAvailable() {
			t.Fatalf("%s cannot run the greedy chain (%s): the cell would test nothing", filepath.Base(path), a.r.greedyChainWhyNot())
		}
		var o arm
		sp := decoder.SamplingParams{
			LogitProcessor: func(gen []int, logits []float32) {
				if o.calls++; o.calls%3 == 0 {
					logits[argmaxF(logits)] = float32(math.Inf(-1))
					o.bans++
				}
			},
			LogitProcessorGate: open,
		}
		s0 := a.r.chainServed
		ch, g := m.Generate(context.Background(), prompt, n, sp)
		for id := range ch {
			o.ids = append(o.ids, id)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("generate (chain off %v): %v", off, err)
		}
		o.served = a.r.chainServed - s0
		return o
	}
	ref, got := run(true), run(false)
	t.Logf("%s: %d tokens; chain on: %d served, %d processor calls (%d bans); off: %d served, %d calls",
		filepath.Base(path), len(got.ids), got.served, got.calls, got.bans, ref.served, ref.calls)
	if ref.served != 0 {
		t.Fatalf("greedyChainOff still served %d tokens", ref.served)
	}
	if !slices.Equal(got.ids, ref.ids) {
		t.Fatalf("with the chain the tokens are %v, without it %v", got.ids, ref.ids)
	}
	if got.calls != ref.calls || got.bans != ref.bans {
		t.Fatalf("the processor ran %d times (%d bans) with the chain and %d (%d) without", got.calls, got.bans, ref.calls, ref.bans)
	}
	if got.bans == 0 {
		t.Fatalf("no open step banned the argmax: the cell would not show a host pick that differs from the device's")
	}
	if len(got.ids) != n {
		t.Fatalf("%d tokens, want %d (an early EOS would skip the second gate window): change the prompt", len(got.ids), n)
	}
	// the chain serves exactly the closed steps
	if want := len(got.ids) - got.calls; got.served != want {
		t.Fatalf("the chain served %d forwards, want %d (%d emitted, %d open steps)", got.served, want, len(got.ids), got.calls)
	}
}

// greedyForTest is m's greedy reply to prompt, n tokens at most.
func greedyForTest(t *testing.T, m *decoder.Model, prompt []int, n int) []int {
	t.Helper()
	ch, g := m.Generate(context.Background(), prompt, n, decoder.SamplingParams{})
	var ids []int
	for id := range ch {
		ids = append(ids, id)
	}
	if err := g.Err(); err != nil {
		t.Fatalf("generate: %v", err)
	}
	return ids
}

// TestChainEmbed_metalHoldsNoSecondTable: after a real load and its first greedy request, the greedy chain gathers from the
// host's own int8 embedding table: the device buffer is over the table's bytes, and the request allocated no buffer its size.
// With GOINFER_METAL_ALIAS=0 the chain copies the table, and both give the same tokens. Two models are loaded in turn and the
// first closed while the second serves; a closed model answers with an error and a fork between requests changes nothing. A tied
// head gathers from the LM head's buffers and its table is left where the loader put it.
func TestChainEmbed_metalHoldsNoSecondTable(t *testing.T) {
	requireMetal(t)
	gguf := func(write func(string) error) func(*testing.T) string {
		return func(t *testing.T) string {
			p := filepath.Join(t.TempDir(), "tiny.gguf")
			if err := write(p); err != nil {
				t.Fatal(err)
			}
			return p
		}
	}
	phi3, llama := gguf(decoder.WritePhi3Q4KTinyGGUFForTest), gguf(decoder.WriteLlamaQ4KTinyGGUFForTest)
	dir := func(tied bool) func(*testing.T) string {
		return func(t *testing.T) string { return writeMC3FixtureTied(t, 4096, tied) }
	}
	for _, c := range []struct {
		name  string
		path  func(*testing.T) string
		quant string
		tied  bool
	}{
		{"q4k gguf", phi3, "q4k", false},
		{"q4k llama gguf", llama, "q4k", false},
		{"int4 gguf", llama, "int4", false},
		{"int8int8 gguf", llama, "int8int8", false},
		{"int4 safetensors", dir(false), "int4", false},
		{"int8int8 safetensors", dir(false), "int8int8", false},
		{"int4 tied", dir(true), "int4", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			path := c.path(t)
			load := func(knobs *decoder.Knobs) (*decoder.Model, *resident) {
				t.Helper()
				m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: c.quant, DirectLoad: true, ResidentContext: 64,
					ResidentKVSlots: 1, Knobs: knobs})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { m.Close() })
				a, ok := m.ResidentForwardForTest().(*metalResident)
				if !ok {
					t.Fatalf("not resident on Metal: %s", m.ResidentDecline())
				}
				return m, a.r
			}
			prompt := []int{1, 7, 3, 12, 5}
			const n = 24

			m, r := load(nil)
			q8, _, _, ok := m.Weights().Embed.Int8()
			if !ok {
				t.Fatalf("the embedding table is %q, not int8", m.Weights().Embed.Kind())
			}
			if r.lmTied != c.tied {
				t.Fatalf("lmTied %v, want %v", r.lmTied, c.tied)
			}
			var copies []gpudev.AllocTrace
			gpudev.AllocTraceForTest = func(_ *gpudev.Device, a gpudev.AllocTrace) {
				if !a.FileMapped && a.Length >= int64(len(q8)) && a.Length < int64(len(q8))+16384 {
					copies = append(copies, a)
				}
			}
			got := greedyForTest(t, m, prompt, n)
			gpudev.AllocTraceForTest = nil
			if r.chainServed == 0 {
				t.Fatal("the greedy chain served no token, so nothing asked for the table")
			}
			if c.tied {
				if r.chainEmbW != (Buffer{}) {
					t.Error("a tied head made a gather table of its own")
				}
				return
			}
			if p := unsafe.Pointer(&r.chainEmbW.Int8s()[0]); p != unsafe.Pointer(&q8[0]) {
				t.Errorf("the chain's table is at %p, the host's at %p: Metal holds a second copy", p, &q8[0])
			}
			if len(copies) != 0 {
				t.Errorf("the first request allocated %d table-sized buffers: %+v", len(copies), copies)
			}

			off := decoder.Knobs{"GOINFER_METAL_ALIAS": "0"}
			mc, rc := load(&off)
			if want := greedyForTest(t, mc, prompt, n); !slices.Equal(got, want) || rc.chainServed == 0 {
				t.Errorf("tokens %v over the shared table, %v over a copy (chain served %d)", got, want, rc.chainServed)
			}

			m2, _ := load(nil)
			if b := greedyForTest(t, m2, prompt, n); !slices.Equal(b, got) {
				t.Errorf("a second model's tokens %v, want %v", b, got)
			}
			if r.chainEmbPages == nil {
				t.Error("the table has no mapping of its own while the model is open")
			}
			w, codes := m.Weights(), slices.Clone(q8)
			if err := m.Close(); err != nil {
				t.Fatal(err)
			}
			if r.chainEmbPages != nil {
				t.Error("Close left the table mapped")
			}
			if back, _, _, ok := w.Embed.Int8(); !ok || !slices.Equal(back, codes) || unsafe.Pointer(&back[0]) == unsafe.Pointer(&q8[0]) {
				t.Error("Close did not put the table back on the heap unchanged")
			}
			if err := exec.Command("/usr/bin/true").Run(); err != nil {
				t.Fatalf("a child process with the table bound: %v", err)
			}
			if b := greedyForTest(t, m2, prompt, n); !slices.Equal(b, got) {
				t.Errorf("after the first model closed, the second's tokens are %v, want %v", b, got)
			}
			ch, g := m.Generate(context.Background(), prompt, n, decoder.SamplingParams{})
			for range ch {
			}
			if g.Err() == nil {
				t.Error("a closed model generated")
			}
		})
	}
}

// TestChainEmbed_closeWhileGenerating: Close from another goroutine while the chain has command buffers in flight over the shared
// table waits for them before the table is unmapped.
func TestChainEmbed_closeWhileGenerating(t *testing.T) {
	requireMetal(t)
	path := writeMC3FixtureTied(t, 4096, false)
	for i := range 12 {
		m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 1024, ResidentKVSlots: 1})
		if err != nil {
			t.Fatal(err)
		}
		a, ok := m.ResidentForwardForTest().(*metalResident)
		if !ok {
			t.Fatalf("not resident on Metal: %s", m.ResidentDecline())
		}
		ch, _ := m.Generate(context.Background(), []int{1, 7, 3, 12, 5}, 900, decoder.SamplingParams{})
		for range 2 + i { // into the chain, at a different token each time
			if _, ok := <-ch; !ok {
				t.Fatal("the generation ended before Close")
			}
		}
		closed := make(chan error, 1)
		go func() { closed <- m.Close() }()
		for range ch {
		}
		if err := <-closed; err != nil {
			t.Fatal(err)
		}
		if a.r.chainServed == 0 {
			t.Fatal("the greedy chain served no token before Close")
		}
	}
}

// TestChainEmbed_cpuGoesOnAfterTheResidentCloses: -backend auto builds the resident for this load, sharing the table, then closes
// it and serves on the CPU (autoMetalKeepsPrecision). The CPU's logits are the ones of a load that never had a resident, and a
// model's CPU path reads the same table before and after its resident closes.
func TestChainEmbed_cpuGoesOnAfterTheResidentCloses(t *testing.T) {
	requireMetal(t)
	const path = "../../testdata/deepseek-tiny" // Metal runs it at int4 whatever it is asked, which -backend auto refuses
	load := func(backend string, auto bool) *decoder.Model {
		t.Helper()
		m, err := decoder.Load(path, decoder.Options{Backend: backend, BackendAuto: auto, Quant: "int8int8", DirectLoad: true})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}
	logits := func(m *decoder.Model) []float32 {
		t.Helper()
		c, out := m.NewCache(0), []float32(nil)
		for _, id := range []int{1, 7, 3, 12, 5} {
			var err error
			if out, err = m.ForwardForTest(id, c); err != nil {
				t.Fatal(err)
			}
		}
		return slices.Clone(out)
	}
	want := logits(load("cpu", false))

	m := load("metal", false)
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok || a.r.chainEmbPages == nil {
		t.Fatalf("this load builds no resident that shares the table (%s), so it cannot show the fallback", m.ResidentDecline())
	}
	if !slices.Equal(logits(m), want) {
		t.Error("the CPU path over the shared table differs from a CPU load")
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(logits(m), want) {
		t.Error("the CPU path differs after the resident closed")
	}

	auto := load("metal", true)
	if auto.ResidentForwardForTest() != nil || !strings.Contains(auto.ResidentDecline(), "re-quantize") {
		t.Fatalf("-backend auto did not close a built resident: %q", auto.ResidentDecline())
	}
	if !slices.Equal(logits(auto), want) {
		t.Error("the CPU path after -backend auto closed the resident differs from a CPU load")
	}
}

// TestMapInt8_movesTheTableAndBack: the codes, scales and shape are unchanged by the move and by the way back, the mapped codes
// start whole pages, and a matrix of another kind is left alone.
func TestMapInt8_movesTheTableAndBack(t *testing.T) {
	const rows, cols = 301, 64 // not a whole number of pages
	q8, scales := make([]int8, rows*cols), make([]float32, rows)
	for i := range q8 {
		q8[i] = int8(i*7 + i/251)
	}
	for i := range scales {
		scales[i] = float32(i) / 3
	}
	want := slices.Clone(q8)
	w := linalg.WrapInt8(q8, scales, rows, cols, true)
	same := func(when string) {
		t.Helper()
		got, sc, w8a8, ok := w.Int8()
		if !ok || !w8a8 || !slices.Equal(got, want) || !slices.Equal(sc, scales) || w.Rows() != rows || w.Cols() != cols {
			t.Errorf("%s the table is not the loader's", when)
		}
	}
	pages, err := mapInt8(&w)
	if err != nil || pages == nil {
		t.Fatalf("mapInt8: %d bytes, %v", len(pages), err)
	}
	same("mapped,")
	got, _, _, _ := w.Int8()
	if p := os.Getpagesize(); unsafe.Pointer(&got[0]) != unsafe.Pointer(&pages[0]) || uintptr(unsafe.Pointer(&pages[0]))%uintptr(p) != 0 || len(pages)%p != 0 {
		t.Errorf("the codes do not start whole pages: %p in %p + %d", &got[0], &pages[0], len(pages))
	}
	unmapInt8(&w, pages)
	same("unmapped,")

	f := linalg.WrapF32(make([]float32, 8), 2, 4)
	if pages, err := mapInt8(&f); pages != nil || err != nil {
		t.Errorf("an f32 table was mapped: %d bytes, %v", len(pages), err)
	}
}
