package serveapp

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/engine"
	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// batchResident is a fakeResident that batches its decode on as many KV slots as the model's load asked for. Every forward's argmax is
// the token whose id is its position, so a reply does not depend on what else runs. It counts the widest step it served.
type batchResident struct {
	fakeResident
	slots      int
	sequential bool // a verify costs as many steps as it checks tokens
	maxStep    atomic.Int32
}

func (f *batchResident) ResidentSubsystems() decoder.ResidentSubsystems {
	return decoder.ResidentSubsystems{Decode: batchDecode{f: f}, Prefill: decoder.NoopResidentPrefill{}, KV: batchKV{f: f}, Runtime: f}
}

func (f *batchResident) VerifyPathInfo() (bool, string, bool) { return !f.sequential, "", true }

func (f *batchResident) Forward(emb []float32, pos int) ([]float32, error) {
	time.Sleep(2 * time.Millisecond) // long enough that two requests sent together overlap
	return f.fakeResident.Forward(emb, pos)
}

type batchDecode struct {
	decoder.NoopResidentDecode
	f *batchResident
}

func (d batchDecode) BatchStepperAvailable() bool { return true }
func (d batchDecode) BatchStepRange() (int, int)  { return 2, d.f.slots }
func (d batchDecode) StepBatch(seqs []decoder.ResidentBatchSeq) ([]decoder.ResidentBatchOut, error) {
	d.f.maxStep.Store(max(d.f.maxStep.Load(), int32(len(seqs))))
	out := make([]decoder.ResidentBatchOut, len(seqs))
	for i, q := range seqs {
		lg, err := d.f.Forward(q.Emb, q.Pos)
		if err != nil {
			return nil, err
		}
		out[i] = decoder.ResidentBatchOut{Logits: lg, ID: -1}
	}
	return out, nil
}

type batchKV struct {
	decoder.NoopResidentKV
	f *batchResident
}

func (k batchKV) KVSlotterAvailable() bool { return true }
func (k batchKV) KVSlots() int             { return k.f.slots }
func (k batchKV) UseKVSlot(int) error      { return nil }

// batchBackend builds a batchResident, with the KV slots a Metal load of the model would ask for, and records what the load asked of it.
type batchBackend struct {
	decoder.Backend
	sequential bool
	rf         *batchResident
	asked      loadPlan
}

// loadPlan is what a load asks of its backend and what the planner makes of the model: the KV slots, the context, the memory kept for
// companions, and the placement with its KV and decode scratch on each GPU backend.
type loadPlan struct {
	slots, ctx      int
	pinned          bool
	extra, extraPos int64
	scratch         int64
	plans           map[string]decoder.Plan
}

func (b *batchBackend) BuildResident(m *decoder.Model) (decoder.ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	b.asked = loadPlan{slots: m.ResidentKVSlotsRequestFor("metal"), ctx: m.ResidentContextRequest(), pinned: m.ResidentContextPinned(),
		extra: m.ExtraResidentBytes(), extraPos: m.ExtraResidentKVPerPosition(), scratch: m.MetalDecodeScratchBytes(0), plans: map[string]decoder.Plan{}}
	for _, be := range []string{"metal", "cuda", "webgpu"} {
		b.asked.plans[be] = m.Plan(be, 8<<30, decoder.PlanRequest{Ctx: b.asked.ctx})
	}
	b.rf = &batchResident{fakeResident: fakeResident{vocab: vocab}, slots: b.asked.slots, sequential: b.sequential}
	return b.rf, true, nil
}

func (b *batchBackend) Close() error { return nil }

// Name is the backend whose operation table the decoder reads: Metal's keeps a recurrent model's state once per KV slot.
func (b *batchBackend) Name() string { return "metal" }

// thinkingCheckpointOf is tinyChatCheckpointOf with a template whose prompt opens a <think> block, and a tokenizer that has the tags.
func thinkingCheckpointOf(t *testing.T, fixture string) string {
	t.Helper()
	dir := tinyChatCheckpointOf(t, fixture)
	raw, err := os.ReadFile("../../../testdata/chat_think_goldens/think_modes.json")
	if err != nil {
		t.Fatal(err)
	}
	var goldens []struct {
		Checkpoint   string `json:"checkpoint"`
		ChatTemplate string `json:"chat_template"`
	}
	if err := json.Unmarshal(raw, &goldens); err != nil {
		t.Fatal(err)
	}
	var tmpl string
	for _, g := range goldens {
		if g.Checkpoint == "qwen3.5-9b" {
			tmpl = g.ChatTemplate
		}
	}
	if tmpl == "" {
		t.Fatal("no qwen3.5-9b template in the think goldens")
	}

	var tok map[string]any
	if err := json.Unmarshal(tinyChatTokenizer(t), &tok); err != nil {
		t.Fatal(err)
	}
	vocab, added := tok["model"].(map[string]any)["vocab"].(map[string]any), tok["added_tokens"].([]any)
	for _, s := range []string{"<think>", "</think>"} {
		id := len(vocab)
		vocab[s] = id
		added = append(added, map[string]any{"id": id, "content": s, "special": false})
	}
	tok["added_tokens"] = added
	for len(vocab) < 256 { // every id the fixtures can pick shows in the reply
		vocab[fmt.Sprintf("~%d", len(vocab))] = len(vocab)
	}
	b, err := json.Marshal(tok)
	if err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{"tokenizer.json": b, "chat_template.jinja": []byte(tmpl)} {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// specServer is a model loaded by newServer at 4 generations and 4 sessions, and what its startup printed.
type specServer struct {
	*server
	be      *batchBackend // nil on the CPU
	startup []string      // what it printed, a line each
	opts    decoder.Options
}

func loadSpecServer(t *testing.T, dir, backend, spec string, adaptive bool) *specServer {
	t.Helper()
	out := &specServer{}
	name := "cpu"
	if backend != "cpu" {
		out.be = &batchBackend{sequential: backend == "batches, sequential verify"}
		name = "webgpu" // a name the load accepts that this test binary does not link, and that -backend auto never tries
		decoder.RegisterBackend(name, func() (decoder.Backend, error) {
			cpu, err := decoder.NewBackend("cpu")
			out.be.Backend = cpu
			return out.be, err
		})
		defer decoder.RegisterBackend(name, nil) // the registry reads a nil factory as a backend that is not linked
	}
	cfg := config{models: modelFlag{{name: "tiny", path: dir}}, kvSessions: 4, kvSessionsSet: true, maxConcurrent: 4, spec: spec,
		specAdaptive: adaptive, thinking: "template", load: loadflags.Flags{Backend: name, Quant: "int8int8", WindowedKV: true, DirectLoad: true}}
	out.opts = cfg.models[0].options(&cfg)
	var err error
	printed := stderrOf(t, func() { out.server, err = newServer(cfg) })
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = out.models["tiny"].model.Close() })
	if got := out.models["tiny"].model.ResidentActive(); got != (out.be != nil) {
		t.Fatalf("resident active = %v on %s", got, backend)
	}
	for line := range strings.Lines(printed) {
		out.startup = append(out.startup, strings.TrimSpace(line))
	}
	return out
}

func (s *specServer) line(contains string) string {
	for _, l := range s.startup {
		if strings.Contains(l, contains) {
			return l
		}
	}
	return ""
}

// chat sends n identical chat requests at once and returns the reasoning and the answer, which must be the same for all.
func (s *specServer) chat(t *testing.T, n int) (reasoning, answer string) {
	t.Helper()
	ts := httptest.NewServer(http.HandlerFunc(s.handleChat))
	defer ts.Close()
	type reply struct{ reasoning, answer string }
	replies := make([]reply, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Go(func() {
			resp, err := http.Post(ts.URL, "application/json",
				strings.NewReader(`{"model":"tiny","messages":[{"role":"user","content":"q"}],"max_tokens":40,"temperature":0}`))
			if err != nil {
				t.Error(err)
				return
			}
			defer resp.Body.Close()
			body, _ := io.ReadAll(resp.Body)
			var got struct {
				Choices []struct {
					Message struct {
						Content   string `json:"content"`
						Reasoning string `json:"reasoning_content"`
					} `json:"message"`
				} `json:"choices"`
			}
			if err := json.Unmarshal(body, &got); err != nil || len(got.Choices) != 1 {
				t.Errorf("status %d: %s", resp.StatusCode, body)
				return
			}
			replies[i] = reply{got.Choices[0].Message.Reasoning, got.Choices[0].Message.Content}
		})
	}
	wg.Wait()
	for _, r := range replies[1:] {
		if r != replies[0] {
			t.Errorf("identical requests answered %+v and %+v", replies[0], r)
		}
	}
	return replies[0].reasoning, replies[0].answer
}

// TestSpecUnused_costsNothing: on a model that cannot use n-gram speculation, a server started with --spec ngram plans, batches and
// budgets reasoning exactly as one started without it, and differs only in the features line that says the flag is not used.
func TestSpecUnused_costsNothing(t *testing.T) {
	for _, tc := range []struct {
		name, fixture, backend string
		adaptive               bool
	}{
		{"sliding window, resident", "cohere2-tiny", "batches", false},
		{"sliding window, resident, -spec-adaptive", "cohere2-tiny", "batches", true},
		{"recurrent, resident", "lfm2-tiny", "batches", false},
		{"verify costs a step a token, resident", "llama-tiny", "batches, sequential verify", false},
		{"sliding window, CPU", "cohere2-tiny", "cpu", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := thinkingCheckpointOf(t, tc.fixture)
			plain, asked := loadSpecServer(t, dir, tc.backend, "", false), loadSpecServer(t, dir, tc.backend, "ngram", tc.adaptive)

			if !reflect.DeepEqual(plain.opts, asked.opts) {
				t.Errorf("load options differ:\nwithout --spec %+v\nwith           %+v", plain.opts, asked.opts)
			}
			if tc.backend != "cpu" {
				if plain.be.asked.slots != 4 || plain.be.asked.scratch == 0 {
					t.Fatalf("the load without --spec asked for %+v, which compares nothing", plain.be.asked)
				}
				if !reflect.DeepEqual(plain.be.asked, asked.be.asked) {
					t.Errorf("the load plan differs:\nwithout --spec %+v\nwith           %+v", plain.be.asked, asked.be.asked)
				}
			}

			if got := asked.line("features:"); !strings.Contains(got, "n-gram asked for, not used (") {
				t.Errorf("features line %q does not say that the flag is not used", got)
			}
			for _, l := range []string{"context:", "session reuse:", "concurrency:"} {
				if got, want := asked.line(l), plain.line(l); want == "" || got != want {
					t.Errorf("startup line %q, want it as without --spec: %q", got, want)
				}
			}
			if got := asked.line("concurrency:"); !strings.Contains(got, "4 generations at once") {
				t.Errorf("concurrency line %q, want 4 generations", got)
			}
			if got := asked.models["tiny"].concurrent; got != 4 {
				t.Errorf("%d generations at once, want 4", got)
			}

			// Grammar-fused drafts stay where only the cost of a verify rules the n-gram kind out.
			wantGrammar := tc.backend == "batches, sequential verify"
			if e := asked.models["tiny"].genEngine().(engine.Local); e.Speculative || e.GrammarSpeculative != wantGrammar {
				t.Errorf("the engine speculates %v, on grammars %v; want false and %v", e.Speculative, e.GrammarSpeculative, wantGrammar)
			}

			wantR, wantA := plain.chat(t, 2)
			gotR, gotA := asked.chat(t, 2)
			if wantA == "" {
				t.Fatalf("the server without --spec never closed the reasoning block (%q), so the budget is not observed", wantR)
			}
			if gotR != wantR || gotA != wantA {
				t.Errorf("reasoning %q and answer %q, want %q and %q as without --spec", gotR, gotA, wantR, wantA)
			}
			if tc.backend != "cpu" {
				if got := asked.be.rf.maxStep.Load(); got < 2 {
					t.Errorf("two requests at once were served by steps of %d sequence(s), want 2", got)
				}
			}
		})
	}
}

// TestSpecUnused_blockDrafterKeepsItsLimits: a block drafter takes n-gram's place, and still runs one generation at a time without a
// reasoning budget on a resident that batches.
func TestSpecUnused_blockDrafterKeepsItsLimits(t *testing.T) {
	s := loadSpecServer(t, thinkingCheckpointOf(t, "llama-tiny"), "batches", "", false)
	lm := s.models["tiny"]
	lm.blockSpec = &fakeDrafter{}
	lm.decideSpec(true)
	if lm.spec || lm.grammarSpec || lm.specDecline != "the block drafter drafts instead" {
		t.Errorf("n-gram in use = %v, grammar-fused = %v, decline %q; want neither, because the drafter drafts", lm.spec, lm.grammarSpec, lm.specDecline)
	}
	if lm.setConcurrency(s.cfg); lm.concurrent != 1 {
		t.Errorf("%d generations at once with a block drafter, want 1", lm.concurrent)
	}
	gr := genRequest{maxTokens: 160}
	s.applyBudget(lm, &gr, lm.tmpl, nil, thinkSettings{})
	if gr.sp.LogitProcessor != nil {
		t.Error("a reasoning budget installed on a model with a block drafter, whose drafter a logit processor turns off")
	}
}

// TestSpecUsed_keepsItsLimits: a model that uses the n-gram speculation asked for runs one generation at a time, says why, and serves
// no reasoning budget; with --spec-adaptive it runs several.
func TestSpecUsed_keepsItsLimits(t *testing.T) {
	dir := thinkingCheckpointOf(t, "llama-tiny")
	s := loadSpecServer(t, dir, "batches", "ngram", false)
	if got := s.line("features:"); !strings.HasSuffix(got, "speculative: n-gram") {
		t.Errorf("features line %q does not say that the model speculates", got)
	}
	if got := s.models["tiny"].concurrent; got != 1 {
		t.Errorf("%d generations at once, want 1", got)
	}
	const want = "concurrency: one generation at a time — -max-concurrent 4 needs a resident that batches decode " +
		"(a dense family on 2+ resident KV slots, no --drafter or adapter, and no --spec in use)"
	if got := s.line("concurrency:"); !strings.HasSuffix(got, want) {
		t.Errorf("concurrency line %q, want %q", got, want)
	}
	if reasoning, answer := s.chat(t, 2); reasoning == "" || answer != "" {
		t.Errorf("reasoning %q and answer %q, want the reasoning never forced closed", reasoning, answer)
	}
	if got := s.be.rf.maxStep.Load(); got != 0 {
		t.Errorf("a step served %d sequences, want no batched step", got)
	}
	if got := loadSpecServer(t, dir, "batches", "ngram", true).models["tiny"].concurrent; got != 4 {
		t.Errorf("with --spec-adaptive %d generations at once, want 4", got)
	}
}
