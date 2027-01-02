package decoder

import (
	"context"
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// The tests of Options.KVShareWait on the copy fake, whose logits hash a slot's whole history: a row that is missing, stale or
// another conversation's changes every later token.

// waitRig is a copy-fake model of n slots with the wait on, chunked prefill, and conversation C decoding in the background, so a
// prompt that arrives is prefilled in 64-token chunks between C's steps.
type waitRig struct {
	m     *Model
	rf    *copyFake
	vocab int
	pre   []int
	wg    sync.WaitGroup
	gate  atomic.Pointer[donorGate]
}

// donorGate holds one prompt's prefill at the boundary after its first chunk until open is called.
type donorGate struct {
	prompt  []int
	reached chan struct{}
	opened  chan struct{}
	open    func()
}

func newWaitRig(t *testing.T, slots int, wait bool, set ...func(*waitRig)) *waitRig {
	t.Helper()
	m, rf := loadWithCopyFake(t, slots, "")
	if got := m.EnableResidentConcurrency(slots); got != slots {
		t.Fatalf("EnableResidentConcurrency(%d) = %d", slots, got)
	}
	r := &waitRig{m: m, rf: rf, vocab: m.w.Arch.VocabSize}
	r.pre = kv2Preamble(r.vocab)
	m.opts.ResidentPrefillChunk, m.opts.KVShareWait = 64, wait
	rf.delay = 3 * time.Millisecond
	for _, f := range set {
		f(r)
	}
	m.batcher.ChunkHookForTest = func(prompt []int, from int) {
		if g := r.gate.Load(); g != nil && from == 64 && slices.Equal(prompt, g.prompt) {
			close(g.reached)
			<-g.opened
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	ch, _ := m.Generate(ctx, snapToks(40, 9, r.vocab), 4000, SamplingParams{})
	<-ch // C is decoding
	r.wg.Go(func() {
		for range ch {
		}
	})
	t.Cleanup(func() {
		if g := r.gate.Load(); g != nil {
			g.open()
		}
		cancel()
		r.wg.Wait()
	})
	return r
}

type waitReply struct {
	ids         []int
	gen         *Generation
	donorFailed bool // the prefill it waited for published nothing
}

// start runs one generation in the background; the channel yields its reply.
func (r *waitRig) start(ctx context.Context, prompt []int, maxTok int) <-chan waitReply {
	out := make(chan waitReply, 1)
	ch, gen := r.m.Generate(ctx, prompt, maxTok, SamplingParams{})
	r.wg.Go(func() {
		var ids []int
		for id := range ch {
			ids = append(ids, id)
		}
		out <- waitReply{ids: ids, gen: gen}
	})
	return out
}

func until(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for end := time.Now().Add(20 * time.Second); !ok(); time.Sleep(200 * time.Microsecond) {
		if time.Now().After(end) {
			t.Fatalf("timed out waiting until %s", what)
		}
	}
}

// startDonor starts prompt and returns once its first chunk is prefilled. Its prefill goes no further until open is called, so
// whatever another request does before that, it does with this prefill in flight.
func (r *waitRig) startDonor(t *testing.T, ctx context.Context, prompt []int, maxTok int) (reply <-chan waitReply, open func()) {
	t.Helper()
	g := &donorGate{prompt: prompt, reached: make(chan struct{}), opened: make(chan struct{})}
	g.open = sync.OnceFunc(func() { close(g.opened) })
	r.gate.Store(g)
	reply = r.start(ctx, prompt, maxTok)
	select {
	case <-g.reached:
	case <-time.After(20 * time.Second):
		t.Fatal("the donor never reached its second chunk")
	}
	return reply, g.open
}

// decide starts a request and returns once it has begun to wait (true) or has finished without waiting. With a donor held, a
// request that finishes took its slot while that prefill was in flight.
func (r *waitRig) decide(t *testing.T, ctx context.Context, prompt []int, maxTok int) (reply <-chan waitReply, waited bool) {
	t.Helper()
	before := r.m.batcher.Flights.Waits()
	reply = r.start(ctx, prompt, maxTok)
	until(t, "the request has waited or finished", func() bool { return len(reply) > 0 || r.m.batcher.Flights.Waits() > before })
	return reply, r.m.batcher.Flights.Waits() > before
}

// mustWait is decide for a request that has to wait.
func (r *waitRig) mustWait(t *testing.T, ctx context.Context, prompt []int, maxTok int) <-chan waitReply {
	t.Helper()
	reply, waited := r.decide(t, ctx, prompt, maxTok)
	if !waited {
		t.Fatal("the request did not wait for the prefill in flight")
	}
	return reply
}

// alone is prompt's reply on a fresh one-slot model: nothing to share and nobody else running.
func alone(t *testing.T, prompt []int, maxTok int) []int {
	t.Helper()
	m, _ := loadWithCopyFake(t, 1, "")
	ch, gen := m.Generate(context.Background(), prompt, maxTok, SamplingParams{})
	var ids []int
	for id := range ch {
		ids = append(ids, id)
	}
	if gen.Err() != nil {
		t.Fatal(gen.Err())
	}
	return ids
}

func (got waitReply) check(t *testing.T, who string, want []int, reused int) {
	t.Helper()
	if err := got.gen.Err(); err != nil {
		t.Errorf("%s: %v", who, err)
	}
	if !slices.Equal(got.ids, want) {
		t.Errorf("%s replied %v, alone %v", who, got.ids, want)
	}
	if waited := got.gen.KVShareWait > 0; waited && reused == 0 && got.gen.Err() == nil && !got.donorFailed {
		t.Errorf("%s waited %v and copied nothing", who, got.gen.KVShareWait)
	}
	if got.gen.PrefillReused != reused || got.gen.PrefillShared != reused {
		t.Errorf("%s reused %d rows, %d of them copied; want %d of both", who, got.gen.PrefillReused, got.gen.PrefillShared, reused)
	}
}

// TestKVShareWait_sharesPrefixInFlight: B shares A's 327-token preamble (five whole blocks, 320 rows) and arrives between two
// chunks of A's prefill. With the wait it copies those rows and prefills its other 77; without it, it prefills all 397. Both
// replies are the ones each prompt gets alone.
func TestKVShareWait_sharesPrefixInFlight(t *testing.T) {
	const maxTok = 6
	for _, tc := range []struct {
		name   string
		wait   bool
		reused int
	}{{"on", true, 320}, {"off", false, 0}} {
		t.Run(tc.name, func(t *testing.T) {
			r := newWaitRig(t, 3, tc.wait)
			a, b := newKV2Conv(r.pre, 0, r.vocab).prompt, newKV2Conv(r.pre, 1, r.vocab).prompt
			ga, open := r.startDonor(t, context.Background(), a, maxTok)
			rb, waited := r.decide(t, context.Background(), b, maxTok)
			if waited != tc.wait {
				t.Errorf("B waited: %v, with the option %v", waited, tc.wait)
			}
			open()
			gb := <-rb
			(<-ga).check(t, "A", alone(t, a, maxTok), 0)
			gb.check(t, "B", alone(t, b, maxTok), tc.reused)
			if waited := gb.gen.KVShareWait > 0; waited != tc.wait {
				t.Errorf("B waited %v with the option %v", gb.gen.KVShareWait, tc.wait)
			}
		})
	}
}

// TestKVShareWait_fanOut: several requests over one preamble that arrive during its first prefill all copy it, and none waits for
// another that waits.
func TestKVShareWait_fanOut(t *testing.T) {
	const maxTok = 6
	r := newWaitRig(t, 5, true)
	prompts := make([][]int, 4)
	for c := range prompts {
		prompts[c] = newKV2Conv(r.pre, c, r.vocab).prompt
	}
	first, open := r.startDonor(t, context.Background(), prompts[0], maxTok)
	out := []<-chan waitReply{first}
	for _, p := range prompts[1:] {
		out = append(out, r.mustWait(t, context.Background(), p, maxTok))
	}
	open()
	for c, p := range prompts {
		want := 320
		if c == 0 {
			want = 0
		}
		(<-out[c]).check(t, string(rune('A'+c)), alone(t, p, maxTok), want)
	}
}

// TestKVShareWait_simultaneous: requests that arrive together, in any order, all finish with the replies they get alone.
func TestKVShareWait_simultaneous(t *testing.T) {
	const maxTok = 4
	r := newWaitRig(t, 5, true, func(r *waitRig) { r.rf.delay = 200 * time.Microsecond })
	for round := range 8 {
		var out [4]<-chan waitReply
		var prompts [4][]int
		for c := range out {
			pre := snapToks(327, 100+round, r.vocab)
			prompts[c] = newKV2Conv(pre, c, r.vocab).prompt
			out[c] = r.start(context.Background(), prompts[c], maxTok)
		}
		for c := range out {
			got := <-out[c]
			if want := alone(t, prompts[c], maxTok); got.gen.Err() != nil || !slices.Equal(got.ids, want) {
				t.Fatalf("round %d request %d: %v (err %v), alone %v", round, c, got.ids, got.gen.Err(), want)
			}
		}
	}
}

// TestKVShareWait_donorEndsEarly: a prefill that is cancelled, or refused by a full KV pool, publishes nothing. Its waiter goes on
// at once and prefills its whole prompt.
func TestKVShareWait_donorEndsEarly(t *testing.T) {
	const maxTok = 6
	for _, how := range []string{"cancelled", "pool full"} {
		t.Run(how, func(t *testing.T) {
			r := newWaitRig(t, 3, true)
			a, b := newKV2Conv(r.pre, 0, r.vocab).prompt, newKV2Conv(r.pre, 1, r.vocab).prompt
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			ga, open := r.startDonor(t, ctx, a, maxTok)
			gb := r.mustWait(t, context.Background(), b, maxTok)
			if how == "cancelled" {
				cancel()
			} else {
				r.rf.poolFull.Store(2) // the chunk, then the pass mc3Prefill falls back to
			}
			open()
			donor := <-ga
			if len(donor.ids) != 0 {
				t.Fatalf("the donor emitted %v; it was meant to end inside its prefill", donor.ids)
			}
			if how == "cancelled" && !errors.Is(donor.gen.Err(), context.Canceled) {
				t.Errorf("the donor's error is %v", donor.gen.Err())
			}
			if n := r.rf.poolFull.Load(); n != 0 {
				t.Errorf("%d refusals meant for the donor were left for B", n)
			}
			got := <-gb
			got.donorFailed = true
			got.check(t, "B", alone(t, b, maxTok), 0)
			if got.gen.KVShareWait <= 0 {
				t.Error("B reports no wait")
			}
		})
	}
}

// TestKVShareWait_waiterCancelled: a request cancelled while it waits ends then, with the context's error, and neither binds nor
// disturbs a slot; the prefill it waited for is unaffected.
func TestKVShareWait_waiterCancelled(t *testing.T) {
	const maxTok = 6
	r := newWaitRig(t, 3, true)
	a, b := newKV2Conv(r.pre, 0, r.vocab).prompt, newKV2Conv(r.pre, 1, r.vocab).prompt
	ga, open := r.startDonor(t, context.Background(), a, maxTok)
	ctx, cancel := context.WithCancel(context.Background())
	gb := r.mustWait(t, ctx, b, maxTok)
	cancel()
	got := <-gb // with the donor still held
	if !errors.Is(got.gen.Err(), context.Canceled) || len(got.ids) != 0 || got.gen.KVShareWait <= 0 {
		t.Errorf("the cancelled waiter emitted %v with error %v after waiting %v", got.ids, got.gen.Err(), got.gen.KVShareWait)
	}
	open()
	donor := <-ga
	donor.check(t, "A", alone(t, a, maxTok), 0)
	held := 0
	for s := range r.m.kvSlots().Count() {
		if r.m.kvSlots().Len(s) > 0 {
			held++
		}
	}
	if held > 2 {
		t.Errorf("%d slots hold a sequence, want at most A's and C's", held)
	}
}

// TestKVShareWait_modelClose: closing the model ends a waiter and the prefill it waits for.
func TestKVShareWait_modelClose(t *testing.T) {
	r := newWaitRig(t, 3, true)
	ga, open := r.startDonor(t, context.Background(), newKV2Conv(r.pre, 0, r.vocab).prompt, 6)
	gb := r.mustWait(t, context.Background(), newKV2Conv(r.pre, 1, r.vocab).prompt, 6)
	done := make(chan error, 1)
	go func() { done <- r.m.Close() }()
	select {
	case got := <-gb: // the close alone ends it: the donor is still held
		if got.gen.Err() == nil {
			t.Error("the waiter the close cut short reports no error")
		}
	case <-time.After(20 * time.Second):
		t.Fatal("the close did not end the waiting request")
	}
	open()
	select {
	case err := <-done:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("Close did not return")
	}
	if (<-ga).gen.Err() == nil {
		t.Error("the donor the close cut short reports no error")
	}
}

// TestKVShareWait_unrelatedRequest: while B waits for A's long prefill, a request that shares nothing takes its own slot, runs and
// finishes before either.
func TestKVShareWait_unrelatedRequest(t *testing.T) {
	const maxTok = 3
	r := newWaitRig(t, 4, true)
	pre := snapToks(1500, 5, r.vocab)
	a, b := newKV2Conv(pre, 0, r.vocab).prompt, newKV2Conv(pre, 1, r.vocab).prompt
	d := snapToks(30, 77, r.vocab)
	ga, open := r.startDonor(t, context.Background(), a, maxTok)
	gb := r.mustWait(t, context.Background(), b, maxTok)
	rd, waited := r.decide(t, context.Background(), d, maxTok)
	if waited {
		t.Fatal("a request that shares nothing waited")
	}
	gd := <-rd // with A held and B waiting
	if len(ga) > 0 || len(gb) > 0 {
		t.Errorf("before the donor went on, A had finished: %v, B: %v", len(ga) > 0, len(gb) > 0)
	}
	open()
	<-ga
	gd.check(t, "D", alone(t, d, maxTok), 0)
	(<-gb).check(t, "B", alone(t, b, maxTok), 1472)
}

// TestKVShareWait_sideCall: a read-only side call over the prefix in flight waits and copies it into a spare slot, leaving the
// parked conversation's slot alone; a NoEvict one never waits.
func TestKVShareWait_sideCall(t *testing.T) {
	const maxTok = 6
	r := newWaitRig(t, 4, true)
	parked := snapToks(200, 41, r.vocab)
	first := <-r.start(context.Background(), parked, maxTok)
	next := append(append(slices.Clone(parked), first.ids...), 3, 4, 5)

	a, b := newKV2Conv(r.pre, 0, r.vocab).prompt, newKV2Conv(r.pre, 1, r.vocab).prompt
	ga, open := r.startDonor(t, context.Background(), a, maxTok)
	gb := r.mustWait(t, WithKVScope(context.Background(), KVScope{ReadOnly: true}), b, maxTok)
	open()
	<-ga
	(<-gb).check(t, "the side call", alone(t, b, maxTok), 320)
	if got := <-r.start(context.Background(), next, maxTok); got.gen.PrefillReused < len(parked) || !slices.Equal(got.ids, alone(t, next, maxTok)) {
		t.Errorf("the parked conversation's next turn reused %d of %d rows", got.gen.PrefillReused, len(parked))
	}

	pre := snapToks(327, 6, r.vocab)
	ga, open = r.startDonor(t, context.Background(), newKV2Conv(pre, 0, r.vocab).prompt, maxTok)
	if _, waited := r.decide(t, WithKVScope(context.Background(), KVScope{NoEvict: true}), newKV2Conv(pre, 1, r.vocab).prompt, maxTok); waited {
		t.Error("a NoEvict request waited")
	}
	plain := r.mustWait(t, context.Background(), newKV2Conv(pre, 2, r.vocab).prompt, maxTok) // the same donor, without NoEvict
	open()
	<-ga
	<-plain
}

// TestKVShareWait_noWait: the cases in which a request acquires at once although a prefill of its prefix is in flight, each beside
// its control: the same pair without that one reason, where the request waits. The reply is the one it gets alone.
func TestKVShareWait_noWait(t *testing.T) {
	const maxTok = 4
	conv := func(rows, c int) func(*waitRig) []int {
		return func(r *waitRig) []int { return newKV2Conv(r.pre[:rows], c, r.vocab).prompt }
	}
	longer := func(own int) func(*waitRig) []int {
		return func(r *waitRig) []int { return append(slices.Clone(r.pre), snapToks(own, 8, r.vocab)...) }
	}
	type pair struct {
		off        bool // Options.KVShareOff
		a, b       func(*waitRig) []int
		aSc, scope KVScope
	}
	plain := pair{a: conv(327, 0), b: conv(327, 1)}
	for _, tc := range []struct {
		name             string
		refused, control pair
	}{
		{"sharing off for the model", pair{off: true, a: plain.a, b: plain.b}, plain},
		{"sharing off for the request", pair{a: plain.a, b: plain.b, scope: KVScope{Off: true}}, plain},
		{"sharing off for the donor", pair{a: plain.a, b: plain.b, aSc: KVScope{Off: true}}, plain},
		{"another namespace", pair{a: plain.a, b: plain.b, scope: KVScope{Namespace: "other"}},
			pair{a: plain.a, b: plain.b, aSc: KVScope{Namespace: "other"}, scope: KVScope{Namespace: "other"}}},
		{"three shared blocks", pair{a: conv(200, 0), b: conv(200, 1)}, pair{a: conv(256, 0), b: conv(256, 1)}},
		{"a donor with far more left than the request", pair{a: longer(1200), b: plain.b}, pair{a: longer(130), b: plain.b}},
	} {
		run := func(p pair, want bool) func(*testing.T) {
			return func(t *testing.T) {
				r := newWaitRig(t, 3, true, func(r *waitRig) { r.m.opts.KVShareOff = p.off })
				b := p.b(r)
				ga, open := r.startDonor(t, WithKVScope(context.Background(), p.aSc), p.a(r), maxTok)
				gb, waited := r.decide(t, WithKVScope(context.Background(), p.scope), b, maxTok)
				if waited != want {
					t.Errorf("waited: %v, want %v", waited, want)
				}
				open()
				<-ga
				if got := <-gb; got.gen.Err() != nil || !slices.Equal(got.ids, alone(t, b, maxTok)) || got.gen.KVShareWait > 0 != want {
					t.Errorf("replied %v (err %v) after waiting %v", got.ids, got.gen.Err(), got.gen.KVShareWait)
				}
			}
		}
		t.Run(tc.name, run(tc.refused, false))
		t.Run(tc.name+"/control", run(tc.control, true))
	}
}
