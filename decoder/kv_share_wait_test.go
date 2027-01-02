package decoder

import (
	"context"
	"errors"
	"slices"
	"sync"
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
	stopC context.CancelFunc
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
	ctx, cancel := context.WithCancel(context.Background())
	r.stopC = cancel
	ch, _ := m.Generate(ctx, snapToks(40, 9, r.vocab), 4000, SamplingParams{})
	<-ch // C is decoding
	r.wg.Go(func() {
		for range ch {
		}
	})
	t.Cleanup(func() { cancel(); r.wg.Wait() })
	return r
}

type waitReply struct {
	ids []int
	gen *Generation
	at  time.Time // when its stream closed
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
		out <- waitReply{ids, gen, time.Now()}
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

// startDonor starts prompt and returns once its first chunk is prefilled and its last is not.
func (r *waitRig) startDonor(t *testing.T, ctx context.Context, prompt []int, maxTok int) <-chan waitReply {
	t.Helper()
	before := r.m.ResidentBatchStats().PrefillPasses
	out := r.start(ctx, prompt, maxTok)
	until(t, "the donor is prefilling", func() bool { return r.m.ResidentBatchStats().PrefillPasses > before })
	return out
}

func (r *waitRig) untilWaiting(t *testing.T, n int) {
	t.Helper()
	until(t, "a request is waiting", func() bool { return r.m.batcher.Flights.Waits() >= n })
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
			ga := r.startDonor(t, context.Background(), a, maxTok)
			gb := <-r.start(context.Background(), b, maxTok)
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
	out := []<-chan waitReply{r.startDonor(t, context.Background(), prompts[0], maxTok)}
	for _, p := range prompts[1:] {
		out = append(out, r.start(context.Background(), p, maxTok))
	}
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
			ga := r.startDonor(t, ctx, a, maxTok)
			gb := r.start(context.Background(), b, maxTok)
			r.untilWaiting(t, 1)
			if how == "cancelled" {
				cancel()
			} else {
				r.rf.poolFull.Store(2) // the chunk, then the pass mc3Prefill falls back to
			}
			donor := <-ga
			if len(donor.ids) != 0 {
				t.Fatalf("the donor emitted %v; it was meant to end inside its prefill", donor.ids)
			}
			if how == "cancelled" && !errors.Is(donor.gen.Err(), context.Canceled) {
				t.Errorf("the donor's error is %v", donor.gen.Err())
			}
			(<-gb).check(t, "B", alone(t, b, maxTok), 0)
		})
	}
}

// TestKVShareWait_waiterCancelled: a request cancelled while it waits ends then, with the context's error, and neither binds nor
// disturbs a slot; the prefill it waited for is unaffected.
func TestKVShareWait_waiterCancelled(t *testing.T) {
	const maxTok = 6
	r := newWaitRig(t, 3, true)
	a, b := newKV2Conv(r.pre, 0, r.vocab).prompt, newKV2Conv(r.pre, 1, r.vocab).prompt
	ga := r.startDonor(t, context.Background(), a, maxTok)
	ctx, cancel := context.WithCancel(context.Background())
	gb := r.start(ctx, b, maxTok)
	r.untilWaiting(t, 1)
	cancel()
	got, donor := <-gb, <-ga
	if !errors.Is(got.gen.Err(), context.Canceled) || len(got.ids) != 0 {
		t.Errorf("the cancelled waiter emitted %v with error %v", got.ids, got.gen.Err())
	}
	if !got.at.Before(donor.at) {
		t.Error("the cancelled waiter ended after the prefill it was waiting for")
	}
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
	ga := r.startDonor(t, context.Background(), newKV2Conv(r.pre, 0, r.vocab).prompt, 6)
	gb := r.start(context.Background(), newKV2Conv(r.pre, 1, r.vocab).prompt, 6)
	r.untilWaiting(t, 1)
	done := make(chan error, 1)
	go func() { done <- r.m.Close() }()
	select {
	case err := <-done:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("Close did not return with a request waiting")
	}
	if (<-ga).gen.Err() == nil || (<-gb).gen.Err() == nil {
		t.Error("a generation the close cut short reports no error")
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
	ga := r.startDonor(t, context.Background(), a, maxTok)
	gb := r.start(context.Background(), b, maxTok)
	r.untilWaiting(t, 1)
	gd := <-r.start(context.Background(), d, maxTok)
	ra, rb := <-ga, <-gb
	gd.check(t, "D", alone(t, d, maxTok), 0)
	rb.check(t, "B", alone(t, b, maxTok), 1472)
	if !gd.at.Before(ra.at) || !gd.at.Before(rb.at) {
		t.Errorf("the unrelated request finished at %v, A at %v, B at %v", gd.at, ra.at, rb.at)
	}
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
	ga := r.startDonor(t, context.Background(), a, maxTok)
	gb := r.start(WithKVScope(context.Background(), KVScope{ReadOnly: true}), b, maxTok)
	r.untilWaiting(t, 1)
	<-ga
	(<-gb).check(t, "the side call", alone(t, b, maxTok), 320)
	if got := <-r.start(context.Background(), next, maxTok); got.gen.PrefillReused < len(parked) || !slices.Equal(got.ids, alone(t, next, maxTok)) {
		t.Errorf("the parked conversation's next turn reused %d of %d rows", got.gen.PrefillReused, len(parked))
	}

	pre := snapToks(327, 6, r.vocab)
	ga = r.startDonor(t, context.Background(), newKV2Conv(pre, 0, r.vocab).prompt, maxTok)
	waits := r.m.batcher.Flights.Waits()
	<-r.start(WithKVScope(context.Background(), KVScope{NoEvict: true}), newKV2Conv(pre, 1, r.vocab).prompt, maxTok)
	<-ga
	if r.m.batcher.Flights.Waits() != waits {
		t.Error("a NoEvict request waited")
	}
}

// TestKVShareWait_noWait: the cases in which a request acquires at once. Its reply is the one it gets alone.
func TestKVShareWait_noWait(t *testing.T) {
	const maxTok = 4
	for _, tc := range []struct {
		name  string
		off   bool // Options.KVShareOff
		scope KVScope
		donor func(r *waitRig) []int
		b     func(r *waitRig) []int
	}{
		{name: "sharing off for the model", off: true},
		{name: "sharing off for the request", scope: KVScope{Off: true}},
		{name: "another namespace", scope: KVScope{Namespace: "other"}},
		{name: "three shared blocks",
			donor: func(r *waitRig) []int { return newKV2Conv(r.pre[:200], 0, r.vocab).prompt },
			b:     func(r *waitRig) []int { return newKV2Conv(r.pre[:200], 1, r.vocab).prompt }},
		{name: "a donor with far more left than the request",
			donor: func(r *waitRig) []int { return append(slices.Clone(r.pre), snapToks(1200, 8, r.vocab)...) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newWaitRig(t, 3, true, func(r *waitRig) { r.m.opts.KVShareOff = tc.off })
			a, b := newKV2Conv(r.pre, 0, r.vocab).prompt, newKV2Conv(r.pre, 1, r.vocab).prompt
			if tc.donor != nil {
				a = tc.donor(r)
			}
			if tc.b != nil {
				b = tc.b(r)
			}
			ga := r.startDonor(t, context.Background(), a, maxTok)
			got := <-r.start(WithKVScope(context.Background(), tc.scope), b, maxTok)
			<-ga
			if n := r.m.batcher.Flights.Waits(); n != 0 || got.gen.KVShareWait != 0 {
				t.Errorf("%d waits, %v waited; want none", n, got.gen.KVShareWait)
			}
			if got.gen.Err() != nil || !slices.Equal(got.ids, alone(t, b, maxTok)) {
				t.Errorf("replied %v (err %v)", got.ids, got.gen.Err())
			}
		})
	}
}
