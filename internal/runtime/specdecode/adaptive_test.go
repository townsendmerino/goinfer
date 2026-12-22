package specdecode

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
	"time"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/resident"
)

// Theta's domain and the per-backend wiring.
//
// The bug these pin: AdaptiveDepth enforced Theta in [0,1) and reset anything outside it to 0.5, but Metal's measured
// Theta is above 1 (a verify node costs more than a decode step), so EVERY value Metal actually has was replaced by 0.5,
// the most over-drafting setting on the dial, chosen automatically at the one moment the measurement said "do not draft
// at all".

// TestTheta_geOneIsLegalAndDisablesDrafting is the domain fix. A Theta >= 1 must
// survive ensure() and must produce depth 0 for every acceptance rate, because
// alpha < 1 always and a node costing a full step can never be repaid.
func TestTheta_geOneIsLegalAndDisablesDrafting(t *testing.T) {
	for _, theta := range []float64{1.0, 1.02, 1.048, 2.0} {
		a := &AdaptiveDepth{Theta: theta}
		EnsureAdaptive(a)
		if a.Theta != theta {
			t.Fatalf("Theta %v was rewritten to %v — the domain still rejects the measured value", theta, a.Theta)
		}
		// Every alpha, including one that would otherwise draft the maximum.
		for _, alpha := range []float64{0.1, 0.5, 0.9, 0.99, 0.9999} {
			SetAlpha(a, alpha)
			if d := a.Depth(8); d != 0 {
				t.Fatalf("Theta=%v alpha=%v: drafted %d, want 0 (a node costs a whole step)", theta, alpha, d)
			}
		}
	}
}

// TestTheta_geOneSkipsTheProbe. The periodic probe forces D>=1 after ProbeEvery
// idle rounds to refresh a stale alpha. When Theta >= 1 the decision does not
// depend on alpha at all, so the probe cannot change any future answer and is
// pure wasted draft work — a token drafted and thrown away every 16 rounds,
// forever, on Metal.
//
// This is a separate assertion from the one above on purpose: the probe check
// sits BEFORE the alpha<=Theta test in Depth(), so a fix that only corrected the
// comparison would leave this path drafting and the test above would still pass.
func TestTheta_geOneSkipsTheProbe(t *testing.T) {
	a := &AdaptiveDepth{Theta: 1.02, ProbeEvery: 4}
	EnsureAdaptive(a)
	for range 20 { // well past ProbeEvery
		if d := a.Depth(8); d != 0 {
			t.Fatalf("probe fired under Theta>=1 (drafted %d); it can never change the answer", d)
		}
		a.Observe(0, 0) // the D=0 round that advances idle
	}
	if idle := IdleCount(a); idle < 4 {
		t.Fatalf("idle=%d — the probe path was never actually reached, so this test proved nothing", idle)
	}
}

// TestTheta_belowOneStillDrafts guards the fix from over-reaching: the whole
// point is that Theta < 1 behaves exactly as before.
func TestTheta_belowOneStillDrafts(t *testing.T) {
	a := &AdaptiveDepth{Theta: 0.25}
	EnsureAdaptive(a)
	SetAlpha(a, 0.9)
	d := a.Depth(8)
	if d <= 0 {
		t.Fatalf("Theta=0.25 alpha=0.9 drafted %d, want > 0 — the disable branch is too greedy", d)
	}
	// And the CUDA constant must draft DEEPER than the CPU one at equal alpha,
	// which is the entire reason for wiring it per backend.
	shallow := &AdaptiveDepth{Theta: ThetaFor("cpu")}
	EnsureAdaptive(shallow)
	SetAlpha(shallow, 0.9)
	deep := &AdaptiveDepth{Theta: ThetaFor("cuda")}
	EnsureAdaptive(deep)
	SetAlpha(deep, 0.9)
	if !(deep.Depth(8) > shallow.Depth(8)) {
		t.Fatalf("cuda depth %d not deeper than cpu depth %d at alpha=0.9 — the table is not doing anything",
			deep.Depth(8), shallow.Depth(8))
	}
}

// TestThetaFor_measuredValues pins the table to the measurements, so a future
// edit that "tidies" a constant has to change a test that says where it came
// from. Bounds, not exact equality: the point is the regime each backend is in.
func TestThetaFor_measuredValues(t *testing.T) {
	if got := ThetaFor("metal"); got <= 0 || got >= 1.0 {
		t.Fatalf("metal Theta %v outside the measured 0.710-0.962 regime (layer-major batched ForwardN, re-measured 2026-09-17)", got)
	}
	if got := ThetaFor("cuda"); got <= 0 || got >= 0.5 {
		t.Fatalf("cuda Theta %v outside the measured 0.155-0.251 regime", got)
	}
	if got := ThetaFor("cpu"); got != DefaultTheta {
		t.Fatalf("cpu Theta %v != %v (re-measured 0.506/0.532 on 2026-09-01)", got, DefaultTheta)
	}
	if got := ThetaFor("nonesuch-backend"); got != DefaultTheta {
		t.Fatalf("unknown backend got %v, want the %v fallback", got, DefaultTheta)
	}
}

type fakeClock struct {
	cur time.Time
}

func newFakeClock() *fakeClock {
	return &fakeClock{cur: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
}

func (c *fakeClock) Now() time.Time          { return c.cur }
func (c *fakeClock) Advance(d time.Duration) { c.cur = c.cur.Add(d) }

var testAdaptiveTokens = AdaptiveTokens{
	ToolCallOpen:  248058,
	ToolCallClose: 248059,
	ThinkOpen:     248068,
	ThinkClose:    248069,
	CodeFenceIDs:  []int{71093, 52451},
}

func TestAdaptivePolicy_MTPToPlainStepDownAndBackoff(t *testing.T) {
	p := NewAdaptivePolicy(AdaptivePolicyConfig{
		HasMTP: true,
	})
	if p.Mode() != SpecModeMTP {
		t.Fatalf("start mode = %v, want mtp", p.Mode())
	}

	// Warmup 8 MTP rounds at ~90 tok/s (2 tokens / 22ms).
	for i := range 7 {
		if p.ObserveMTP([]int{10, 11}, 0.022) {
			t.Fatalf("warmup round %d switched prematurely", i)
		}
	}
	if !p.ObserveMTP([]int{10, 11}, 0.022) {
		t.Fatal("8th warmup round should enter L=1 calibration")
	}
	if p.Mode() != SpecModePlain || !p.CalibratingL1() {
		t.Fatalf("after warmup: mode=%v calibrating=%v, want plain+true", p.Mode(), p.CalibratingL1())
	}

	// Calibrate L=1 over 6 tokens at 100 tok/s (1 token / 10ms) -> 90 < 100*0.98 -> commit to Plain.
	for i := range 6 {
		if p.ObservePlain([]int{20}, 0.010) {
			t.Fatalf("calibration token %d switched back to MTP despite slower MTP", i)
		}
	}
	if p.Mode() != SpecModePlain || p.CalibratingL1() {
		t.Fatalf("after calibration: mode=%v calibrating=%v, want plain+false", p.Mode(), p.CalibratingL1())
	}
	if st := p.Stats(); st.SwitchesToPlain != 1 {
		t.Fatalf("SwitchesToPlain = %d, want 1", st.SwitchesToPlain)
	}

	// Verify exponential reprobe backoff: 16 -> 32 -> 64 -> 128 -> 128.
	wantIntervals := []int{16, 32, 64, 128, 128}
	for round, wantIV := range wantIntervals {
		if got := p.PlainReprobeInterval(); got != wantIV {
			t.Fatalf("cycle %d: PlainReprobeInterval = %d, want %d", round, got, wantIV)
		}
		for i := range wantIV - 1 {
			if p.ObservePlain([]int{20}, 0.010) {
				t.Fatalf("cycle %d plain token %d reprobed early (want %d)", round, i+1, wantIV)
			}
		}
		if !p.ObservePlain([]int{20}, 0.010) || p.Mode() != SpecModeMTP {
			t.Fatalf("cycle %d plain token %d did not reprobe MTP", round, wantIV)
		}
		// Failed 4-round reprobe (still ~90 tok/s vs 100 tok/s) steps back to Plain and doubles interval.
		for i := range 3 {
			if p.ObserveMTP([]int{10, 11}, 0.022) {
				t.Fatalf("cycle %d reprobe round %d stepped down early", round, i+1)
			}
		}
		if !p.ObserveMTP([]int{10, 11}, 0.022) || p.Mode() != SpecModePlain {
			t.Fatalf("cycle %d 4th reprobe round did not step down to Plain", round)
		}
	}
	st := p.Stats()
	if st.Reprobes != len(wantIntervals) || st.SwitchesToMTP != len(wantIntervals) {
		t.Fatalf("stats = %+v, want Reprobes=SwitchesToMTP=%d", st, len(wantIntervals))
	}
	if st.SwitchesToPlain != 1+len(wantIntervals) {
		t.Fatalf("SwitchesToPlain = %d, want %d", st.SwitchesToPlain, 1+len(wantIntervals))
	}
}

func TestAdaptivePolicy_HysteresisAndRecovery(t *testing.T) {
	p := NewAdaptivePolicy(AdaptivePolicyConfig{HasMTP: true})
	// Warmup MTP at ~120 tok/s (2 tok / 16.5ms).
	for range 8 {
		p.ObserveMTP([]int{1, 2}, 0.0165)
	}
	// Calibrate L=1 at 100 tok/s (1 tok / 10ms) -> MTP wins, switches back cleanly with SwitchesToPlain=0.
	switched := false
	for range 6 {
		switched = p.ObservePlain([]int{3}, 0.010)
	}
	if !switched || p.Mode() != SpecModeMTP {
		t.Fatalf("fast MTP should return after calibration: switched=%v mode=%v", switched, p.Mode())
	}
	if st := p.Stats(); st.SwitchesToPlain != 0 || st.Reprobes != 0 {
		t.Fatalf("fast MTP calibration polluted counters: %+v", st)
	}

	// One slow step inside an 8-round window must not trigger step-down.
	for i := range 8 {
		dt := 0.0165
		if i == 3 {
			dt = 0.030
		}
		if p.ObserveMTP([]int{1, 2}, dt) {
			t.Fatalf("single slow step at round %d stepped down", i)
		}
	}

	// One entire slow 8-round steady-state window (~66 tok/s) must be absorbed by hysteresis (streak=2).
	for range 8 {
		if p.ObserveMTP([]int{1}, 0.015) {
			t.Fatal("single slow steady-state window bypassed hysteresis")
		}
	}
	if p.Mode() != SpecModeMTP {
		t.Fatalf("mode = %v, want mtp after 1 slow window", p.Mode())
	}
	// A healthy window clears the low streak completely.
	for range 8 {
		if p.ObserveMTP([]int{1, 2}, 0.0165) {
			t.Fatal("healthy window should stay on MTP")
		}
	}
	// Two consecutive slow steady-state windows (16 rounds) step down to Plain.
	for i := range 15 {
		if p.ObserveMTP([]int{1}, 0.015) {
			t.Fatalf("round %d of 2-window drop switched early", i+1)
		}
	}
	if !p.ObserveMTP([]int{1}, 0.015) || p.Mode() != SpecModePlain {
		t.Fatal("2nd consecutive slow window did not step down to Plain")
	}

	// Fail first reprobe (interval 16 -> 32) even at 1.03x (Schmitt recover ratio is 1.05x),
	// then succeed on second reprobe at 1.21x -> reset interval to 16.
	for range 16 {
		p.ObservePlain([]int{3}, 0.010)
	}
	if p.Mode() != SpecModeMTP {
		t.Fatalf("mode = %v, want mtp at 16-token reprobe", p.Mode())
	}
	for range 4 {
		p.ObserveMTP([]int{1, 2}, 0.0194) // ~103 tok/s == 1.03x < 1.05x recover threshold
	}
	if p.Mode() != SpecModePlain || p.PlainReprobeInterval() != 32 {
		t.Fatalf("after marginal reprobe: mode=%v iv=%d, want plain/32", p.Mode(), p.PlainReprobeInterval())
	}
	for range 32 {
		p.ObservePlain([]int{3}, 0.010)
	}
	if p.Mode() != SpecModeMTP {
		t.Fatalf("mode = %v, want mtp at 32-token reprobe", p.Mode())
	}
	for range 4 {
		if p.ObserveMTP([]int{1, 2}, 0.0165) {
			t.Fatal("recovering MTP reprobe unexpectedly stepped down")
		}
	}
	if p.Mode() != SpecModeMTP || p.PlainReprobeInterval() != 16 {
		t.Fatalf("after recovery: mode=%v iv=%d, want mtp/16", p.Mode(), p.PlainReprobeInterval())
	}

	// Verify calibration snapshot seeds a subsequent generation without re-calibrating L=1.
	cal := p.Calibration()
	if !cal.Calibrated || cal.Mode != SpecModeMTP || cal.L1StepSecs <= 0 {
		t.Fatalf("unexpected calibration snapshot: %+v", cal)
	}
	p2 := NewAdaptivePolicy(AdaptivePolicyConfig{HasMTP: true, Initial: &cal})
	if p2.Mode() != SpecModeMTP || p2.CalibratingL1() {
		t.Fatalf("seeded policy: mode=%v cal=%v, want mtp+false", p2.Mode(), p2.CalibratingL1())
	}
	for range 16 {
		if p2.ObserveMTP([]int{1, 2}, 0.0165) {
			t.Fatal("seeded fast-MTP policy should not interrupt to calibrate L=1")
		}
	}
}

func TestAdaptivePolicy_DualDrafterTriggersAndThroughput(t *testing.T) {
	t.Run("tool_call routes to MTP and think_close restores DFlash", func(t *testing.T) {
		p := NewAdaptivePolicy(AdaptivePolicyConfig{
			HasDFlash: true,
			HasMTP:    true,
			PromptLen: 18000,
			Tokens:    testAdaptiveTokens,
		})
		p.SeedPromptContext(nil, testAdaptiveTokens.ToolCallOpen)
		if p.Mode() != SpecModeMTP {
			t.Fatalf("tool_call seed mode = %v, want mtp", p.Mode())
		}
		for range 23 {
			if p.ObserveMTP([]int{100, 101}, 0.026) {
				t.Fatal("short tool call reprobed DFlash too early")
			}
		}
		if !p.ObserveMTP([]int{100, 101}, 0.026) || p.Mode() != SpecModeDFlash {
			t.Fatal("24th MTP step should reprobe DFlash")
		}
		// Closing tool call resets probe timer so consecutive short tool calls stay in MTP.
		if !p.ObserveLookup([]int{testAdaptiveTokens.ToolCallOpen}) || p.Mode() != SpecModeMTP {
			t.Fatal("ObserveLookup(<tool_call>) did not switch to MTP")
		}
		for range 20 {
			if p.ObserveMTP([]int{100, 101}, 0.026) {
				t.Fatal("reprobed early inside tool call")
			}
		}
		if p.ObserveMTP([]int{testAdaptiveTokens.ToolCallClose, 198}, 0.026) || p.Mode() != SpecModeMTP {
			t.Fatal("</tool_call> should reset timer and remain in MTP")
		}
		for range 23 {
			if p.ObserveMTP([]int{100, 101}, 0.026) {
				t.Fatal("timer was not reset by </tool_call>")
			}
		}
		// Closing </think> immediately restores DFlash.
		p.ObserveLookup([]int{testAdaptiveTokens.ToolCallOpen})
		if !p.ObserveMTP([]int{testAdaptiveTokens.ThinkClose, 42}, 0.026) || p.Mode() != SpecModeDFlash {
			t.Fatal("</think> did not immediately restore DFlash")
		}
	})

	t.Run("code fence opening promotes DFlash and closing fence does not", func(t *testing.T) {
		p := NewAdaptivePolicy(AdaptivePolicyConfig{
			HasDFlash: true,
			HasMTP:    true,
			PromptLen: 16000,
			Tokens:    testAdaptiveTokens,
		})
		// Long-ctx requires 2 consecutive 6-step low windows to drop DFlash -> MTP.
		for range 11 {
			if p.ObserveDFlash([]int{1, 2}, 0.055) {
				t.Fatal("long-ctx DFlash dropped before 2-window streak")
			}
		}
		if !p.ObserveDFlash([]int{3, 4}, 0.055) || p.Mode() != SpecModeMTP {
			t.Fatal("2nd low DFlash window did not drop to MTP")
		}
		// Opening code fence promotes to DFlash immediately and resets backoff.
		if !p.ObserveMTP([]int{testAdaptiveTokens.CodeFenceIDs[0], 99}, 0.028) || p.Mode() != SpecModeDFlash {
			t.Fatal("opening code fence did not switch to DFlash")
		}
		// Drop back to MTP via <tool_call> or low throughput, then closing code fence must NOT promote.
		p.ObserveDFlash([]int{testAdaptiveTokens.ToolCallOpen}, 0.030)
		p.ObserveMTP([]int{testAdaptiveTokens.ToolCallClose}, 0.028)
		if p.ObserveMTP([]int{testAdaptiveTokens.CodeFenceIDs[0], 198}, 0.028) || p.Mode() != SpecModeMTP {
			t.Fatal("closing code fence spuriously promoted to DFlash")
		}
	})

	t.Run("dimensionless throughput ratio is hardware-speed invariant and lookup misses do not eject", func(t *testing.T) {
		slow := NewAdaptivePolicy(AdaptivePolicyConfig{HasDFlash: true, HasMTP: true, PromptLen: 16000, Tokens: testAdaptiveTokens})
		for range 10 {
			if slow.ObserveLookup([]int{1}) {
				t.Fatal("lookup miss ejected DFlash")
			}
		}
		for range 6 {
			if slow.ObserveDFlash([]int{1, 2, 3, 4, 5}, 0.110) {
				t.Fatal("high-AL DFlash ejected on 2x slower hardware")
			}
		}
		if slow.Mode() != SpecModeDFlash {
			t.Fatalf("slow mode = %v, want dflash", slow.Mode())
		}

		// DFlash + Plain fallback (no MTP) drops to Plain on low AL and reprobes DFlash.
		l1 := NewAdaptivePolicy(AdaptivePolicyConfig{HasDFlash: true, HasMTP: false, PromptLen: 18000, Tokens: testAdaptiveTokens})
		for range 11 {
			if l1.ObserveDFlash([]int{1}, 0.040) {
				t.Fatal("DFlash+Plain dropped before 2-window streak")
			}
		}
		if !l1.ObserveDFlash([]int{1}, 0.040) || l1.Mode() != SpecModePlain {
			t.Fatalf("DFlash+Plain mode = %v, want plain", l1.Mode())
		}
		for range 23 {
			if l1.ObservePlain([]int{1}, 0.020) {
				t.Fatal("DFlash+Plain reprobed early")
			}
		}
		if !l1.ObservePlain([]int{1}, 0.020) || l1.Mode() != SpecModeDFlash {
			t.Fatalf("DFlash+Plain did not reprobe DFlash at interval 24: mode=%v", l1.Mode())
		}
	})
}

type recordingMTPDrafter struct {
	pos       int
	calls     int
	lastStart int
	seenEmbs  [][]float32
	seenHids  [][]float32
	nextDraft int
	err       error
}

func (d *recordingMTPDrafter) Reset()             { d.pos = 0 }
func (d *recordingMTPDrafter) Truncate(pos int)   { d.pos = pos }
func (d *recordingMTPDrafter) Pos() int           { return d.pos }
func (d *recordingMTPDrafter) DeviceBytes() int64 { return 0 }
func (d *recordingMTPDrafter) StepArgmax(embs, hids [][]float32, startPos int) (int, error) {
	d.calls++
	d.lastStart = startPos
	d.seenEmbs = append(d.seenEmbs[:0], embs...)
	d.seenHids = append(d.seenHids[:0], hids...)
	if d.err != nil {
		return 0, d.err
	}
	d.pos = startPos + len(embs)
	return d.nextDraft, nil
}

type recordingBlockDrafter struct {
	fuseCalls    []int
	extendRows   int
	failOnCall   int // 1-based FuseContext call to fail
	failOnExtend int // 1-based ExtendContext call to fail
	extendCalls  int
}

func (d *recordingBlockDrafter) FuseContext(rows [][]float32) ([][]float32, error) {
	d.fuseCalls = append(d.fuseCalls, len(rows))
	if d.failOnCall > 0 && len(d.fuseCalls) == d.failOnCall {
		return nil, errors.New("injected fuse error")
	}
	return rows, nil
}
func (d *recordingBlockDrafter) ExtendContext(fused [][]float32) error {
	d.extendCalls++
	if d.failOnExtend > 0 && d.extendCalls == d.failOnExtend {
		return errors.New("injected extend error")
	}
	d.extendRows += len(fused)
	return nil
}
func (d *recordingBlockDrafter) TruncateContext(int)                         {}
func (d *recordingBlockDrafter) ContextLen() int                             { return d.extendRows }
func (d *recordingBlockDrafter) DraftBlock([][]float32) ([][]float32, error) { return nil, nil }
func (d *recordingBlockDrafter) DraftTokens([][]float32) ([]int, error)      { return nil, nil }

func TestDeferredSync_MTPAndDFlashParityAndOverflow(t *testing.T) {
	t.Run("MTP batch flush clones inputs and advances in one StepArgmax call", func(t *testing.T) {
		ds := NewDeferredSync(8, 8)
		src := []float32{1, 2, 3, 4}
		if !ds.EnqueueMTP(10, src) {
			t.Fatal("EnqueueMTP failed")
		}
		src[0] = 999 // caller mutation must not affect queued copy
		ok, err := ds.EnqueueMTPBatch([]int{11, 12}, [][]float32{{5, 6, 7, 8}, {9, 10, 11, 12}})
		if err != nil || !ok {
			t.Fatalf("EnqueueMTPBatch: ok=%v err=%v", ok, err)
		}
		if ds.MTPLen() != 3 || ds.MTPOverflowed() {
			t.Fatalf("len=%d overflow=%v, want 3/false", ds.MTPLen(), ds.MTPOverflowed())
		}
		if _, err := ds.EnqueueMTPBatch([]int{1}, nil); err == nil {
			t.Fatal("expected error on mismatched batch lengths")
		}

		rd := &recordingMTPDrafter{pos: 5, nextDraft: 77}
		draft, flushed, needReset, err := ds.FlushMTP(rd, func(id int) []float32 { return []float32{float32(id)} })
		if err != nil || needReset || flushed != 3 || draft != 77 {
			t.Fatalf("FlushMTP: draft=%d flushed=%d needReset=%v err=%v", draft, flushed, needReset, err)
		}
		if rd.calls != 1 || rd.lastStart != 5 || rd.pos != 8 {
			t.Fatalf("rd: calls=%d start=%d pos=%d, want 1/5/8", rd.calls, rd.lastStart, rd.pos)
		}
		if rd.seenHids[0][0] != 1 {
			t.Fatalf("queued hidden was aliased: got %v, want 1", rd.seenHids[0][0])
		}
		if ds.MTPLen() != 0 {
			t.Fatalf("queue not drained after flush: len=%d", ds.MTPLen())
		}
	})

	t.Run("MTP overflow drops rows and signals needReset without calling rd", func(t *testing.T) {
		ds := NewDeferredSync(2, 4)
		if !ds.EnqueueMTP(1, []float32{1}) || !ds.EnqueueMTP(2, []float32{2}) {
			t.Fatal("unexpected overflow within cap")
		}
		if ds.EnqueueMTP(3, []float32{3}) {
			t.Fatal("expected overflow past cap=2")
		}
		if !ds.MTPOverflowed() || ds.MTPLen() != 0 {
			t.Fatalf("overflow=%v len=%d, want true/0", ds.MTPOverflowed(), ds.MTPLen())
		}
		rd := &recordingMTPDrafter{pos: 10}
		_, flushed, needReset, err := ds.FlushMTP(rd, func(int) []float32 { return nil })
		if err != nil || !needReset || flushed != 0 || rd.calls != 0 {
			t.Fatalf("overflow FlushMTP: flushed=%d needReset=%v calls=%d err=%v", flushed, needReset, rd.calls, err)
		}
		if ds.MTPOverflowed() {
			t.Fatal("FlushMTP did not clear overflow flag")
		}
	})

	t.Run("DFlash chunked flush and overflow", func(t *testing.T) {
		ds := NewDeferredSync(8, BlockSpecFuseRows+10)
		rows := make([][]float32, BlockSpecFuseRows+5)
		for i := range rows {
			rows[i] = []float32{float32(i)}
		}
		if !ds.EnqueueDFlash(rows) {
			t.Fatal("EnqueueDFlash within cap failed")
		}
		bd := &recordingBlockDrafter{}
		flushed, needReset, err := ds.FlushDFlash(bd)
		if err != nil || needReset || flushed != len(rows) {
			t.Fatalf("FlushDFlash: flushed=%d needReset=%v err=%v", flushed, needReset, err)
		}
		if !slices.Equal(bd.fuseCalls, []int{BlockSpecFuseRows, 5}) || bd.extendRows != len(rows) {
			t.Fatalf("chunked fuseCalls=%v extendRows=%d", bd.fuseCalls, bd.extendRows)
		}
		if ds.EnqueueDFlash(make([][]float32, BlockSpecFuseRows+11)) {
			t.Fatal("expected DFlash overflow")
		}
		if !ds.DFlashOverflowed() {
			t.Fatal("DFlashOverflowed = false after overflow")
		}
		_, needReset, err = ds.FlushDFlash(bd)
		if err != nil || !needReset {
			t.Fatalf("overflow FlushDFlash: needReset=%v err=%v", needReset, err)
		}
	})

	t.Run("FlushMTP and FlushDFlash mark overflow on error and report partial DFlash progress", func(t *testing.T) {
		ds := NewDeferredSync(8, BlockSpecFuseRows*2)
		ds.EnqueueMTP(10, []float32{1, 2})
		rdErr := &recordingMTPDrafter{pos: 3, err: resident.ErrMTPSpanLimit}
		_, flushed, needReset, err := ds.FlushMTP(rdErr, func(int) []float32 { return []float32{0} })
		if !errors.Is(err, resident.ErrMTPSpanLimit) || flushed != 0 || needReset {
			t.Fatalf("FlushMTP err: flushed=%d needReset=%v err=%v", flushed, needReset, err)
		}
		if !ds.MTPOverflowed() || ds.MTPLen() != 0 {
			t.Fatalf("FlushMTP error did not mark overflow: overflow=%v len=%d", ds.MTPOverflowed(), ds.MTPLen())
		}

		// Second chunk failure in FlushDFlash returns first chunk's committed row count and marks overflow.
		rows := make([][]float32, BlockSpecFuseRows+7)
		for i := range rows {
			rows[i] = []float32{float32(i)}
		}
		ds.EnqueueDFlash(rows)
		bdErr := &recordingBlockDrafter{failOnCall: 2}
		flushed, needReset, err = ds.FlushDFlash(bdErr)
		if err == nil || flushed != BlockSpecFuseRows || needReset {
			t.Fatalf("partial FlushDFlash: flushed=%d needReset=%v err=%v, want %d/false/err", flushed, needReset, err, BlockSpecFuseRows)
		}
		if !ds.DFlashOverflowed() || ds.DFlashLen() != 0 {
			t.Fatalf("partial FlushDFlash did not mark overflow: overflow=%v len=%d", ds.DFlashOverflowed(), ds.DFlashLen())
		}

		// ExtendContext failure on first chunk reports 0 extended and marks overflow.
		ds.ResetDFlash()
		ds.EnqueueDFlash(rows[:3])
		bdExtErr := &recordingBlockDrafter{failOnExtend: 1}
		flushed, _, err = ds.FlushDFlash(bdExtErr)
		if err == nil || flushed != 0 || !ds.DFlashOverflowed() {
			t.Fatalf("ExtendContext err: flushed=%d overflow=%v err=%v", flushed, ds.DFlashOverflowed(), err)
		}
	})
}

func TestAdaptivePolicy_SanitizationZeroTokensAndDFlashReset(t *testing.T) {
	t.Run("NaN Inf zero and negative durations and config floats never poison state", func(t *testing.T) {
		p := NewAdaptivePolicy(AdaptivePolicyConfig{
			HasMTP:                true,
			MTPSwitchRatio:        math.NaN(),
			MTPRecoverRatio:       math.Inf(1),
			DFlashSwitchRatio:     math.Inf(-1),
			DFlashCodeSwitchRatio: math.NaN(),
			DFlashStepRatioPrior:  math.NaN(),
			Initial: &AdaptiveCalibration{
				Calibrated: true,
				L1StepSecs: math.NaN(),
				Mode:       SpecModePlain,
			},
		})
		if p.Mode() != SpecModeMTP {
			t.Fatalf("NaN Initial.L1StepSecs should be rejected, got mode=%v", p.Mode())
		}
		for _, dt := range []float64{0, -0.05, math.NaN(), math.Inf(1), math.Inf(-1)} {
			p.ObserveMTP([]int{1, 2}, dt)
		}
		for range 4 {
			p.ObserveMTP([]int{1, 2}, 0.01)
		}
		for _, dt := range []float64{0, -0.01, math.NaN(), math.Inf(1), math.Inf(-1), 0.01} {
			p.ObservePlain([]int{3}, dt)
		}
		st := p.Stats()
		if math.IsNaN(st.CalibratedL1TPS) || math.IsInf(st.CalibratedL1TPS, 0) ||
			math.IsNaN(st.LastMTPTPS) || math.IsInf(st.LastMTPTPS, 0) {
			t.Fatalf("non-finite rates leaked into stats: %+v", st)
		}

		// Also verify DFlash with non-finite durations stays finite.
		df := NewAdaptivePolicy(AdaptivePolicyConfig{HasDFlash: true, HasMTP: true})
		for _, dt := range []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1), 0.02} {
			df.ObserveDFlash([]int{1, 2, 3}, dt)
		}
		if math.IsNaN(df.dfWinSecs) || math.IsInf(df.dfWinSecs, 0) {
			t.Fatalf("dfWinSecs poisoned: %v", df.dfWinSecs)
		}
	})

	t.Run("zero-valued AdaptiveTokens never triggers on token id 0", func(t *testing.T) {
		p := NewAdaptivePolicy(AdaptivePolicyConfig{HasDFlash: true, HasMTP: true})
		p.SeedPromptContext([]int{0, 0}, 0)
		if p.Mode() != SpecModeDFlash || p.inToolCall || p.inThink || p.inCodeFence {
			t.Fatalf("zero tokens mutated state at seed: mode=%v tool=%v think=%v code=%v", p.Mode(), p.inToolCall, p.inThink, p.inCodeFence)
		}
		if p.ObserveLookup([]int{0}) || p.Mode() != SpecModeDFlash {
			t.Fatalf("ObserveLookup(0) fired with empty AdaptiveTokens")
		}
		if p.ObserveDFlash([]int{0, 0, 0, 0}, 0.02) || p.Mode() != SpecModeDFlash {
			t.Fatalf("ObserveDFlash(0) fired with empty AdaptiveTokens")
		}
		p.switchFromDFlash(false)
		if p.ObserveMTP([]int{0, 0}, 0.02) || p.Mode() != SpecModeMTP {
			t.Fatalf("ObserveMTP(0) fired with empty AdaptiveTokens")
		}
		if p.inToolCall || p.inThink || p.inCodeFence {
			t.Fatalf("token 0 toggled flags: tool=%v think=%v code=%v", p.inToolCall, p.inThink, p.inCodeFence)
		}
	})

	t.Run("DFlash transitions reset MTP window and doubleClamped avoids int overflow", func(t *testing.T) {
		p := NewAdaptivePolicy(AdaptivePolicyConfig{
			HasDFlash:       true,
			HasMTP:          true,
			EnableL1Gate:    true,
			MTPWarmupRounds: 4,
			Tokens:          testAdaptiveTokens,
		})
		p.switchFromDFlash(false)
		// Accumulate 3 warmup MTP rounds and then jump to DFlash on </think>.
		for range 3 {
			p.ObserveMTP([]int{1, 2}, 0.02)
		}
		if !p.ObserveMTP([]int{testAdaptiveTokens.ThinkClose}, 0.02) || p.Mode() != SpecModeDFlash {
			t.Fatal("expected </think> to switch to DFlash")
		}
		if p.mtpWinRounds != 0 || p.mtpLowStreak != 0 {
			t.Fatalf("switchToDFlash left stale MTP window: rounds=%d streak=%d", p.mtpWinRounds, p.mtpLowStreak)
		}
		p.mtpWinRounds, p.mtpLowStreak = 5, 1
		p.switchFromDFlash(false)
		if p.mtpWinRounds != 0 || p.mtpLowStreak != 0 {
			t.Fatalf("switchFromDFlash left stale MTP window: rounds=%d streak=%d", p.mtpWinRounds, p.mtpLowStreak)
		}
		if got := doubleClamped(math.MaxInt-1, 16, math.MaxInt); got != math.MaxInt {
			t.Fatalf("doubleClamped overflowed: got %d, want %d", got, math.MaxInt)
		}
	})
}

// oracleMTPHost serves a deterministic token sequence by target position while strictly enforcing
// sequential positions, exact fed tokens, and FlushFold invariants before any non-verify forward.
type oracleMTPHost struct {
	resident.RuntimeSubsystem
	clk         *fakeClock
	hidden      int
	promptLen   int
	oracle      []int // oracle[i] is the target token produced after position promptLen-1+i
	verifyDelay time.Duration
	singleDelay time.Duration
	capRows     int
	nextPos     int
	expectedTok int
	marked      bool
	flushes     int
	drops       int
	fastCalls   int
	verifyCalls int
	reenterRows int
}

func (h *oracleMTPHost) SetBatchedCapture([]int) error { return nil }
func (h *oracleMTPHost) BatchedCapture() [][]float32 {
	return [][]float32{make([]float32, h.capRows*h.hidden)}
}
func (h *oracleMTPHost) tokAt(pos int) int {
	idx := pos - (h.promptLen - 1)
	if idx < 0 || idx >= len(h.oracle) {
		return 1
	}
	return h.oracle[idx]
}
func (h *oracleMTPHost) PrefillLastNArgmax(embs [][]float32, startPos int) ([]int, error) {
	if h.marked {
		return nil, fmt.Errorf("PrefillLastNArgmax called with unflushed fold at pos %d", startPos)
	}
	h.capRows = len(embs)
	if startPos == 0 {
		h.nextPos = len(embs)
	} else {
		if startPos != h.nextPos {
			return nil, fmt.Errorf("PrefillLastNArgmax startPos=%d != nextPos=%d", startPos, h.nextPos)
		}
		if len(embs) == 1 && int(embs[0][0]) != h.expectedTok {
			return nil, fmt.Errorf("PrefillLastNArgmax fed tok=%d != expected=%d at pos %d", int(embs[0][0]), h.expectedTok, startPos)
		}
		h.nextPos += len(embs)
		if len(embs) == 1 {
			h.reenterRows++
			h.clk.Advance(h.singleDelay)
		}
	}
	out := make([]int, len(embs))
	for i := range embs {
		out[i] = h.tokAt(startPos + i)
	}
	h.expectedTok = out[len(out)-1]
	return out, nil
}
func (h *oracleMTPHost) VerifyLastNArgmax(embs [][]float32, startPos int) ([]int, error) {
	if startPos != h.nextPos {
		return nil, fmt.Errorf("VerifyLastNArgmax startPos=%d != nextPos=%d", startPos, h.nextPos)
	}
	if int(embs[0][0]) != h.expectedTok {
		return nil, fmt.Errorf("VerifyLastNArgmax fed row0 tok=%d != expected=%d at pos %d", int(embs[0][0]), h.expectedTok, startPos)
	}
	h.capRows = len(embs)
	h.verifyCalls++
	h.marked = false
	h.clk.Advance(h.verifyDelay)
	out := make([]int, len(embs))
	for i := range embs {
		out[i] = h.tokAt(startPos + i)
	}
	return out, nil
}
func (h *oracleMTPHost) FastStep(emb []float32, pos int) (int, error) {
	if h.marked {
		return 0, fmt.Errorf("FastGreedy called with unflushed fold at pos %d", pos)
	}
	if pos != h.nextPos {
		return 0, fmt.Errorf("FastGreedy pos=%d != nextPos=%d", pos, h.nextPos)
	}
	if int(emb[0]) != h.expectedTok {
		return 0, fmt.Errorf("FastGreedy fed tok=%d != expected=%d at pos %d", int(emb[0]), h.expectedTok, pos)
	}
	h.fastCalls++
	h.clk.Advance(h.singleDelay)
	next := h.tokAt(pos)
	h.nextPos++
	h.expectedTok = next
	return next, nil
}
func (h *oracleMTPHost) FoldVerified(n int) error {
	h.marked = true
	h.nextPos += n
	h.expectedTok = h.tokAt(h.nextPos - 1)
	return nil
}
func (h *oracleMTPHost) FlushFold() error {
	if h.marked {
		h.flushes++
		h.marked = false
	}
	return nil
}
func (h *oracleMTPHost) DropFold() {
	if h.marked {
		h.drops++
		h.marked = false
	}
}

type timedOracleDrafter struct {
	clk         *fakeClock
	delay       time.Duration
	pos         int
	calls       int
	resets      int
	spanLimitAt int
	draftSeq    int
}

func (d *timedOracleDrafter) Reset()             { d.pos = 0; d.resets++ }
func (d *timedOracleDrafter) Truncate(pos int)   { d.pos = pos }
func (d *timedOracleDrafter) Pos() int           { return d.pos }
func (d *timedOracleDrafter) DeviceBytes() int64 { return 0 }
func (d *timedOracleDrafter) StepArgmax(embs, _ [][]float32, startPos int) (int, error) {
	d.calls++
	d.clk.Advance(d.delay)
	if d.spanLimitAt > 0 && startPos+len(embs) >= d.spanLimitAt {
		return 0, resident.ErrMTPSpanLimit
	}
	d.pos = startPos + len(embs)
	d.draftSeq++
	return 200 + d.draftSeq, nil
}

func TestRunMTPSpec_AdaptiveTransitionsAndBitExactness(t *testing.T) {
	prompt := []int{1, 2, 3, 4}
	oracle := make([]int, 160)
	for i := range oracle {
		oracle[i] = 100 + i
	}

	makeEnv := func(clk *fakeClock, host *oracleMTPHost, rd *timedOracleDrafter, maxToks int, eos map[int]bool, cfg *AdaptivePolicyConfig) MTPSpecEnv {
		return MTPSpecEnv{
			Host: host, RD: rd, Fold: host, HiddenDim: host.hidden, MaxTokens: maxToks, EOS: eos,
			Embed: func(id int) []float32 {
				v := make([]float32, host.hidden)
				v[0] = float32(id)
				return v
			},
			SeedAnchor: func(embs [][]float32, pos int) (int, error) {
				ids, err := host.PrefillLastNArgmax(embs, pos)
				if err != nil {
					return 0, err
				}
				return ids[len(ids)-1], nil
			},
			CanFastGreedy:  true,
			FastGreedy:     host.FastStep,
			CtxCap:         func() int { return 512 },
			AdaptiveConfig: cfg,
		}
	}

	t.Run("slow MTP steps down to Plain, skips drafter calls, and stays 100% bit-exact", func(t *testing.T) {
		clk := newFakeClock()
		// MTP round (verify 15ms + draft 5ms = 20ms for 1 tok on reject = 50 tok/s) vs L=1 (10ms = 100 tok/s).
		host := &oracleMTPHost{clk: clk, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 15 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd := &timedOracleDrafter{clk: clk, delay: 5 * time.Millisecond}
		env := makeEnv(clk, host, rd, 90, nil, &AdaptivePolicyConfig{Now: clk.Now})

		out, st, _, completed, err := RunMTPSpec(context.Background(), env, prompt)
		if err != nil || !completed {
			t.Fatalf("RunMTPSpec: completed=%v err=%v", completed, err)
		}
		if !slices.Equal(out, oracle[:90]) {
			t.Fatalf("token divergence:\ngot  %v\nwant %v", out, oracle[:90])
		}
		if st.SwitchesToPlain < 2 || st.Reprobes < 1 || st.PlainTokens < 50 {
			t.Fatalf("expected adaptive step-down and reprobe, got %+v", st)
		}
		if host.fastCalls < 50 {
			t.Fatalf("expected FastGreedy calls during plain steps, got %d", host.fastCalls)
		}
		// Drafter calls must be far fewer than generated tokens because plain steps skip MTP completely.
		if rd.calls > st.Rounds+st.Reprobes+2 {
			t.Fatalf("drafter ran during plain steps: rd.calls=%d stats=%+v", rd.calls, st)
		}
		if rd.resets == 0 {
			t.Fatal("expected MTP Reset on Plain -> MTP reprobe")
		}
		if host.flushes == 0 {
			t.Fatal("expected FlushFold on MTP -> Plain transitions")
		}
	})

	t.Run("fast MTP stays locked in MTP with zero switches to plain", func(t *testing.T) {
		clk := newFakeClock()
		// Every draft matches oracle so MTP emits 2 tokens per 14ms (~143 tok/s) vs L=1 (10ms = 100 tok/s).
		host := &oracleMTPHost{clk: clk, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 12 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd := &timedOracleDrafter{clk: clk, delay: 2 * time.Millisecond}
		// Match drafts to oracle by using a wrapper drafter.
		matchRD := &matchingDrafter{timedOracleDrafter: rd}
		env := makeEnv(clk, host, rd, 60, nil, &AdaptivePolicyConfig{Now: clk.Now})
		env.RD = matchRD

		out, st, _, completed, err := RunMTPSpec(context.Background(), env, prompt)
		if err != nil || !completed {
			t.Fatalf("RunMTPSpec: completed=%v err=%v", completed, err)
		}
		if !slices.Equal(out, oracle[:60]) {
			t.Fatalf("token divergence:\ngot  %v\nwant %v", out, oracle[:60])
		}
		if st.SwitchesToPlain != 0 || st.Reprobes != 0 {
			t.Fatalf("fast MTP should stay locked in MTP: %+v", st)
		}
		if st.Rounds < 20 || st.PlainTokens > 10 {
			t.Fatalf("unexpected round/plain split for fast MTP: %+v", st)
		}
	})

	t.Run("EOS during plain step and ErrMTPSpanLimit on reprobe finish cleanly", func(t *testing.T) {
		clk := newFakeClock()
		host := &oracleMTPHost{clk: clk, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 15 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd := &timedOracleDrafter{clk: clk, delay: 5 * time.Millisecond}
		eosTok := oracle[20] // lands inside plain mode after step-down
		env := makeEnv(clk, host, rd, 80, map[int]bool{eosTok: true}, &AdaptivePolicyConfig{Now: clk.Now})

		out, st, _, completed, err := RunMTPSpec(context.Background(), env, prompt)
		if err != nil || !completed {
			t.Fatalf("EOS in plain: completed=%v err=%v", completed, err)
		}
		if !slices.Equal(out, oracle[:20]) {
			t.Fatalf("EOS in plain out = %v, want %v", out, oracle[:20])
		}
		if st.PlainTokens == 0 {
			t.Fatalf("expected EOS to be hit in plain mode, stats=%+v", st)
		}

		// ErrMTPSpanLimit during reprobe reenterMTP falls back cleanly to finishPlain.
		clk2 := newFakeClock()
		host2 := &oracleMTPHost{clk: clk2, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 15 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd2 := &timedOracleDrafter{clk: clk2, delay: 5 * time.Millisecond, spanLimitAt: 100}
		env2 := makeEnv(clk2, host2, rd2, 50, nil, &AdaptivePolicyConfig{
			Now:               clk2.Now,
			MTPWarmupRounds:   2,
			CalibrateL1Tokens: 2,
			PlainReprobeMin:   4,
		})
		// Arm spanLimit during plain mode so reenterMTP's StepArgmax after Reset hits ErrMTPSpanLimit.
		rd2.spanLimitAt = 0
		origFast := env2.FastGreedy
		env2.FastGreedy = func(emb []float32, pos int) (int, error) {
			if host2.fastCalls >= 4 {
				rd2.spanLimitAt = 1
			}
			return origFast(emb, pos)
		}
		out2, st2, _, completed2, err2 := RunMTPSpec(context.Background(), env2, prompt)
		if err2 != nil || !completed2 {
			t.Fatalf("spanLimit on reprobe: completed=%v err=%v", completed2, err2)
		}
		if !slices.Equal(out2, oracle[:50]) {
			t.Fatalf("spanLimit on reprobe out diverged")
		}
		if st2.Reprobes != 1 {
			t.Fatalf("expected exactly 1 reprobe before permanent plain fallback, got %+v", st2)
		}
	})

	t.Run("seeded Plain calibration skips prompt seedMTP, reprobes, and keeps interrupted reprobe Plain", func(t *testing.T) {
		clk := newFakeClock()
		host := &oracleMTPHost{clk: clk, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 15 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd := &timedOracleDrafter{clk: clk, delay: 5 * time.Millisecond}
		prior := AdaptiveCalibration{
			Calibrated:           true,
			L1StepSecs:           0.010,
			Mode:                 SpecModePlain,
			PlainReprobeInterval: 16,
			PromptLen:            len(prompt),
		}
		var gotCal AdaptiveCalibration
		// MaxTokens=20: seed(1) + 16 plain + 1 reenter + 2 MTP rounds (interrupted mid-reprobe!).
		env := makeEnv(clk, host, rd, 20, nil, &AdaptivePolicyConfig{Now: clk.Now, Initial: &prior})
		env.OnCalibration = func(c AdaptiveCalibration) { gotCal = c }

		out, st, _, completed, err := RunMTPSpec(context.Background(), env, prompt)
		if err != nil || !completed {
			t.Fatalf("seeded Plain RunMTPSpec: completed=%v err=%v", completed, err)
		}
		if !slices.Equal(out, oracle[:20]) {
			t.Fatalf("seeded Plain out diverged")
		}
		if st.Reprobes != 1 || st.PlainTokens < 16 {
			t.Fatalf("expected 1 reprobe after 16 plain tokens, got %+v", st)
		}
		// Prompt seedMTP was skipped; drafter only ran on reenterMTP + subsequent MTP rounds.
		if rd.calls > st.Rounds+1 {
			t.Fatalf("expected prompt seedMTP to be skipped: rd.calls=%d rounds=%d", rd.calls, st.Rounds)
		}
		if gotCal.Mode != SpecModePlain {
			t.Fatalf("interrupted reprobe flipped cached calibration mode to %v, want plain", gotCal.Mode)
		}
	})
}

type matchingDrafter struct {
	*timedOracleDrafter
}

func (m *matchingDrafter) StepArgmax(embs, hids [][]float32, startPos int) (int, error) {
	if _, err := m.timedOracleDrafter.StepArgmax(embs, hids, startPos); err != nil {
		return 0, err
	}
	// oracle[i] = 100 + i, so the token following curTok encoded in the last row's emb[0] is curTok+1.
	return int(embs[len(embs)-1][0]) + 1, nil
}

func makeOracleEnv(host *oracleMTPHost, rd resident.MTPDrafter, maxToks, ctxCap int, eos map[int]bool, cfg *AdaptivePolicyConfig) MTPSpecEnv {
	return MTPSpecEnv{
		Host: host, RD: rd, Fold: host, HiddenDim: host.hidden, MaxTokens: maxToks, EOS: eos,
		Embed: func(id int) []float32 {
			v := make([]float32, host.hidden)
			v[0] = float32(id)
			return v
		},
		SeedAnchor: func(embs [][]float32, pos int) (int, error) {
			ids, err := host.PrefillLastNArgmax(embs, pos)
			if err != nil {
				return 0, err
			}
			return ids[len(ids)-1], nil
		},
		CanFastGreedy:  true,
		FastGreedy:     host.FastStep,
		CtxCap:         func() int { return ctxCap },
		AdaptiveConfig: cfg,
	}
}

func TestRunMTPSpec_AdaptiveEdgeCasesAndMTPSpecEndToEnd(t *testing.T) {
	prompt := []int{1, 2, 3, 4}
	oracle := make([]int, 160)
	for i := range oracle {
		oracle[i] = 100 + i
	}

	t.Run("multi-transition Plain->MTP->Plain->MTP and HasDFlash forced off", func(t *testing.T) {
		clk := newFakeClock()
		// Alternate slow/fast verify delay so the loop transitions MTP -> Plain -> MTP -> Plain -> MTP.
		host := &oracleMTPHost{clk: clk, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 18 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd := &matchingDrafter{timedOracleDrafter: &timedOracleDrafter{clk: clk, delay: 2 * time.Millisecond}}
		// Passing HasDFlash=true must be forced off by RunMTPSpec so L=1 self-gating still runs.
		env := makeOracleEnv(host, rd, 70, 512, nil, &AdaptivePolicyConfig{
			HasDFlash:         true,
			Now:               clk.Now,
			MTPWarmupRounds:   2,
			MTPEvalRounds:     2,
			MTPReprobeRounds:  2,
			CalibrateL1Tokens: 2,
			MTPLowStreak:      1,
			PlainReprobeMin:   4,
		})
		// First 2 warmup rounds slow (20ms/2tok=100 vs 100, actually make reject? Use 24ms -> 83 tok/s),
		// then fast on reprobe 1 (12ms -> 166 tok/s), then slow again (24ms), then fast on reprobe 2.
		host.verifyDelay = 22 * time.Millisecond
		env.OnRound = func(int) {
			switch host.verifyCalls {
			case 2:
				host.verifyDelay = 10 * time.Millisecond
			case 4:
				host.verifyDelay = 22 * time.Millisecond
			case 6:
				host.verifyDelay = 10 * time.Millisecond
			}
		}
		out, st, _, completed, err := RunMTPSpec(context.Background(), env, prompt)
		if err != nil || !completed {
			t.Fatalf("multi-transition: completed=%v err=%v", completed, err)
		}
		if !slices.Equal(out, oracle[:70]) {
			t.Fatalf("multi-transition token divergence")
		}
		if st.SwitchesToPlain < 2 || st.Reprobes < 2 || host.flushes < 2 {
			t.Fatalf("expected >=2 step-downs, reprobes, and flushes, got stats=%+v flushes=%d", st, host.flushes)
		}
	})

	t.Run("ctx cancel and Emit stop during plain mode and before reenterMTP", func(t *testing.T) {
		clk := newFakeClock()
		host := &oracleMTPHost{clk: clk, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 18 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd := &timedOracleDrafter{clk: clk, delay: 5 * time.Millisecond}
		ctx, cancel := context.WithCancel(context.Background())
		prior := AdaptiveCalibration{Calibrated: true, L1StepSecs: 0.010, Mode: SpecModePlain, PlainReprobeInterval: 4, PromptLen: len(prompt)}
		emitted := 0
		env := makeOracleEnv(host, rd, 40, 512, nil, &AdaptivePolicyConfig{Now: clk.Now, Initial: &prior})
		// Cancel right on the 4th plain token (triggers ObservePlain->SpecModeMTP): ctx.Err() must block reenterMTP.
		env.Emit = func(ids []int) bool {
			emitted += len(ids)
			if emitted == 5 { // seed + 4 plain
				cancel()
			}
			return true
		}
		_, _, _, completed, err := RunMTPSpec(ctx, env, prompt)
		if !errors.Is(err, context.Canceled) || completed {
			t.Fatalf("cancel before reenterMTP: completed=%v err=%v, want false/context.Canceled", completed, err)
		}
		if host.reenterRows != 0 {
			t.Fatalf("reenterMTP ran after ctx cancel: reenterRows=%d", host.reenterRows)
		}

		// Emit returning false inside reenterMTP stops cleanly with completed=false.
		clk2 := newFakeClock()
		host2 := &oracleMTPHost{clk: clk2, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 18 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd2 := &timedOracleDrafter{clk: clk2, delay: 5 * time.Millisecond}
		emitted2 := 0
		env2 := makeOracleEnv(host2, rd2, 40, 512, nil, &AdaptivePolicyConfig{Now: clk2.Now, Initial: &prior})
		env2.Emit = func(ids []int) bool {
			emitted2 += len(ids)
			return emitted2 < 6 // stops on reenterMTP's emitted token (seed + 4 plain + 1 reenter)
		}
		out2, _, _, completed2, err2 := RunMTPSpec(context.Background(), env2, prompt)
		if err2 != nil || completed2 || !slices.Equal(out2, oracle[:6]) {
			t.Fatalf("Emit stop in reenterMTP: len=%d completed=%v err=%v", len(out2), completed2, err2)
		}
	})

	t.Run("ctxCap boundary and EOS on reenterMTP transition token", func(t *testing.T) {
		clk := newFakeClock()
		host := &oracleMTPHost{clk: clk, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 18 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd := &timedOracleDrafter{clk: clk, delay: 5 * time.Millisecond}
		prior := AdaptiveCalibration{Calibrated: true, L1StepSecs: 0.010, Mode: SpecModePlain, PlainReprobeInterval: 4, PromptLen: len(prompt)}
		// prompt(4) + 4 plain + 1 reenter = pos 9; ctxCap=10 -> pos+2=11 > ctxCap so reenterMTP skips StepArgmax and finishPlain emits last token.
		env := makeOracleEnv(host, rd, 40, 10, nil, &AdaptivePolicyConfig{Now: clk.Now, Initial: &prior})
		out, st, pos, completed, err := RunMTPSpec(context.Background(), env, prompt)
		if err != nil || !completed || pos != 10 || !slices.Equal(out, oracle[:7]) {
			t.Fatalf("ctxCap on reenterMTP: len=%d pos=%d completed=%v err=%v", len(out), pos, completed, err)
		}
		if rd.calls != 0 || st.Rounds != 0 {
			t.Fatalf("expected reenterMTP to skip StepArgmax when pos+2>ctxCap: rd.calls=%d st=%+v", rd.calls, st)
		}

		// EOS right on reenterMTP's transition token (oracle[5]).
		clk2 := newFakeClock()
		host2 := &oracleMTPHost{clk: clk2, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 18 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd2 := &timedOracleDrafter{clk: clk2, delay: 5 * time.Millisecond}
		env2 := makeOracleEnv(host2, rd2, 40, 512, map[int]bool{oracle[5]: true}, &AdaptivePolicyConfig{Now: clk2.Now, Initial: &prior})
		out2, _, _, completed2, err2 := RunMTPSpec(context.Background(), env2, prompt)
		if err2 != nil || !completed2 || !slices.Equal(out2, oracle[:5]) {
			t.Fatalf("EOS on reenterMTP: out=%v completed=%v err=%v", out2, completed2, err2)
		}
	})

	t.Run("MTPSpec.Generate end-to-end Commit, DropFold, and calibration prompt-shift invalidation", func(t *testing.T) {
		clk := newFakeClock()
		host := &oracleMTPHost{clk: clk, hidden: 8, promptLen: len(prompt), oracle: oracle, verifyDelay: 18 * time.Millisecond, singleDelay: 10 * time.Millisecond}
		rd := &timedOracleDrafter{clk: clk, delay: 5 * time.Millisecond}
		var committed []int
		sp := NewMTPSpec(MTPSpecHost{
			Host: host, Fold: host, RD: rd, Arch: &darch.Architecture{NumLayers: 4, HiddenDim: 8},
			HasRecurrent: true, CtxCap: func() int { return 2048 },
			Embed: func(id int) []float32 {
				v := make([]float32, 8)
				v[0] = float32(id)
				return v
			},
			SeedAnchor: func(embs [][]float32, pos int) (int, error) {
				ids, err := host.PrefillLastNArgmax(embs, pos)
				if err != nil {
					return 0, err
				}
				return ids[len(ids)-1], nil
			},
			CanFastGreedy: true,
			FastGreedy:    host.FastStep,
			Commit:        func(_, out []int, keep int) { committed = slices.Clone(out[:keep]) },
		})

		// Warmup calibration via Generate stores calibration and commits full output (including trailing token).
		out, _, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 25})
		if err != nil || !slices.Equal(out, oracle[:25]) || !slices.Equal(committed, oracle[:25]) {
			t.Fatalf("Generate 1: err=%v len(out)=%d len(committed)=%d", err, len(out), len(committed))
		}
		if host.marked {
			t.Fatal("pending fold not flushed after completed Generate")
		}
		// Seed a cached calibration at promptLen=4 and verify loadCalibration hits at 100 and invalidates at 600 (> 4*2+512).
		sp.storeCalibration(AdaptiveCalibration{Calibrated: true, L1StepSecs: 0.010, Mode: SpecModePlain, PlainReprobeInterval: 32, PromptLen: 4})
		if sp.loadCalibration(100) == nil {
			t.Fatal("expected loadCalibration hit at similar prompt length")
		}
		if sp.loadCalibration(600) != nil {
			t.Fatal("expected loadCalibration invalidation after prompt-length regime shift")
		}
		// Early exit via Emit returning false must DropFold and not Commit.
		committed = nil
		emits := 0
		_, _, err = sp.Generate(context.Background(), prompt, MTPSpecOptions{
			MaxTokens:       20,
			DisableAdaptive: true,
			Emit:            func([]int) bool { emits++; return emits < 2 },
		})
		if err != nil || host.drops == 0 || host.marked || committed != nil {
			t.Fatalf("early exit Generate: err=%v drops=%d marked=%v committed=%v", err, host.drops, host.marked, committed)
		}
	})
}
