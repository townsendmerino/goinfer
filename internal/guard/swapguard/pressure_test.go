package swapguard

import (
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

func TestPressureEvaluator_macOS(t *testing.T) {
	t.Setenv("GOINFER_SWAP_GUARD", "")
	const mib = int64(1 << 20)
	t0 := time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)

	t.Run("healthy load and single transient WARN with zero disk swap IO never trips", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig())
		seq := []struct {
			dt  time.Duration
			lvl probe.PressureLevel
		}{
			{0, probe.PressureNormal},
			{2 * time.Second, probe.PressureNormal},
			{4 * time.Second, probe.PressureWarn}, // brief 1-poll WARN (Arm B)
			{6 * time.Second, probe.PressureNormal},
			{8 * time.Second, probe.PressureWarn},
			{10 * time.Second, probe.PressureWarn}, // sustained WARN, still 0 disk swap IO
		}
		for _, step := range seq {
			e, why := ev.Observe(t0.Add(step.dt), probe.PressureSample{
				Level:         step.lvl,
				SwapIOKnown:   true,
				SwapInBytes:   100 * mib,
				SwapOutBytes:  200 * mib,
				SwapKnown:     true,
				SwapUsedBytes: 336 * mib,
			})
			if e != EventNone {
				t.Fatalf("at %s: unexpected event %v (%q)", step.dt, e, why)
			}
		}
	})

	t.Run("CRITICAL trips immediately and auto-recovers after ResumeAfter calm", func(t *testing.T) {
		cfg := DefaultServingPressureConfig()
		cfg.ResumeAfter = 30 * time.Second
		ev := NewPressureEvaluator(cfg)

		if e, _ := ev.Observe(t0, probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapKnown: true}); e != EventNone {
			t.Fatalf("baseline: got %v", e)
		}
		e, why := ev.Observe(t0.Add(2*time.Second), probe.PressureSample{Level: probe.PressureCritical, SwapIOKnown: true, SwapKnown: true})
		if e != EventTrip || !strings.Contains(why, "critical") {
			t.Fatalf("critical: got (%v, %q), want EventTrip mentioning critical", e, why)
		}
		// Calm starts at t+4s; must not recover before t+34s.
		if e, _ := ev.Observe(t0.Add(4*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapKnown: true}); e != EventNone {
			t.Fatalf("calm start: unexpected %v", e)
		}
		for d := 6 * time.Second; d < 34*time.Second; d += 2 * time.Second {
			if e, _ := ev.Observe(t0.Add(d), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapKnown: true}); e != EventNone {
				t.Fatalf("at %s, before ResumeAfter: unexpected %v", d, e)
			}
		}
		// At t+34s (30s continuous calm): auto-recovers with no permanent 503 latch-up!
		if e, _ := ev.Observe(t0.Add(34*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapKnown: true}); e != EventResume {
			t.Fatalf("at ResumeAfter: got %v, want EventResume", e)
		}
	})

	t.Run("sustained WARN plus active disk swap IO trips and recovers once IO stops", func(t *testing.T) {
		cfg := DefaultServingPressureConfig()
		cfg.ResumeAfter = 10 * time.Second
		ev := NewPressureEvaluator(cfg)

		ev.Observe(t0, probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapInBytes: 0, SwapOutBytes: 0})
		// First WARN poll with +70 MiB combined IO (under 128 MiB standalone swapout): streak=1 < WarnPolls(2) -> no trip yet.
		if e, _ := ev.Observe(t0.Add(2*time.Second), probe.PressureSample{Level: probe.PressureWarn, SwapIOKnown: true, SwapInBytes: 10 * mib, SwapOutBytes: 60 * mib}); e != EventNone {
			t.Fatalf("first WARN poll: got %v, want EventNone", e)
		}
		// Second consecutive WARN poll with +80 MiB combined IO -> trips!
		e, why := ev.Observe(t0.Add(4*time.Second), probe.PressureSample{Level: probe.PressureWarn, SwapIOKnown: true, SwapInBytes: 15 * mib, SwapOutBytes: 65 * mib})
		if e != EventTrip || !strings.Contains(why, "warning") {
			t.Fatalf("second WARN poll: got (%v, %q), want EventTrip", e, why)
		}
		// Pressure returns to NORMAL and swap IO freezes; after the 10s rate window expires + 10s ResumeAfter, recovers.
		ev.Observe(t0.Add(16*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapInBytes: 15 * mib, SwapOutBytes: 65 * mib})
		if e, _ := ev.Observe(t0.Add(26*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapInBytes: 15 * mib, SwapOutBytes: 65 * mib}); e != EventResume {
			t.Fatalf("after IO window + calm: got %v, want EventResume", e)
		}
	})

	t.Run("disk swap-in with swap-out trips even while pressure level is NORMAL", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig())
		ev.Observe(t0, probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapInBytes: 0})
		e, why := ev.Observe(t0.Add(2*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapInBytes: 40 * mib, SwapOutBytes: 1 * mib})
		if e != EventTrip || !strings.Contains(why, "swap-in") {
			t.Fatalf("swap-in thrash: got (%v, %q), want EventTrip mentioning swap-in", e, why)
		}
	})
}

func TestPressureEvaluator_linuxZramAndPSI(t *testing.T) {
	const (
		mib = int64(1 << 20)
		gib = int64(1 << 30)
	)
	t.Setenv("GOINFER_SWAP_GUARD", "")
	t0 := time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)

	t.Run("zram-only cold page compression with low PSI does not false-trip", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig())
		// Baseline 0.5 GiB zram, then +2 GiB written to zram (still 31% of 8 GiB zram), PSI calm -> no trip!
		ev.Observe(t0, probe.PressureSample{
			Level: probe.PressureNormal, SwapKnown: true, SwapUsedBytes: 512 * mib, SwapTotalBytes: 8 * gib,
			SwapIOKnown: true, SwapOutBytes: 0, ZramOnly: true, PSIKnown: true, PSISomeAvg10: 0.2, PSIFullAvg10: 0.0,
		})
		e, why := ev.Observe(t0.Add(2*time.Second), probe.PressureSample{
			Level: probe.PressureNormal, SwapKnown: true, SwapUsedBytes: 2560 * mib, SwapTotalBytes: 8 * gib,
			SwapIOKnown: true, SwapOutBytes: 2048 * mib, ZramOnly: true, PSIKnown: true, PSISomeAvg10: 1.5, PSIFullAvg10: 0.0,
		})
		if e != EventNone {
			t.Fatalf("healthy zram compression tripped: %v (%q)", e, why)
		}
	})

	t.Run("PSI critical trips even on swapless host and recovers when PSI falls", func(t *testing.T) {
		cfg := DefaultServingPressureConfig()
		cfg.ResumeAfter = 10 * time.Second
		ev := NewPressureEvaluator(cfg)

		ev.Observe(t0, probe.PressureSample{Level: probe.PressureNormal, PSIKnown: true})
		e, why := ev.Observe(t0.Add(2*time.Second), probe.PressureSample{
			Level: probe.PressureCritical, PSIKnown: true, PSISomeAvg10: 30.0, PSIFullAvg10: 12.0,
		})
		if e != EventTrip || !strings.Contains(why, "PSI") {
			t.Fatalf("PSI critical: got (%v, %q), want EventTrip mentioning PSI", e, why)
		}
		ev.Observe(t0.Add(4*time.Second), probe.PressureSample{Level: probe.PressureNormal, PSIKnown: true, PSISomeAvg10: 1.0, PSIFullAvg10: 0.0})
		if e, _ := ev.Observe(t0.Add(14*time.Second), probe.PressureSample{Level: probe.PressureNormal, PSIKnown: true, PSISomeAvg10: 0.5, PSIFullAvg10: 0.0}); e != EventResume {
			t.Fatalf("PSI recovery: got %v, want EventResume", e)
		}
	})

	t.Run("Rebaseline clears a trip and takes the swap now in use as the new zero", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig())
		ev.Observe(t0, probe.PressureSample{Level: probe.PressureNormal, SwapKnown: true, SwapUsedBytes: 100 * mib})
		e, why := ev.Observe(t0.Add(2*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapKnown: true, SwapUsedBytes: 4300 * mib})
		if e != EventTrip || !strings.Contains(why, "disk swap grew") {
			t.Fatalf("disk swap growth: got (%v, %q), want EventTrip", e, why)
		}
		if !ev.Rebaseline() {
			t.Fatal("Rebaseline returned false after trip")
		}
		if e, _ := ev.Observe(t0.Add(4*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapKnown: true, SwapUsedBytes: 4300 * mib}); e != EventNone {
			t.Fatalf("after Rebaseline: unexpected %v", e)
		}
	})
}

// GOINFER_SWAP_GUARD=N makes the serving guard trip at N MB of system disk swap growth; unset, at BackstopMB.
func TestServingPressureConfig_envSetsTheSwapLimit(t *testing.T) {
	for _, tc := range []struct {
		env  string
		want int64
	}{{"", 4096 << 20}, {"256", 256 << 20}, {"4096", 4096 << 20}, {"8192", 8192 << 20}, {"nonsense", 4096 << 20}} {
		t.Setenv("GOINFER_SWAP_GUARD", tc.env)
		if got := DefaultServingPressureConfig().BackstopLimit; got != tc.want {
			t.Errorf("GOINFER_SWAP_GUARD=%q: limit %d MiB, want %d", tc.env, got>>20, tc.want>>20)
		}
	}
}

// The load-time guard through loadPressure, which is what StartLoad and StartBuild call, on each OS's rules.
func TestLoadPressure_perOS(t *testing.T) {
	const mib = int64(1 << 20)
	t0 := time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)
	type reading struct {
		s    probe.PressureSample
		self int64 // MiB
	}
	disk := func(level probe.PressureLevel, in, out, used, self int64) reading {
		return reading{probe.PressureSample{Level: level, SwapIOKnown: true, SwapInBytes: in * mib, SwapOutBytes: out * mib,
			SwapKnown: true, SwapUsedBytes: used * mib}, self}
	}
	zramOnly := func(level probe.PressureLevel, self int64) reading {
		r := disk(level, 0, 3000, 3000, self)
		r.s.ZramOnly, r.s.SwapTotalBytes = true, 8192*mib
		return r
	}
	const normal, critical = probe.PressureNormal, probe.PressureCritical
	for _, tc := range []struct {
		name, goos string
		noSelf     bool
		a, b       reading
		want       string // a substring of the trip, or "" for no trip
	}{
		{"linux: own swap +600 MiB", "linux", false, disk(normal, 0, 0, 1000, 0), disk(normal, 0, 0, 1000, 600), "process's swap"},
		{"linux: own swap +400 MiB", "linux", false, disk(normal, 0, 0, 1000, 0), disk(normal, 0, 0, 1000, 400), ""},
		{"linux: another process adds 2 GiB of swap", "linux", false, disk(normal, 0, 0, 1000, 0), disk(normal, 0, 2048, 3048, 0), ""},
		{"linux: another process thrashes swap-in", "linux", false, disk(normal, 0, 0, 1000, 0), disk(normal, 500, 0, 1000, 0), ""},
		{"linux: system swap past the backstop", "linux", false, disk(normal, 0, 0, 1000, 0), disk(normal, 0, 0, 5200, 0), "system disk swap"},
		{"linux: PSI critical", "linux", false, disk(normal, 0, 0, 1000, 0), disk(critical, 0, 0, 1000, 0), "critical"},
		{"linux: no per-process reading, system +600 MiB", "linux", true, disk(normal, 0, 0, 1000, 0), disk(normal, 0, 0, 1600, 0), "system disk swap"},
		{"linux zram-only: VmSwap +3 GiB is compressed RAM", "linux", false, zramOnly(normal, 0), zramOnly(normal, 3000), ""},
		{"linux zram-only: PSI critical", "linux", false, zramOnly(normal, 0), zramOnly(critical, 0), "critical"},
		{"darwin: compressed pages +2 GiB, no disk swap", "darwin", false, disk(normal, 0, 0, 300, 0), disk(normal, 0, 0, 300, 2048), ""},
		{"darwin: system swap +600 MiB without an I/O burst", "darwin", false, disk(normal, 0, 0, 300, 0), disk(normal, 0, 100, 900, 0), ""},
		{"darwin: swap-out burst", "darwin", false, disk(normal, 0, 0, 1748, 0), disk(normal, 0, 802, 2550, 0), "swap-out"},
		{"darwin: swap-in alone over the limit, normal pressure", "darwin", false, disk(normal, 0, 0, 1748, 0), disk(normal, 40, 0, 1748, 0), "swap-in"},
		{"darwin: critical", "darwin", false, disk(normal, 0, 0, 300, 0), disk(critical, 0, 0, 300, 0), "critical"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("GOINFER_SWAP_GUARD", "")
			cur := tc.a
			self := func() (int64, bool) { return cur.self * mib, !tc.noSelf }
			read, cfg, first, ok := loadPressure(tc.goos, func() (probe.PressureSample, bool) { return cur.s, true }, self)
			if !ok {
				t.Fatal("no first sample")
			}
			ev := NewPressureEvaluator(cfg)
			if e, why := ev.Observe(t0, first); e != EventNone {
				t.Fatalf("tripped on the baseline: %q", why)
			}
			cur = tc.b
			s, _ := read()
			e, why := ev.Observe(t0.Add(500*time.Millisecond), s)
			switch {
			case tc.want == "" && e != EventNone:
				t.Fatalf("tripped: %q, want no trip", why)
			case tc.want != "" && (e != EventTrip || !strings.Contains(why, tc.want)):
				t.Fatalf("got (%v, %q), want a trip naming %q", e, why, tc.want)
			}
		})
	}
}

// StartPressure must report a failed poll to the evaluator: otherwise the calm clock runs on through the failures and the
// first good poll after them reopens the gate.
func TestStartPressure_failedPollsAreNotCalmTime(t *testing.T) {
	t.Setenv("GOINFER_SWAP_GUARD", "")
	cfg := DefaultServingPressureConfig()
	cfg.ResumeAfter = 300 * time.Millisecond
	level := func(l probe.PressureLevel) probe.PressureSample { return probe.PressureSample{Level: l} }
	var n int
	var lastMiss time.Time
	read := func() (probe.PressureSample, bool) {
		n++
		switch {
		case n == 1:
			return level(probe.PressureCritical), true
		case n == 2:
			return level(probe.PressureNormal), true
		case n <= 82: // at least 400 ms of failures at a 5 ms poll
			lastMiss = time.Now()
			return probe.PressureSample{}, false
		}
		return level(probe.PressureNormal), true
	}
	resumed := make(chan time.Duration, 1)
	w := StartPressure("test", read, cfg, 5*time.Millisecond, nil, func(string) { resumed <- time.Since(lastMiss) })
	defer w.Stop()
	select {
	case d := <-resumed:
		if d < cfg.ResumeAfter {
			t.Fatalf("reopened %s after the last failed poll; want at least %s of good polls", d, cfg.ResumeAfter)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("never reopened")
	}
}

// The load guard judges PSI by the stall the kernel counted after it armed, over the window avg10 averages (psiWindow), at
// avg10's critical thresholds; the serving guard still reads avg10.
func TestLoadPressure_PSIJudgedSinceArming(t *testing.T) {
	t.Setenv("GOINFER_SWAP_GUARD", "")
	t0 := time.Date(2026, 12, 16, 17, 0, 0, 0, time.UTC)
	const s = uint64(time.Second / time.Microsecond)
	at := func(sec float64) time.Time { return t0.Add(time.Duration(sec * float64(time.Second))) }
	// psi is a sample whose avg10 the kernel carried in from before arming (57% full, as on the 26B load whose own pre-read
	// left it there), with stall totals that have grown by someUS/fullUS since t0.
	psi := func(someUS, fullUS uint64) probe.PressureSample {
		return probe.PressureSample{Level: probe.PressureCritical, PSIKnown: true, PSISomeAvg10: 57.1, PSIFullAvg10: 56.8,
			PSISomeTotalUS: 900*s + someUS, PSIFullTotalUS: 800*s + fullUS, SwapKnown: true, SwapUsedBytes: 4 << 30}
	}
	load := func() *PressureEvaluator { return NewPressureEvaluator(loadPressureConfig("linux", true)) }

	t.Run("a critical avg10 at arming with no stall after it does not trip", func(t *testing.T) {
		ev := load()
		for i := range 40 {
			if e, why := ev.Observe(at(float64(i)*0.5), psi(0, 0)); e != EventNone {
				t.Fatalf("poll %d: tripped on pressure from before arming: %q", i, why)
			}
		}
	})
	t.Run("full stall of a tenth of the window after arming trips", func(t *testing.T) {
		ev := load()
		ev.Observe(at(0), psi(0, 0))
		if e, why := ev.Observe(at(5), psi(s*29/10, s*29/10)); e != EventNone {
			t.Fatalf("2.9 s of full stall in the window tripped: %q", why)
		}
		e, why := ev.Observe(at(6), psi(s*31/10, s*31/10))
		if e != EventTrip || !strings.Contains(why, "PSI") || !strings.Contains(why, "since the guard armed") {
			t.Fatalf("3.1 s of full stall in 30 s: got (%v, %q), want a PSI trip judged since arming", e, why)
		}
	})
	t.Run("some stall of a quarter of the window after arming trips", func(t *testing.T) {
		ev := load()
		ev.Observe(at(0), psi(0, 0))
		if e, why := ev.Observe(at(10), psi(s*74/10, 0)); e != EventNone {
			t.Fatalf("7.4 s of some stall in 30 s tripped: %q", why)
		}
		if e, why := ev.Observe(at(11), psi(s*76/10, 0)); e != EventTrip || !strings.Contains(why, "some") {
			t.Fatalf("7.6 s of some stall in 30 s: got (%v, %q), want a trip", e, why)
		}
	})
	t.Run("stall older than the window has aged out", func(t *testing.T) {
		ev := load()
		ev.Observe(at(0), psi(0, 0))
		ev.Observe(at(1), psi(s*25/10, s*25/10))
		for i := 2; i <= 90; i++ {
			if e, why := ev.Observe(at(float64(i)), psi(s*25/10+uint64(i-1)*s/100, s*25/10+uint64(i-1)*s/100)); e != EventNone {
				t.Fatalf("t=%ds: 2.5 s of old stall plus 1%% a second tripped: %q", i, why)
			}
		}
	})
	t.Run("the cgroup's own stall counts", func(t *testing.T) {
		ev := load()
		cg := func(fullUS uint64) probe.PressureSample {
			p := psi(0, 0)
			p.CgroupPSIKnown, p.CgroupPSIFullTotalUS, p.CgroupPSISomeTotalUS = true, 50*s+fullUS, 60*s+fullUS
			return p
		}
		ev.Observe(at(0), cg(0))
		if e, why := ev.Observe(at(4), cg(4*s)); e != EventTrip {
			t.Fatalf("4 s of cgroup full stall: got (%v, %q), want a trip", e, why)
		}
	})
	t.Run("swap still trips with PSI quiet", func(t *testing.T) {
		ev := load()
		q := psi(0, 0)
		q.Level, q.PSISomeAvg10, q.PSIFullAvg10 = probe.PressureNormal, 0, 0
		q.SelfSwapKnown, q.SelfSwapBytes = true, 0
		ev.Observe(at(0), q)
		q.SelfSwapBytes = 513 << 20
		if e, why := ev.Observe(at(1), q); e != EventTrip || !strings.Contains(why, "VmSwap") {
			t.Fatalf("VmSwap +513 MiB: got (%v, %q), want the per-process swap trip", e, why)
		}
		ev = load()
		q.SelfSwapBytes = 0
		ev.Observe(at(0), q)
		q.SwapUsedBytes += 4097 << 20
		if e, why := ev.Observe(at(1), q); e != EventTrip || !strings.Contains(why, "system disk swap grew") {
			t.Fatalf("system swap +4097 MiB: got (%v, %q), want the backstop", e, why)
		}
	})
	t.Run("the serving guard still trips on avg10", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig())
		if e, _ := ev.Observe(at(0), psi(0, 0)); e != EventTrip {
			t.Fatalf("serving: got %v on critical avg10, want EventTrip", e)
		}
	})
	t.Run("without totals the load guard falls back to avg10", func(t *testing.T) {
		ev := load()
		p := psi(0, 0)
		p.PSISomeTotalUS, p.PSIFullTotalUS = 0, 0
		if e, _ := ev.Observe(at(0), p); e != EventTrip {
			t.Fatalf("no totals: got %v on critical avg10, want EventTrip", e)
		}
	})
}

// A load's PSI trip needs sustained stall: a burst like the one recorded during the 26B's pinned allocation (1.8 s of full
// stall within 3.5 s, then quiet) does not abort it, while stall that continues still does, and within the window.
// docs/measurements/pt21-pressure-guard-26b-load-2026-12-16/README.md, "Follow-up, same day".
func TestLoadPressure_PSIStallMustBeSustained(t *testing.T) {
	t.Setenv("GOINFER_SWAP_GUARD", "")
	t0 := time.Date(2026, 12, 16, 19, 0, 0, 0, time.UTC)
	const s = uint64(time.Second / time.Microsecond)
	at := func(sec float64) time.Time { return t0.Add(time.Duration(sec * float64(time.Second))) }
	psi := func(stallUS uint64) probe.PressureSample {
		return probe.PressureSample{Level: probe.PressureNormal, PSIKnown: true,
			PSISomeTotalUS: 900*s + stallUS, PSIFullTotalUS: 800*s + stallUS, SwapKnown: true, SwapUsedBytes: 4 << 30}
	}
	load := func() *PressureEvaluator { return NewPressureEvaluator(loadPressureConfig("linux", true)) }

	t.Run("a 1.8 s burst after arming does not trip", func(t *testing.T) {
		ev := load()
		var stall uint64
		for i := 0; i <= 120; i++ { // 60 s at the load guard's 0.5 s poll
			if sec := float64(i) * 0.5; sec >= 12 && sec < 15.5 {
				stall += s * 26 / 100 // 0.26 s per 0.5 s poll for seven polls: 1.82 s
			}
			if e, why := ev.Observe(at(float64(i)*0.5), psi(stall)); e != EventNone {
				t.Fatalf("t=%.1fs: a 1.8 s burst tripped: %q", float64(i)*0.5, why)
			}
		}
	})
	t.Run("stall that continues trips within the window", func(t *testing.T) {
		ev := load()
		for i := 0; i <= 60; i++ { // full stall half of every second, from arming
			e, why := ev.Observe(at(float64(i)*0.5), psi(uint64(i)*s/4))
			if e == EventTrip {
				if !strings.Contains(why, "since the guard armed") {
					t.Fatalf("tripped with %q, want the since-arming PSI trip", why)
				}
				if sec := float64(i) * 0.5; sec > 30 {
					t.Fatalf("50%% full stall took %.1f s to trip, want within the 30 s window", sec)
				}
				return
			}
		}
		t.Fatal("50% full stall for 30 s never tripped")
	})
}

// The serving guard's condition on swap-in is the serving guard's alone: a macOS load still aborts on the recorded readings
// that must not trip serving (TestServingGuardIncidents).
func TestLoadPressure_swapInAloneStillTrips(t *testing.T) {
	t.Setenv("GOINFER_SWAP_GUARD", "")
	ev := NewPressureEvaluator(loadPressureConfig("darwin", false))
	t0 := time.Date(2026, 12, 17, 22, 55, 4, 0, time.UTC)
	for _, k := range swapInAfterHog(true) {
		e, why := ev.Observe(t0.Add(k.at), k.s)
		if e == EventNone {
			continue
		}
		if e != EventTrip || !strings.Contains(why, "swap-in thrashing") {
			t.Fatalf("at %s: %v (%q), want the swap-in trip", k.at, e, why)
		}
		return
	}
	t.Fatal("the load guard did not trip")
}
