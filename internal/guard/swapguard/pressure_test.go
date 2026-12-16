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

	t.Run("disk swap-in thrash trips even while pressure level is NORMAL", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig())
		ev.Observe(t0, probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapInBytes: 0})
		e, why := ev.Observe(t0.Add(2*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapInBytes: 40 * mib})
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
