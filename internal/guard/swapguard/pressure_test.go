package swapguard

import (
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

func TestPressureEvaluator_macOS(t *testing.T) {
	const mib = int64(1 << 20)
	t0 := time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)

	t.Run("healthy load and single transient WARN with zero disk swap IO never trips", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig(512*mib, 512))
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
		cfg := DefaultServingPressureConfig(512*mib, 512)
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
		if e, _ := ev.Observe(t0.Add(32*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapKnown: true}); e != EventNone {
			t.Fatalf("before ResumeAfter: unexpected %v", e)
		}
		// At t+34s (30s continuous calm): auto-recovers with no permanent 503 latch-up!
		if e, _ := ev.Observe(t0.Add(34*time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapIOKnown: true, SwapKnown: true}); e != EventResume {
			t.Fatalf("at ResumeAfter: got %v, want EventResume", e)
		}
	})

	t.Run("sustained WARN plus active disk swap IO trips and recovers once IO stops", func(t *testing.T) {
		cfg := DefaultServingPressureConfig(512*mib, 512)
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
		ev := NewPressureEvaluator(DefaultServingPressureConfig(512*mib, 512))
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
	t0 := time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)

	t.Run("zram-only cold page compression with low PSI does not false-trip", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig(512*mib, 512))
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
		cfg := DefaultServingPressureConfig(512*mib, 512)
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

	t.Run("zram swap saturation >= 85% trips before systemd-oomd 90%", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultServingPressureConfig(512*mib, 512))
		e, why := ev.Observe(t0, probe.PressureSample{
			Level: probe.PressureCritical, SwapKnown: true, SwapUsedBytes: 7 * gib, SwapTotalBytes: 8 * gib,
			ZramOnly: true, PSIKnown: true, PSISomeAvg10: 2.0, PSIFullAvg10: 0.0,
		})
		if e != EventTrip || !strings.Contains(why, "saturation") {
			t.Fatalf("zram saturation: got (%v, %q), want EventTrip mentioning saturation", e, why)
		}
	})

	t.Run("load mode aborts on +512 MiB disk swap growth and Rebaseline clears serving trip", func(t *testing.T) {
		ev := NewPressureEvaluator(DefaultLoadPressureConfig(512 * mib))
		ev.Observe(t0, probe.PressureSample{Level: probe.PressureNormal, SwapKnown: true, SwapUsedBytes: 100 * mib})
		e, why := ev.Observe(t0.Add(500*time.Millisecond), probe.PressureSample{Level: probe.PressureNormal, SwapKnown: true, SwapUsedBytes: 700 * mib})
		if e != EventTrip || !strings.Contains(why, "disk swap grew") {
			t.Fatalf("load disk swap growth: got (%v, %q), want EventTrip", e, why)
		}
		if !ev.Rebaseline() {
			t.Fatal("Rebaseline returned false after trip")
		}
		// New baseline at 700 MiB: staying at 700 MiB must not re-trip.
		if e, _ := ev.Observe(t0.Add(time.Second), probe.PressureSample{Level: probe.PressureNormal, SwapKnown: true, SwapUsedBytes: 700 * mib}); e != EventNone {
			t.Fatalf("after Rebaseline: unexpected %v", e)
		}
	})
}
