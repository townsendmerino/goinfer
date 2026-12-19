package swapguard

import (
	"fmt"
	"sync"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// Re-exported probe pressure types so callers like serveapp depend only on swapguard, not runtime/mem/probe directly.
type (
	PressureLevel  = probe.PressureLevel
	PressureSample = probe.PressureSample
)

const (
	PressureUnknown  = probe.PressureUnknown
	PressureNormal   = probe.PressureNormal
	PressureWarn     = probe.PressureWarn
	PressureCritical = probe.PressureCritical
)

// PressureMode selects load-time vs serving evaluation rules.
type PressureMode uint8

const (
	PressureModeServing PressureMode = iota
	PressureModeLoad
)

// Default active-pressure and disk swap I/O rate limits for PressureEvaluator.
// Measured justification: docs/measurements/memory-guard-redesign-2026-12/README.md.
const (
	DefaultSwapInRateBytes     int64 = 32 << 20  // 32 MiB/10s active disk swap-in thrashing
	DefaultSwapOutRateBytes    int64 = 128 << 20 // 128 MiB/10s active disk swap-out burst
	DefaultWarnSwapIORateBytes int64 = 64 << 20  // 64 MiB/10s combined disk swap I/O during sustained WARN
	DefaultRateWindow                = 10 * time.Second
	DefaultWarnPolls                 = 2
)

// PressureConfig holds the thresholds for PressureEvaluator. Zero rate fields take their defaults.
type PressureConfig struct {
	Mode PressureMode
	// BackstopLimit is the growth of system-wide disk swap over its baseline that trips; 0 disables it.
	BackstopLimit int64
	// SelfSwapLimit is the growth of the process's own swap (PressureSample.SelfSwapBytes) that trips; 0 disables it.
	SelfSwapLimit int64
	// NoIORateTrips disables the trips on system-wide disk swap I/O rates.
	NoIORateTrips       bool
	SwapInRateLimit     int64
	SwapOutRateLimit    int64
	WarnSwapIORateLimit int64
	RateWindow          time.Duration
	WarnPolls           int
	ResumeAfter         time.Duration // 0 disables recovery (load mode)
}

func (c PressureConfig) withDefaults() PressureConfig {
	if c.SwapInRateLimit <= 0 {
		c.SwapInRateLimit = DefaultSwapInRateBytes
	}
	if c.SwapOutRateLimit <= 0 {
		c.SwapOutRateLimit = DefaultSwapOutRateBytes
	}
	if c.WarnSwapIORateLimit <= 0 {
		c.WarnSwapIORateLimit = DefaultWarnSwapIORateBytes
	}
	if c.RateWindow <= 0 {
		c.RateWindow = DefaultRateWindow
	}
	if c.WarnPolls <= 0 {
		c.WarnPolls = DefaultWarnPolls
	}
	return c
}

// systemLimitBytes is the system-wide disk swap growth that trips where no per-process figure is the primary trip: a valid
// GOINFER_SWAP_GUARD in MB when one is set, else BackstopMB.
func systemLimitBytes() int64 {
	if mb, set := explicitThresholdMB(); set {
		return mb << 20
	}
	return BackstopMB << 20
}

// DefaultServingPressureConfig is the serving guard's configuration under the current GOINFER_SWAP_GUARD.
func DefaultServingPressureConfig() PressureConfig {
	return PressureConfig{
		Mode:          PressureModeServing,
		BackstopLimit: systemLimitBytes(),
		ResumeAfter:   ResumeAfter,
	}.withDefaults()
}

// loadPressureConfig is the load-time guard's configuration on goos. On macOS it trips on kernel pressure and disk swap I/O
// rates; macOS has no per-process disk-swap figure (task_vm_info.compressed counts pages compressed in RAM). On Linux it
// trips on the process's own VmSwap at the GOINFER_SWAP_GUARD threshold and on PSI, never on system-wide I/O rates, which
// other processes drive; selfReadable false falls back to system-wide growth at that threshold.
func loadPressureConfig(goos string, selfReadable bool) PressureConfig {
	threshold, mb, _ := ThresholdBytes()
	c := PressureConfig{Mode: PressureModeLoad, BackstopLimit: systemLimitBytes()}
	if goos == "linux" {
		c.NoIORateTrips = true
		if selfReadable {
			c.SelfSwapLimit = threshold
			c.BackstopLimit = max(int64(BackstopMB), mb) << 20
		} else {
			c.BackstopLimit = threshold
		}
	}
	return c.withDefaults()
}

// PressureEvent is the state transition PressureEvaluator.Observe returns.
type PressureEvent uint8

const (
	EventNone PressureEvent = iota
	EventTrip
	EventResume
)

// A full swap device trips only while it is still filling: at or over swapFullTrip of capacity, with more than
// swapGrowthActive added since its low-water mark. swapFullWarn counts as WARN for the warn-plus-I/O trip.
const (
	swapFullTrip           = 0.85
	swapFullWarn           = 0.75
	swapGrowthActive int64 = 64 << 20
)

// swapPoint is one reading of a pair of swap figures: the I/O counters (a in, b out) or bytes used (a).
type swapPoint struct {
	t    time.Time
	a, b int64
}

// swapWindow holds the readings of the last RateWindow and, always, the one before the newest, so a poll that arrives
// late is still differenced against what preceded it.
type swapWindow []swapPoint

// add records p and returns how far a and b have risen since the oldest reading held.
func (w *swapWindow) add(p swapPoint, window time.Duration) (da, db int64) {
	pts := append(*w, p)
	keep, cutoff := 0, p.t.Add(-window)
	for keep < len(pts)-2 && pts[keep].t.Before(cutoff) {
		keep++
	}
	pts = append(pts[:0], pts[keep:]...)
	*w = pts
	return max(p.a-pts[0].a, 0), max(p.b-pts[0].b, 0)
}

// psiWindow is the span the load guard judges PSI stall over, at avg10's thresholds: 30 s, so a trip needs sustained stall
// (full 10% is 3 s of it) and a burst of a second or two during the build does not abort the load, while continuing stall
// still trips within the window. docs/code-notes/guards.md has the rule and its evidence.
const psiWindow = 30 * time.Second

// psiPoint is one reading of the PSI stall totals, in microseconds: the system's, and the process's cgroup's when cg.
type psiPoint struct {
	t              time.Time
	some, full     uint64
	cgSome, cgFull uint64
	cg             bool
}

// psiSinceArming records s's stall totals and returns the share of the last psiWindow spent stalled, counting only stall
// after the first reading (the guard's arming): the larger of the system's and the cgroup's, in percent. A window shorter
// than psiWindow, because the guard armed less than psiWindow ago, is still divided by psiWindow. ok is false where s
// carries no totals.
func (e *PressureEvaluator) psiSinceArming(now time.Time, s probe.PressureSample) (somePct, fullPct float64, ok bool) {
	if !s.PSIKnown || (s.PSISomeTotalUS == 0 && s.PSIFullTotalUS == 0) {
		return 0, 0, false
	}
	pts := append(e.psi, psiPoint{t: now, some: s.PSISomeTotalUS, full: s.PSIFullTotalUS,
		cgSome: s.CgroupPSISomeTotalUS, cgFull: s.CgroupPSIFullTotalUS, cg: s.CgroupPSIKnown})
	// Keep the newest reading at or before the window's start as its base, and everything after it.
	cutoff, keep := now.Add(-psiWindow), 0
	for keep+1 < len(pts) && !pts[keep+1].t.After(cutoff) {
		keep++
	}
	e.psi = append(pts[:0], pts[keep:]...)
	base, cur := e.psi[0], e.psi[len(e.psi)-1]
	span := max(cur.t.Sub(base.t), psiWindow).Seconds() * 1e6
	pct := func(a, b uint64) float64 {
		if b < a {
			return 0
		}
		return 100 * float64(b-a) / span
	}
	somePct, fullPct = pct(base.some, cur.some), pct(base.full, cur.full)
	if base.cg && cur.cg {
		somePct, fullPct = max(somePct, pct(base.cgSome, cur.cgSome)), max(fullPct, pct(base.cgFull, cur.cgFull))
	}
	return somePct, fullPct, true
}

// PressureEvaluator is the pure, deterministic state machine behind StartPressure. Conditions on how much swap is in use
// (the backstop, a full swap device) trip on growth and never hold a trip: clearing is decided only by what is happening
// now. The rules and their reasons: docs/code-notes/guards.md.
type PressureEvaluator struct {
	cfg PressureConfig

	hasBase    bool
	swapBase   int64 // backstop baseline
	hasLow     bool
	swapLow    int64 // low-water mark for the full-swap trip
	hasSelf    bool
	selfBase   int64
	warnStreak int
	io, used   swapWindow
	ioSource   string // the PressureSample.SwapIOSource that io's readings come from

	// Which signals have ever answered: one that has and now does not blocks recovery.
	seenLevel, seenIO, seenPSI, seenSwap, seenDiskUsed bool

	tripped      bool
	tripReason   string
	hasCalmSince bool
	calmSince    time.Time
	last         time.Time

	// psi is the load guard's PSI readings since it armed (psiSinceArming), and psiSome/psiFull/psiJudged its latest verdict.
	psi              []psiPoint
	psiSome, psiFull float64
	psiJudged        bool
}

// NewPressureEvaluator constructs a PressureEvaluator with cfg's defaults applied.
func NewPressureEvaluator(cfg PressureConfig) *PressureEvaluator {
	return &PressureEvaluator{cfg: cfg.withDefaults()}
}

// Rebaseline resets the swap baselines to the next observed sample and clears any active trip.
// Returns true if the evaluator was tripped (so the caller should fire OnResume once).
func (e *PressureEvaluator) Rebaseline() bool {
	was := e.tripped
	*e = PressureEvaluator{cfg: e.cfg, seenLevel: e.seenLevel, seenIO: e.seenIO, seenPSI: e.seenPSI, seenSwap: e.seenSwap, seenDiskUsed: e.seenDiskUsed}
	return was
}

// Miss records a poll whose probe failed. Time without a reading is not calm time.
func (e *PressureEvaluator) Miss() { e.hasCalmSince = false }

// Observe evaluates one sample taken at now and returns any state transition plus a human-readable reason.
func (e *PressureEvaluator) Observe(now time.Time, s probe.PressureSample) (PressureEvent, string) {
	if !e.last.IsZero() && now.Sub(e.last) > e.cfg.RateWindow {
		e.hasCalmSince = false
	}
	e.last = now
	e.seenLevel = e.seenLevel || s.Level != probe.PressureUnknown
	e.seenIO = e.seenIO || s.SwapIOKnown
	e.seenPSI = e.seenPSI || s.PSIKnown
	e.seenSwap = e.seenSwap || s.SwapKnown

	var deltaIn, deltaOut, deltaUsed int64
	if s.SwapIOKnown {
		if s.SwapIOSource != e.ioSource { // another device's running totals: a difference across the change means nothing
			e.io, e.ioSource = nil, s.SwapIOSource
		}
		deltaIn, deltaOut = e.io.add(swapPoint{t: now, a: s.SwapInBytes, b: s.SwapOutBytes}, e.cfg.RateWindow)
	}
	if s.SwapKnown {
		deltaUsed, _ = e.used.add(swapPoint{t: now, a: s.SwapUsedBytes}, e.cfg.RateWindow)
		if !e.hasLow {
			e.swapLow, e.hasLow = s.SwapUsedBytes, true
		}
		e.swapLow = min(e.swapLow, s.SwapUsedBytes)
	}
	if used, ok := e.backstopUsed(s); ok && !e.hasBase {
		e.swapBase, e.hasBase = used, true
	}
	if s.SelfSwapKnown && !e.hasSelf {
		e.selfBase, e.hasSelf = s.SelfSwapBytes, true
	}
	e.psiJudged = false
	if e.cfg.Mode == PressureModeLoad {
		e.psiSome, e.psiFull, e.psiJudged = e.psiSinceArming(now, s)
	}
	if s.Level == probe.PressureWarn || swapFullness(s) >= swapFullWarn {
		e.warnStreak++
	} else {
		e.warnStreak = 0
	}

	if !e.tripped {
		why := e.checkTrip(s, deltaIn, deltaOut)
		if why == "" {
			return EventNone, ""
		}
		e.tripped, e.tripReason, e.hasCalmSince = true, why, false
		return EventTrip, why
	}

	if e.cfg.ResumeAfter <= 0 || !e.isCalm(s, deltaIn, deltaOut, deltaUsed) {
		e.hasCalmSince = false
		return EventNone, ""
	}
	if !e.hasCalmSince {
		e.calmSince, e.hasCalmSince = now, true
		return EventNone, ""
	}
	if now.Sub(e.calmSince) < e.cfg.ResumeAfter {
		return EventNone, ""
	}
	prev := e.tripReason
	e.tripped, e.tripReason, e.hasCalmSince = false, "", false
	// What is in swap now is the new zero: the next trip needs new growth.
	if s.SwapKnown {
		e.swapLow = s.SwapUsedBytes
	}
	if used, ok := e.backstopUsed(s); ok {
		e.swapBase = used
	}
	if s.SelfSwapKnown {
		e.selfBase = s.SelfSwapBytes
	}
	return EventResume, prev
}

// backstopUsed is the swap in use that the backstop measures growth of. Serving counts the disk devices alone where the probe
// tells them apart, because zram is RAM; once it has, a poll that cannot is no reading, not a return to the larger total.
// A load counts all of it.
func (e *PressureEvaluator) backstopUsed(s probe.PressureSample) (int64, bool) {
	if e.cfg.Mode == PressureModeServing {
		e.seenDiskUsed = e.seenDiskUsed || s.DiskSwapUsedKnown
		if e.seenDiskUsed {
			return s.DiskSwapUsedBytes, s.DiskSwapUsedKnown
		}
	}
	return s.SwapUsedBytes, s.SwapKnown
}

func swapFullness(s probe.PressureSample) float64 {
	if !s.SwapKnown || s.SwapTotalBytes <= 0 {
		return 0
	}
	return float64(s.SwapUsedBytes) / float64(s.SwapTotalBytes)
}

// checkTrip says why s trips an untripped guard, or "".
func (e *PressureEvaluator) checkTrip(s probe.PressureSample, deltaIn, deltaOut int64) string {
	if e.psiJudged {
		if e.psiFull >= probe.PSICriticalFullPct || e.psiSome >= probe.PSICriticalSomePct {
			return fmt.Sprintf("kernel memory pressure critical since the guard armed (PSI stall some %.1f%%, full %.1f%% of the last %s)", e.psiSome, e.psiFull, psiWindow)
		}
	} else if s.Level == probe.PressureCritical {
		if s.PSIKnown {
			return fmt.Sprintf("kernel memory pressure critical (PSI some avg10=%.1f%%, full avg10=%.1f%%)", s.PSISomeAvg10, s.PSIFullAvg10)
		}
		return "kernel memory pressure critical"
	}
	if f := swapFullness(s); f >= swapFullTrip && s.SwapUsedBytes-e.swapLow > swapGrowthActive {
		return fmt.Sprintf("swap saturation critical (%.0f%% of %.1f MiB swap used, and filling)", 100*f, float64(s.SwapTotalBytes)/(1<<20))
	}
	if s.ZramOnly {
		return ""
	}
	if !e.cfg.NoIORateTrips && s.SwapIOKnown {
		if e.swapInHarm(s, deltaIn, deltaOut) {
			return fmt.Sprintf("active disk swap-in thrashing (+%.1f MiB in %s)", float64(deltaIn)/(1<<20), e.cfg.RateWindow)
		}
		if deltaOut > e.cfg.SwapOutRateLimit {
			return fmt.Sprintf("active disk swap-out burst (+%.1f MiB in %s)", float64(deltaOut)/(1<<20), e.cfg.RateWindow)
		}
		if e.warnStreak >= e.cfg.WarnPolls && deltaIn+deltaOut > e.cfg.WarnSwapIORateLimit {
			return fmt.Sprintf("sustained kernel memory warning with active disk swap I/O (+%.1f MiB in %s)", float64(deltaIn+deltaOut)/(1<<20), e.cfg.RateWindow)
		}
	}
	if e.cfg.SelfSwapLimit > 0 && s.SelfSwapKnown && e.hasSelf {
		if growth := s.SelfSwapBytes - e.selfBase; growth > e.cfg.SelfSwapLimit {
			return fmt.Sprintf("this process's swap (VmSwap, with descendants) grew +%.1f MiB over baseline", float64(growth)/(1<<20))
		}
	}
	if used, ok := e.backstopUsed(s); ok && e.hasBase && e.cfg.BackstopLimit > 0 {
		if growth := used - e.swapBase; growth > e.cfg.BackstopLimit {
			return fmt.Sprintf("system disk swap grew +%.1f MiB over baseline (%.1f MiB used now)", float64(growth)/(1<<20), float64(used)/(1<<20))
		}
	}
	return ""
}

// swapInHarm reports whether disk swap-in in this window is evidence of harm, the one condition for it to trip and to break
// calm: over the limit and, when serving, beside swap-out in the same window or kernel pressure at WARN or above. Swap-in
// alone is also other processes reading their own pages back after memory was freed, and a serving guard tripped or held
// shut on it refuses every request while nothing is short of memory. docs/code-notes/guards.md, "What trips".
func (e *PressureEvaluator) swapInHarm(s probe.PressureSample, deltaIn, deltaOut int64) bool {
	return deltaIn > e.cfg.SwapInRateLimit && (e.cfg.Mode != PressureModeServing || deltaOut > 0 || s.Level >= probe.PressureWarn)
}

// isCalm reports whether nothing is going wrong at this poll. WARN by itself is calm, as it does not trip by itself.
func (e *PressureEvaluator) isCalm(s probe.PressureSample, deltaIn, deltaOut, deltaUsed int64) bool {
	switch {
	case e.seenLevel && s.Level == probe.PressureUnknown,
		e.seenIO && !s.SwapIOKnown,
		e.seenPSI && !s.PSIKnown,
		e.seenSwap && !s.SwapKnown:
		return false
	case s.Level == probe.PressureCritical:
		return false
	case s.PSIKnown && (s.PSISomeAvg10 >= 5.0 || s.PSIFullAvg10 >= 1.0):
		return false
	case !s.ZramOnly && (deltaOut > 0 || e.swapInHarm(s, deltaIn, deltaOut)):
		return false
	case deltaUsed > swapGrowthActive:
		return false
	}
	return true
}

// PressureBanner describes the active pressure guard configuration for startup logs.
func PressureBanner(cfg PressureConfig, first probe.PressureSample) string {
	trips := "kernel pressure critical"
	if first.PSIKnown {
		trips = fmt.Sprintf("PSI some>=%g%% or full>=%g%%", probe.PSICriticalSomePct, probe.PSICriticalFullPct)
		if cfg.Mode == PressureModeLoad {
			trips += fmt.Sprintf(" of the last %s, counted from arming", psiWindow)
		}
	}
	switch {
	case first.ZramOnly:
		trips += fmt.Sprintf(", or zram swap >= %d%% and filling", int(100*swapFullTrip))
	case cfg.SelfSwapLimit > 0:
		trips += fmt.Sprintf(", server swap +%d MiB over baseline, system swap +%d MiB as a backstop", cfg.SelfSwapLimit>>20, cfg.BackstopLimit>>20)
	case cfg.NoIORateTrips:
		trips += fmt.Sprintf(", or system swap +%d MiB over baseline (no per-process swap reading)", cfg.BackstopLimit>>20)
	default:
		on := ""
		if first.SwapIOSource != "" {
			on = " (on " + first.SwapIOSource + "; zram is not counted)"
		}
		trips += fmt.Sprintf(", active disk swap I/O%s, or system disk swap +%d MiB", on, cfg.BackstopLimit>>20)
	}
	if cfg.Mode == PressureModeLoad {
		return fmt.Sprintf("%s (poll %s)", trips, LoadPollInterval)
	}
	return fmt.Sprintf("%s (auto-recovers after %s calm)", trips, cfg.ResumeAfter)
}

// StartServing arms the live OS pressure+rate guard for serving when probe.ReadPressure is supported on this platform.
// supported is false where the platform has no pressure probe (callers fall back to Select). When GOINFER_SWAP_GUARD=off,
// supported is true and disabled is true (no watch started).
func StartServing(label string, onTrip func(reason string), onResume func(reason string)) (w *Watch, banner string, supported, disabled bool) {
	first, ok := probe.ReadPressure()
	if !ok {
		return nil, "", false, false
	}
	if _, _, on := ThresholdBytes(); !on {
		return nil, "", true, true
	}
	cfg := DefaultServingPressureConfig()
	banner = PressureBanner(cfg, first)
	var once sync.Once
	wrappedRead := func() (probe.PressureSample, bool) {
		handed := false
		once.Do(func() { handed = true })
		if handed {
			return first, true
		}
		return probe.ReadPressure()
	}
	return StartPressure(label, wrappedRead, cfg, PollInterval, onTrip, onResume), banner, true, false
}

// StartPressure runs a background pressure+rate watch using read. It reads one baseline sample synchronously before
// returning, logs the baseline, and returns a *Watch compatible with Stop and Rebaseline.
func StartPressure(label string, read func() (probe.PressureSample, bool), cfg PressureConfig, poll time.Duration, onTrip func(reason string), onResume func(reason string)) *Watch {
	if poll <= 0 {
		poll = PollInterval
	}
	ev := NewPressureEvaluator(cfg)
	first, firstOK := read()
	if firstOK {
		if first.SwapKnown {
			logs.Infof("%s: baseline pressure=%s, system swap %.1f MiB (zram_only=%v)", label, first.Level, float64(first.SwapUsedBytes)/(1<<20), first.ZramOnly)
		} else {
			logs.Infof("%s: baseline pressure=%s", label, first.Level)
		}
		if event, why := ev.Observe(time.Now(), first); event == EventTrip && onTrip != nil {
			onTrip(why)
		}
	} else {
		logs.Warnf("%s: pressure probe reports unknown on first sample; will not trip until readable", label)
	}

	stopCh := make(chan struct{})
	rebaseCh := make(chan struct{}, 1)
	doneCh := make(chan struct{})
	var stopOnce sync.Once

	go func() {
		defer close(doneCh)
		tk := time.NewTicker(poll)
		defer tk.Stop()
		for {
			select {
			case <-stopCh:
				return
			case <-rebaseCh:
				if ev.Rebaseline() && onResume != nil {
					onResume("re-baselined after load")
				}
			case now := <-tk.C:
				s, ok := read()
				if !ok {
					ev.Miss()
					continue
				}
				switch event, why := ev.Observe(now, s); event {
				case EventTrip:
					if onTrip != nil {
						onTrip(why)
					}
				case EventResume:
					if onResume != nil {
						onResume(why)
					}
				}
			}
		}
	}()

	return &Watch{
		stopFn: func() {
			stopOnce.Do(func() { close(stopCh) })
			<-doneCh
		},
		rebaselineFn: func() {
			select {
			case rebaseCh <- struct{}{}:
			default:
			}
		},
	}
}
