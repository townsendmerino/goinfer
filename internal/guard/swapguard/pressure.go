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

// PressureConfig holds the thresholds for PressureEvaluator. Zero fields take defaults where appropriate.
type PressureConfig struct {
	Mode                PressureMode
	SwapGrowthLimit     int64 // load-time disk swap growth over baseline (default 512 MiB from GOINFER_SWAP_GUARD)
	BackstopLimit       int64 // serving-time system disk swap growth backstop (default 4096 MiB)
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

// DefaultServingPressureConfig builds serving defaults honoring GOINFER_SWAP_GUARD (ThresholdBytes).
func DefaultServingPressureConfig(thresholdBytes, thresholdMB int64) PressureConfig {
	back := max(int64(BackstopMB), thresholdMB) * (1 << 20)
	return PressureConfig{
		Mode:            PressureModeServing,
		SwapGrowthLimit: thresholdBytes,
		BackstopLimit:   back,
		ResumeAfter:     ResumeAfter,
	}.withDefaults()
}

// DefaultLoadPressureConfig builds load-time defaults honoring GOINFER_SWAP_GUARD (ThresholdBytes).
func DefaultLoadPressureConfig(thresholdBytes int64) PressureConfig {
	return PressureConfig{
		Mode:            PressureModeLoad,
		SwapGrowthLimit: thresholdBytes,
		BackstopLimit:   thresholdBytes,
	}.withDefaults()
}

// PressureEvent is the state transition PressureEvaluator.Observe returns.
type PressureEvent uint8

const (
	EventNone PressureEvent = iota
	EventTrip
	EventResume
)

type ioPoint struct {
	t       time.Time
	in, out int64
}

// PressureEvaluator is the pure, deterministic state machine behind StartPressure.
// It separates active memory distress (kernel pressure level, Linux PSI, swap saturation, and disk swap I/O rate)
// from cold pages compressed in RAM (macOS compressor / Linux zram), and auto-recovers once pressure subsides.
type PressureEvaluator struct {
	cfg PressureConfig

	hasBase      bool
	swapBase     int64
	warnStreak   int
	ioWin        []ioPoint
	tripped      bool
	tripReason   string
	hasCalmSince bool
	calmSince    time.Time
}

// NewPressureEvaluator constructs a PressureEvaluator with cfg's defaults applied.
func NewPressureEvaluator(cfg PressureConfig) *PressureEvaluator {
	return &PressureEvaluator{cfg: cfg.withDefaults()}
}

// Rebaseline resets the swap-used baseline to the next observed sample and clears any active trip.
// Returns true if the evaluator was tripped (so the caller should fire OnResume once).
func (e *PressureEvaluator) Rebaseline() bool {
	was := e.tripped
	e.hasBase = false
	e.warnStreak = 0
	e.ioWin = e.ioWin[:0]
	e.tripped = false
	e.tripReason = ""
	e.hasCalmSince = false
	return was
}

// Observe evaluates one sample taken at now and returns any state transition plus a human-readable reason.
func (e *PressureEvaluator) Observe(now time.Time, s probe.PressureSample) (PressureEvent, string) {
	if s.SwapKnown && !e.hasBase {
		e.swapBase = s.SwapUsedBytes
		e.hasBase = true
	}

	var deltaIn, deltaOut int64
	if s.SwapIOKnown {
		e.ioWin = append(e.ioWin, ioPoint{t: now, in: s.SwapInBytes, out: s.SwapOutBytes})
		cutoff := now.Add(-e.cfg.RateWindow)
		keep := 0
		for keep < len(e.ioWin)-1 && e.ioWin[keep].t.Before(cutoff) {
			keep++
		}
		if keep > 0 {
			e.ioWin = append(e.ioWin[:0], e.ioWin[keep:]...)
		}
		oldest := e.ioWin[0]
		if s.SwapInBytes > oldest.in {
			deltaIn = s.SwapInBytes - oldest.in
		}
		if s.SwapOutBytes > oldest.out {
			deltaOut = s.SwapOutBytes - oldest.out
		}
	}

	if s.Level >= probe.PressureWarn {
		e.warnStreak++
	} else {
		e.warnStreak = 0
	}

	tripWhy := e.checkTrip(s, deltaIn, deltaOut)
	if tripWhy != "" {
		e.hasCalmSince = false
		if !e.tripped {
			e.tripped = true
			e.tripReason = tripWhy
			return EventTrip, tripWhy
		}
		return EventNone, ""
	}

	if !e.tripped || e.cfg.ResumeAfter <= 0 {
		return EventNone, ""
	}
	if e.isCalm(s, deltaIn, deltaOut) {
		if !e.hasCalmSince {
			e.calmSince = now
			e.hasCalmSince = true
		} else if now.Sub(e.calmSince) >= e.cfg.ResumeAfter {
			prev := e.tripReason
			e.tripped = false
			e.tripReason = ""
			e.hasCalmSince = false
			return EventResume, prev
		}
	} else {
		e.hasCalmSince = false
	}
	return EventNone, ""
}

func (e *PressureEvaluator) checkTrip(s probe.PressureSample, deltaIn, deltaOut int64) string {
	if s.Level == probe.PressureCritical {
		if s.PSIKnown && (s.PSIFullAvg10 >= 10.0 || s.PSISomeAvg10 >= 25.0) {
			return fmt.Sprintf("kernel memory pressure critical (PSI some avg10=%.1f%%, full avg10=%.1f%%)", s.PSISomeAvg10, s.PSIFullAvg10)
		}
		if s.SwapKnown && s.SwapTotalBytes > 0 && float64(s.SwapUsedBytes)/float64(s.SwapTotalBytes) >= 0.85 {
			pct := 100 * float64(s.SwapUsedBytes) / float64(s.SwapTotalBytes)
			return fmt.Sprintf("swap saturation critical (%.0f%% of %.1f MiB swap used)", pct, float64(s.SwapTotalBytes)/(1<<20))
		}
		return "kernel memory pressure critical"
	}

	diskSwap := !s.ZramOnly
	if diskSwap && s.SwapIOKnown {
		if deltaIn > e.cfg.SwapInRateLimit {
			return fmt.Sprintf("active disk swap-in thrashing (+%.1f MiB in %s)", float64(deltaIn)/(1<<20), e.cfg.RateWindow)
		}
		if deltaOut > e.cfg.SwapOutRateLimit {
			return fmt.Sprintf("active disk swap-out burst (+%.1f MiB in %s)", float64(deltaOut)/(1<<20), e.cfg.RateWindow)
		}
		if s.Level == probe.PressureWarn && e.warnStreak >= e.cfg.WarnPolls && deltaIn+deltaOut > e.cfg.WarnSwapIORateLimit {
			return fmt.Sprintf("sustained kernel memory warning with active disk swap I/O (+%.1f MiB in %s)", float64(deltaIn+deltaOut)/(1<<20), e.cfg.RateWindow)
		}
	}

	if diskSwap && s.SwapKnown && e.hasBase {
		growth := s.SwapUsedBytes - e.swapBase
		limit := e.cfg.BackstopLimit
		if e.cfg.Mode == PressureModeLoad {
			limit = e.cfg.SwapGrowthLimit
		}
		if limit > 0 && growth > limit {
			return fmt.Sprintf("system disk swap grew +%.1f MiB over baseline (%.1f MiB used now)", float64(growth)/(1<<20), float64(s.SwapUsedBytes)/(1<<20))
		}
	}
	return ""
}

func (e *PressureEvaluator) isCalm(s probe.PressureSample, deltaIn, deltaOut int64) bool {
	if s.Level >= probe.PressureWarn {
		return false
	}
	if s.PSIKnown && (s.PSISomeAvg10 >= 5.0 || s.PSIFullAvg10 >= 1.0) {
		return false
	}
	if s.SwapKnown && s.SwapTotalBytes > 0 && float64(s.SwapUsedBytes)/float64(s.SwapTotalBytes) >= 0.80 {
		return false
	}
	if !s.ZramOnly && s.SwapIOKnown && (deltaIn > 0 || deltaOut > 0) {
		return false
	}
	return true
}

// PressureBanner describes the active pressure guard configuration for startup logs.
func PressureBanner(cfg PressureConfig, first probe.PressureSample) string {
	if cfg.Mode == PressureModeLoad {
		if first.ZramOnly {
			return fmt.Sprintf("kernel pressure / PSI critical or swap >= 85%% (zram-only swap, poll %s)", LoadPollInterval)
		}
		return fmt.Sprintf("kernel pressure critical, disk swap I/O thrash, or system disk swap +%d MiB (poll %s)", cfg.SwapGrowthLimit/(1<<20), LoadPollInterval)
	}
	if first.ZramOnly {
		return fmt.Sprintf("kernel pressure / PSI (some>=25%%, full>=10%%) or zram swap >= 85%% (auto-recovers after %s calm)", cfg.ResumeAfter)
	}
	return fmt.Sprintf("kernel pressure + active disk swap I/O rate, system disk swap +%d MiB backstop (auto-recovers after %s calm)", cfg.BackstopLimit/(1<<20), cfg.ResumeAfter)
}

// StartServing arms the live OS pressure+rate guard for serving when probe.ReadPressure is supported on this platform.
// supported is false where the platform has no pressure probe (callers fall back to Select). When GOINFER_SWAP_GUARD=off,
// supported is true and disabled is true (no watch started).
func StartServing(label string, onTrip func(reason string), onResume func(reason string)) (w *Watch, banner string, supported, disabled bool) {
	first, ok := probe.ReadPressure()
	if !ok {
		return nil, "", false, false
	}
	thresholdBytes, thresholdMB, on := ThresholdBytes()
	if !on {
		return nil, "", true, true
	}
	cfg := DefaultServingPressureConfig(thresholdBytes, thresholdMB)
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
