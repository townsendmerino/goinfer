package swapguard

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// BackstopMB is the system-wide swap growth that trips the guard on a machine where the per-process figure is read (CLAUDE.md, "guard
// thresholds"; Francis's decision of 2026-10-17). It is a fixed number, not an env read: a larger GOINFER_SWAP_GUARD raises it with
// the per-process threshold, so the backstop is never the lower of the two.
const BackstopMB = 4096

// PollInterval, LoadPollInterval and ResumeAfter are the watch's sampling periods and the serving half's resume hysteresis;
// variables so a test can shorten them. LoadPollInterval is faster than PollInterval so sub-second .giw loads are observed.
var (
	PollInterval     = 2 * time.Second
	LoadPollInterval = 500 * time.Millisecond
	ResumeAfter      = 30 * time.Second
)

// Source is one swap figure the guard watches and the growth over its baseline that trips it.
type Source struct {
	Name      string // what a trip message calls it: probe.SelfSwapName ("server swap", "server compressed" on macOS) or "system swap"
	Read      decoder.SwapReader
	Threshold int64 // bytes of growth over the first reading
	// Headroom is how far Read can still grow: the machine's free swap, which bounds the server's own figure as much as the
	// system one. nil, or !ok, where there is no ceiling (macOS adds swap on demand). Start uses it to say when the
	// threshold cannot be reached.
	Headroom func() (int64, bool)
}

// freeSwap is the machine's swap that is not in use, where its size is a ceiling (probe.SwapTotal).
func freeSwap() (int64, bool) {
	total, ok := probe.SwapTotal()
	if !ok {
		return 0, false
	}
	used, ok := probe.SwapUsed()
	if !ok {
		return 0, false
	}
	return max(total-used, 0), true
}

// Select picks what the guard watches. own is the per-process reader (probe.SelfSwapReader: VmSwap on Linux, the server's compressed
// pages on macOS; nil, with ownWhy, where the platform has none); sys is the system-wide one. Where own reads, the guard has two
// sources: the server's own figure at the GOINFER_SWAP_GUARD threshold (512 MB by default), and system swap at BackstopMB. Where it
// does not, it has one: system swap at the GOINFER_SWAP_GUARD threshold, and banner says why. ok is false for GOINFER_SWAP_GUARD=off.
func Select(own decoder.SwapReader, ownWhy string, sys decoder.SwapReader) (srcs []Source, banner string, ok bool) {
	threshold, mb, on := ThresholdBytes()
	if !on {
		return nil, "", false
	}
	if own != nil {
		if _, readable := own(); !readable {
			own, ownWhy = nil, "the per-process figure ("+probe.SelfSwapWhat+") is not readable"
		}
	}
	if own == nil {
		return []Source{{"system swap", sys, threshold, freeSwap}},
			fmt.Sprintf("system swap +%d MB over baseline (the per-process reader is not armed: %s)", mb, ownWhy), true
	}
	back := max(int64(BackstopMB), mb)
	return []Source{{probe.SelfSwapName, own, threshold, freeSwap}, {"system swap", sys, back * 1024 * 1024, freeSwap}},
		fmt.Sprintf("%s (%s) +%d MB over baseline, system swap +%d MB as a backstop", probe.SelfSwapName, probe.SelfSwapWhat, mb, back), true
}

// Watch is the running samplers of a guard, either one SwapWatch per Source or a PressureWatch.
type Watch struct {
	ws           []*decoder.SwapWatch
	stopFn       func()
	rebaselineFn func()
}

// Stop ends every sampler and blocks until each has exited. Safe on a nil receiver.
func (w *Watch) Stop() {
	if w == nil {
		return
	}
	if w.stopFn != nil {
		w.stopFn()
	}
	for _, x := range w.ws {
		x.Stop()
	}
}

// Rebaseline re-baselines every sampler (decoder.SwapWatch.Rebaseline). Safe on a nil receiver.
func (w *Watch) Rebaseline() {
	if w == nil {
		return
	}
	if w.rebaselineFn != nil {
		w.rebaselineFn()
	}
	for _, x := range w.ws {
		x.Rebaseline()
	}
}

// Start runs one SwapWatch per source. onTrip fires when a source first passes its threshold; onResume (nil for none) when that source has
// been back within it for resumeAfter. Each source is read once before Start returns, and that reading is printed and handed to the watch
// as its first sample, so the baseline is printed when the guard is armed and is the one it measures from. label begins each line it
// prints ("swap guard", "swap guard (load)").
func Start(label string, srcs []Source, resumeAfter time.Duration, onTrip func(src Source, used, delta int64), onResume func(src Source)) *Watch {
	w := &Watch{}
	for _, src := range srcs {
		first, firstOK := src.Read()
		var room int64
		haveRoom := false
		if src.Headroom != nil {
			room, haveRoom = src.Headroom()
		}
		if firstOK {
			logs.Infof("%s: %s", label, baselineLine(src, first, room, haveRoom))
		} else {
			logs.Warnf("%s: the %s probe reports unknown on the first sample; that source will not trip until it reports a real reading", label, src.Name)
		}
		var once sync.Once
		w.ws = append(w.ws, decoder.StartSwapWatch(context.Background(), decoder.SwapWatchOptions{
			Read: func() (used int64, ok bool) {
				handed := false
				once.Do(func() { used, ok, handed = first, firstOK, true })
				if handed {
					return used, ok
				}
				return src.Read()
			},
			PollInterval: PollInterval,
			Threshold:    src.Threshold,
			ResumeAfter:  resumeAfter,
			OnTrip:       func(used, delta int64) { onTrip(src, used, delta) },
			OnResume: func() {
				if onResume != nil {
					onResume(src)
				}
			},
		}))
	}
	return w
}

// baselineLine is Start's line for a source's first reading, used, and, where swap has a ceiling, room (the swap still free)
// and whether the source's threshold of growth fits in it: past that, the source cannot trip until swap frees up.
func baselineLine(src Source, used, room int64, haveRoom bool) string {
	line := fmt.Sprintf("baseline %.2f GB (%s)", float64(used)/1e9, src.Name)
	if !haveRoom {
		return line
	}
	line += fmt.Sprintf(", %.2f GB of swap free", float64(room)/1e9)
	if room < src.Threshold {
		line += fmt.Sprintf(" — less than its +%d MB threshold, so this source cannot trip unless swap frees up", src.Threshold/(1024*1024))
	}
	return line
}
