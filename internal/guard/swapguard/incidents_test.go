package swapguard

import (
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// The serving guard's incident table: sequences of readings, each with the answer the guard must give, replayed through
// PressureEvaluator. A new serving-guard incident is closed by adding its row (docs/code-notes/guards.md). Readings are
// recorded where the cited record has them and constructed otherwise; each row says which.

const (
	incMiB = int64(1 << 20)
	incGiB = int64(1 << 30)
)

// tick is one poll: at is the time since the guard was armed, miss a poll whose probe failed, want whether the guard is
// tripped once the poll has been handled.
type tick struct {
	at   time.Duration
	s    probe.PressureSample
	miss bool
	want bool
}

func sec(n int) time.Duration { return time.Duration(n) * time.Second }

// mac is a macOS reading with every signal answering. in, out and used are in MiB.
func mac(level probe.PressureLevel, in, out, used int64) probe.PressureSample {
	return probe.PressureSample{Level: level, SwapIOKnown: true, SwapInBytes: in * incMiB, SwapOutBytes: out * incMiB,
		SwapKnown: true, SwapUsedBytes: used * incMiB}
}

// zram is a Linux reading on a box whose only swap is 8 GiB of zram. used is in MiB, some is PSI some avg10.
func zram(level probe.PressureLevel, some float64, used int64) probe.PressureSample {
	return probe.PressureSample{Level: level, SwapIOKnown: true, SwapKnown: true, SwapUsedBytes: used * incMiB,
		SwapTotalBytes: 8 * incGiB, ZramOnly: true, PSIKnown: true, PSISomeAvg10: some}
}

// calmFor is polls of s every 2 s over [from, to], all expecting want.
func calmFor(from, to int, s probe.PressureSample, want bool) []tick {
	var out []tick
	for t := from; t <= to; t += 2 {
		out = append(out, tick{at: sec(t), s: s, want: want})
	}
	return out
}

func seq(parts ...[]tick) []tick {
	var out []tick
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

func one(at int, s probe.PressureSample, want bool) []tick {
	return []tick{{at: sec(at), s: s, want: want}}
}

func missed(from, to int, want bool) []tick {
	var out []tick
	for t := from; t <= to; t += 2 {
		out = append(out, tick{at: sec(t), miss: true, want: want})
	}
	return out
}

// swapInAfterHog is the reading every 2 s, the guard's poll, from 22:55:04 to 22:55:40 of the 2026-12-17 run in
// docs/measurements/pt19-mac-thrash-2026-12-17/: macOS background services reading their own pages back, 98 s after a memory
// hog had been killed. The kernel reported normal pressure and the swap-out counter stood still throughout.
func swapInAfterHog(want bool) []tick {
	const page, swapOutPages = 16 << 10, 3303424
	var out []tick
	for _, r := range []struct {
		at          int
		swapInPages int64
		usedMiB     float64
	}{
		{0, 1898005, 1066.38},
		{2, 1898009, 1066.38},
		{4, 1898017, 1066.38},
		{6, 1898017, 1066.38},
		{8, 1898029, 1066.38},
		{10, 1898029, 1066.38},
		{12, 1900226, 1026.38},
		{14, 1901109, 1018.38},
		{16, 1902105, 994.38},
		{18, 1902278, 994.38},
		{20, 1902306, 994.38},
		{22, 1902322, 994.38},
		{24, 1902905, 986.38},
		{26, 1902973, 986.38},
		{28, 1902977, 986.38},
		{30, 1903109, 978.38},
		{32, 1903193, 978.38},
		{34, 1903193, 978.38},
		{36, 1903209, 978.38},
	} {
		out = append(out, tick{at: sec(r.at), want: want, s: probe.PressureSample{Level: probe.PressureNormal,
			SwapIOKnown: true, SwapInBytes: r.swapInPages * page, SwapOutBytes: swapOutPages * page,
			SwapKnown: true, SwapUsedBytes: int64(r.usedMiB * float64(incMiB))}})
	}
	return out
}

// trickle is a poll every 2 s over [from, to] with swap-in up inStep MiB and swap-out up outStep MiB at each, from in and 0.
func trickle(from, to int, level probe.PressureLevel, in, inStep, outStep int64, want bool) []tick {
	var ts []tick
	var out int64
	for t := from; t <= to; t += 2 {
		in, out = in+inStep, out+outStep
		ts = append(ts, tick{at: sec(t), s: mac(level, in, out, 300), want: want})
	}
	return ts
}

// pt19 is run 2 of docs/measurements/pt19-linux-pressure-2026-12-18/, every 2 s: seconds, the PSI some and full the guard judged,
// the system's swap-in and swap-out since the first row and its swap in use, in MiB. Every page went to zram; an idle disk
// partition held 69 MiB throughout.
type pt19 struct {
	at         int
	some, full float64
	in, out    int64
	used       int64
}

var (
	// pt19Neighbour is the swapout step: another process past its own cgroup limit, the server untouched.
	pt19Neighbour = []pt19{
		{0, 0.00, 0.00, 0, 0, 4354},
		{2, 0.00, 0.00, 0, 0, 4354},
		{4, 0.18, 0.18, 0, 9, 4362},
		{6, 0.51, 0.51, 5, 43, 4392},
		{8, 0.78, 0.78, 5, 76, 4426},
		{10, 1.44, 1.44, 5, 185, 4535},
		{12, 1.66, 1.66, 5, 230, 4579},
		{14, 2.27, 2.27, 5, 278, 4627},
		{16, 2.76, 2.76, 5, 327, 4676},
		{18, 3.17, 3.17, 5, 372, 4721},
		{20, 3.50, 3.50, 5, 424, 4773},
		{22, 3.95, 3.95, 5, 469, 4818},
		{24, 4.32, 4.32, 5, 519, 4868},
	}
	// pt19Thrash is the thrash step: the server's cgroup well past its limit.
	pt19Thrash = []pt19{
		{0, 0.00, 0.00, 0, 0, 4329},
		{2, 0.00, 0.00, 0, 0, 4329},
		{4, 0.00, 0.00, 0, 0, 4329},
		{6, 0.00, 0.00, 0, 0, 4329},
		{8, 3.98, 3.80, 4, 111, 5638},
		{10, 4.24, 4.06, 5, 153, 5652},
		{12, 4.02, 3.87, 5, 261, 5669},
		{14, 4.59, 4.49, 6, 756, 5775},
		{16, 16.98, 16.90, 6, 1108, 5935},
		{18, 22.64, 22.64, 7, 1390, 6003},
		{20, 21.08, 21.08, 302, 1397, 6293},
		{22, 33.02, 33.02, 521, 1784, 6537},
		{24, 42.25, 42.25, 673, 2156, 6859},
		{26, 50.00, 50.00, 943, 2498, 6177},
	}
)

// mixed is rows on a box with 8 GiB of zram beside a 69 GiB disk partition, as the probe reads them when the swap went to
// zram, or, with onDisk, to the partition. Every poll before tripAt wants an open guard and the rest a tripped one.
func mixed(rows []pt19, onDisk bool, tripAt int) []tick {
	var out []tick
	for _, r := range rows {
		s := probe.PressureSample{Level: probe.PressureNormal, PSIKnown: true, PSISomeAvg10: r.some, PSIFullAvg10: r.full,
			SwapIOKnown: true, SwapIOSource: "nvme0n1p4", SwapKnown: true, SwapUsedBytes: r.used * incMiB, SwapTotalBytes: 77 * incGiB,
			DiskSwapUsedKnown: true, DiskSwapUsedBytes: 69 * incMiB}
		switch {
		case r.full >= probe.PSICriticalFullPct || r.some >= probe.PSICriticalSomePct:
			s.Level = probe.PressureCritical
		case r.full >= 2 || r.some >= 10:
			s.Level = probe.PressureWarn
		}
		if onDisk {
			s.SwapInBytes, s.SwapOutBytes = r.in*incMiB, r.out*incMiB
			s.DiskSwapUsedBytes += (r.used - rows[0].used) * incMiB
		}
		out = append(out, tick{at: sec(r.at), s: s, want: r.at >= tripAt})
	}
	return out
}

const never = 1 << 30

// withDisk is a calm reading on that box: used MiB of swap in all, disk MiB of it on the partition.
func withDisk(used, disk int64) probe.PressureSample {
	s := mixed([]pt19{{used: used}}, false, never)[0].s
	s.DiskSwapUsedBytes = disk * incMiB
	return s
}

// withSource is a calm reading on that box whose swap counters, in MiB, come from source.
func withSource(source string, in, out int64) probe.PressureSample {
	s := withDisk(300, 69)
	s.SwapIOSource, s.SwapInBytes, s.SwapOutBytes = source, in*incMiB, out*incMiB
	return s
}

func TestServingGuardIncidents(t *testing.T) {
	const (
		normal   = probe.PressureNormal
		warn     = probe.PressureWarn
		critical = probe.PressureCritical
		unknown  = probe.PressureUnknown
	)
	noLevel := mac(unknown, 0, 0, 300)
	noIO := mac(normal, 0, 0, 300)
	noIO.SwapIOKnown = false

	for _, tc := range []struct {
		name  string
		ticks []tick
	}{
		// Must not trip.
		{
			// Recorded: docs/measurements/memory-guard-redesign-2026-12/README.md, experiment arm A.
			name:  "4.3 GiB compressed in RAM, swap flat, pressure normal",
			ticks: calmFor(0, 140, mac(normal, 0, 0, 336), false),
		},
		{
			// Recorded: the same experiment, arm B.
			name:  "one-second WARN with no disk swap I/O",
			ticks: seq(one(0, mac(normal, 0, 0, 336), false), one(2, mac(warn, 0, 0, 336), false), calmFor(4, 40, mac(normal, 0, 0, 336), false)),
		},
		{
			// Constructed.
			name:  "another app adds 600 MiB of swap slowly",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(60, mac(normal, 0, 100, 400), false), one(120, mac(normal, 0, 200, 600), false), one(180, mac(normal, 0, 300, 900), false)),
		},
		{
			// Constructed.
			name:  "server starts on a box whose zram is already 90% full and idle",
			ticks: calmFor(0, 120, zram(normal, 0, 7400), false),
		},
		{
			// Recorded, with a constructed calm tail: swapInAfterHog.
			name: "other processes read their pages back after a memory hog exits",
			ticks: seq(swapInAfterHog(false), calmFor(38, 80, probe.PressureSample{Level: normal, SwapIOKnown: true,
				SwapInBytes: 1903209 * 16 << 10, SwapOutBytes: 3303424 * 16 << 10, SwapKnown: true, SwapUsedBytes: 978 * incMiB}, false)),
		},
		{
			// Constructed. The rule gives this one up: swap-in alone does not say whose pages are coming back.
			name:  "swap-in over the limit at normal pressure with no swap-out",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(normal, 40, 0, 300), false)),
		},

		{
			// Recorded: pt19Neighbour. The guard refused every request for about a minute for it.
			name:  "another process swaps to zram beside an idle disk partition",
			ticks: mixed(pt19Neighbour, false, never),
		},
		{
			// Constructed: 5 GiB more in zram, the disk partition flat.
			name:  "zram fills past the 4 GiB backstop beside an idle disk partition",
			ticks: seq(one(0, withDisk(300, 69), false), one(120, withDisk(5400, 69), false)),
		},
		{
			// Constructed: zram is switched off, so the counters go from the partition's own to the system's running total.
			name:  "the swap counters change source",
			ticks: seq(one(0, withSource("nvme0n1p4", 0, 0), false), one(2, withSource("", 13000, 32000), false), one(4, withSource("", 13000, 32000), false)),
		},

		// Must trip.
		{
			// Recorded, taken as if the partition had been the device: pt19Neighbour.
			name:  "another process swaps to disk beside zram",
			ticks: mixed(pt19Neighbour, true, 10),
		},
		{
			// Recorded: pt19Thrash. With the swap on zram, PSI is what trips.
			name:  "the server's own cgroup thrashes on zram",
			ticks: mixed(pt19Thrash, false, 16),
		},
		{
			// Constructed.
			name:  "disk swap grows past the 4 GiB backstop beside zram",
			ticks: seq(one(0, withDisk(300, 69), false), one(120, withDisk(4500, 4269), true)),
		},
		{
			// Reconstructed: docs/measurements/swap-tripwire-2026-09-22.md recorded swap-used +800 MiB within seconds; the
			// swap-out counter is taken as at least that growth.
			name:  "September gpt-oss-20b thrash",
			ticks: seq(one(0, mac(normal, 0, 0, 1748), false), one(2, mac(normal, 0, 802, 2550), true)),
		},
		{
			// Constructed.
			name:  "swap-in over the limit with swap-out at normal pressure",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(normal, 40, 1, 300), true)),
		},
		{
			// Constructed.
			name:  "swap-in over the limit at WARN with no swap-out",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(warn, 40, 0, 300), true)),
		},
		{
			// Constructed: review of pull request 1786, finding 1.
			name:  "thrash stall delays the next poll past the rate window",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(normal, 0, 0, 300), false), one(25, mac(normal, 400, 10, 300), true)),
		},
		{
			// Constructed.
			name:  "system swap grows past the 4 GiB backstop",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(120, mac(normal, 0, 0, 4500), true)),
		},
		{
			// Constructed: systemd-oomd kills at 90% swap used, so growth near full must still shed load.
			name:  "zram climbs from 80% to 87% full",
			ticks: seq(one(0, zram(normal, 0, 6550), false), one(2, zram(normal, 0, 7130), true)),
		},
		{
			// Constructed.
			name:  "zram creeps past 85% too slowly to show in one rate window",
			ticks: seq(one(0, zram(normal, 0, 6900), false), one(20, zram(normal, 0, 6925), false), one(40, zram(normal, 0, 6950), false), one(60, zram(normal, 0, 7000), true)),
		},
		{
			// Constructed.
			name:  "Linux PSI critical",
			ticks: seq(one(0, zram(normal, 0, 500), false), one(2, zram(critical, 30, 500), true)),
		},

		// Must clear while the server is idle.
		{
			// Constructed.
			name:  "critical, then normal",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true), calmFor(4, 32, mac(normal, 0, 0, 300), true), one(34, mac(normal, 0, 0, 300), false)),
		},
		{
			// Constructed. WARN alone never trips, so WARN alone must not hold a trip.
			name:  "thrash ends but other apps hold macOS at WARN",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(warn, 40, 0, 300), true), calmFor(4, 40, mac(warn, 40, 0, 300), true), one(42, mac(warn, 40, 0, 300), false), calmFor(44, 80, mac(warn, 40, 0, 300), false)),
		},
		{
			// Constructed.
			name:  "swap past the backstop stays allocated after growth stops",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(120, mac(normal, 0, 0, 4500), true), calmFor(122, 150, mac(normal, 0, 0, 4500), true), one(152, mac(normal, 0, 0, 4500), false), calmFor(154, 200, mac(normal, 0, 0, 4500), false)),
		},
		{
			// Constructed.
			name:  "zram stays 87% full after the growth that tripped it stops",
			ticks: seq(one(0, zram(normal, 0, 6550), false), one(2, zram(normal, 0, 7130), true), calmFor(4, 40, zram(normal, 0, 7130), true), one(42, zram(normal, 0, 7130), false), calmFor(44, 80, zram(normal, 0, 7130), false)),
		},
		{
			// Constructed.
			name: "other processes' swap-in trickles on after the trip, at normal pressure",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true),
				trickle(4, 32, normal, 0, 1, 0, true), trickle(34, 60, normal, 15, 1, 0, false)),
		},
		{
			// Constructed. A trickle at WARN does not trip, so it must not hold a trip; more than the limit trips again.
			name: "swap-in trickles on at WARN, then passes the limit",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true),
				trickle(4, 32, warn, 0, 1, 0, true), trickle(34, 60, warn, 15, 1, 0, false), one(62, mac(warn, 69, 0, 300), true)),
		},

		// Must not clear.
		{
			// Constructed.
			name:  "swap-in trickles on with swap-out continuing",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true), trickle(4, 90, normal, 0, 1, 1, true)),
		},
		{
			// Constructed.
			name:  "swap-in trickles on at WARN with swap-out continuing",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true), trickle(4, 90, warn, 0, 1, 1, true)),
		},
		{
			// Constructed: 40 MiB of swap-in in every 10 s.
			name:  "swap-in stays over the limit at WARN with no swap-out",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true), trickle(4, 90, warn, 0, 8, 0, true)),
		},
		{
			// Constructed: review of pull request 1786, finding 3.
			name:  "pressure level stops answering",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true), calmFor(4, 90, noLevel, true)),
		},
		{
			// Constructed.
			name:  "swap I/O counters stop answering",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true), calmFor(4, 90, noIO, true)),
		},
		{
			// Constructed. Failed polls are not calm time: the 30 s starts again from the first good poll after them.
			name:  "probe fails through most of the calm window",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(critical, 0, 0, 300), true), one(4, mac(normal, 0, 0, 300), true), missed(6, 34, true), one(36, mac(normal, 0, 0, 300), true), calmFor(38, 64, mac(normal, 0, 0, 300), true), one(66, mac(normal, 0, 0, 300), false)),
		},
		{
			// Constructed.
			name:  "still thrashing",
			ticks: seq(one(0, mac(normal, 0, 0, 300), false), one(2, mac(normal, 40, 10, 300), true), one(12, mac(normal, 90, 20, 300), true), one(22, mac(normal, 140, 30, 300), true), one(32, mac(normal, 190, 40, 300), true), one(42, mac(normal, 240, 50, 300), true)),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("GOINFER_SWAP_GUARD", "")
			ev := NewPressureEvaluator(DefaultServingPressureConfig())
			t0 := time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)
			tripped := false
			for _, k := range tc.ticks {
				if k.miss {
					ev.Miss()
				} else {
					switch e, _ := ev.Observe(t0.Add(k.at), k.s); e {
					case EventTrip:
						tripped = true
					case EventResume:
						tripped = false
					}
				}
				if tripped != k.want {
					t.Fatalf("at %s: tripped = %v, want %v (reading %+v, miss %v)", k.at, tripped, k.want, k.s, k.miss)
				}
			}
		})
	}
}
