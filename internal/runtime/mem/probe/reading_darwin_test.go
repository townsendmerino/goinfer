//go:build darwin

package probe

import (
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"testing"

	"golang.org/x/sys/unix"
)

// TestReadTask_peakFootprintIsAHighWaterMark maps and touches 96 MiB, then unmaps it. The footprint rises with the mapping and
// falls with the unmapping; PhysFootprintPeak rises with it and does not fall, so a read after the memory is gone still
// gives the peak.
func TestReadTask_peakFootprintIsAHighWaterMark(t *testing.T) {
	const size = 96 << 20
	read := func(when string) TaskVM {
		v, ok := ReadTask(os.Getpid())
		if !ok {
			t.Fatalf("no task reading %s", when)
		}
		return v
	}
	before := read("before the mapping")
	if before.PhysFootprintPeak < before.PhysFootprint || before.PhysFootprint <= 0 {
		t.Fatalf("before the mapping: peak %d under footprint %d", before.PhysFootprintPeak, before.PhysFootprint)
	}
	mem, err := unix.Mmap(-1, 0, size, unix.PROT_READ|unix.PROT_WRITE, unix.MAP_ANON|unix.MAP_PRIVATE)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < size; i += 4096 {
		mem[i] = 1
	}
	held := read("with the mapping held")
	if err := unix.Munmap(mem); err != nil {
		t.Fatal(err)
	}
	after := read("after the unmapping")
	t.Logf("footprint %d -> %d -> %d MiB, peak %d -> %d -> %d MiB", before.PhysFootprint>>20, held.PhysFootprint>>20,
		after.PhysFootprint>>20, before.PhysFootprintPeak>>20, held.PhysFootprintPeak>>20, after.PhysFootprintPeak>>20)
	if held.PhysFootprint-before.PhysFootprint < size*3/4 {
		t.Errorf("footprint rose %d bytes under a %d byte mapping", held.PhysFootprint-before.PhysFootprint, size)
	}
	if held.PhysFootprintPeak < held.PhysFootprint {
		t.Errorf("peak %d under the footprint %d it was read with", held.PhysFootprintPeak, held.PhysFootprint)
	}
	if held.PhysFootprint-after.PhysFootprint < size*3/4 {
		t.Errorf("footprint fell %d bytes after unmapping %d", held.PhysFootprint-after.PhysFootprint, size)
	}
	if after.PhysFootprintPeak < held.PhysFootprintPeak {
		t.Errorf("peak fell from %d to %d after the unmapping", held.PhysFootprintPeak, after.PhysFootprintPeak)
	}
}

// TestRead_matchesMemoryPressure checks that Level matches memory_pressure's free percentage and that Available sits
// between Reclaimable and physical - wired - compressed (never counting active app memory as available the way
// kern.memorystatus_level does).
func TestRead_matchesMemoryPressure(t *testing.T) {
	pressure := func() int {
		out, err := exec.Command("/usr/bin/memory_pressure").Output()
		if err != nil {
			t.Fatalf("memory_pressure: %v", err)
		}
		m := regexp.MustCompile(`System-wide memory free percentage: (\d+)%`).FindSubmatch(out)
		if m == nil {
			t.Fatalf("no free percentage in memory_pressure's output:\n%s", out)
		}
		pct, _ := strconv.Atoi(string(m[1]))
		return pct
	}
	before := pressure()
	r, ok := Read()
	after := pressure()
	if !ok {
		t.Fatal("no reading")
	}
	g := func(b int64) float64 { return float64(b) / (1 << 30) }
	t.Logf("memory_pressure %d%% then %d%%; level %d%%, available %.2f GiB, reclaimable %.2f GiB, physical %.2f GiB", before, after,
		r.Level, g(r.Available), g(r.Reclaimable), g(r.Physical))
	lo, hi := min(before, after)-1, max(before, after)+1
	if r.Level < lo || r.Level > hi {
		t.Errorf("level %d%% outside memory_pressure's %d%%..%d%% (±1)", r.Level, before, after)
	}
	ceiling := max(r.Physical-r.Wired-r.Compressed-PressureBuffer, 0)
	if r.Available < min(max(r.Reclaimable-PressureBuffer, 0), ceiling) || r.Available > ceiling {
		t.Errorf("available %d outside [%d, %d]", r.Available, min(r.Reclaimable, ceiling), ceiling)
	}
	if r.Reclaimable <= 0 || r.Reclaimable > r.Physical*int64(r.Level+5)/100 {
		t.Errorf("reclaimable %d outside (0, level+5%% of physical]", r.Reclaimable)
	}
}

// TestSwapIOBytes_countsAllSwapIO holds SwapIOBytes, which voids a timed cell, to vm_statistics64's totals: the
// pressure-attributed counters the guard reads leave out background swap I/O.
func TestSwapIOBytes_countsAllSwapIO(t *testing.T) {
	totals := func() vmStats64 {
		buf, ok := machOnce().vmStats()
		if !ok {
			t.Fatal("no vm_statistics64")
		}
		s, ok := decodeVMStats64(buf[:])
		if !ok {
			t.Fatal("decode")
		}
		return s
	}
	ps := int64(os.Getpagesize())
	before := totals()
	in, out, ok := SwapIOBytes()
	after := totals()
	if !ok {
		t.Fatal("no reading")
	}
	t.Logf("SwapIOBytes %d/%d; vm_statistics64 %d/%d", in, out, int64(after.swapins)*ps, int64(after.swapouts)*ps)
	if in < int64(before.swapins)*ps || in > int64(after.swapins)*ps || out < int64(before.swapouts)*ps || out > int64(after.swapouts)*ps {
		t.Errorf("SwapIOBytes = %d/%d, outside vm_statistics64's %d..%d / %d..%d", in, out,
			int64(before.swapins)*ps, int64(after.swapins)*ps, int64(before.swapouts)*ps, int64(after.swapouts)*ps)
	}
}
