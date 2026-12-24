package probe

import "encoding/binary"

// vmStats64Size is sizeof(struct vm_statistics64) in mach/vm_statistics.h, HOST_VM_INFO64_COUNT (38) integer_t words.
const vmStats64Size = 152

// vmStats64 is the part of struct vm_statistics64 the formula reads, in pages.
type vmStats64 struct {
	free, active, inactive, wire, purgeable, speculative, compressor, external, internal uint32
	swapins, swapouts                                                                    uint64
}

// decodeVMStats64 decodes the struct host_statistics64(HOST_VM_INFO64) fills, little-endian as on every Mac: four natural_t
// counts, nine uint64s, purgeable and speculative, four uint64s (decompressions, compressions, swapins, swapouts), then
// compressor, throttled, external and internal page counts.
func decodeVMStats64(b []byte) (vmStats64, bool) {
	if len(b) != vmStats64Size {
		return vmStats64{}, false
	}
	u := func(off int) uint32 { return binary.LittleEndian.Uint32(b[off:]) }
	u64 := func(off int) uint64 { return binary.LittleEndian.Uint64(b[off:]) }
	return vmStats64{free: u(0), active: u(4), inactive: u(8), wire: u(12), purgeable: u(88), speculative: u(92),
		swapins: u64(112), swapouts: u64(120),
		compressor: u(128), external: u(136), internal: u(140)}, true
}

// fromVMStats64 adds up, as Reclaimable, what the kernel can reclaim without compressing or swapping: free, file-backed (external) and
// purgeable pages
// (docs/measurements/hostmem-available-2026-10/README.md, "Amendment A5"). host_statistics64's free count includes the speculative
// (read-ahead) pages, and so does its external count, so Free is the free count less speculative (vm_stat's "Pages free") and each
// speculative page is counted once, as file-backed. Adding these, rather than subtracting what is used from physical, leaves out the
// memory no page counter covers. App memory (internal less purgeable), wired and compressed pages are Activity Monitor's Memory Used
// terms, reported as context.
func fromVMStats64(s vmStats64, pageSize, physical int64) Reading {
	pg := func(n uint32) int64 { return int64(n) * pageSize }
	app := max(pg(s.internal)-pg(s.purgeable), 0)
	free := max(pg(s.free)-pg(s.speculative), 0)
	return Reading{Physical: physical, Reclaimable: free + pg(s.external) + pg(s.purgeable),
		Free: free, Speculative: pg(s.speculative), FileBacked: pg(s.external), Purgeable: pg(s.purgeable),
		App: app, Wired: pg(s.wire), Compressed: pg(s.compressor)}
}

// macAvailable computes macOS available memory for load-time fit decisions: reclaimable pages (free + file-backed +
// purgeable) plus half of inactive anonymous pages (cold app pages XNU can compress in RAM at ~2x without disturbing
// active working sets), less PressureBuffer, and never more than physical less wired, compressed and PressureBuffer.
// Unlike kern.memorystatus_level, active app pages are never counted as available.
func macAvailable(s vmStats64, pageSize, physical int64) int64 {
	pg := func(n uint32) int64 { return int64(n) * pageSize }
	free := max(pg(s.free)-pg(s.speculative), 0)
	reclaimable := free + pg(s.external) + pg(s.purgeable)
	app := max(pg(s.internal)-pg(s.purgeable), 0)
	inactiveAnon := min(max(pg(s.inactive)-pg(s.external), 0), app)
	headroom := max(reclaimable+inactiveAnon/2-PressureBuffer, 0)
	ceiling := max(physical-pg(s.wire)-pg(s.compressor)-PressureBuffer, 0)
	return min(headroom, ceiling)
}

// taskVMInfoRev3Bytes covers struct task_vm_info through ledger_phys_footprint_peak, which revision 3 of the struct added.
const taskVMInfoRev3Bytes = 176

// taskVMInfoRev6Bytes covers struct task_vm_info through ledger_swapins, which revision 6 of the struct added. The struct is packed
// to 4 bytes, and the 4-byte decompressions before it puts ledger_swapins at 348.
const taskVMInfoRev6Bytes = 356

// decodeTaskVM decodes the fields of struct task_vm_info (mach/task_info.h) that TaskVM reports. b holds the kernel's reply from
// its first byte; PhysFootprintPeak and SwapIns are read only from a reply that reaches them.
func decodeTaskVM(b []byte) TaskVM {
	u := func(off int) int64 { return int64(binary.LittleEndian.Uint64(b[off:])) }
	t := TaskVM{Resident: u(16), Internal: u(48), Compressed: u(120), CompressedPeak: u(128), PhysFootprint: u(144)}
	if len(b) >= taskVMInfoRev3Bytes {
		t.PhysFootprintPeak = u(168)
	}
	if len(b) >= taskVMInfoRev6Bytes {
		t.SwapIns, t.SwapInsKnown = u(taskVMInfoRev6Bytes-8), true
	}
	return t
}
