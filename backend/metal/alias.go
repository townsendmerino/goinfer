//go:build darwin

package metal

import (
	"fmt"
	"os"
	"path/filepath"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
)

// weightAlias binds a dense int4 weight in place instead of copying it a second time. Without it a weight is copied twice at
// build (the .giw's mapping, a heap []uint32, then a StorageModeShared MTLBuffer), and the MTLBuffer copy is a large part of a
// Metal load's dirty IOAccelerator memory. For a canonical int4 array that lives in the
// mapping it wraps the array's pages in a no-copy MTLBuffer (newBufferWithBytesNoCopy) and binds the array at its offset inside
// that window, so the GPU reads the nibbles straight from the page cache. Same bytes, same kernels, same bind order; only who
// owns the memory changes.
//
// One buffer per tensor, over the page-aligned window that encloses it (Model.MmapAliasWindow), not one over the whole mapping: a
// large .giw exceeds a 16 GB Mac's MTLBuffer size limit, and a window per tensor needs no page padding in the file (every array
// is 16-byte-aligned, which is all the kernels' vector loads need). The binary16 group scales alias too wherever they are one
// run in the mapping: a single tensor's always are, and a fused group's are in a file written with -target metal. Otherwise
// they are copied into a small buffer and the banner says so.
//
// The mapping must be MAP_SHARED (decoder.Load does this on darwin, decoder/giwmap_darwin.go). IOKit wires a no-copy buffer's
// pages with write intent, so over a MAP_PRIVATE mapping every GPU-read page becomes a wired anonymous copy-on-write copy:
// aliasing then saves nothing, and fork() copies the whole mapping (docs/measurements/s6-alias-2026-09-24.md, "MAP_SHARED").
//
// On by default, by owner decision; not every one of its gates read as passed (docs/code-notes/metal.md#weightAlias).
// GOINFER_METAL_ALIAS=0 turns it off: this type is then nil and int4Buf is byte-for-byte the copy path.
type weightAlias struct {
	m    residentModel
	page int

	tensors int   // int4 tensors wrapped in place
	aliased int64 // int4 nibble bytes served from the mapping

	int8Tensors        int   // int8 matrices (the LM head, mixed-int8 layers) whose codes are wrapped in place
	scaleBytes         int64 // f16 group-scale bytes served from the mapping
	int8Bytes          int64 // int8 code bytes served from the mapping
	q4kTensors         int   // Q4_K tensors/runs whose super-blocks are wrapped in place
	q4kBytes           int64 // Q4_K super-block bytes served from the mapping
	q5kTensors         int   // Q5_K tensors/runs whose super-blocks are wrapped in place
	q5kBytes           int64 // Q5_K super-block bytes served from the mapping
	q80Tensors         int   // Q8_0 tensors/runs whose blocks are wrapped in place
	q80Bytes           int64 // Q8_0 block bytes served from the mapping
	nativeDenseTensors int   // NVFP4/MXFP4 dense tensors/runs whose blocks are wrapped in place
	nativeDenseBytes   int64 // NVFP4/MXFP4 dense block bytes served from the mapping
	copied             int   // eligible int4 tensors that were not in the mapping (heap-backed) and took the copy path
	copiedB            int64
	declined           int // in the mapping but not 16-byte-aligned, so copied

	groups      int   // fused groups (q|k|v, gate|up) wrapped as ONE buffer over their contiguous nibbles
	groupBytes  int64 // nibble bytes those groups cover
	nonAdjacent int   // fused groups whose members are in the mapping but not back to back (a file for another target, or a K=V layer's Q|K|K)

	copyB        int64 // weight bytes (nibbles/codes + scales) the build still COPIED into new buffers with aliasing on: the anonymous part
	f16Converted int   // tensors/groups whose f16 scales were copied into a buffer because they are not one run in the mapping
}

// addCopy records n weight bytes built on the copy path while aliasing was on (nil-safe: aliasing off counts nothing).
func (a *weightAlias) addCopy(n int64) {
	if a != nil {
		a.copyB += n
	}
}

// int4ConcatBytes is what int4Concat allocates for wms: N*K/2 nibble bytes plus N*K/32 f16 scales per member.
func int4ConcatBytes(wms []*linalg.WeightMat) int64 {
	var b int64
	for _, w := range wms {
		n, k := int64(w.Rows()), int64(w.Cols())
		b += n*k/2 + 2*(n*k/32)
	}
	return b
}

// newWeightAlias returns an aliaser for any model backed by a MAP_SHARED .giw or direct .gguf mapping unless GOINFER_METAL_ALIAS=0;
// any other value (unset, "1", "force") leaves it on.
//
// There is deliberately no size limit. A size guard once existed because an aliased 26B run paged the whole server out, but the
// cause was fork() copying a MAP_PRIVATE mapping, not aliasing's memory. decoder.Load marks both mappings VM_INHERIT_NONE and
// the swap guard reads swap with a bare sysctl (docs/measurements/m26-alias-fork-collapse-2026-09-24.md).
func newWeightAlias(m residentModel) *weightAlias {
	if m == nil || modelKnob(m, "GOINFER_METAL_ALIAS") == "0" {
		return nil
	}
	if m.GiwPath() != "" || m.Weights().HasSharedGGUFMap() {
		return &weightAlias{m: m, page: os.Getpagesize()}
	}
	return nil
}

func (a *weightAlias) sourcePath() string {
	if gp := a.m.GiwPath(); gp != "" {
		return gp
	}
	if w := a.m.Weights(); w != nil {
		return w.GGUFPath
	}
	return ""
}

func (a *weightAlias) byteOffset(b []byte) (int64, bool) {
	if a.m.GiwPath() != "" {
		return a.m.MmapByteOffset(b)
	}
	return a.m.Weights().GGUFByteOffset(b)
}

func (a *weightAlias) aliasWindow(b []byte, pageSize int) (unsafe.Pointer, int, int, bool) {
	if a.m.GiwPath() != "" {
		return a.m.MmapAliasWindow(b, pageSize)
	}
	return a.m.Weights().GGUFAliasWindow(b, pageSize)
}

// nibbles returns w's canonical packed int4 array as a Metal buffer bound at its offset in the mapping,
// or ok=false when it cannot be aliased (not a canonical group-32 int4, not in the mapping, or not
// 16-byte aligned) — the caller then takes the copy path unchanged.
func (a *weightAlias) nibblesOn(line string, d *Device, w *linalg.WeightMat) (Buffer, bool) {
	if a == nil {
		return Buffer{}, false
	}
	q4, _, group, ok := w.Int4F16()
	if !ok || group != 32 || len(q4) == 0 {
		return Buffer{}, false
	}
	return a.windowOn(line, d, q4)
}

// int8Codes is nibbles for an int8 (W8A8) matrix, the LM head: its codes are one contiguous array in the .giw, 16-byte aligned
// since weights format v12, and the kernels read them as the same signed bytes, so they bind in place like int4 nibbles.
func (a *weightAlias) int8CodesOn(line string, d *Device, w *linalg.WeightMat) (Buffer, bool) {
	if a == nil {
		return Buffer{}, false
	}
	q8, _, _, ok := w.Int8()
	if !ok || len(q8) == 0 {
		return Buffer{}, false
	}
	buf, ok := a.windowOn(line, d, unsafe.Slice((*byte)(unsafe.Pointer(&q8[0])), len(q8)))
	if ok {
		a.int8Tensors++
		a.int8Bytes += int64(len(q8))
		a.tensors-- // counted separately from the int4 singles
		a.aliased -= int64(len(q8))
	}
	return buf, ok
}

// window binds b in place: ONE no-copy buffer over b's page-aligned window of the mapping, bound at b's
// offset in it. ok=false (and the caller copies) when b is not in the mapping or not 16-byte aligned.
func (a *weightAlias) windowOn(line string, d *Device, b []byte) (Buffer, bool) {
	base, n, off, ok := a.aliasWindow(b, a.page)
	if !ok {
		a.copied++
		a.copiedB += int64(len(b))
		return Buffer{}, false
	}
	if off%16 != 0 {
		a.declined++
		return Buffer{}, false
	}
	a.tensors++
	a.aliased += int64(len(b))
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// q4kSingleOn binds one Q4_K WeightMat's raw super-blocks in place from the .giw mapping (16-byte aligned since
// giwcodec kind 8 uses AlignArray). ok=false when not in the mapping or not 16-byte aligned.
func (a *weightAlias) q4kSingleOn(line string, d *Device, w *linalg.WeightMat) (Buffer, bool) {
	if a == nil {
		return Buffer{}, false
	}
	raw, ok := w.Q4K()
	if !ok || len(raw) == 0 {
		return Buffer{}, false
	}
	base, n, off, in := a.aliasWindow(raw, a.page)
	if !in {
		a.copied++
		a.copiedB += int64(len(raw))
		return Buffer{}, false
	}
	if off%16 != 0 {
		a.declined++
		return Buffer{}, false
	}
	a.q4kTensors++
	a.q4kBytes += int64(len(raw))
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// canAliasQ4K reports whether w's Q4_K bytes sit in the .giw mapping at a 16-byte aligned offset, without recording stats.
func (a *weightAlias) canAliasQ4K(w *linalg.WeightMat) bool {
	if a == nil {
		return false
	}
	raw, ok := w.Q4K()
	if !ok || len(raw) == 0 {
		return false
	}
	_, _, off, in := a.aliasWindow(raw, a.page)
	return in && off%16 == 0
}

// canAliasInt8 reports whether w's int8 codes sit in the .giw mapping at a 16-byte aligned offset, without recording stats.
func (a *weightAlias) canAliasInt8(w *linalg.WeightMat) bool {
	if a == nil {
		return false
	}
	q8, _, _, ok := w.Int8()
	if !ok || len(q8) == 0 {
		return false
	}
	_, _, off, in := a.aliasWindow(unsafe.Slice((*byte)(unsafe.Pointer(&q8[0])), len(q8)), a.page)
	return in && off%16 == 0
}

// concatQ4KOn binds wms's Q4_K super-blocks as ONE no-copy buffer when they form a single contiguous, 16-byte-aligned run
// in the .giw mapping (always true for a single tensor in a .giw file).
func (a *weightAlias) concatQ4KOn(line string, d *Device, wms []*linalg.WeightMat) (Buffer, bool) {
	if a == nil || len(wms) == 0 {
		return Buffer{}, false
	}
	if len(wms) == 1 {
		return a.q4kSingleOn(line, d, wms[0])
	}
	parts := make([][]byte, len(wms))
	total := 0
	for i, w := range wms {
		raw, ok := w.Q4K()
		if !ok || len(raw) == 0 {
			return Buffer{}, false
		}
		if _, in := a.byteOffset(raw); !in {
			return Buffer{}, false
		}
		if i > 0 {
			prev := parts[i-1]
			if uintptr(unsafe.Pointer(&prev[0]))+uintptr(len(prev)) != uintptr(unsafe.Pointer(&raw[0])) {
				return Buffer{}, false
			}
		}
		parts[i] = raw
		total += len(raw)
	}
	run := unsafe.Slice(&parts[0][0], total)
	base, n, off, ok := a.aliasWindow(run, a.page)
	if !ok || off%16 != 0 {
		return Buffer{}, false
	}
	a.q4kTensors += len(wms)
	a.q4kBytes += int64(total)
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// q5kSingleOn binds one un-permuted Q5_K WeightMat's raw super-blocks in place from the shared GGUF mapping.
func (a *weightAlias) q5kSingleOn(line string, d *Device, kq *decoder.KQuantReader, w *linalg.WeightMat) (Buffer, bool) {
	if a == nil || kq == nil {
		return Buffer{}, false
	}
	raw, ok := kq.ContiguousQ5KRaw(w)
	if !ok || len(raw) == 0 {
		return Buffer{}, false
	}
	base, n, off, in := a.aliasWindow(raw, a.page)
	if !in {
		a.copied++
		a.copiedB += int64(len(raw))
		return Buffer{}, false
	}
	if off%16 != 0 {
		a.declined++
		return Buffer{}, false
	}
	a.q5kTensors++
	a.q5kBytes += int64(len(raw))
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// canAliasQ5K reports whether w's verbatim Q5_K blocks sit in the shared GGUF mapping at a 16-byte aligned offset.
func (a *weightAlias) canAliasQ5K(kq *decoder.KQuantReader, w *linalg.WeightMat) bool {
	if a == nil || kq == nil {
		return false
	}
	raw, ok := kq.ContiguousQ5KRaw(w)
	if !ok || len(raw) == 0 {
		return false
	}
	_, _, off, in := a.aliasWindow(raw, a.page)
	return in && off%16 == 0
}

// concatQ5KOn binds wms's verbatim Q5_K super-blocks as ONE no-copy buffer when they form a single contiguous,
// 16-byte-aligned run in the shared GGUF mapping (such as Phi-3's fused attn_qkv).
func (a *weightAlias) concatQ5KOn(line string, d *Device, kq *decoder.KQuantReader, wms []*linalg.WeightMat) (Buffer, bool) {
	if a == nil || kq == nil || len(wms) == 0 {
		return Buffer{}, false
	}
	if len(wms) == 1 {
		return a.q5kSingleOn(line, d, kq, wms[0])
	}
	parts := make([][]byte, len(wms))
	total := 0
	for i, w := range wms {
		raw, ok := kq.ContiguousQ5KRaw(w)
		if !ok || len(raw) == 0 {
			return Buffer{}, false
		}
		if _, in := a.byteOffset(raw); !in {
			return Buffer{}, false
		}
		if i > 0 {
			prev := parts[i-1]
			if uintptr(unsafe.Pointer(&prev[0]))+uintptr(len(prev)) != uintptr(unsafe.Pointer(&raw[0])) {
				return Buffer{}, false
			}
		}
		parts[i] = raw
		total += len(raw)
	}
	run := unsafe.Slice(&parts[0][0], total)
	base, n, off, ok := a.aliasWindow(run, a.page)
	if !ok || off%16 != 0 {
		return Buffer{}, false
	}
	a.q5kTensors += len(wms)
	a.q5kBytes += int64(total)
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// concatInt8CodesOn binds wms's int8 codes as ONE no-copy buffer when they form a single contiguous, 16-byte-aligned run
// in the .giw mapping, as a metal-target file lays out q|k|v and gate|up (giwcodec.Writer.FusedGroup).
func (a *weightAlias) concatInt8CodesOn(line string, d *Device, wms []*linalg.WeightMat) (Buffer, bool) {
	if a == nil || len(wms) == 0 {
		return Buffer{}, false
	}
	if len(wms) == 1 {
		return a.int8CodesOn(line, d, wms[0])
	}
	parts := make([][]byte, len(wms))
	total := 0
	for i, w := range wms {
		q8, _, _, ok := w.Int8()
		if !ok || len(q8) == 0 {
			return Buffer{}, false
		}
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&q8[0])), len(q8))
		if _, in := a.byteOffset(raw); !in {
			return Buffer{}, false
		}
		if i > 0 {
			prev := parts[i-1]
			if uintptr(unsafe.Pointer(&prev[0]))+uintptr(len(prev)) != uintptr(unsafe.Pointer(&raw[0])) {
				a.nonAdjacent++
				return Buffer{}, false
			}
		}
		parts[i] = raw
		total += len(raw)
	}
	run := unsafe.Slice(&parts[0][0], total)
	base, n, off, ok := a.aliasWindow(run, a.page)
	if !ok || off%16 != 0 {
		return Buffer{}, false
	}
	a.groups++
	a.int8Tensors += len(wms)
	a.int8Bytes += int64(total)
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// int4BufWritableScalesOn aliases w's int4 nibbles in place when backed by the .giw mapping, while always returning a
// freshly allocated writable f16 scales buffer (for callers that fold a residual multiplier into the scales).
func int4BufWritableScalesOn(line string, d *Device, a *weightAlias, w *linalg.WeightMat) (Buffer, Buffer, error) {
	if nib, ok := a.nibblesOn(line, d, w); ok {
		if q4s16 := w.Int4ScalesF16(); len(q4s16) > 0 {
			a.addCopy(int64(2 * len(q4s16)))
			return nib, NewBufferU16sOn(line, d, q4s16), nil
		}
		_, q4s, _, _ := decoder.Int4F32(w)
		scales := make([]uint16, len(q4s))
		for i, s := range q4s {
			scales[i] = f32ToF16(s)
		}
		a.addCopy(int64(2 * len(scales)))
		a.f16Converted++
		return nib, NewBufferU16sOn(line, d, scales), nil
	}
	return int4BufAOn(line, d, nil, w)
}

// int8BufA is int8Buf with the alias: the int8 codes bound in place when they are in the mapping, the
// per-row f32 scales (a few hundred KB) copied as before.
func int8BufAOn(line string, d *Device, a *weightAlias, w *linalg.WeightMat) (Buffer, Buffer, error) {
	if codes, ok := a.int8CodesOn(line, d, w); ok {
		_, sc, _, _ := w.Int8()
		a.addCopy(int64(4 * len(sc))) // the per-row f32 scales are still built
		return codes, NewBufferFloatsOn(line, d, sc), nil
	}
	if q8, sc, _, ok := w.Int8(); ok {
		a.addCopy(int64(len(q8) + 4*len(sc)))
	}
	return int8BufOn(line, d, w)
}

// concatNibbles is nibbles for a FUSED group: it returns ONE buffer bound over the members' nibble bytes
// when they are a single contiguous run in the mapping in the order the fused kernel wants — which is
// exactly what a v13 metal-target .giw's group block guarantees for q|k|v and gate|up (decoder/serialize.go,
// fusedGroup). Detected, not assumed: a pre-v13 file, a K=V layer's q|k|k (k twice), an int8-requantized
// member or a heap-backed one all fail the check and the caller takes the copy path unchanged. The bytes
// are the same as int4Concat's concatenation (row-major nibbles, member after member), so the kernel
// cannot tell the difference.
func (a *weightAlias) concatNibblesOn(line string, d *Device, wms []*linalg.WeightMat) (Buffer, bool) {
	if a == nil || len(wms) == 0 {
		return Buffer{}, false
	}
	first := make([][]byte, len(wms))
	total := 0
	for i, w := range wms {
		q4, _, group, ok := w.Int4F16()
		if !ok || group != 32 || len(q4) == 0 {
			return Buffer{}, false
		}
		first[i] = q4
		total += len(q4)
	}
	for i := range first {
		if _, ok := a.byteOffset(first[i]); !ok {
			a.copied++
			a.copiedB += int64(total)
			return Buffer{}, false
		}
		if i > 0 {
			prev := first[i-1]
			if uintptr(unsafe.Pointer(&prev[0]))+uintptr(len(prev)) != uintptr(unsafe.Pointer(&first[i][0])) {
				a.nonAdjacent++
				return Buffer{}, false
			}
		}
	}
	run := unsafe.Slice(&first[0][0], total) // one slice over the whole contiguous run
	base, n, off, ok := a.aliasWindow(run, a.page)
	if !ok {
		a.copied++
		a.copiedB += int64(total)
		return Buffer{}, false
	}
	if off%16 != 0 {
		a.declined++
		return Buffer{}, false
	}
	a.groups++
	a.groupBytes += int64(total)
	a.aliased += int64(total)
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// scales16 binds the binary16 group scales of wms (one tensor, or a fused group in member order) in place, when they
// form one contiguous, 16-aligned run in the model's mapping. A .giw gives that to every single int4 tensor, and to a
// fused group written for the Metal target; a group from a file for another target has its members' scales apart, and
// a heap-built weight has none in the mapping. ok=false then, and the caller copies them into a buffer.
func (a *weightAlias) scales16On(line string, d *Device, wms []*linalg.WeightMat) (Buffer, bool) {
	if a == nil || len(wms) == 0 {
		return Buffer{}, false
	}
	parts := make([][]uint16, len(wms))
	total := 0
	for i, w := range wms {
		f := w.Int4ScalesF16()
		if len(f) == 0 {
			return Buffer{}, false
		}
		if i > 0 {
			prev := parts[i-1]
			if uintptr(unsafe.Pointer(&prev[0]))+uintptr(2*len(prev)) != uintptr(unsafe.Pointer(&f[0])) {
				return Buffer{}, false
			}
		}
		parts[i] = f
		total += len(f)
	}
	run := unsafe.Slice((*byte)(unsafe.Pointer(&parts[0][0])), 2*total)
	base, n, off, ok := a.aliasWindow(run, a.page)
	if !ok || off%16 != 0 {
		return Buffer{}, false
	}
	a.scaleBytes += int64(2 * total)
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// int4ConcatA is int4Concat with the fused-group alias: when the members' nibbles are one contiguous run in
// the mapping the nibbles are bound in place and only the f16 scales (concatenated in member order, converted
// exactly as int4Concat converts them) are built; otherwise it is int4Concat unchanged.
func int4ConcatAOn(line string, d *Device, a *weightAlias, wms ...*linalg.WeightMat) (Buffer, Buffer) {
	for _, w := range wms {
		if w.Cols()%32 != 0 { // int4Concat owns the K%32 panic
			return int4ConcatOn(line, d, wms...)
		}
	}
	nib, ok := a.concatNibblesOn(line, d, wms)
	if !ok {
		a.addCopy(int4ConcatBytes(wms))
		return int4ConcatOn(line, d, wms...)
	}
	if sc, ok := a.scales16On(line, d, wms); ok { // a metal-target file: the members' f16 scales are one run too
		return nib, sc
	}
	nScales := 0
	for _, w := range wms {
		_, q4s, _, _ := decoder.Int4F32(w)
		nScales += len(q4s)
	}
	scales := make([]uint16, 0, nScales)
	for _, w := range wms {
		_, q4s, _, _ := decoder.Int4F32(w)
		for _, s := range q4s {
			scales = append(scales, f32ToF16(s))
		}
	}
	a.addCopy(int64(2 * len(scales)))
	a.f16Converted++
	return nib, NewBufferU16sOn(line, d, scales)
}

// summary is the banner line: how much of the weights is served from the file and how much the build still copied into anonymous
// memory, plus, for a file none of whose fused groups could be bound in place, what to do about it. A single tensor's nibbles
// and scales bind from any file; only a -target metal bundle lays a fused group's members out back to back.
func (a *weightAlias) summary() string {
	if a == nil {
		return ""
	}
	q4kPart := ""
	if a.q4kBytes > 0 {
		q4kPart += fmt.Sprintf(" + %.0f MB q4k (%d tensors)", float64(a.q4kBytes)/(1<<20), a.q4kTensors)
	}
	if a.q5kBytes > 0 {
		q4kPart += fmt.Sprintf(" + %.0f MB q5k (%d tensors)", float64(a.q5kBytes)/(1<<20), a.q5kTensors)
	}
	if a.q80Bytes > 0 {
		q4kPart += fmt.Sprintf(" + %.0f MB q8_0 (%d tensors)", float64(a.q80Bytes)/(1<<20), a.q80Tensors)
	}
	if a.nativeDenseBytes > 0 {
		q4kPart += fmt.Sprintf(" + %.0f MB native-dense (%d tensors)", float64(a.nativeDenseBytes)/(1<<20), a.nativeDenseTensors)
	}
	line := fmt.Sprintf("[metal] weights aliased from %s (GOINFER_METAL_ALIAS=0 to copy instead): %.0f MB bound in place, %.0f MB copied (anonymous) — "+
		"%.0f MB int4 nibbles (%d single tensors + %d fused groups = %.0f MB) + %.0f MB int8 codes (%d matrices) + %.0f MB f16 scales%s; "+
		"copied: %d heap-backed, %d unaligned, %d fused groups not adjacent, %d scale sets converted\n",
		filepath.Base(a.sourcePath()), float64(a.aliased+a.int8Bytes+a.scaleBytes+a.q4kBytes+a.q5kBytes+a.q80Bytes+a.nativeDenseBytes)/(1<<20), float64(a.copyB)/(1<<20),
		float64(a.aliased)/(1<<20), a.tensors, a.groups, float64(a.groupBytes)/(1<<20), float64(a.int8Bytes)/(1<<20), a.int8Tensors,
		float64(a.scaleBytes)/(1<<20), q4kPart, a.copied, a.declined, a.nonAdjacent, a.f16Converted)
	if a.groups == 0 && a.nonAdjacent > 0 {
		line += fmt.Sprintf("[metal] note: %s's fused weight groups are not in the layout Metal binds (a file not written with "+
			"-target metal, or an int8 one from before its groups were laid out), so they were copied at load — rebuild it with prequant -target metal to alias them too\n",
			filepath.Base(a.sourcePath()))
	}
	return line
}
