//go:build goinfer_testhooks

package decoder

import (
	"cmp"
	"reflect"
	"slices"
	"strings"
	"unsafe"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// CPUHoldsForTest leases on l what the CPU backend holds for this model and cache c: it has no allocator to account, so a row reads the
// loaded weights and the cache by walking them (holdsWalker). An expert's weights lease on the experts line, the cache's K/V on kv, its recurrent
// state on state, the rest of the weights on dense, and scratch on scratch. A cache field on no list leases one byte on a line named for it,
// whatever it holds, which is an unknown line and red. The returned function releases every lease.
func (m *Model) CPUHoldsForTest(l *mem.Ledger, c *KVCache) (release func()) {
	h := &holdsWalker{l: l}
	w := reflect.ValueOf(m.w).Elem()
	weights := func(path string) mem.LineID {
		for f := range strings.SplitSeq(path, ".") {
			if f == "Experts" || f == "ExpertsGateUp" || f == "ExpertsDown" {
				return mem.LineExperts
			}
		}
		return mem.LineDense
	}
	for i := range w.NumField() {
		switch f := w.Type().Field(i); f.Name {
		case "Cfg", "Arch", "Schema", "Backing", "ST", "BakedQuant", "GGUFPath", "Prof": // a load's config, label, path and timings, package-level tables, and what the file maps
		default:
			h.root(weights, f.Name, w.Field(i))
		}
	}
	cv := reflect.ValueOf(&c.c).Elem()
	for _, f := range reflect.VisibleFields(cv.Type()) {
		name := f.Name
		if f.Anonymous || cpuCacheIgnored[name] {
			continue
		}
		ln, ok := cpuCacheLines[name]
		if !ok { // whatever it holds on this path: a new field is red until a list names it
			h.unread("cache field " + name)
			continue
		}
		h.root(func(path string) mem.LineID {
			if (strings.Contains(path, ".HQ") || strings.Contains(path, ".hq")) || strings.Contains(path, ".dn.") || strings.HasSuffix(path, ".dn") ||
				path == "Mamba.conv" || path == "Mamba.y" ||
				strings.HasSuffix(path, ".tq") || strings.HasSuffix(path, ".tsc") || strings.HasSuffix(path, ".th") {
				return mem.LineScratch // rewritten every step
			}
			if ov, ok := cpuCachePathLines[path]; ok {
				return ov
			}
			return ln
		}, name, cv.FieldByIndex(f.Index))
	}
	return h.finish()
}

// holdsWalker is what CPUHoldsForTest reads a value with, as address ranges.
type holdsWalker struct {
	l      *mem.Ledger
	spans  []holdSpan
	leases []*mem.Lease
	seen   map[holdVisit]bool // per line, so a thing two lines name is seen by both and read as an overlap
	boxed  int                // above 0 inside a value an interface holds, which has no address to read
}

type holdSpan struct {
	lo, hi uintptr
	line   mem.LineID
}

type holdVisit struct {
	addr uintptr
	typ  reflect.Type
	line mem.LineID
}

func (h *holdsWalker) unread(what string) {
	h.leases = append(h.leases, h.l.Reserve(mem.HostAnon, mem.LineID("unread "+what), 1, 1))
}

// root walks one top-level field, whose lines line names by path.
func (h *holdsWalker) root(line func(path string) mem.LineID, path string, v reflect.Value) {
	if h.seen == nil {
		h.seen = map[holdVisit]bool{}
	}
	h.walk(line, path, v)
}

// walk records what v holds. A scalar, an inline array, a slice's backing array, a map's entries and a string's bytes lease on the line of the field
// they came from, down through pointers, interfaces and slices' spare capacity. A word that only names other memory (a slice, pointer, map, string or
// interface header) leases on scratch, since no plan prices it. A func, chan or unsafe pointer the walk cannot read leases one byte on a line named
// for it, which is an unknown line and red.
//
// What it cannot see: padding between fields; a map's buckets and spare slots, and a map entry's header words, which lease with the entry on its line;
// the array before the first address a slice names, so a view into a longer array counts only its tail; the allocator's size classes; what a func
// closes over; and anything reached only through a field CPUHoldsForTest skips. A box two interfaces share has no address to compare, so it counts twice.
// Inside an interface's box, a map counts its entries twice, by size and again as each key and value leases, and a box nested in another reads the
// same way, so the same holds of any map under it.
func (h *holdsWalker) walk(line func(string) mem.LineID, path string, v reflect.Value) {
	inline := func(ln mem.LineID) { // v's own bytes. A map's values have no address and their entry is leased with the map; an interface's box has none and is leased here
		switch {
		case ln == "":
		case v.CanAddr():
			lo := v.UnsafeAddr()
			h.spans = append(h.spans, holdSpan{lo, lo + v.Type().Size(), ln})
		case h.boxed > 0:
			n := int64(v.Type().Size())
			h.leases = append(h.leases, h.l.Reserve(mem.HostAnon, ln, n, n))
		}
	}
	switch v.Kind() {
	case reflect.Bool, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64, reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32,
		reflect.Uint64, reflect.Uintptr, reflect.Float32, reflect.Float64, reflect.Complex64, reflect.Complex128:
		inline(line(path))
	case reflect.Pointer:
		inline(mem.LineScratch)
		if key := (holdVisit{v.Pointer(), v.Type(), line(path)}); !v.IsNil() && !h.seen[key] {
			h.seen[key] = true
			h.walk(line, path, v.Elem())
		}
	case reflect.Interface:
		inline(mem.LineScratch)
		if v.IsNil() {
			return
		}
		switch e := v.Elem(); e.Kind() {
		case reflect.Pointer, reflect.Map, reflect.Chan, reflect.Func, reflect.UnsafePointer: // pointer-shaped: the interface's own word holds it
			h.walk(line, path, e)
		default:
			h.boxed++
			h.walk(line, path, e)
			h.boxed--
		}
	case reflect.Map:
		inline(mem.LineScratch)
		if ln := line(path); v.Len() > 0 && ln != "" {
			n := int64(v.Len()) * int64(v.Type().Key().Size()+v.Type().Elem().Size())
			h.leases = append(h.leases, h.l.Reserve(mem.HostAnon, ln, n, n))
		}
		for it := v.MapRange(); it.Next(); {
			h.walk(line, path, it.Key())
			h.walk(line, path, it.Value())
		}
	case reflect.Array:
		if holdsNoWords(v.Type().Elem()) {
			inline(line(path))
			return
		}
		for i := range v.Len() {
			h.walk(line, path, v.Index(i))
		}
	case reflect.String:
		inline(mem.LineScratch)
		if ln := line(path); v.Len() > 0 && ln != "" {
			lo := uintptr(unsafe.Pointer(unsafe.StringData(v.String())))
			h.spans = append(h.spans, holdSpan{lo, lo + uintptr(v.Len()), ln})
		}
	case reflect.Slice:
		inline(mem.LineScratch)
		if v.IsNil() || v.Cap() == 0 {
			return
		}
		if holdsNoWords(v.Type().Elem()) {
			if ln := line(path); ln != "" {
				lo := v.Pointer()
				h.spans = append(h.spans, holdSpan{lo, lo + uintptr(v.Cap())*v.Type().Elem().Size(), ln})
			}
			return
		}
		all := v.Slice(0, v.Cap()) // spare capacity is held too
		for i := range all.Len() {
			h.walk(line, path, all.Index(i))
		}
	case reflect.Struct:
		t := v.Type()
		for i := range v.NumField() {
			h.walk(line, path+"."+t.Field(i).Name, v.Field(i))
		}
	case reflect.Func, reflect.Chan, reflect.UnsafePointer:
		inline(mem.LineScratch)
		if !v.IsNil() {
			h.unread(path)
		}
	}
}

// holdsNoWords reports whether a value of t is all scalars, so its whole size is one field's bytes.
func holdsNoWords(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Bool, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64, reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32,
		reflect.Uint64, reflect.Uintptr, reflect.Float32, reflect.Float64, reflect.Complex64, reflect.Complex128:
		return true
	case reflect.Array:
		return holdsNoWords(t.Elem())
	}
	return false
}

// finish merges the ranges into leases. Overlapping ranges count once: scratch yields to any other line, and two other lines read as an unknown
// line, red, rather than one line's bytes read as the other's. It returns the function that releases them.
func (h *holdsWalker) finish() (release func()) {
	spans := h.spans
	slices.SortFunc(spans, func(a, b holdSpan) int { return cmp.Compare(a.lo, b.lo) })
	for i := 0; i < len(spans); {
		s := spans[i]
		for i++; i < len(spans) && spans[i].lo < s.hi; i++ {
			s.hi = max(s.hi, spans[i].hi)
			switch next := spans[i].line; {
			case next == s.line || next == mem.LineScratch:
			case s.line == mem.LineScratch:
				s.line = next
			default:
				s.line = mem.LineID("overlap of " + string(s.line) + " and " + string(next))
			}
		}
		n := int64(s.hi - s.lo)
		h.leases = append(h.leases, h.l.Reserve(mem.HostAnon, s.line, n, n))
	}
	return func() {
		for _, ls := range h.leases {
			ls.Release()
		}
	}
}

// CPUScratchBudgetForTest is the per-stream scratch the CPU's fit allows: the figure a row holds the scratch line to.
const CPUScratchBudgetForTest = cpuengine.PrefillAttnScratchBudget

// cpuCacheLines is the plan line of each KVCache field that holds bytes or bookkeeping.
var cpuCacheLines = map[string]mem.LineID{"KeysBuf": mem.LineKV, "ValsBuf": mem.LineKV, "KeysQ": mem.LineKV, "ValsQ": mem.LineKV, "KeyScale": mem.LineKV, "ValScale": mem.LineKV,
	"KeysH": mem.LineKV, "ValsH": mem.LineKV, "Rings": mem.LineKV, "MLALatent": mem.LineKV,
	"Delta": mem.LineState, "Conv": mem.LineState, "Mamba": mem.LineState, "KDA": mem.LineState, "Ink": mem.LineState,
	"Scr": mem.LineScratch, "Qwen4": mem.LineScratch, "ImgBlocks": mem.LineScratch, "MRopePos": mem.LineScratch, "Deepstack": mem.LineScratch, "Stride": mem.LineScratch, "CaptureLayers": mem.LineScratch,
	"Captured": mem.LineScratch, "LayerInputs": mem.LineScratch, "SubAttn": mem.LineScratch, "SubMLP": mem.LineScratch, "SubMLPPre": mem.LineScratch, "SubCtx": mem.LineScratch, "SubPLE": mem.LineScratch, "TreeRowPos": mem.LineScratch,
	"TreeMask": mem.LineScratch, "NumLayers": mem.LineScratch, "PlanRows": mem.LineScratch, "RowCeiling": mem.LineScratch, "RegrownBytes": mem.LineScratch, "KVDim": mem.LineScratch,
	"Window": mem.LineScratch, "MRopeDelta": mem.LineScratch, "PosN": mem.LineScratch, "LocalAny": mem.LineScratch, "Quant": mem.LineScratch, "HeadDim": mem.LineScratch,
	"ManualPos": mem.LineScratch, "RecurrentResets": mem.LineScratch, "LatentDim": mem.LineScratch, "SubCapture": mem.LineScratch, "Interp": mem.LineScratch,
	"RowPad": mem.LineScratch, "F16InPlaceReads": mem.LineScratch}

// cpuCachePathLines overrides a nested field's plan line: ring scalar bookkeeping leases on scratch, and Qwen4's four fixed per-slot state slices lease on state.
var cpuCachePathLines = map[string]mem.LineID{"Rings.W": mem.LineScratch, "Rings.Stride": mem.LineScratch, "Rings.Count": mem.LineScratch, "Rings.Quant": mem.LineScratch, "Rings.HeadDim": mem.LineScratch, "Rings.rewind.floor": mem.LineScratch, "Rings.rewind.n": mem.LineScratch,
	"Qwen4.Layers.convBuf": mem.LineState, "Qwen4.Layers.ssm": mem.LineState, "Qwen4.Layers.idxTail": mem.LineState, "Qwen4.Layers.pleConvBuf": mem.LineState}

// cpuCacheIgnored is what KVCache points at and does not own: a request's counter, the adapter the model holds, a predicate, and the model's test seams.
var cpuCacheIgnored = map[string]bool{"Cost": true, "CostPhase": true, "LoRALayers": true, "SkipAppend": true, "Knobs": true, "Seams": true}

// PricedDenseVectorBytesForTest is what the plan's dense figure now holds of what a backend's gap table once bounded as vectors, so a table can
// bound only what is left.
func (m *Model) PricedDenseVectorBytesForTest(backend string) int64 {
	if m == nil {
		return 0
	}
	n := memprice.DenseVectorBytes(m.w)
	if backend == "cuda" || backend == "webgpu" {
		n += memprice.ExpertBiasBytes(m.w)
	}
	if backend == "cuda" {
		n += memprice.CUDADerivedTableBytes(m.w, m.Program())
	}
	return n
}
