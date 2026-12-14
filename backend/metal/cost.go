//go:build darwin

package metal

import (
	"fmt"
	"reflect"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/townsendmerino/goinfer/internal/cost"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// costPlantForTest plants the cost counters' Metal defects: 1 commits and waits on one more, empty command buffer in the token; 2 keeps
// the executor from re-encoding a buffer it encoded ahead with no counter attached (execLoop), so the token commits it
// unattributed.
var costPlantForTest int

// The resident's cost counters (internal/cost). gpudev's Device counts, always, the dispatches in each command buffer
// committed, the buffers and the host's waits on them (Activity). For one counted span the resident attaches a dispatch
// hook, and each dispatch in a buffer the span commits is attributed to its pipeline, named by the resident field that
// holds it, when the buffer was encoded while a hook was set. The executor re-encodes a buffer it encoded ahead before the
// counter was attached, so the first counted token is attributed in full; a buffer any other path commits that was encoded
// with no counter attached is counted and not attributed: dispatch_other. Nothing names the operation a dispatch belongs to,
// so a Metal operation is a pipeline. A dispatch's bytes and time are not counted: it is asynchronous.

// costNames caches pipelineNames per resident.
var costNames sync.Map // *resident -> map[Pipeline]string

// dispatchUnmeasured is what a dispatch's counts leave out.
var dispatchUnmeasured = []string{cost.FieldBytesRead, cost.FieldBytesWritten, cost.FieldTime}

// costToken runs one token's work with c counting into phase p, and adds the token's device-level counts.
func (r *resident) costToken(c *cost.Counter, p cost.Phase, token func() error) error {
	return r.CostSpan(c, p, func() (int, error) { return 1, token() })
}

// CostSpan is decoder.ResidentRuntimeSubsystem: work runs with c counting into phase p, then the span's device-level
// counts (syncs, submits, ledger allocations, any unattributed dispatches), its wall time, and the tokens work reports
// are added; a span that covered no token and touched the device not at all adds nothing.
func (r *resident) CostSpan(c *cost.Counter, p cost.Phase, work func() (int, error)) error {
	names := r.pipelineNames()
	var attributed atomic.Int64
	r.d.SetDispatchHook(func(pl Pipeline) {
		attributed.Add(1)
		name, ok := names[pl]
		if !ok {
			name = "pipeline"
		}
		c.Add(p, name, cost.Counts{Calls: 1, Launches: 1, Unmeasured: dispatchUnmeasured})
	})
	defer r.d.SetDispatchHook(nil)
	led, _ := r.d.Leaser().(*deviceLedger)
	var u0 mem.Usage
	if led != nil {
		u0 = led.Usage()
	}
	d0, s0, w0 := r.d.Activity()
	t0 := time.Now()
	tokens, err := work()
	if costPlantForTest == 1 {
		r.q.Begin().End()
	}
	wall := time.Since(t0)
	d1, s1, w1 := r.d.Activity()
	var u1 mem.Usage
	if led != nil {
		u1 = led.Usage()
	}
	if tokens == 0 && d1 == d0 && s1 == s0 && w1 == w0 && (led == nil || u1.Reserved == u0.Reserved) {
		return err // nothing ran on the device and no token was covered: the phase stays absent, as on the CPU
	}
	c.Tokens(p, tokens)
	c.Wall(p, int64(wall))
	c.Add(p, "sync", cost.Counts{Syncs: w1 - w0, Unmeasured: dispatchUnmeasured})
	c.Add(p, "submit", cost.Counts{Submits: s1 - s0, Unmeasured: dispatchUnmeasured})
	if led != nil {
		c.Add(p, "alloc", cost.Counts{Allocs: int64(u1.Reserved - u0.Reserved), AllocBytes: u1.ReservedRequested - u0.ReservedRequested,
			Unmeasured: dispatchUnmeasured})
	} else {
		c.Add(p, "alloc", cost.Counts{Unmeasured: append([]string{cost.FieldAllocs, cost.FieldAllocBytes}, dispatchUnmeasured...)})
	}
	if other := (d1 - d0) - attributed.Load(); other != 0 {
		c.Add(p, "dispatch_other", cost.Counts{Calls: other, Launches: other, Unmeasured: dispatchUnmeasured})
	}
	return err
}

// pipelineNames maps each pipeline the resident holds in a field, or in an array field, to that field's name (the first such
// field, in declaration order). An embedded struct's fields are read in its place under their promoted names, so a field
// grouped into a subsystem struct keeps its name. It reads the fields by reflection, so it runs once per resident, and only
// when a counter is attached.
func (r *resident) pipelineNames() map[Pipeline]string {
	if names, ok := costNames.Load(r); ok {
		return names.(map[Pipeline]string)
	}
	names := map[Pipeline]string{}
	pt := reflect.TypeFor[Pipeline]()
	read := func(f reflect.Value) Pipeline {
		return *(*Pipeline)(unsafe.Pointer(f.UnsafeAddr()))
	}
	add := func(pl Pipeline, name string) {
		if _, seen := names[pl]; !seen && pl != (Pipeline{}) {
			names[pl] = name
		}
	}
	var walk func(v reflect.Value)
	walk = func(v reflect.Value) {
		for i := range v.NumField() {
			f, name := v.Field(i), v.Type().Field(i).Name
			switch {
			case f.Type() == pt:
				add(read(f), name)
			case f.Kind() == reflect.Array && f.Type().Elem() == pt:
				for j := range f.Len() {
					add(read(f.Index(j)), fmt.Sprintf("%s[%d]", name, j))
				}
			case f.Kind() == reflect.Struct && v.Type().Field(i).Anonymous:
				walk(f)
			}
		}
	}
	walk(reflect.ValueOf(r).Elem())
	costNames.Store(r, names)
	return names
}
