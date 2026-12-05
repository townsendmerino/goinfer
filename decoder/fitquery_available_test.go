package decoder

import (
	"encoding/json"
	"strings"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// TestFitQueryAvailable_isFitQueryAtThatReading (MM6 gate G-MM6-1): FitQueryAvailable with a reading answers as FitQuery
// does when the probe reads the same, for a safetensors directory and a .gguf, at readings that fit, cap and refuse.
func TestFitQueryAvailable_isFitQueryAtThatReading(t *testing.T) {
	fake := &probe.Fake{PhysicalBytes: 64 << 30}
	useProbe(t, fake)
	for _, path := range []string{longContextFixture(t, 1<<17), "testdata/gptoss_tiny.gguf"} {
		for _, avail := range []int64{0, 1, 64 << 20, 1 << 30, 64 << 30} {
			fake.Set(func(f *probe.Fake) { f.AvailableBytes = avail })
			resetAvailProbeCache()
			want, err1 := FitQuery(path, Options{Quant: "int4"})
			got, err2 := FitQueryAvailable(path, Options{Quant: "int4"}, avail)
			w, _ := json.Marshal(want)
			g, _ := json.Marshal(got)
			if (err1 == nil) != (err2 == nil) || string(w) != string(g) {
				t.Errorf("%s at %d: FitQueryAvailable %s (%v), FitQuery %s (%v)", path, avail, g, err2, w, err1)
			}
		}
	}
}

// TestFitQueryAvailable_unpricedReasonIsTheRecordedReading: a recorded reading of 0 is the reason an answer is unpriced, whatever this
// machine's own probe reads, and a recorded reading above 0 on a machine with no probe does not name memory: a .giw with no maximum
// context and nothing pinned, the guard on, is unpriced for that reason and reports the reading. The guard's decision on the same
// readings stays "proceed, unpriced".
func TestFitQueryAvailable_unpricedReasonIsTheRecordedReading(t *testing.T) {
	const gguf = "testdata/gptoss_tiny.gguf"
	fake := &probe.Fake{PhysicalBytes: 64 << 30, AvailableBytes: 64 << 30}
	useProbe(t, fake)
	resetAvailProbeCache()
	opts := Options{Quant: "int4"}
	f := fitCheckForAt(gguf, "int4", quantInt4, opts, func() int64 { return 0 })
	if pin, d := f.decide(); f.known() || pin != 0 || d != nil {
		t.Fatalf("the guard at an unknown reading: known %v, pin %d, decline %v; want unpriced, no pin, no refusal", f.known(), pin, d)
	}
	a, err := FitQueryAvailable(gguf, opts, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !a.Fits || a.CtxCapped || !strings.Contains(a.Unpriced, "available memory") {
		t.Errorf("recorded reading 0: Fits %v, CtxCapped %v, Unpriced %q; want a fit, no cap, and the unknown memory named", a.Fits, a.CtxCapped, a.Unpriced)
	}

	fake.Set(func(f *probe.Fake) { f.AvailableBytes = 0 })
	resetAvailProbeCache()
	giwPath := writeTinyGIWWith(t, func(w *darch.Weights) { w.Cfg.MaxPositions = 0 })
	cfg, _, err := readGIWConfig(giwPath)
	if err != nil {
		t.Fatal(err)
	}
	const recorded = int64(64 << 30)
	if cfg.MaxPositions != 0 {
		t.Fatalf("VOID: the .giw declares a maximum context of %d; want none", cfg.MaxPositions)
	}
	if d := decideGIWFitAt(cfg, Options{}, func() int64 { return recorded }); d.known || d.pinCtx != 0 || d.err != nil {
		t.Fatalf("the guard on a .giw with no maximum context: known %v, pin %d, err %v; want unpriced, no pin, no refusal", d.known, d.pinCtx, d.err)
	}
	a, err = FitQueryAvailable(giwPath, Options{}, recorded)
	if err != nil {
		t.Fatal(err)
	}
	if !a.Fits || a.CtxCapped || a.AvailBytes != recorded || !strings.Contains(a.Unpriced, "no maximum context") {
		t.Errorf("recorded %d for a .giw with no maximum context on a machine with no probe: Fits %v, CtxCapped %v, AvailBytes %d, Unpriced %q; want a fit, no cap, the reading, and the missing context named",
			recorded, a.Fits, a.CtxCapped, a.AvailBytes, a.Unpriced)
	}
}

// TestFitQueryAvailable_cappedNeedIsTheGuards: when the guard caps an unpinned context, the answer's NeedBytes and KVBytes are the
// guard's own at that context, the prefix-snapshot store a Metal resident holds included. The reading is the lowest the guard admits,
// searched rather than written in, where it caps the context; the answer reports that decision.
func TestFitQueryAvailable_cappedNeedIsTheGuards(t *testing.T) {
	withFakeMetalCompiled(t)
	const gguf = "testdata/gptoss_tiny.gguf"
	opts := Options{Quant: "int4", Backend: "metal", KVHostBytes: 64 << 20}
	avail := lowestAdmitting(t, 1, 64<<30, admittedAt(gguf, opts, false))
	f := fitCheckForAt(gguf, "int4", quantInt4, opts, func() int64 { return avail })
	if f.snapshotBytes == 0 || f.deviceKV {
		t.Fatalf("VOID: want a Metal resident with a snapshot store: snapshot %d, deviceKV %v", f.snapshotBytes, f.deviceKV)
	}
	pin, d := f.decide()
	if pin <= 0 || d != nil {
		t.Fatalf("the guard at %d available, the lowest it admits: pin %d, decline %v; want a context cap", avail, pin, d)
	}
	a, err := FitQueryAvailable(gguf, opts, avail)
	if err != nil {
		t.Fatal(err)
	}
	if !a.Fits || !a.CtxCapped || a.Ctx != pin {
		t.Fatalf("answer Fits %v, CtxCapped %v, Ctx %d; want the guard's cap to %d", a.Fits, a.CtxCapped, a.Ctx, pin)
	}
	at := *f
	at.effCtx, at.kvBytes = pin, f.kvAt(pin)
	if a.NeedBytes != at.need() || a.KVBytes != at.kvBytes {
		t.Errorf("capped to %d: NeedBytes %d, KVBytes %d; the guard prices need %d, KV %d (snapshot store %d)",
			pin, a.NeedBytes, a.KVBytes, at.need(), at.kvBytes, f.snapshotBytes)
	}
	if a.NeedBytes > a.BudgetBytes {
		t.Errorf("a load the guard admits reports NeedBytes %d over BudgetBytes %d", a.NeedBytes, a.BudgetBytes)
	}
}

// TestFitQueryAvailable_giwKVBytesIsTheKV: a .giw answer's KVBytes is the KV the guard priced, not the need less the other terms: 0 for
// a CUDA resident (its KV is VRAM) and the KV alone beside a snapshot store on the CPU. The guard's decision is unchanged: admitted, no cap.
func TestFitQueryAvailable_giwKVBytesIsTheKV(t *testing.T) {
	withFakeCUDACompiled(t)
	path := writeTinyGIW(t)
	const snap, avail = int64(512 << 20), int64(64 << 30)
	cfg, _, err := readGIWConfig(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		backend string
		devKV   bool
	}{{"cuda", true}, {"cpu", false}} {
		opts := Options{Backend: c.backend, KVHostBytes: snap}
		d := decideGIWFitAt(cfg, opts, func() int64 { return avail })
		if !d.known || d.err != nil || d.pinCtx != 0 {
			t.Fatalf("%s: the guard: known %v, err %v, pin %d; want admitted with no cap", c.backend, d.known, d.err, d.pinCtx)
		}
		a, err := FitQueryAvailable(path, opts, avail)
		if err != nil {
			t.Fatal(err)
		}
		if !a.Fits || a.CtxCapped || a.NeedBytes != d.need {
			t.Errorf("%s: answer Fits %v, CtxCapped %v, NeedBytes %d; the guard admits with need %d", c.backend, a.Fits, a.CtxCapped, a.NeedBytes, d.need)
		}
		p, _ := kvPricingFor(cfg, opts)
		want := p.bytes(cfg, d.ctx)
		if c.devKV {
			want = 0
		}
		if a.KVBytes != want {
			t.Errorf("%s: KVBytes %d, want the KV the guard priced, %d (need %d, snapshot store %d)", c.backend, a.KVBytes, want, a.NeedBytes, snap)
		}
	}
}
