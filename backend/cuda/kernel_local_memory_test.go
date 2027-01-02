//go:build cuda && goinfer_testhooks

package cuda

import (
	"cmp"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	gc "github.com/eitamring/gocudrv/cuda"
	"os"
	"path/filepath"
)

// pipeShim mirrors aikit's `type Pipeline struct{ f *gc.Function }` so a test can reach the driver
// handle. aikit exposes no accessor and the field is unexported in another module; the layout is a
// single pointer, so the cast is well-defined for as long as that holds. If aikit ever adds a field
// this stops compiling rather than reading garbage, because the shim is a distinct type.
type pipeShim struct{ f *gc.Function }

func rawFunc(p Pipeline) *gc.Function { return (*pipeShim)(unsafe.Pointer(&p)).f }

var ptxEntry = regexp.MustCompile(`\.visible\s+\.entry\s+([A-Za-z_][A-Za-z0-9_$]*)`)

var ptxTarget = regexp.MustCompile(`(?m)^\.target\s+sm_(\d+)`)

// ptxTargetAbove reports whether ptx targets a compute capability newer than major.minor. Such a module does not load on the
// device, so none of its kernels can reserve local memory there. A module with no readable target is not above anything.
func ptxTargetAbove(ptx []byte, major, minor int) bool {
	m := ptxTarget.FindSubmatch(ptx)
	if m == nil {
		return false
	}
	sm, err := strconv.Atoi(string(m[1]))
	return err == nil && sm > major*10+minor
}

// ptxModules is every PTX blob goinfer embeds, DERIVED from kernels.go's //go:embed list rather than
// hand-listed, so the census cannot miss a new production module (a hand-written list once missed
// gptoss_act.ptx, the expert-cache path the moe_route precondition exists for). Reading
// testdata/<name>.ptx is byte-for-byte what go:embed embeds. TestPTXModules_coverEveryEmbed holds
// the result to the embed list, as TestKernelFMALint_coversEmbeddedPTX does for the FMA lint.
func ptxModules() []struct {
	name string
	ptx  []byte
} {
	var out []struct {
		name string
		ptx  []byte
	}
	kb, err := os.ReadFile("kernels.go")
	if err != nil {
		return out
	}
	for _, m := range regexp.MustCompile(`//go:embed testdata/([A-Za-z0-9_]+\.ptx)`).FindAllStringSubmatch(string(kb), -1) {
		if b, err := os.ReadFile(filepath.Join("testdata", m[1])); err == nil {
			out = append(out, struct {
				name string
				ptx  []byte
			}{m[1], b})
		}
	}
	return out
}

// TestKernelLocalMemoryCensus reports CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES for every entry point in
// every embedded module, and checks the backing-store multiplier against a measured reservation.
//
// Local memory per thread is a per-kernel compile-time property, so any kernel with per-thread
// arrays carries its own deferred reservation (moe_route's first launch reserves 138,412,032 B,
// TestMoERouteFirstLaunchReservation); this is the loop over all of them. It also settles the
// multiplier: "MOE_MAX_E 256 -> 512 doubled the cost" assumes the backing store is linear in
// per-thread bytes with a constant occupancy factor, an assumption about the driver that is checked
// here against multiProcessorCount x maxThreadsPerMultiProcessor rather than asserted.
func TestKernelLocalMemoryCensus(t *testing.T) {
	dev, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	defer dev.ReleaseObjects()
	raw := dev.Context().Device()
	sms, err := raw.Attribute(gc.DeviceAttributeMultiprocessorCount)
	if err != nil {
		t.Fatalf("MultiprocessorCount: %v", err)
	}
	maxT, err := raw.Attribute(gc.DeviceAttributeMaxThreadsPerMultiprocessor)
	if err != nil {
		t.Fatalf("MaxThreadsPerMultiprocessor: %v", err)
	}
	ccMajor, err := raw.Attribute(gc.DeviceAttributeComputeCapabilityMajor)
	if err != nil {
		t.Fatalf("ComputeCapabilityMajor: %v", err)
	}
	ccMinor, err := raw.Attribute(gc.DeviceAttributeComputeCapabilityMinor)
	if err != nil {
		t.Fatalf("ComputeCapabilityMinor: %v", err)
	}
	t.Logf("device: compute %d.%d, %d SMs x %d max threads/SM = %d resident threads", ccMajor, ccMinor, sms, maxT, sms*maxT)

	type row struct {
		mod, fn   string
		local     int
		predicted int64
	}
	var rows []row
	var total int64
	var examined, tooNew []string
	for _, m := range ptxModules() {
		names := map[string]bool{}
		for _, mm := range ptxEntry.FindAllStringSubmatch(string(m.ptx), -1) {
			names[mm[1]] = true
		}
		if len(names) == 0 {
			t.Errorf("%s: no .visible .entry found — the census cannot be complete if a module "+
				"contributes no entries; either the regexp is wrong or the blob is empty", m.name)
			continue
		}
		mod, e := dev.CompileLibrary(m.ptx)
		if e != nil && ptxTargetAbove(m.ptx, ccMajor, ccMinor) {
			tooNew = append(tooNew, m.name)
			continue
		}
		if e != nil {
			t.Errorf("%s: CompileLibrary: %v", m.name, e)
			continue
		}
		examined = append(examined, m.name)
		sorted := make([]string, 0, len(names))
		for n := range names {
			sorted = append(sorted, n)
		}
		slices.Sort(sorted)
		for _, n := range sorted {
			p, e := dev.NewComputePipeline(mod, n)
			if e != nil {
				t.Errorf("%s/%s: NewComputePipeline: %v", m.name, n, e)
				continue
			}
			local, e := rawFunc(p).Attribute(gc.FuncAttrLocalSizeBytes)
			if e != nil {
				t.Errorf("%s/%s: LOCAL_SIZE_BYTES: %v", m.name, n, e)
				continue
			}
			pred := int64(local) * int64(sms) * int64(maxT)
			rows = append(rows, row{m.name, n, local, pred})
			total += pred
		}
	}

	slices.SortFunc(rows, func(a, b row) int { return cmp.Compare(b.local, a.local) })
	t.Logf("%-22s %-28s %10s %16s", "module", "kernel", "local/thr", "SMs*maxT*local")
	nonZero := 0
	for _, r := range rows {
		if r.local == 0 {
			continue
		}
		nonZero++
		t.Logf("%-22s %-28s %10d %16d  (%.1f MiB)", r.mod, r.fn, r.local, r.predicted,
			float64(r.predicted)/(1<<20))
	}
	t.Logf("%d entry points across %d modules; %d declare per-thread local memory",
		len(rows), len(examined), nonZero)
	// DENOMINATOR, stated every run. ptxModules() is DERIVED from kernels.go's own //go:embed list
	// (see its doc comment), not hand-maintained, so it cannot silently drop a new production module
	// the way a hand-picked list could. Naming the modules examined still makes the set visible in the
	// log, not just the count.
	t.Logf("EXAMINED: %d of %d module(s) in kernels.go's //go:embed list — %s",
		len(examined), len(ptxModules()), strings.Join(examined, " "))
	if len(tooNew) != 0 {
		t.Logf("NOT EXAMINED: %d module(s) that target a newer compute capability than this device's %d.%d and do not load on it — %s",
			len(tooNew), ccMajor, ccMinor, strings.Join(tooNew, " "))
	}
	// Only the production embeds count: .ptx blobs embedded across cuda/*.go that no non-test file
	// uses are variant-comparison blobs with no production path. If kernels.go's embed list ever needs
	// independent confirmation, re-run the count (`grep -n go:embed cuda/*.go`, then which vars
	// non-test files use); the derivation above means it can no longer drift silently, only the source
	// file can move.
	t.Logf("SUM of per-kernel backing stores at full occupancy: %d B (%.1f MiB) — an UPPER BOUND on "+
		"the deferred cost, not a prediction: the driver may share or reuse a backing store across "+
		"kernels, and nothing here shows that it allocates them all simultaneously",
		total, float64(total)/(1<<20))

	// ---- PINNED: the per-kernel local footprint of the shipped PTX ----
	//
	// A gate that asserts only "a reservation exists" lets a future MOE_MAX_E change double a hidden
	// cost while still passing, so the BYTE FIGURES are pinned.
	//
	// This is the enumerated form, not a sample: every entry point with non-zero local memory is
	// listed, so a regeneration that gives any kernel per-thread scratch trips the gate even if
	// moe_route is untouched. LOCAL_SIZE_BYTES is read from the compiled shipped artifact, so it
	// tracks the PTX rather than the source constant — MOE_MAX_E cannot change without moving it.
	pinned := map[string]int{
		"moe_route": 4416, // two float[MOE_MAX_E] at MOE_MAX_E=512, plus the group scratch
		// moe_rows.ptx: moe_route for a pass's rows in one launch, with moe_route's scratch a thread. It equals the maximum, so
		// the pool the forced moe_route pays covers it (kernels.TestMoERouteRowsSharesMoERoutePool measures that).
		"moe_route_rows":  4416,
		"rope_kv":         32,
		"rope_kv_batched": 32,
		// The ragged step's twin of rope_kv_batched (prefill_batched.cu): the same 28 B cosf/sinf slow-path scratch, so the same
		// 1.2 MiB at full occupancy, and no larger than the largest kernel already pinned.
		"rope_kv_ragged": 32,
		// The next two come from modules the census reads only because ptxModules() is derived from
		// kernels.go's embeds.
		"route_gptoss":          4608, // gptoss_act.ptx; larger than moe_route, so backend.go forces it too
		"rope_kv_mrope_batched": 32,   // rope_mrope_prefill.ptx
		// rope_pairwise.ptx: the GPT-J pairwise twins; the same 28 B cosf/sinf slow-path scratch
		// (argument reduction) as their NeoX counterparts above.
		"rope_kv_pw":               32,
		"rope_kv_batched_pw":       32,
		"rope_kv_mrope_batched_pw": 32,
		"mla_q_rope":               32, // mla.ptx (FeatMLA)
		"mla_latent_store":         32, // mla.ptx (FeatMLA)
		"mamba_conv":               32, // mamba.ptx (Mamba-2 conv); the same 1.2 MiB at full occupancy as the 32 B rope kernels above
		"ink2_conv_win_update":     32, // inkling2.ptx: a float[8] shift buffer
		// deltanet.ptx, the batched Gated-DeltaNet prefill: the
		// scan holds its 128-float state row in registers across the rows and spills 24 floats of it at 255
		// registers (launch_bounds(128, 1) gives the same 96 B). That is 3.8 MiB at full occupancy, accepted
		// for the speed over the no-spill generic scan.
		"delta_rule_rows_128": 96,
		// Its verify twin runs the same row body over
		// the folded rows and its own, and spills the same 96 B: the backing store, sized by the largest kernel launched, does
		// not grow.
		"delta_rule_rows_128_spec": 96,
	}
	got := map[string]int{}
	for _, r := range rows {
		if r.local != 0 {
			got[r.fn] = r.local
		}
	}
	for fn, want := range pinned {
		if g, ok := got[fn]; !ok {
			t.Errorf("PINNED: %s no longer declares local memory (was %d B/thread) — its deferred "+
				"first-launch reservation has changed and the recorded figures are stale", fn, want)
		} else if g != want {
			t.Errorf("PINNED: %s local memory %d B/thread, pinned at %d. A change here moves a "+
				"deferred first-launch reservation that the expert-cache sizing does not account "+
				"for; re-measure the demand threshold before updating this number", fn, g, want)
		}
	}
	for fn, g := range got {
		if _, ok := pinned[fn]; !ok {
			t.Errorf("PINNED: %s declares %d B/thread of local memory and is not in the pinned set — "+
				"a NEW deferred reservation exists that nothing has measured", fn, g)
		}
	}

	// ---- the moe_route-forcing precondition ----
	//
	// BuildResident forces moe_route BY NAME before sizing the expert cache, which is only sound
	// because the local-memory backing store is shared and sized by the LARGEST kernel (launching the
	// whole census gives a threshold and residual identical to moe_route alone, to the byte). Forcing
	// the maximum forces the pool for everything.
	//
	// That moe_route IS the maximum is checked here rather than assumed. Without this, a new kernel
	// with deeper per-thread scratch would make the warm-up force the wrong pool, allocSlots would
	// again size against memory about to be taken, and nothing would say so — naming one member of a
	// set is the sibling-drift shape, and this is what keeps the naming honest.
	//
	// route_gptoss is the one exception, and it declares more. It is bound only on gpt-oss,
	// and backend.go forces it in the same warm-up wherever it is bound; that launch is checked below.
	// Every other kernel runs where moe_route alone is forced, so none of the rest may declare more
	// than moe_route. One that declares exactly its bytes is covered by the same pool.
	maxFn, maxLocal := "", -1
	for _, r := range rows {
		if r.fn != "route_gptoss" && r.local > maxLocal {
			maxFn, maxLocal = r.fn, r.local
		}
	}
	if maxLocal > pinned["moe_route"] {
		t.Errorf("%s declares %d B/thread, more than moe_route's %d — cuda/backend.go forces "+
			"moe_route before allocSlots to pay the deferred local-memory reservation, and that is "+
			"sound only while moe_route is the maximum. Force %s there instead, or force both, and "+
			"re-measure the demand threshold", maxFn, maxLocal, pinned["moe_route"], maxFn)
	}
	if be, err := os.ReadFile("backend.go"); err != nil {
		t.Fatalf("read backend.go: %v", err)
	} else if !strings.Contains(string(be), "r.stream.Launch(r.gptOssRoute, onecfg(1, 0),") {
		t.Errorf("backend.go no longer forces route_gptoss before allocSlots, and it declares %d B/thread "+
			"against moe_route's %d: on gpt-oss the larger local-memory pool would grow after the "+
			"expert cache was sized (G-13(b))", got["route_gptoss"], pinned["moe_route"])
	}

	// ---- the multiplier, checked rather than assumed ----
	//
	// moe_route's reservation was measured at 138,412,032 B (TestMoERouteFirstLaunchReservation). If the
	// naive form local x SMs x maxThreadsPerSM reproduces it, the "256 -> 512 doubles it" derivation is
	// sound. If it does not, the multiplier carries something else and the derivation was doing more
	// work than it looked.
	const measuredMoERoute = 138412032
	for _, r := range rows {
		if r.fn != "moe_route" {
			continue
		}
		t.Logf("moe_route: local %d B/thread, naive form predicts %d B, MEASURED %d B (ratio %.4f)",
			r.local, r.predicted, int64(measuredMoERoute), float64(measuredMoERoute)/float64(r.predicted))
		if r.predicted != measuredMoERoute {
			t.Logf("  => the naive multiplier does NOT reproduce the measurement. The occupancy "+
				"factor is not SMs x maxThreadsPerSM (%d x %d); proportionality in local-bytes is "+
				"therefore UNVERIFIED, and any 'halving MOE_MAX_E halves the cost' claim must be "+
				"measured by building at 256 rather than derived from this form.", sms, maxT)
		} else {
			t.Logf("  => the naive multiplier reproduces the measurement exactly, so the backing " +
				"store is linear in per-thread bytes at fixed occupancy and the halving derivation " +
				"is sound.")
		}
	}
}
