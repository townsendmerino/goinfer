package decoder

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/paging"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

func moeTinyGGUF(t *testing.T) string {
	t.Helper()
	mem1NeedsSidecarPlatform(t)
	src := filepath.Join(t.TempDir(), "moe.gguf")
	if err := testassets.WriteMoETinyGGUF(src); err != nil {
		t.Fatal(err)
	}
	return src
}

// The working-set rate read from a .gguf's header before its sidecar is written is never under the rate the load computes
// on the sidecar it then maps, at every paging quant and at a budget under, inside and over the experts: a refusal made
// before the write is one the load would make. And the header's bounds stand on the side that keeps it so.
func TestPreflightSidecar_moeRateBoundsTheLoads(t *testing.T) {
	src := moeTinyGGUF(t)
	sidecarDefaultOn(t)
	for _, q := range []string{"int4", "int4mix", "int8", "int8int8"} {
		m, err := Load(src, Options{Backend: "cpu", Quant: q})
		if err != nil {
			t.Fatalf("%s: %v", q, err)
		}
		total, maxExpert, n := paging.MappedExpertBytes(m.w, m.mmap)
		if total <= 0 {
			m.Close()
			t.Fatalf("%s: the loaded sidecar backs no expert bytes; the fixture must span pages for this test to compare anything", q)
		}
		g, err := OpenGGUFMmap(src)
		if err != nil {
			t.Fatal(err)
		}
		e := paging.GGUFExpertBounds(g, m.w.Cfg.NumLayers, m.w.Arch.MoE.NumExperts)
		g.Close()
		if e.Total <= 0 || e.Total > total || e.MaxExpert < maxExpert || e.Experts < n || e.Layers > len(m.w.Layers) || e.Dense > m.ResidentDenseWeightBytes() {
			t.Errorf("%s: header bounds %+v against the load's total %d, max expert %d, experts %d, layers %d, dense %d: each must be on the optimistic side",
				q, e, total, maxExpert, n, len(m.w.Layers), m.ResidentDenseWeightBytes())
		}
		for _, cache := range []int64{1, total / 3, 4 * total} {
			opts := Options{Backend: "cpu", Quant: q, WeightCacheBytes: cache}
			pre := preflightSidecarAt(src, opts, func() int64 { return 8 << 30 })
			load, ok := mappedMoEWorkingSetPrediction(m, cache)
			if !ok || pre.MoETokPerSec <= 0 {
				t.Errorf("%s, cache %d: header rate %v, load rate %v (ok %v): both must be priced", q, cache, pre.MoETokPerSec, load, ok)
				continue
			}
			if pre.MoETokPerSec < load {
				t.Errorf("%s, cache %d: the header predicts %.1f tok/s, under the load's %.1f: a check before the write could refuse a load that passes", q, cache, pre.MoETokPerSec, load)
			}
		}
		m.Close()
	}
}

// What the .giw guard decides from a .gguf's header before the sidecar is written is what it decides on the built sidecar:
// the same verdict, context, cap and bytes, where it fits, where it caps and where it refuses.
func TestPreflightSidecar_giwGuardAgreesWithTheBuiltSidecar(t *testing.T) {
	src := moeTinyGGUF(t)
	sidecarDefaultOn(t)
	m, err := Load(src, Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	built := m.loadPath
	m.Close()
	if !strings.HasSuffix(built, ".giw") {
		t.Fatalf("loaded %s, want the sidecar", built)
	}
	verdicts := map[bool]int{}
	for _, c := range []struct {
		avail int64
		ctx   int
	}{{8 << 30, 0}, {8 << 30, 64}, {512 << 20, 0}, {512 << 20, 64}, {0, 0}} {
		opts := Options{Backend: "cpu", Quant: "int4", ResidentContext: c.ctx}
		read := func() int64 { return c.avail }
		pre := preflightSidecarAt(src, opts, read)
		want, err := fitQueryAt(built, opts, read)
		if err != nil {
			t.Fatal(err)
		}
		got := pre.Fit
		want.DecodePath, want.DecodeUnknown, want.ResidentCtx = "", "", 0 // the path a built bundle is asked for; not the guard's
		if got != want {
			t.Errorf("avail %d, ctx %d: before the write %+v, on the built sidecar %+v", c.avail, c.ctx, got, want)
		}
		if (pre.Refusal != nil) != !want.Fits {
			t.Errorf("avail %d, ctx %d: refusal %v before the write, Fits %v on the built sidecar", c.avail, c.ctx, pre.Refusal, want.Fits)
		}
		verdicts[want.Fits]++
	}
	if verdicts[true] == 0 || verdicts[false] == 0 {
		t.Errorf("the cases reached %v: want both a fit and a refusal compared", verdicts)
	}
}

// The library's default route makes the working-set refusal before the write, as the load's own error about the source
// rather than a failed sidecar build, and with AcceptSlowMoE the sidecar builds and loads: the build's self-check, which
// runs no request, does not make the refusal the caller waived. The floor is raised for every load in the test, the
// self-check's included, as the registered floor reaches it.
func TestSidecarRoute_slowMoEIsRefusedBeforeTheSidecarIsWritten(t *testing.T) {
	src := moeTinyGGUF(t)
	sidecarDefaultOn(t)
	testgate.SetForTest(t, &moeSlowTokPerSecThreshold, 1e18)
	m, err := Load(src, Options{Backend: "cpu", Quant: "int4"})
	if err == nil {
		m.Close()
		t.Fatal("a load predicted under the floor succeeded")
	}
	if !strings.Contains(err.Error(), "moe.gguf's paged-MoE working set predicts") || strings.Contains(err.Error(), "sidecar .giw for") {
		t.Errorf("the error is not the working-set refusal about the source: %v", err)
	}
	if names := dirNames(t, filepath.Dir(src)); len(names) != 1 {
		t.Errorf("the refused load left %v, want the source alone", names)
	}
	m, err = Load(src, Options{Backend: "cpu", Quant: "int4", AcceptSlowMoE: true})
	if err != nil {
		t.Fatalf("with AcceptSlowMoE the sidecar must build and load: %v", err)
	}
	if !strings.HasSuffix(m.loadPath, ".giw") {
		t.Errorf("loaded %s, want the sidecar", m.loadPath)
	}
	m.Close()
}
