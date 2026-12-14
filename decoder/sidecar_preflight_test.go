package decoder

import (
	"os"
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

// moeHeaderRateSlack is how far over the load's rate the header's may stand on moeTinyGGUF's file with the experts all in
// budget, where the rate is the bytes one token reads and nothing else. The header's bound leaves out the shared expert,
// the dense block's FFN and the untied head, and takes two pages off projections of four to eight pages; a real model's
// projections are hundreds of pages and its dense term is mostly the embedding and attention the header does count. A
// tensor priced at half its stored width doubles the ratio and passes this bar at no quant.
const moeHeaderRateSlack = 2.5

// The working-set rate read from a .gguf's header before its sidecar is written is never under the rate the load computes
// on the sidecar, mapped or paged (-stream-weights), at every paging quant and at a budget under, inside and over the
// experts: a refusal made before the write is one the load would make. With the experts in budget it is within
// moeHeaderRateSlack of the mapped load's, so a load is not passed before the write and refused after it for a width the
// header misprices. And each of the header's bounds stands on the side that keeps it so.
func TestPreflightSidecar_moeRateBoundsTheLoads(t *testing.T) {
	src := moeTinyGGUF(t)
	sidecarDefaultOn(t)
	avail := func() int64 { return 8 << 30 }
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
		e := paging.GGUFExpertBounds(g, m.w.Arch.NumLayers, m.w.Arch.MoE.NumExperts, q)
		g.Close()
		if e.Total <= 0 || e.Total > total || e.MaxExpert < maxExpert || e.Experts < n || e.Layers > len(m.w.Layers) || e.Dense > m.ResidentDenseWeightBytes() {
			t.Errorf("%s: header bounds %+v against the load's total %d, max expert %d, experts %d, layers %d, dense %d: each must be on the optimistic side",
				q, e, total, maxExpert, n, len(m.w.Layers), m.ResidentDenseWeightBytes())
		}
		// The file's twelve expert projections (four experts, three each) lose at most two pages apiece to the pager's
		// alignment, which is all the header's total may stand under the load's by: a projection priced under its stored
		// width fails here at any quant.
		if trim := int64(12 * 2 * os.Getpagesize()); total-e.Total > trim {
			t.Errorf("%s: the header's expert bytes %d are %d under the load's %d, more than the %d the page trim explains", q, e.Total, total-e.Total, total, trim)
		}
		for _, cache := range []int64{1, total / 3, 4 * total} {
			opts := Options{Backend: "cpu", Quant: q, WeightCacheBytes: cache}
			pre := preflightSidecarAt(src, opts, avail)
			load, ok := mappedMoEWorkingSetPrediction(m, cache)
			if !ok || pre.MoETokPerSec <= 0 {
				t.Errorf("%s, cache %d: header rate %v, load rate %v (ok %v): both must be priced", q, cache, pre.MoETokPerSec, load, ok)
				continue
			}
			if pre.MoETokPerSec < load {
				t.Errorf("%s, cache %d: the header predicts %.1f tok/s, under the load's %.1f: a check before the write could refuse a load that passes", q, cache, pre.MoETokPerSec, load)
			}
			if cache >= total && pre.MoETokPerSec > moeHeaderRateSlack*load {
				t.Errorf("%s: with the experts in budget the header predicts %.1f tok/s, %.2f times the load's %.1f (bar %.1f): a load between the two is passed before the write and refused after it",
					q, pre.MoETokPerSec, pre.MoETokPerSec/load, load, moeHeaderRateSlack)
			}

			opts.StreamWeights = true
			paged, err := Load(src, opts)
			if err != nil {
				t.Errorf("%s, cache %d: -stream-weights load: %v", q, cache, err)
				continue
			}
			pagedRate, ok := moeWorkingSetPrediction(paged)
			paged.Close()
			if pre := preflightSidecarAt(src, opts, avail); !ok || pre.MoETokPerSec < pagedRate {
				t.Errorf("%s, cache %d, -stream-weights: the header predicts %.1f tok/s, the pager's load %.1f (ok %v): the header must be priced and not under it",
					q, cache, pre.MoETokPerSec, pagedRate, ok)
			}
		}
		m.Close()
	}
}

// A source whose header cannot be priced says why and carries no answer: no refusal and no warning, so a load goes on to
// its build, and nothing a reporter could read as a verdict.
func TestPreflightSidecar_aHeaderThatDoesNotReadPricesNothing(t *testing.T) {
	src := moeTinyGGUF(t)
	avail := func() int64 { return 8 << 30 }
	if pre := preflightSidecarAt(src, Options{Backend: "cpu", Quant: "int4"}, avail); pre.HeaderErr != nil || !pre.Fit.Fits || pre.SidecarBytes <= 0 {
		t.Fatalf("the whole file: %+v; want it priced", pre)
	}
	if err := os.Truncate(src, 600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{src, filepath.Join(filepath.Dir(src), "model.safetensors")} {
		pre := preflightSidecarAt(path, Options{Backend: "cpu", Quant: "int4"}, avail)
		if pre.HeaderErr == nil {
			t.Errorf("%s: no HeaderErr", filepath.Base(path))
		}
		if pre.Refusal != nil || pre.Warning != "" || pre.Fit != (FitAnswer{}) || pre.SidecarBytes != 0 || pre.MoETokPerSec != 0 {
			t.Errorf("%s: an unpriced header carries %+v", filepath.Base(path), pre)
		}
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

// A direct CPU load of a mixture-of-experts .gguf that does not fit is refused without -stream-weights named as the way out
// (its experts would be read from disk every token, and the loader does not retry it that way), and the refusal says why.
func TestFitGuard_cpuMoERefusalDoesNotOfferStreamWeights(t *testing.T) {
	src := moeTinyGGUF(t)
	defer injectHostRAM(t, 128<<10)()
	m, err := Load(src, Options{Backend: "cpu", Quant: "int4", DirectLoad: true})
	if err == nil {
		m.Close()
		t.Fatal("a direct load with 128 KiB available succeeded: the guard did not fire")
	}
	msg := err.Error()
	if !strings.Contains(msg, "NOT loaded") {
		t.Fatalf("the error is not the resident guard's refusal: %v", err)
	}
	if strings.Contains(msg, "Re-run goinfer-serve with -stream-weights") || strings.Contains(msg, "-stream-weights to lift") {
		t.Errorf("the refusal of a CPU MoE recommends -stream-weights:\n%s", msg)
	}
	if !strings.Contains(msg, "mixture-of-experts") {
		t.Errorf("the refusal does not say why -stream-weights will not help:\n%s", msg)
	}
}

// llamaTinyDir copies the committed llama-tiny safetensors directory into a fresh one and returns the copy, alone in its
// parent, where its sidecar would be written.
func llamaTinyDir(t *testing.T) string {
	t.Helper()
	mem1NeedsSidecarPlatform(t)
	src := filepath.Join(t.TempDir(), "llama-tiny")
	if err := os.CopyFS(src, os.DirFS("../testdata/llama-tiny")); err != nil {
		t.Fatal(err)
	}
	return src
}

// What the .giw guard decides from a safetensors directory's config.json before its sidecar is written is what it decides
// on the built sidecar, as for a .gguf's header: the same verdict, context, cap and bytes, where it fits and where it refuses.
func TestPreflightSidecar_dirGIWGuardAgreesWithTheBuiltSidecar(t *testing.T) {
	src := llamaTinyDir(t)
	sidecarDefaultOn(t)
	m, err := Load(src, Options{Backend: "cpu", Quant: "int8"})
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
		opts := Options{Backend: "cpu", Quant: "int8", ResidentContext: c.ctx}
		read := func() int64 { return c.avail }
		pre := preflightSidecarAt(src, opts, read)
		if pre.HeaderErr != nil {
			t.Fatalf("the directory was not priced: %v", pre.HeaderErr)
		}
		want, err := fitQueryAt(built, opts, read)
		if err != nil {
			t.Fatal(err)
		}
		want.DecodePath, want.DecodeUnknown, want.ResidentCtx = "", "", 0
		if pre.Fit != want {
			t.Errorf("avail %d, ctx %d: before the write %+v, on the built sidecar %+v", c.avail, c.ctx, pre.Fit, want)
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

// The library's default route refuses a safetensors directory the .giw guard will refuse before its sidecar is written,
// with the guard's refusal, rather than building the sidecar or falling back to the direct load.
func TestSidecarRoute_dirGIWGuardRefusesBeforeTheSidecarIsWritten(t *testing.T) {
	src := llamaTinyDir(t)
	sidecarDefaultOn(t)
	injectHostRAMAvailable(t, 512<<20)
	m, err := Load(src, Options{Backend: "cpu", Quant: "int8"})
	if err == nil {
		m.Close()
		t.Fatal("a load with 512 MiB available succeeded")
	}
	if !strings.Contains(err.Error(), "currently-available memory") {
		t.Errorf("the error is not the .giw guard's refusal: %v", err)
	}
	if names := dirNames(t, filepath.Dir(src)); len(names) != 1 {
		t.Errorf("the refused load left %v beside the directory, want the directory alone", names)
	}
}

// The working-set floor's band edges on moeTinyGGUF's file at a forced expert budget that holds the experts, with the floor
// placed against the two rates themselves, so the verdicts do not depend on the machine: the header's rate (the check before the write) and the
// built sidecar's (the load's). A floor just over the header's rate is refused before the sidecar is written; one just under
// it passes the check before the write; one just under the load's rate loads. Between the two rates the check passes and
// the load refuses after the write, the residual band, which stays within moeHeaderRateSlack.
func TestPreflightSidecar_moeFloorBandEdges(t *testing.T) {
	avail := func() int64 { return 8 << 30 }
	src := moeTinyGGUF(t)
	sidecarDefaultOn(t)
	m, err := Load(src, Options{Backend: "cpu", Quant: "int4", AcceptSlowMoE: true})
	if err != nil {
		t.Fatal(err)
	}
	total, _, _ := paging.MappedExpertBytes(m.w, m.mmap)
	cache := 4 * total // forced over the experts' bytes, so the machine's memory sets neither rate
	load, ok := mappedMoEWorkingSetPrediction(m, cache)
	m.Close()
	opts := Options{Backend: "cpu", Quant: "int4", WeightCacheBytes: cache}
	header := preflightSidecarAt(src, opts, avail).MoETokPerSec
	if header <= 0 || !ok || load <= 0 {
		t.Fatalf("VOID: header rate %v, load rate %v (ok %v): want both priced", header, load, ok)
	}
	if load > header || header > moeHeaderRateSlack*load {
		t.Fatalf("the header's rate %.1f and the load's %.1f are not a band of at most %.1fx above the load's", header, load, moeHeaderRateSlack)
	}

	for _, c := range []struct {
		name         string
		floor        float64
		refusedFirst bool // the check before the write refuses
		loads        bool
	}{
		{"just over the header's rate", header * 1.01, true, false},
		{"just under the header's rate", header * 0.99, false, header*0.99 <= load},
		{"just under the load's rate", load * 0.99, false, true},
	} {
		o := opts
		o.moeSlowFloor = c.floor
		pre := preflightSidecarAt(src, o, avail)
		if (pre.Refusal != nil) != c.refusedFirst {
			t.Errorf("%s (floor %.1f): the check before the write refused %v, want %v", c.name, c.floor, pre.Refusal, c.refusedFirst)
		}
		fresh := moeTinyGGUF(t)
		m, err := Load(fresh, o)
		if err == nil {
			m.Close()
		}
		if (err == nil) != c.loads {
			t.Errorf("%s (floor %.1f): the load returned %v, want it to load %v", c.name, c.floor, err, c.loads)
		}
		if err != nil && !strings.Contains(err.Error(), "paged-MoE working set predicts") {
			t.Errorf("%s: the load's error is not the working-set refusal: %v", c.name, err)
		}
		if names := dirNames(t, filepath.Dir(fresh)); c.refusedFirst && len(names) != 1 {
			t.Errorf("%s: refused before the write, yet the directory holds %v", c.name, names)
		}
	}
}
