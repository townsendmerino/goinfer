//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/giw"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

// tinyMetalGIW writes the wide-window tiny model as a Metal-target .giw at quant.
func tinyMetalGIW(t *testing.T, quant string) string {
	t.Helper()
	src, err := decoder.Load(wideWindowTiny(t), decoder.Options{Quant: quant})
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	blob, err := decoder.SerializeWeightsForTarget(src.Weights(), "fit-test", decoder.GIWTargetForBackend("metal"))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "tiny.giw")
	if err := os.WriteFile(path, giw.Write(blob, []byte("tok")), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestFitQuery_metalGIWPlansWhatTheLoadBuilds: for a .giw on Metal, FitQuery's decode path is the one the load then
// reports, from the checks BuildResident makes before it allocates (PriceResident). With room, it names the resident and
// the context the resident holds; with a memory figure the guard refuses even at the floor context, it names the CPU path
// with the guard's own decline, the same text the load records.
func TestFitQuery_metalGIWPlansWhatTheLoadBuilds(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	path := tinyMetalGIW(t, "int4")
	live := metalLiveAvailable
	t.Cleanup(func() { metalLiveAvailable = live })
	opts := decoder.Options{Backend: "metal"}
	for _, c := range []struct {
		name     string
		budget   int64
		resident bool
	}{
		{"room", 8 << 30, true},
		{"the guard refuses", 4 << 10, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			metalLiveAvailable = func() int64 { return c.budget }
			a, err := decoder.FitQuery(path, opts)
			if err != nil {
				t.Fatal(err)
			}
			if !a.Fits || a.DecodePath == "" {
				t.Fatalf("fits %v, decode path %q (unknown: %s)", a.Fits, a.DecodePath, a.DecodeUnknown)
			}
			m, err := decoder.Load(path, opts)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if got := m.DecodePath(); got != a.DecodePath {
				t.Errorf("the plan says %q; the load reports %q", a.DecodePath, got)
			}
			res, ok := m.ResidentForwardForTest().(*metalResident)
			if ok != c.resident {
				t.Fatalf("resident %v, want %v (%s)", ok, c.resident, m.ResidentDecline())
			}
			if c.resident {
				if a.DecodePath != "metal-resident (int4)" || a.ResidentCtx != res.ContextCap() {
					t.Errorf("plan %q at ctx %d; the resident holds %d", a.DecodePath, a.ResidentCtx, res.ContextCap())
				}
			} else if !strings.Contains(a.DecodePath, residentMemoryDeclinePrefix) || a.ResidentCtx != 0 {
				t.Errorf("plan %q at ctx %d: want the memory guard's decline and no resident context", a.DecodePath, a.ResidentCtx)
			}
		})
	}
}

// TestFitQuery_metalInt8LeavesTheLabelToTheBuild: an int8int8 .giw's resident quant is decided inside the build (native
// int8 or re-quantized to int4), so the plan reports the path as unknown and says so, rather than guess the label.
func TestFitQuery_metalInt8LeavesTheLabelToTheBuild(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	live := metalLiveAvailable
	metalLiveAvailable = func() int64 { return 8 << 30 }
	t.Cleanup(func() { metalLiveAvailable = live })
	path := tinyMetalGIW(t, "int8int8")
	a, err := decoder.FitQuery(path, decoder.Options{Backend: "metal"})
	if err != nil {
		t.Fatal(err)
	}
	if a.DecodePath != "" || !strings.Contains(a.DecodeUnknown, "decided by the build") || a.ResidentCtx == 0 {
		t.Errorf("decode path %q, unknown %q, ctx %d", a.DecodePath, a.DecodeUnknown, a.ResidentCtx)
	}

	// With per-32 activation scales, which Metal's resident projections do not implement, decoder's own admission sends the
	// load to the CPU before the backend is asked: the plan names that path and reason, as the load does.
	opts := decoder.Options{Backend: "metal", ActQuantGroup: 32}
	a, err = decoder.FitQuery(path, opts)
	if err != nil {
		t.Fatal(err)
	}
	m, err := decoder.Load(path, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if !strings.Contains(a.DecodePath, "ActQuantGroup 32") || a.DecodePath != m.DecodePath() {
		t.Errorf("the plan says %q; the load reports %q", a.DecodePath, m.DecodePath())
	}
}

// giwBeside lists the files beside src whose name contains ".giw": a sidecar, its temporary or its marker.
func giwBeside(src string) []string {
	ents, _ := os.ReadDir(filepath.Dir(src))
	var out []string
	for _, e := range ents {
		if strings.Contains(e.Name(), ".giw") {
			out = append(out, e.Name())
		}
	}
	return out
}

// The checks a load makes before it writes its sidecar run on the Metal backend too, through modelload.Load, the apps'
// path: a load the .giw guard refuses (KV and scratch against available memory, with Metal's KV pricing) is refused with
// that refusal and nothing is written. With room it builds the Metal sidecar and loads.
func TestLoad_metalGIWGuardRefusesBeforeTheSidecarIsWritten(t *testing.T) {
	if !decoder.DefaultToSidecar(false) {
		t.Skip("the sidecar default is off in this process")
	}
	opts := decoder.Options{Backend: "metal", Quant: "int4"}
	for _, c := range []struct {
		avail   int64
		refused bool
	}{{512 << 20, true}, {64 << 30, false}} {
		src := filepath.Join(t.TempDir(), "moe.gguf")
		if err := testassets.WriteMoETinyGGUF(src); err != nil {
			t.Fatal(err)
		}
		restore := decoder.SetHostRAMAvailableForTest(c.avail)
		res, err := modelload.Load(context.Background(), modelload.Request{Spec: src, Opts: opts})
		restore()
		if err == nil {
			defer res.Model.Close()
		}
		switch {
		case c.refused && err == nil:
			t.Fatalf("a Metal load with %d bytes available succeeded", c.avail)
		case c.refused && (!strings.Contains(err.Error(), "currently-available memory") || strings.Contains(err.Error(), "sidecar cache (")):
			t.Errorf("the error is not the .giw guard's refusal made before the build: %v", err)
		case c.refused && len(giwBeside(src)) > 0:
			t.Errorf("the refused load left %v beside the source", giwBeside(src))
		case !c.refused && err != nil:
			t.Fatalf("a Metal load with 64 GiB available: %v", err)
		case !c.refused && !strings.HasSuffix(res.LoadPath, ".metal.v"+strconv.Itoa(decoder.GIWFormatVersion)+".giw"):
			t.Errorf("loaded %s, want the Metal sidecar", res.LoadPath)
		}
	}
}

// The working-set floor belongs to a MoE that decodes on the CPU: a Metal load of the MoE fixture that goes resident is not
// refused by it before the write or at load, under a floor no rate meets, and decodes on Metal.
func TestLoad_metalResidentMoEIsNotHeldToTheCPUFloor(t *testing.T) {
	src := filepath.Join(t.TempDir(), "moe.gguf")
	if err := testassets.WriteMoETinyGGUF(src); err != nil {
		t.Fatal(err)
	}
	opts := decoder.Options{Backend: "metal", Quant: "int4"}
	decoder.SetMoESlowFloorForTest(&opts, 1e18)
	res, err := modelload.Load(context.Background(), modelload.Request{Spec: src, Opts: opts})
	if err != nil {
		t.Fatalf("a Metal load under a floor no rate meets was refused: %v", err)
	}
	defer res.Model.Close()
	if p := res.Model.DecodePath(); !strings.HasPrefix(p, "metal-resident") {
		t.Fatalf("VOID: the fixture decodes on %q, not resident on Metal, so the CPU floor applies", p)
	}
	if !strings.HasSuffix(res.LoadPath, ".giw") {
		t.Errorf("loaded %s, want the sidecar", res.LoadPath)
	}
}
