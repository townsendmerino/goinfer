//go:build goinfer_testhooks

package fitcmd

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/fit"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

// TestSourceFor_opensWhatTheLoadOpens: fit plans each backend on what a load on that backend opens. The quant is the load's own
// (modelload.Plan: with no -quant, the per-family default, which for a Phi-3 .gguf is not int4), and a Metal line reads through the
// fresh metal sidecar where a load reads one (decoder.DefaultToSidecar), the .gguf where it reads that.
func TestSourceFor_opensWhatTheLoadOpens(t *testing.T) {
	src := filepath.Join(t.TempDir(), "phi3.gguf")
	if err := decoder.WritePhi3Q4KTinyGGUFForTest(src); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-time.Hour)
	if err := os.Chtimes(src, old, old); err != nil {
		t.Fatal(err)
	}
	for _, be := range []string{"cpu", "cuda", "metal", "webgpu"} {
		s, err := sourceFor(src, "int4", "", be, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		pl, err := modelload.Plan(modelload.Request{Spec: src, Opts: decoder.Options{Quant: "int4", Backend: be}})
		if err != nil {
			t.Fatal(err)
		}
		if s.quant != pl.Opts.Quant || s.group != pl.Opts.ActQuantGroup {
			t.Errorf("%s, no -quant: fit plans %s/%d, the load takes %s/%d", be, s.quant, s.group, pl.Opts.Quant, pl.Opts.ActQuantGroup)
		}
	}

	sidecar := decoder.SidecarPath(src, "q4k", "metal", false)
	if err := decoder.TranscodeGIW(context.Background(), src, sidecar, "q4k", false, decoder.GIWTargetForBackend("metal")); err != nil {
		t.Fatal(err)
	}
	s, err := sourceFor(src, "q4k", "q4k", "metal", 0, false)
	if err != nil {
		t.Fatal(err)
	}
	want := src // where a load reads a .gguf directly (decoder.DefaultToSidecar: Windows), it opens the .gguf
	if decoder.DefaultToSidecar(false) {
		want = sidecar
	}
	if s.path != want {
		t.Fatalf("metal at q4k: fit opens %s, want %s, what a load on %s opens", s.path, want, runtime.GOOS)
	}
	m, err := decoder.Load(s.path, fitLoadOptions(s, 0))
	if err != nil {
		t.Fatalf("the metal sidecar does not open as fit opens it: %v", err)
	}
	m.Close()
}

// TestPlanFor_metalPricesASourceAsItsSidecarRoute: a Metal load of a .gguf or a safetensors directory with no fresh sidecar builds
// the metal sidecar first and runs on it (modelload's sidecar routes), so fit's Metal line prices such a source as that .giw holds it:
// Metal's layout (canonical int4, no row4 repack) and a host copy the bundle maps. Each source is planned as Run plans it (sourceFor,
// fitLoadOptions, planFor) before and after its sidecar is built, and the two plans agree to the byte. The sources are qwen35-tiny's
// directory and a synthetic llama q4_k .gguf (no Qwen3.5 GGUF is committed, and glm-tiny.gguf has no tokenizer to transcode with).
func TestPlanFor_metalPricesASourceAsItsSidecarRoute(t *testing.T) {
	if !decoder.DefaultToSidecar(false) {
		t.Skipf("a load on %s reads its source directly and builds no sidecar (decoder.DefaultToSidecar), so there is no sidecar route to price", runtime.GOOS)
	}
	plan := func(t *testing.T, path string) (fit.Plan, string) {
		t.Helper()
		s, err := sourceFor(path, "int4", "int4", "metal", 0, false)
		if err != nil {
			t.Fatal(err)
		}
		m, err := decoder.Load(s.path, fitLoadOptions(s, 64))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		return planFor(m, "metal", 1<<40, fit.PlanRequest{Ctx: 64, CtxPinned: true}), s.path
	}
	copyTo := func(t *testing.T, from, to string) {
		t.Helper()
		b, err := os.ReadFile(from)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(to, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, c := range []struct{ name, fixture string }{
		{"qwen35-tiny's directory", "../../../testdata/qwen35-tiny"},
		{"a llama q4_k .gguf", ""}, // decoder.WriteLlamaQ4KTinyGGUFForTest's: a .gguf the sidecar transcode takes needs a tokenizer
	} {
		t.Run(c.name, func(t *testing.T) {
			src := filepath.Join(t.TempDir(), "model.gguf") // its sidecar is written beside it
			if c.fixture == "" {
				if err := decoder.WriteLlamaQ4KTinyGGUFForTest(src); err != nil {
					t.Fatal(err)
				}
			} else if st, err := os.Stat(c.fixture); err != nil {
				t.Fatal(err)
			} else if src = filepath.Join(filepath.Dir(src), filepath.Base(c.fixture)); st.IsDir() {
				if err := os.Mkdir(src, 0o755); err != nil {
					t.Fatal(err)
				}
				ents, err := os.ReadDir(c.fixture)
				if err != nil {
					t.Fatal(err)
				}
				for _, e := range ents {
					if e.Type().IsRegular() {
						copyTo(t, filepath.Join(c.fixture, e.Name()), filepath.Join(src, e.Name()))
					}
				}
			} else {
				copyTo(t, c.fixture, src)
			}
			old := time.Now().Add(-time.Hour)
			if err := os.Chtimes(src, old, old); err != nil {
				t.Fatal(err)
			}
			before, from := plan(t, src)
			if from != src || before.Placement != fit.PlacementResident {
				t.Fatalf("before the sidecar: fit planned %s (%v, %s), want the source, resident", from, before.Placement, before.Reason)
			}
			// The control: opened as the source itself, not as its sidecar's stand-in, it holds a heap host copy, and on a core that builds
			// the CPU's row4 repack beside canonical int4 (arm64 with its kernels), that repack too.
			plain, err := decoder.Load(src, decoder.Options{Quant: "int4", DirectLoad: true, ResidentContext: 64})
			if err != nil {
				t.Fatal(err)
			}
			p := planFor(plain, "metal", 1<<40, fit.PlanRequest{Ctx: 64, CtxPinned: true})
			plain.Close()
			row4 := runtime.GOARCH == "arm64" && linalg.PreferredInt4Layout(256, 256, 32) == linalg.LayoutRow4
			if p.HostCopyBytes <= before.HostCopyBytes || p.DenseBytes < before.DenseBytes || row4 && p.DenseBytes == before.DenseBytes {
				t.Fatalf("the source opened as itself prices dense %d, host copy %d B, against its stand-in's %d, %d B (row4 on this core: %v): the test cannot see the layout",
					p.DenseBytes, p.HostCopyBytes, before.DenseBytes, before.HostCopyBytes, row4)
			}
			sidecar := decoder.SidecarPath(src, "int4", "metal", false)
			if err := decoder.TranscodeGIW(context.Background(), src, sidecar, "int4", false, decoder.GIWTargetForBackend("metal")); err != nil {
				t.Fatal(err)
			}
			after, from := plan(t, src)
			if from != sidecar {
				t.Fatalf("after the sidecar is built fit plans %s, want it", from)
			}
			if before.DenseBytes != after.DenseBytes || before.ExpertBytesFull != after.ExpertBytesFull ||
				before.HostCopyBytes != after.HostCopyBytes || before.NeedBytes() != after.NeedBytes() {
				t.Errorf("the source prices dense %d, experts %d, host copy %d, need %d B; its sidecar dense %d, experts %d, host copy %d, need %d B",
					before.DenseBytes, before.ExpertBytesFull, before.HostCopyBytes, before.NeedBytes(),
					after.DenseBytes, after.ExpertBytesFull, after.HostCopyBytes, after.NeedBytes())
			}
		})
	}
}

// cpuLineOf is the cpu backend's line of a fit report and the lines indented under it.
func cpuLineOf(report string) string {
	var out []string
	for l := range strings.SplitSeq(report, "\n") {
		switch {
		case strings.HasPrefix(l, "cpu "):
			out = append(out, l)
		case len(out) > 0 && strings.HasPrefix(l, "        "):
			out = append(out, l)
		case len(out) > 0:
			return strings.Join(out, "\n")
		}
	}
	return strings.Join(out, "\n")
}

// TestRun_cpuLineIsTheLoadTheDefaultMakes: for a .gguf with no sidecar built, fit's cpu line is the load a default
// `--model` makes (through the sidecar it builds first), so the two agree where that load goes on and where it is refused,
// and fit writes no sidecar to say so. With -direct-load the line is the direct build instead, which agrees with the load
// -direct-load makes, with or without a sidecar already built. At 512 MiB available the two routes differ on the tiny fixture: the sidecar load's guard leaves no
// room for KV and scratch, and the direct build's guard prices a few megabytes against its share.
func TestRun_cpuLineIsTheLoadTheDefaultMakes(t *testing.T) {
	if !decoder.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	run := func(args ...string) (code int, cpu string) {
		out := captureStdout(t, func() { code = Run(args) })
		return code, cpuLineOf(out)
	}
	const viaSidecar = "priced as the cpu sidecar its load builds first"
	for _, c := range []struct {
		avail int64
		loads bool
	}{{8 << 30, true}, {512 << 20, false}} {
		dir := t.TempDir()
		src := filepath.Join(dir, "moe.gguf")
		if err := testassets.WriteMoETinyGGUF(src); err != nil {
			t.Fatal(err)
		}
		restore := decoder.SetHostRAMAvailableForTest(c.avail)

		code, cpu := run(src)
		if !strings.Contains(cpu, viaSidecar) {
			t.Errorf("%d available: the cpu line does not price the sidecar load a default --model makes:\n%s", c.avail, cpu)
		}
		if refused := code != 0 || strings.Contains(cpu, "NOT PLANNED"); refused == c.loads {
			t.Errorf("%d available: fit exits %d with\n%s\nwant a load that goes on: %v", c.avail, code, cpu, c.loads)
		}
		if m, _ := filepath.Glob(filepath.Join(dir, "*.giw*")); len(m) > 0 {
			t.Errorf("%d available: fit wrote %v", c.avail, m)
		}

		direct, dcpu := run(src, "-direct-load")
		if direct != 0 || strings.Contains(dcpu, viaSidecar) || !strings.Contains(dcpu, "RESIDENT") {
			t.Errorf("%d available: fit -direct-load exits %d with\n%s\nwant the direct build, which fits", c.avail, direct, dcpu)
		}

		opts := decoder.Options{Backend: "cpu", Quant: "int4"}
		res, err := modelload.Load(context.Background(), modelload.Request{Spec: src, Opts: opts, DirectLoad: true})
		if err != nil {
			t.Errorf("%d available: the -direct-load load is refused (%v) where fit -direct-load says\n%s", c.avail, err, dcpu)
		} else {
			res.Model.Close()
		}
		res, err = modelload.Load(context.Background(), modelload.Request{Spec: src, Opts: opts})
		if err == nil {
			res.Model.Close()
		}
		if (err == nil) != c.loads {
			t.Errorf("%d available: the default load returns %v, want it to go on: %v", c.avail, err, c.loads)
		}
		if (err == nil) != (code == 0) {
			t.Errorf("%d available: fit exits %d and the default load returns %v: they disagree. fit's cpu line:\n%s", c.avail, code, err, cpu)
		}
		if err != nil && !strings.Contains(cpu, strings.TrimPrefix(err.Error(), "load model ("+src+"): ")) {
			t.Errorf("%d available: fit's refusal is not the load's.\nfit:  %s\nload: %v", c.avail, cpu, err)
		}
		if c.loads { // the default load above built the sidecar
			if _, cpu := run(src); !strings.Contains(cpu, "read through its sidecar") {
				t.Errorf("%d available: with its sidecar built, fit's cpu line does not read through it:\n%s", c.avail, cpu)
			}
			direct, dcpu := run(src, "-direct-load")
			if direct != 0 || strings.Contains(dcpu, "sidecar") || !strings.Contains(dcpu, "RESIDENT") {
				t.Errorf("%d available: with a sidecar built, fit -direct-load exits %d with\n%s\nwant the direct build, which -direct-load loads whatever sidecar exists",
					c.avail, direct, dcpu)
			}
		}
		restore()
	}
}

// The report's first line says the context it plans at is fit's own default when -ctx was not given.
func TestRun_headerSaysTheContextIsFitsDefault(t *testing.T) {
	src := filepath.Join(t.TempDir(), "moe.gguf")
	if err := testassets.WriteMoETinyGGUF(src); err != nil {
		t.Fatal(err)
	}
	head := func(args ...string) string {
		out := captureStdout(t, func() { Run(args) })
		first, _, _ := strings.Cut(out, "\n")
		return first
	}
	if h := head(src); !strings.Contains(h, "ctx=16384 (fit's default") {
		t.Errorf("header %q does not say 16384 is fit's default", h)
	}
	if h := head(src, "-ctx", "64"); !strings.Contains(h, "ctx=64 (pinned") || strings.Contains(h, "default") {
		t.Errorf("header %q for a pinned -ctx", h)
	}
}

// setGGUFUint32 overwrites, in the .gguf at path, the value of the uint32 metadata key.
func setGGUFUint32(t *testing.T, path, key string, v uint32) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	tagged := append([]byte(key), 4, 0, 0, 0) // the key, then the uint32 type tag
	i := bytes.Index(b, tagged)
	if i < 0 {
		t.Fatalf("%s has no uint32 key %s", path, key)
	}
	binary.LittleEndian.PutUint32(b[i+len(tagged):], v)
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// A .gguf whose header cannot be priced is not planned on the cpu line: fit names the reason and exits 1, as the load of
// the file fails, and neither writes a sidecar. Cut inside its metadata; cut inside its tensor data with the metadata
// whole; and whole, with a dimension outside the bounds the transcode checks (ggufconfig.ValidateDims).
func TestRun_cpuLineOfAGGUFThatDoesNotReadIsNotPlanned(t *testing.T) {
	if !decoder.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	cut := func(keep func(size int64) int64) func(*testing.T, string) {
		return func(t *testing.T, src string) {
			fi, err := os.Stat(src)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Truncate(src, keep(fi.Size())); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, c := range []struct {
		name, reason string
		spoil        func(*testing.T, string)
	}{
		{"cut in its metadata", "truncated", cut(func(int64) int64 { return 600 })},
		{"cut in its tensor data", "tensor", cut(func(size int64) int64 { return size / 2 })},
		{"head_count_kv out of range", "head_count_kv", func(t *testing.T, src string) {
			setGGUFUint32(t, src, "glm4moe.attention.head_count_kv", 1<<20)
		}},
	} {
		dir := t.TempDir()
		src := filepath.Join(dir, "spoiled.gguf")
		if err := testassets.WriteMoETinyGGUF(src); err != nil {
			t.Fatal(err)
		}
		c.spoil(t, src)
		var code int
		cpu := cpuLineOf(captureStdout(t, func() { code = Run([]string{src}) }))
		if code != 1 || !strings.Contains(cpu, "NOT PLANNED") || strings.Contains(cpu, "fits") || !strings.Contains(cpu, c.reason) {
			t.Errorf("%s: fit exits %d with\n%s\nwant NOT PLANNED naming %q, and exit 1", c.name, code, cpu, c.reason)
		}
		if _, err := modelload.Load(context.Background(), modelload.Request{Spec: src, Opts: decoder.Options{Backend: "cpu", Quant: "int4"}}); err == nil {
			t.Errorf("%s: the load succeeded", c.name)
		}
		if m, _ := filepath.Glob(filepath.Join(dir, "*.giw*")); len(m) > 0 {
			t.Errorf("%s: fit and the failed load left %v", c.name, m)
		}
	}
}

// fit -measure without -ctx loads the cpu probe at the context the load takes, not the window an unpinned cpu plan prices.
// The window here is so long that the sidecar load's guard caps it at a context whose KV the probe's direct build cannot
// also hold beside its heap weights: pinned there, the probe's load is refused; unpinned, it caps the context and decodes.
func TestRun_measureOnCPUTakesTheLoadsContext(t *testing.T) {
	if !decoder.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	src := filepath.Join(t.TempDir(), "moe.gguf")
	if err := testassets.WriteMoETinyGGUF(src); err != nil {
		t.Fatal(err)
	}
	setGGUFUint32(t, src, "glm4moe.context_length", 1<<24)
	defer decoder.SetHostRAMAvailableForTest(8 << 30)()
	pre := decoder.PreflightSidecarLoad(src, decoder.Options{Backend: "cpu", Quant: "int4"})
	pinned, err := decoder.FitQuery(src, decoder.Options{Backend: "cpu", Quant: "int4", ResidentContext: pre.Fit.Ctx})
	if err != nil || pre.Refusal != nil || !pre.Fit.CtxCapped || pinned.Fits {
		t.Fatalf("VOID: the fixture does not separate the two contexts (cap %d capped %v, refusal %v; the direct build pinned there fits: %v, %v)",
			pre.Fit.Ctx, pre.Fit.CtxCapped, pre.Refusal, pinned.Fits, err)
	}
	out := captureStdout(t, func() { Run([]string{src, "-measure"}) })
	if !strings.Contains(out, "(measure) cpu") || !strings.Contains(out, "tok/s") || strings.Contains(out, "load failed") {
		t.Errorf("fit -measure on the cpu line did not decode at the load's context:\n%s", out)
	}
}

// fit -profile prices the load fit's cpu line prices: for a .gguf with no sidecar, the sidecar load's own checks on the header;
// with -direct-load, the direct build; once the sidecar is built, the load through it. At each recorded reading the two say the
// same thing (both go on, or both refuse, with the same text), and at 512 MiB, where the two routes differ on this fixture, the
// profile follows the route.
func TestProfile_pricesTheLoadFitsCPULinePrices(t *testing.T) {
	if !decoder.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	profileOf := func(avail int64, args ...string) (int, profileVerdict) {
		var code int
		out := captureStdout(t, func() {
			code = Run(append(args, "-profile", writeProfile(t, "box", avail), "-json"))
		})
		var v profileVerdict
		if err := json.Unmarshal([]byte(out), &v); err != nil {
			t.Fatalf("fit %v -profile: not one JSON line (%v):\n%s", args, err, out)
		}
		return code, v
	}
	lineOf := func(args ...string) (int, string) {
		var code int
		out := captureStdout(t, func() { code = Run(args) })
		return code, cpuLineOf(out)
	}
	agree := func(label string, avail int64, fitCode int, cpu string, profCode int, v profileVerdict, guard string) {
		t.Helper()
		if (fitCode == 0) != (profCode == 0) || (profCode != 0 && profCode != ExitRefused) {
			t.Errorf("%s at %d available: fit exits %d, fit -profile exits %d (%s); they disagree. cpu line:\n%s", label, avail, fitCode, profCode, v.Verdict, cpu)
		}
		if v.Answer.Guard != guard {
			t.Errorf("%s at %d available: -profile priced the %q guard, want %q (the load fit's cpu line prices)", label, avail, v.Answer.Guard, guard)
		}
		if v.Verdict == "refused" && (v.Answer.Decline == "" || !strings.Contains(cpu, v.Answer.Decline)) {
			t.Errorf("%s at %d available: -profile's refusal %q is not fit's cpu line:\n%s", label, avail, v.Answer.Decline, cpu)
		}
	}
	for _, avail := range []int64{8 << 30, 512 << 20} {
		dir := t.TempDir()
		src := filepath.Join(dir, "moe.gguf")
		if err := testassets.WriteMoETinyGGUF(src); err != nil {
			t.Fatal(err)
		}
		restore := decoder.SetHostRAMAvailableForTest(avail)
		code, cpu := lineOf(src)
		pcode, v := profileOf(avail, src)
		agree("no sidecar", avail, code, cpu, pcode, v, "giw")
		if avail == 512<<20 && pcode != ExitRefused {
			t.Errorf("no sidecar at 512 MiB: -profile says %s, want the sidecar load's refusal", v.Verdict)
		}
		dcode, dcpu := lineOf(src, "-direct-load")
		dpcode, dv := profileOf(avail, src, "-direct-load")
		agree("-direct-load", avail, dcode, dcpu, dpcode, dv, "resident")
		if m, _ := filepath.Glob(filepath.Join(dir, "*.giw*")); len(m) > 0 {
			t.Errorf("%d available: fit -profile wrote %v", avail, m)
		}
		if code == 0 {
			res, err := modelload.Load(context.Background(), modelload.Request{Spec: src, Opts: decoder.Options{Backend: "cpu", Quant: "int4"}})
			if err != nil {
				t.Fatal(err)
			}
			res.Model.Close()
			code, cpu = lineOf(src)
			if !strings.Contains(cpu, "read through its sidecar") {
				t.Fatalf("VOID: with the sidecar built, fit's cpu line does not read through it:\n%s", cpu)
			}
			pcode, v = profileOf(avail, src)
			agree("sidecar built", avail, code, cpu, pcode, v, "giw")
			dpcode, dv = profileOf(avail, src, "-direct-load")
			agree("sidecar built, -direct-load", avail, dcode, dcpu, dpcode, dv, "resident")
		}
		restore()
	}
}
