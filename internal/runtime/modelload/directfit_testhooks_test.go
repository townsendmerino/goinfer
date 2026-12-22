//go:build goinfer_testhooks

package modelload

import (
	"bytes"
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
)

// longQ4KSource writes the synthetic Q4_K .gguf of arch with a declared window of ctx positions, so that a pinned context
// gives the tiny model a KV of any size.
func longQ4KSource(t *testing.T, arch string, ctx uint32) string {
	t.Helper()
	write := decoder.WritePhi3Q4KTinyGGUFForTest
	if arch == "llama" {
		write = decoder.WriteLlamaQ4KTinyGGUFForTest
	}
	return longSource(t, arch, ctx, write)
}

// longSource is longQ4KSource for any writer of a .gguf of arch.
func longSource(t *testing.T, arch string, ctx uint32, write func(string) error) string {
	t.Helper()
	src := filepath.Join(t.TempDir(), arch+".gguf")
	if err := write(src); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	key := []byte(arch + ".context_length")
	i := bytes.Index(raw, key)
	if i < 0 {
		t.Fatalf("VOID: no %s in the fixture", key)
	}
	binary.LittleEndian.PutUint32(raw[i+len(key)+4:], ctx) // past the value's type tag
	if err := os.WriteFile(src, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return src
}

// A default load of a Q4_K .gguf on a GPU backend whose direct load the fit guard refuses, and whose sidecar load it does
// not, takes the sidecar with a note, built or not: Plan and Load agree on it. With room for the direct load it stays
// direct, and where neither fits the direct load's refusal stands. An int4 default on Metal never tries the direct load.
func TestLoad_refusedDirectQ4KTakesTheSidecarThatFits(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	const ctx = 1 << 21
	for _, c := range []struct{ arch, quant string }{
		{"phi3", "q4k"}, // the activation-safe default already is q4k
		{"llama", "int4"},
	} {
		for _, backend := range []string{"metal", "cuda"} {
			if backend == "metal" && c.quant == "int4" {
				continue // TestPlan_defaultQ4KGGUFPerBackend
			}
			t.Run(c.arch+"/"+backend, func(t *testing.T) {
				src := longQ4KSource(t, c.arch, ctx)
				// The two *Default pairs are as the apps' flags leave them: on, and not asked for.
				req := Request{Spec: src, Opts: decoder.Options{Backend: backend, Quant: "int4", ResidentContext: ctx,
					NativeExperts: true, NativeExpertsDefault: true, EmbedInt4: true, EmbedInt4Default: true}}

				// The two guards as a function of available memory: find a reading between them.
				direct := req.Opts
				direct.Quant, direct.DirectLoad = "q4k", true
				a, err := decoder.FitQueryAvailable(src, direct, 1<<40)
				if err != nil || a.NeedBytes < 6<<30 {
					t.Fatalf("VOID: the direct load needs %d bytes (%v), too few to separate the guards", a.NeedBytes, err)
				}
				avail := a.NeedBytes * 10 / 8 // the direct guard allows 70% of it
				t.Cleanup(decoder.SetHostRAMAvailableForTest(avail))
				if a, err = decoder.FitQuery(src, direct); err != nil || a.Fits {
					t.Fatalf("VOID: the direct load fits %d bytes (%v)", avail, err)
				}

				p, err := Plan(req)
				if err != nil {
					t.Fatal(err)
				}
				want := decoder.SidecarPath(src, c.quant, backend, true)
				if p.Build != want || p.Opts.Quant != c.quant {
					t.Errorf("Plan builds %q at %s, want the sidecar %q at %s", p.Build, p.Opts.Quant, want, c.quant)
				}
				if !slices.ContainsFunc(p.Notes, func(n string) bool { return strings.Contains(n, "through its --quant "+c.quant+" sidecar") }) {
					t.Errorf("Plan's notes do not name the sidecar: %q", p.Notes)
				}
				res, err := Load(context.Background(), req)
				if err != nil {
					t.Fatalf("Load: %v", err)
				}
				res.Model.Close()
				if res.LoadPath != want {
					t.Errorf("Load opened %s, want %s", res.LoadPath, want)
				}
				if p, err = Plan(req); err != nil || p.LoadPath != want {
					t.Errorf("with the sidecar built Plan opens %s (%v), want %s", p.LoadPath, err, want)
				}

				for _, o := range []struct {
					name  string
					avail int64
				}{{"room for the direct load", a.NeedBytes * 2}, {"room for neither", 1 << 30}} {
					restore := decoder.SetHostRAMAvailableForTest(o.avail)
					p, err := Plan(req)
					restore()
					if err != nil || p.LoadPath != src || p.Opts.Quant != "q4k" || p.Build != "" {
						t.Errorf("%s: Plan opens %s at %s, build %q (%v), want the .gguf directly at q4k", o.name, p.LoadPath, p.Opts.Quant, p.Build, err)
					}
				}
			})
		}
	}
}

// With memory to spare, a default load of a Q4_K .gguf opens the file itself on CUDA and builds the int4 sidecar on Metal,
// where int4 decodes faster. A family whose safe default already is q4k opens the file on both. A file whose rows Q4_K's blocks do
// not divide keeps the int4 sidecar on CUDA too, with a note naming the width.
func TestPlan_defaultQ4KGGUFPerBackend(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	t.Cleanup(decoder.SetHostRAMAvailableForTest(1 << 40))
	for _, c := range []struct {
		arch, backend, quant string
		sidecar              bool
	}{
		{"llama", "metal", "int4", true},
		{"llama", "cuda", "q4k", false},
		{"phi3", "metal", "q4k", false},
		{"phi3", "cuda", "q4k", false},
		{"narrow", "metal", "int4", true},
		{"narrow", "cuda", "int4", true},
	} {
		t.Run(c.arch+"/"+c.backend, func(t *testing.T) {
			narrow := c.arch == "narrow"
			var src string
			if narrow {
				src = longSource(t, "llama", 4096, decoder.WriteNarrowQ4KTinyGGUFForTest)
			} else {
				src = longQ4KSource(t, c.arch, 4096)
			}
			p, err := Plan(Request{Spec: src, Opts: decoder.Options{Backend: c.backend, Quant: "int4", ResidentContext: 256,
				NativeExperts: true, NativeExpertsDefault: true, EmbedInt4: true, EmbedInt4Default: true}})
			if err != nil {
				t.Fatal(err)
			}
			want := ""
			if c.sidecar {
				want = decoder.SidecarPath(src, c.quant, c.backend, true)
			}
			if p.Opts.Quant != c.quant || p.Build != want {
				t.Errorf("Plan loads at %s and builds %q, want %s and %q", p.Opts.Quant, p.Build, c.quant, want)
			}
			noted := slices.ContainsFunc(p.Notes, func(n string) bool { return strings.Contains(n, "128 weights wide") })
			if noted != (narrow && c.backend == "cuda") {
				t.Errorf("Plan's notes: %q; want the row width named only for the narrow file on CUDA", p.Notes)
			}
		})
	}
}
