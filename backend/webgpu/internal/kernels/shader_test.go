//go:build gpu

package kernels

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/shadermod"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"

	"github.com/oliverbestmann/webgpu/wgpu"
)

func TestBareLoopsFor(t *testing.T) {
	for _, c := range []struct {
		backend wgpu.BackendType
		vendor  uint32
		want    bool
	}{
		{wgpu.BackendTypeVulkan, vendorNVIDIA, true}, {wgpu.BackendTypeVulkan, vendorIntel, false},
		{wgpu.BackendTypeVulkan, 0x1002, false}, {wgpu.BackendTypeMetal, 0, false}, {wgpu.BackendTypeD3D12, vendorNVIDIA, false},
	} {
		if got := bareLoopsFor(c.backend, c.vendor); got != c.want {
			t.Errorf("%v vendor %#x: %v, want %v", c.backend, c.vendor, got, c.want)
		}
	}
}

// The unwrapped call works against the binding this module pins, on every adapter: the module it returns runs a looping
// shader to the right answer, and out-of-bounds reads stay defined. A binding whose handles moved gives nil here.
func TestWithoutLoopGuards_runs(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	const src = `
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: vec4<u32>;
@compute @workgroup_size(1)
fn main() {
    var s = 0u;
    for (var i = 0u; i < p.x; i = i + 1u) { s = s + a[i]; }
    out[0] = s;
    out[1] = select(0u, 1u, a[p.y] <= 7u);
}`
	sm := shadermod.WithoutLoopGuards(c.device, "bare-loop-test", src)
	if sm == nil {
		t.Fatal("no module: the binding's device or shader type is not laid out as shadermod expects")
	}
	defer sm.Release()
	pl, err := c.device.TryCreateComputePipeline(&wgpu.ComputePipelineDescriptor{
		Label: "bare-loop-test", Compute: wgpu.ProgrammableStageDescriptor{Module: sm, EntryPoint: "main"},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer pl.Release()
	ly := pl.GetBindGroupLayout(0)
	defer ly.Release()
	in, err := c.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes([]uint32{1, 2, 3, 4, 5, 6, 7, 7}), Usage: wgpu.BufferUsageStorage})
	if err != nil {
		t.Fatal(err)
	}
	defer in.Release()
	got := w4Encode(t, c, 2, func(dst *wgpu.Buffer, uni func([]uint32) *wgpu.Buffer, bind func(*wgpu.BindGroupLayout, ...*wgpu.Buffer) *wgpu.BindGroup, disp func(*wgpu.ComputePipeline, *wgpu.BindGroup, uint32, uint32)) {
		disp(pl, bind(ly, in, dst, uni([]uint32{8, 1 << 28, 0, 0})), 1, 1)
	})
	if F32bits(got[0]) != 35 || F32bits(got[1]) != 1 {
		t.Errorf("sum %d and in-bounds flag %d, want 35 and 1", F32bits(got[0]), F32bits(got[1]))
	}
}

var (
	wgslFor  = regexp.MustCompile(`for \(([^;{}]*); *([^;{}]*); *([^{}]*?)\) *\{`)
	wgslLoop = regexp.MustCompile(`(^|\W)(loop|while)\W`)
	wgslStep = regexp.MustCompile(`^(\w+) = (\w+) (?:(\+|>>) \S.*|(/) [2-9]u)$`)
	wgslExit = regexp.MustCompile(`if \(\(?(\w+) [^{}]*\) \{ break; \}`)
)

// loopEndless returns why the loops of a WGSL text may not end, or "" when each one steps the value its exit tests: a for
// loop that adds toward an upper bound or shifts or divides down to zero, or a loop whose body breaks on a value it then reassigns.
func loopEndless(src string) string {
	for _, m := range wgslFor.FindAllStringSubmatch(src, -1) {
		cond, step := strings.TrimSpace(m[2]), wgslStep.FindStringSubmatch(strings.TrimSpace(m[3]))
		switch {
		case step == nil || step[1] != step[2] || !strings.HasPrefix(cond, step[1]+" "):
			return m[0] + ": the step does not move the value the condition tests"
		case step[3] == "+" && !strings.Contains(cond, "<"), step[3] != "+" && !strings.HasSuffix(cond, "> 0u"):
			return m[0] + ": the step moves away from the bound"
		}
	}
	for _, at := range wgslLoop.FindAllStringIndex(src, -1) {
		open := strings.IndexByte(src[at[0]:], '{')
		if open < 0 {
			return "a loop with no body"
		}
		body, depth := src[at[0]+open:], 0
		for i, r := range body {
			if r == '{' {
				depth++
			} else if r == '}' {
				if depth--; depth == 0 {
					body = body[:i]
					break
				}
			}
		}
		exit := wgslExit.FindStringSubmatchIndex(body)
		if exit == nil {
			return "a loop with no exit test: " + strings.TrimSpace(body[:min(len(body), 80)])
		}
		v := body[exit[2]:exit[3]]
		if !regexp.MustCompile(`\W` + v + ` = `).MatchString(body[exit[1]:]) {
			return "a loop that never changes " + v + ", which its exit tests"
		}
	}
	return ""
}

// Every loop in this module's WGSL ends by itself: newShader leaves out the counter that would stop one that does not.
func TestShaderLoops_end(t *testing.T) {
	loops := 0
	raw := regexp.MustCompile("(?s)`[^`]*`")
	for _, dir := range []string{".", "../wgsl", "../towers"} {
		files, err := filepath.Glob(filepath.Join(dir, "*.go"))
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range slices.DeleteFunc(files, func(f string) bool { return strings.HasSuffix(f, "_test.go") }) {
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			for _, s := range raw.FindAllString(string(b), -1) {
				s = regexp.MustCompile(`//[^\n]*`).ReplaceAllString(s, "")
				loops += len(wgslFor.FindAllString(s, -1)) + len(wgslLoop.FindAllString(s, -1))
				if why := loopEndless(s); why != "" {
					t.Errorf("%s: %s", f, why)
				}
			}
		}
	}
	// A generated kernel's loops can open in one literal and close in another, so its whole text is read too.
	for _, f := range append(wgsl.W4TiledForms(), wgsl.W4InOrderForms()...) {
		if why := loopEndless(wgsl.MatmulTiledW4A8(f)); why != "" {
			t.Errorf("tiled int4 %s: %s", f, why)
		}
	}
	for hd := range 129 {
		if !wgsl.AttnRowBlockTakes(hd) {
			continue
		}
		for _, rows := range []int{4, 8, 16} {
			if why := loopEndless(wgsl.AttnRowBlockShaderWGSL(hd, rows)); why != "" {
				t.Errorf("block attention, %d floats a head, %d rows a block: %s", hd, rows, why)
			}
		}
	}
	if loops < 200 {
		t.Errorf("found %d loops: the scan is not reading the shaders", loops)
	}
	if why := loopEndless("for (var i = 64u; i > 0u; i = i / 2u) { }"); why != "" {
		t.Error(why)
	}
	for name, src := range map[string]string{
		"a step on another value":   "for (var i = 0u; i < n; j = j + 1u) { }",
		"a step away from zero":     "for (var i = 8u; i > 0u; i = i + 1u) { }",
		"a step that divides by 1":  "for (var i = 8u; i > 0u; i = i / 1u) { }",
		"a division toward a top":   "for (var i = 8u; i < 9u; i = i / 2u) { }",
		"a loop with no exit":       "loop { x = x + 1u; }",
		"an exit value never moved": "loop { if (s == 0u) { break; } x = x + 1u; }",
	} {
		if loopEndless(src) == "" {
			t.Errorf("%s: not caught", name)
		}
	}
}
