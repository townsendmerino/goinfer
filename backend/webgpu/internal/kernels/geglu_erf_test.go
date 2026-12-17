//go:build gpu

package kernels

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
)

func geluErfRef(x float64) float64 {
	return 0.5 * x * (1 + math.Erf(x/math.Sqrt2))
}

func runGatedQuantKernel(t *testing.T, ctx *Context, pl *wgpu.ComputePipeline, ly *wgpu.BindGroupLayout, gate, up []float32, nScales int) ([]int8, []float32) {
	t.Helper()
	n := len(gate)
	kp := PadK32(n)
	dev := ctx.device
	stor := wgpu.BufferUsageStorage
	mb := mustVal[*wgpu.Buffer](t)
	mbg := mustVal[*wgpu.BindGroup](t)
	menc := mustVal[*wgpu.CommandEncoder](t)
	mcmd := mustVal[*wgpu.CommandBuffer](t)

	gB := mb(dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(gate), Usage: stor}))
	uB := mb(dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(up), Usage: stor}))
	qB := mb(dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: uint64(kp), Usage: stor | wgpu.BufferUsageCopySrc}))
	sBytes := uint64(nScales * 4)
	sB := mb(dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: sBytes, Usage: stor | wgpu.BufferUsageCopySrc}))
	pB := mb(dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes([]uint32{uint32(n), uint32(kp), 0, 0}),
		Usage:    wgpu.BufferUsageUniform,
	}))
	qStag := mb(dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: uint64(kp), Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst}))
	sStag := mb(dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: sBytes, Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst}))
	bg := mbg(dev.TryCreateBindGroup(&wgpu.BindGroupDescriptor{
		Layout: ly,
		Entries: []wgpu.BindGroupEntry{
			{Binding: 0, Buffer: gB, Size: gB.GetSize()},
			{Binding: 1, Buffer: uB, Size: uB.GetSize()},
			{Binding: 2, Buffer: qB, Size: qB.GetSize()},
			{Binding: 3, Buffer: sB, Size: sB.GetSize()},
			{Binding: 4, Buffer: pB, Size: pB.GetSize()},
		},
	}))
	enc := menc(dev.TryCreateCommandEncoder(nil))
	pass := enc.BeginComputePass(nil)
	pass.SetPipeline(pl)
	pass.SetBindGroup(0, bg, nil)
	pass.DispatchWorkgroups(1, 1, 1)
	mustOK(t, pass.TryEnd())
	pass.Release()
	mustOK(t, enc.TryCopyBufferToBuffer(qB, 0, qStag, 0, uint64(kp)))
	mustOK(t, enc.TryCopyBufferToBuffer(sB, 0, sStag, 0, sBytes))
	cmd := mcmd(enc.TryFinish(nil))
	ctx.queue.Submit(cmd)
	cmd.Release()
	enc.Release()
	bg.Release()

	var stQ, stS wgpu.MapAsyncStatus
	mustOK(t, qStag.TryMapAsync(wgpu.MapModeRead, 0, uint64(kp), func(s wgpu.MapAsyncStatus) { stQ = s }))
	mustOK(t, sStag.TryMapAsync(wgpu.MapModeRead, 0, sBytes, func(s wgpu.MapAsyncStatus) { stS = s }))
	dev.Poll(true, nil)
	if stQ != wgpu.MapAsyncStatusSuccess || stS != wgpu.MapAsyncStatusSuccess {
		t.Fatalf("map failed: q=%v s=%v", stQ, stS)
	}
	rawQ := qStag.GetMappedRange(0, uint(kp))
	outQ := make([]int8, kp)
	for i, b := range rawQ {
		outQ[i] = int8(b)
	}
	outS := append([]float32(nil), wgpu.FromBytes[float32](sStag.GetMappedRange(0, uint(sBytes)))...)
	mustOK(t, qStag.TryUnmap())
	mustOK(t, sStag.TryUnmap())
	for _, buf := range []*wgpu.Buffer{gB, uB, qB, sB, pB, qStag, sStag} {
		buf.Release()
	}
	return outQ, outS
}

// TestGegluErfQuant verifies GegluErfQuantWGSL against an exact float64 erf reference across
// small, non-multiple-of-64, multi-stride, large-magnitude, and all-zero inputs.
func TestGegluErfQuant(t *testing.T) {
	ctx := newOrSkip(t)
	defer ctx.Close()
	mustOK(t, ctx.ensureGegluErfQuant())

	for _, n := range []int{32, 64, 77, 128, 193, 512} {
		gate := make([]float32, n)
		up := make([]float32, n)
		for i := range n {
			gate[i] = float32(math.Sin(float64(i)*0.37+0.2) * 3.5)
			up[i] = float32(math.Cos(float64(i)*0.23-0.5) * 1.8)
		}
		if n >= 64 {
			gate[0], up[0] = 20.0, 1.0
			gate[1], up[1] = -20.0, 1.0
		}
		gotQ, gotSs := runGatedQuantKernel(t, ctx, ctx.gegluErfQuant.pl, ctx.gegluErfQuant.ly, gate, up, 1)
		gotS := gotSs[0]
		ref := make([]float64, n)
		var mx float64
		for i := range n {
			ref[i] = geluErfRef(float64(gate[i])) * float64(up[i])
			if a := math.Abs(ref[i]); a > mx {
				mx = a
			}
		}
		wantS := mx / 127.0
		if wantS == 0 {
			wantS = 1
		}
		if math.Abs(float64(gotS)-wantS)/wantS > 1e-5 {
			t.Errorf("n=%d: scale got=%g want=%g", n, gotS, wantS)
		}
		for i := range n {
			wantQ := max(-127, min(127, int(math.Round(ref[i]/wantS))))
			if d := int(gotQ[i]) - wantQ; d < -1 || d > 1 {
				t.Errorf("n=%d idx=%d: q got=%d want=%d (gate=%g up=%g ref=%g)", n, i, gotQ[i], wantQ, gate[i], up[i], ref[i])
				break
			}
		}
		for i := n; i < len(gotQ); i++ {
			if gotQ[i] != 0 {
				t.Errorf("n=%d pad idx=%d: got=%d want 0", n, i, gotQ[i])
				break
			}
		}
	}

	// All-zero input: scale stays 1.0 and all codes are 0.
	zeros := make([]float32, 64)
	gotQ, gotSs := runGatedQuantKernel(t, ctx, ctx.gegluErfQuant.pl, ctx.gegluErfQuant.ly, zeros, zeros, 1)
	if gotSs[0] != 1.0 {
		t.Errorf("all-zero: scale=%g, want 1.0", gotSs[0])
	}
	for i, q := range gotQ {
		if q != 0 {
			t.Errorf("all-zero idx=%d: q=%d, want 0", i, q)
			break
		}
	}
}

// TestGegluErfQuantG32 verifies GegluErfQuantG32WGSL (per-32 activation scales) against exact
// float64 erf GELU across multiple groups, non-multiple-of-32 tails, and an all-zero group.
func TestGegluErfQuantG32(t *testing.T) {
	ctx := newOrSkip(t)
	defer ctx.Close()
	mustOK(t, ctx.ensureActG32())

	for _, n := range []int{32, 77, 128, 300} {
		kp := PadK32(n)
		ng := kp / 32
		gate := make([]float32, n)
		up := make([]float32, n)
		for i := range n {
			if n >= 64 && i >= 32 && i < 64 {
				continue // exercise the all-zero group convention
			}
			gate[i] = float32(math.Sin(float64(i)*0.41-0.3) * 4.0)
			up[i] = float32(math.Cos(float64(i)*0.19+0.4) * 2.0)
		}
		gotQ, gotS := runGatedQuantKernel(t, ctx, ctx.actG32.gegluErfQuant.pl, ctx.actG32.gegluErfQuant.ly, gate, up, ng)
		for g := range ng {
			var mx float64
			vals := make([]float64, 32)
			for j := range 32 {
				k := g*32 + j
				if k < n {
					vals[j] = geluErfRef(float64(gate[k])) * float64(up[k])
					if a := math.Abs(vals[j]); a > mx {
						mx = a
					}
				}
			}
			wantS := mx / 127.0
			if wantS == 0 {
				if gotS[g] != 0 {
					t.Errorf("n=%d g=%d: zero-group scale got=%g want 0", n, g, gotS[g])
				}
				continue
			}
			if math.Abs(float64(gotS[g])-wantS)/wantS > 1e-5 {
				t.Errorf("n=%d g=%d: scale got=%g want=%g", n, g, gotS[g], wantS)
			}
			for j := range 32 {
				k := g*32 + j
				wantQ := 0
				if k < n {
					wantQ = max(-127, min(127, int(math.Round(vals[j]/wantS))))
				}
				if d := int(gotQ[k]) - wantQ; d < -1 || d > 1 {
					t.Errorf("n=%d k=%d: q got=%d want=%d", n, k, gotQ[k], wantQ)
					break
				}
			}
		}
	}
}

// TestRunModelToPrefill_declinesGatedGELUErf verifies that batched prefill accepts a valid
// minimal dense model and declines the same model when GatedGELUErf is set.
func TestRunModelToPrefill_declinesGatedGELUErf(t *testing.T) {
	w := &ResidentW8A8{}
	rm := RunModel{
		LmHead: w,
		Layers: []RunLayer{{Q: w, K: w, V: w, O: w, Gate: w, Up: w, Down: w}},
	}
	if _, _, ok := RunModelToPrefill(&rm, 64); !ok {
		t.Fatal("RunModelToPrefill declined minimal dense model; want accept")
	}
	rm.GatedGELUErf = true
	if _, _, ok := RunModelToPrefill(&rm, 64); ok {
		t.Fatal("RunModelToPrefill accepted GatedGELUErf model; want decline")
	}
}

// TestRunModelToPrefill_declinesMixedPartialRoPE verifies that a mixed-RoPE-length model where
// one layer overrides Ghd/Ghalf to full rotation and another layer inherits a partial model RopeHalf
// is declined by batched prefill.
func TestRunModelToPrefill_declinesMixedPartialRoPE(t *testing.T) {
	w := &ResidentW8A8{}
	rm := RunModel{
		LmHead:   w,
		RopeHalf: 32,
		Layers: []RunLayer{
			{Q: w, K: w, V: w, O: w, Gate: w, Up: w, Down: w, Ghd: 64, GnKV: 2, Ghalf: 32},
			{Q: w, K: w, V: w, O: w, Gate: w, Up: w, Down: w},
		},
	}
	if _, _, ok := RunModelToPrefill(&rm, 64); !ok {
		t.Fatal("RunModelToPrefill declined full-rotation mixed geometry model; want accept")
	}
	rm.RopeHalf = 8
	if _, _, ok := RunModelToPrefill(&rm, 64); ok {
		t.Fatal("RunModelToPrefill accepted model with partial RopeHalf on an un-overridden layer; want decline")
	}
}

// TestValidateDecodeModel_gatedGELUErfAndInvFreq covers validateDecodeModel's guards on
// GatedGELUErf conflicts and undersized per-layer InvFreq buffers.
func TestValidateDecodeModel_gatedGELUErfAndInvFreq(t *testing.T) {
	ctx := newOrSkip(t)
	defer ctx.Close()

	invFull, err := ctx.UploadF32(make([]float32, 16))
	if err != nil {
		t.Fatalf("upload invFull: %v", err)
	}
	defer invFull.Close()
	invPartial, err := ctx.UploadF32(make([]float32, 4))
	if err != nil {
		t.Fatalf("upload invPartial: %v", err)
	}
	defer invPartial.Close()

	valid := RunModel{
		GatedGELUErf: true,
		RopeHalf:     16,
		Layers: []RunLayer{
			{InvFreq: invFull.buf},
			{InvFreq: invPartial.buf, Ghd: 32, GnKV: 2, Ghalf: 4},
		},
	}
	if err := validateDecodeModel(valid, 32); err != nil {
		t.Fatalf("validateDecodeModel rejected valid mixed-RoPE GatedGELUErf model: %v", err)
	}

	cases := []struct {
		name string
		edit func(*RunModel)
		want string
	}{
		{
			name: "GatedGELU and GatedGELUErf both set",
			edit: func(m *RunModel) { m.GatedGELU = true },
			want: "cannot both be set",
		},
		{
			name: "NonGatedMLP with GatedGELUErf",
			edit: func(m *RunModel) { m.NonGatedMLP = true; m.NonGatedGELUTanh = true },
			want: "invalid on a non-gated MLP",
		},
		{
			name: "undersized base InvFreq",
			edit: func(m *RunModel) { m.Layers[0].InvFreq = invPartial.buf },
			want: "smaller than rotary half 16",
		},
		{
			name: "undersized overridden InvFreq",
			edit: func(m *RunModel) { m.Layers[1].Ghalf = 16 },
			want: "smaller than rotary half 16",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := valid
			m.Layers = append([]RunLayer(nil), valid.Layers...)
			tc.edit(&m)
			err := validateDecodeModel(m, 32)
			if err == nil {
				t.Fatalf("validateDecodeModel accepted %s; want error containing %q", tc.name, tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("validateDecodeModel error = %q, want substring %q", err.Error(), tc.want)
			}
		})
	}
}

// gegluErfUpProbeWGSL wraps GegluErfQuantWGSL's own erf_approx and geglu_erf_up (cut from its source, so the probe runs the
// shipped text) in a kernel that writes geglu_erf_up(gate[i], 1) as f32, with no int8 quantize between it and the reference.
func gegluErfUpProbeWGSL(t *testing.T) string {
	t.Helper()
	src := wgsl.GegluErfQuantWGSL
	i, j := strings.Index(src, "fn erf_approx"), strings.Index(src, "@compute")
	if i < 0 || j < i || !strings.Contains(src[i:j], "fn geglu_erf_up") {
		t.Fatal("GegluErfQuantWGSL no longer defines erf_approx and geglu_erf_up before its entry point")
	}
	return `
@group(0) @binding(0) var<storage, read>       gate: array<f32>;
@group(0) @binding(1) var<storage, read_write> outv: array<f32>;
` + src[i:j] + `@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&gate)) { outv[gid.x] = geglu_erf_up(gate[gid.x], 1.0); }
}
`
}

// runF32Map compiles src (bindings: 0 = read input, 1 = read_write output of the same length) and returns its output on in.
func runF32Map(t *testing.T, ctx *Context, label, src string, in []float32) []float32 {
	t.Helper()
	_, pl, ly, err := ctx.mkPipeline(label, src)
	mustOK(t, err)
	dev, n := ctx.device, uint64(len(in)*4)
	mb := mustVal[*wgpu.Buffer](t)
	iB := mb(dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(in), Usage: wgpu.BufferUsageStorage}))
	oB := mb(dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: n, Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopySrc}))
	stag := mb(dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: n, Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst}))
	defer func() {
		for _, b := range []*wgpu.Buffer{iB, oB, stag} {
			b.Release()
		}
	}()
	bg := mustVal[*wgpu.BindGroup](t)(dev.TryCreateBindGroup(&wgpu.BindGroupDescriptor{
		Layout:  ly,
		Entries: []wgpu.BindGroupEntry{{Binding: 0, Buffer: iB, Size: n}, {Binding: 1, Buffer: oB, Size: n}},
	}))
	defer bg.Release()
	enc := mustVal[*wgpu.CommandEncoder](t)(dev.TryCreateCommandEncoder(nil))
	pass := enc.BeginComputePass(nil)
	pass.SetPipeline(pl)
	pass.SetBindGroup(0, bg, nil)
	pass.DispatchWorkgroups(uint32((len(in)+63)/64), 1, 1)
	mustOK(t, pass.TryEnd())
	pass.Release()
	mustOK(t, enc.TryCopyBufferToBuffer(oB, 0, stag, 0, n))
	cmd := mustVal[*wgpu.CommandBuffer](t)(enc.TryFinish(nil))
	ctx.queue.Submit(cmd)
	cmd.Release()
	enc.Release()
	var st wgpu.MapAsyncStatus
	mustOK(t, stag.TryMapAsync(wgpu.MapModeRead, 0, n, func(s wgpu.MapAsyncStatus) { st = s }))
	dev.Poll(true, nil)
	if st != wgpu.MapAsyncStatusSuccess {
		t.Fatalf("map failed: %v", st)
	}
	out := slices.Clone(wgpu.FromBytes[float32](stag.GetMappedRange(0, uint(n))))
	mustOK(t, stag.TryUnmap())
	return out
}

// TestGegluErfUp_matchesErf reads geglu_erf_up's f32 output directly against 0.5·x·(1+erf(x/√2)) over |x| in [0.5, 4], the
// range where erf and tanh GELU part by up to about 5e-4 (TestGegluErfQuant's int8 codes are one step in 127 of the row
// maximum, too coarse to tell them apart). The bound erfUpTol covers the A&S 7.1.26 erf's 1.5e-7 error times |x|/2 plus f32
// rounding. A tanh-GELU geglu_erf_up is planted and must exceed the bound by tanhMargin.
func TestGegluErfUp_matchesErf(t *testing.T) {
	ctx := newOrSkip(t)
	defer ctx.Close()
	const (
		erfUpTol   = 2e-6
		tanhMargin = 50 // the planted tanh's worst error must be at least tanhMargin × erfUpTol
	)
	var xs []float32
	for k := range 701 { // 0.5, 0.505, …, 4.0 on each side of zero
		x := float32(0.5 + 3.5*float64(k)/700)
		xs = append(xs, x, -x)
	}
	worst := func(out []float32) (e float64, at float32) {
		for i, x := range xs {
			if d := math.Abs(float64(out[i]) - geluErfRef(float64(x))); d > e {
				e, at = d, x
			}
		}
		return e, at
	}

	src := gegluErfUpProbeWGSL(t)
	e, at := worst(runF32Map(t, ctx, "geglu-erf-up-probe", src, xs))
	t.Logf("geglu_erf_up vs math.Erf over |x| in [0.5, 4]: worst abs error %.3g at x=%g (bound %g)", e, at, erfUpTol)
	if e > erfUpTol {
		t.Errorf("geglu_erf_up is off the exact erf GELU by %.3g at x=%g, over the bound %g", e, at, erfUpTol)
	}

	const erfLine = "fn geglu_erf_up(g: f32, u: f32) -> f32 { return 0.5 * g * (1.0 + erf_approx(g * 0.7071067811865475)) * u; }"
	const tanhLine = "fn geglu_erf_up(g: f32, u: f32) -> f32 { return 0.5 * g * (1.0 + tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u; }"
	if strings.Count(src, erfLine) != 1 {
		t.Fatalf("the planted text no longer matches geglu_erf_up in GegluErfQuantWGSL exactly once")
	}
	e, at = worst(runF32Map(t, ctx, "geglu-erf-up-probe-tanh", strings.Replace(src, erfLine, tanhLine, 1), xs))
	t.Logf("planted tanh GELU: worst abs error %.3g at x=%g", e, at)
	if e < tanhMargin*erfUpTol {
		t.Errorf("a tanh-GELU geglu_erf_up reads worst error %.3g, under %g×%g: the check does not tell erf from tanh", e, float64(tanhMargin), erfUpTol)
	}
}
