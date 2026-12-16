//go:build gpu

package kernels

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// TestLayerNormBiasQuant_parity verifies LayerNormBiasQuantWGSL against a float32 CPU reference on an odd width
// (non-multiple of 32) with non-zero weights and biases, and checks that a non-zero bias shifts the output relative to
// the bias-free LayerNormQuantWGSL.
func TestLayerNormBiasQuant_parity(t *testing.T) {
	ctx := newOrSkipHW(t)
	defer ctx.Close()
	if err := ctx.ensureLayerNorm(); err != nil {
		t.Fatal(err)
	}
	if err := ctx.ensureLayerNormBias(); err != nil {
		t.Fatal(err)
	}
	const H = 500 // non-multiple of 32 exercises padding
	const eps = float32(1e-5)
	kp := PadK32(H)
	rng := rand.New(rand.NewPCG(19, 23))
	x := make([]float32, H)
	w := make([]float32, H)
	b := make([]float32, H)
	for i := range H {
		x[i] = float32(rng.NormFloat64()*1.5 + 0.4)
		w[i] = float32(rng.NormFloat64()*0.3 + 1.0)
		b[i] = float32(rng.NormFloat64()*0.5 - 0.2)
	}

	run := func(bias []float32) ([]float32, float32) {
		dev := ctx.device
		stor := wgpu.BufferUsageStorage
		srcB, _ := dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(x), Usage: stor})
		wB, _ := dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(w), Usage: stor})
		qB, _ := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: uint64(kp), Usage: stor | wgpu.BufferUsageCopySrc})
		sB, _ := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: 4, Usage: stor | wgpu.BufferUsageCopySrc})
		pB, _ := dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
			Contents: wgpu.ToBytes([]uint32{uint32(H), F32bits(eps), 0, uint32(kp)}),
			Usage:    wgpu.BufferUsageUniform,
		})
		qStag, _ := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: uint64(kp), Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst})
		sStag, _ := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: 4, Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst})
		var bB *wgpu.Buffer
		var pl *wgpu.ComputePipeline
		var bg *wgpu.BindGroup
		if bias != nil {
			bB, _ = dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(bias), Usage: stor})
			pl = ctx.layerNormBiasQuant.pl
			bg, _ = dev.TryCreateBindGroup(&wgpu.BindGroupDescriptor{
				Layout: ctx.layerNormBiasQuant.ly,
				Entries: []wgpu.BindGroupEntry{
					{Binding: 0, Buffer: srcB, Size: srcB.GetSize()},
					{Binding: 1, Buffer: wB, Size: wB.GetSize()},
					{Binding: 2, Buffer: qB, Size: qB.GetSize()},
					{Binding: 3, Buffer: sB, Size: sB.GetSize()},
					{Binding: 4, Buffer: pB, Size: pB.GetSize()},
					{Binding: 5, Buffer: bB, Size: bB.GetSize()},
				},
			})
		} else {
			pl = ctx.layerNormQuant.pl
			bg, _ = dev.TryCreateBindGroup(&wgpu.BindGroupDescriptor{
				Layout: ctx.layerNormQuant.ly,
				Entries: []wgpu.BindGroupEntry{
					{Binding: 0, Buffer: srcB, Size: srcB.GetSize()},
					{Binding: 1, Buffer: wB, Size: wB.GetSize()},
					{Binding: 2, Buffer: qB, Size: qB.GetSize()},
					{Binding: 3, Buffer: sB, Size: sB.GetSize()},
					{Binding: 4, Buffer: pB, Size: pB.GetSize()},
				},
			})
		}
		enc, _ := dev.TryCreateCommandEncoder(nil)
		pass := enc.BeginComputePass(nil)
		pass.SetPipeline(pl)
		pass.SetBindGroup(0, bg, nil)
		pass.DispatchWorkgroups(1, 1, 1)
		pass.TryEnd()
		pass.Release()
		enc.TryCopyBufferToBuffer(qB, 0, qStag, 0, uint64(kp))
		enc.TryCopyBufferToBuffer(sB, 0, sStag, 0, 4)
		cmd, _ := enc.TryFinish(nil)
		ctx.queue.Submit(cmd)
		cmd.Release()
		enc.Release()
		bg.Release()

		var stQ, stS wgpu.MapAsyncStatus
		qStag.TryMapAsync(wgpu.MapModeRead, 0, uint64(kp), func(s wgpu.MapAsyncStatus) { stQ = s })
		sStag.TryMapAsync(wgpu.MapModeRead, 0, 4, func(s wgpu.MapAsyncStatus) { stS = s })
		dev.Poll(true, nil)
		if stQ != wgpu.MapAsyncStatusSuccess || stS != wgpu.MapAsyncStatusSuccess {
			t.Fatalf("map failed: q=%v s=%v", stQ, stS)
		}
		qBytes := append([]byte(nil), qStag.GetMappedRange(0, uint(kp))...)
		scale := wgpu.FromBytes[float32](sStag.GetMappedRange(0, 4))[0]
		qStag.TryUnmap()
		sStag.TryUnmap()
		for _, buf := range []*wgpu.Buffer{srcB, wB, qB, sB, pB, qStag, sStag, bB} {
			if buf != nil {
				buf.Release()
			}
		}
		deq := make([]float32, H)
		for i := range H {
			deq[i] = float32(int8(qBytes[i])) * scale
		}
		return deq, scale
	}

	// CPU float32 reference: (x - mean) * inv * w + b.
	var sum float64
	for _, v := range x {
		sum += float64(v)
	}
	mean := sum / H
	var vsum float64
	for _, v := range x {
		d := float64(v) - mean
		vsum += d * d
	}
	inv := 1.0 / math.Sqrt(vsum/H+float64(eps))
	want := make([]float32, H)
	var maxAbs float64
	for i := range H {
		val := (float64(x[i])-mean)*inv*float64(w[i]) + float64(b[i])
		want[i] = float32(val)
		if a := math.Abs(val); a > maxAbs {
			maxAbs = a
		}
	}
	wantScale := float32(maxAbs / 127.0)

	got, gotScale := run(b)
	if math.Abs(float64(gotScale-wantScale)) > 1e-4*float64(wantScale) {
		t.Errorf("scale mismatch: got %.6g want %.6g", gotScale, wantScale)
	}
	var maxErr float64
	for i := range H {
		if d := math.Abs(float64(got[i] - want[i])); d > maxErr {
			maxErr = d
		}
	}
	// int8 rounding error is bounded by ~0.55 * scale.
	if maxErr > 0.6*float64(wantScale) {
		t.Errorf("LayerNormBiasQuant max abs err %.6g > 0.6*scale (%.6g)", maxErr, 0.6*float64(wantScale))
	}

	// Verify bias-free output differs substantially from biased output.
	gotNoBias, _ := run(nil)
	var diff float64
	for i := range H {
		if d := math.Abs(float64(got[i] - gotNoBias[i])); d > diff {
			diff = d
		}
	}
	if diff < 0.2 {
		t.Errorf("expected non-zero bias to shift LayerNorm output, max diff %.6g", diff)
	}
}

// TestGeluTanhQuant_parity verifies GeluTanhQuantWGSL against float32 gelu_tanh on an odd width, including negative,
// zero, positive, and large |x| > 15 inputs that exercise the tanh clamp.
func TestGeluTanhQuant_parity(t *testing.T) {
	ctx := newOrSkipHW(t)
	defer ctx.Close()
	if err := ctx.ensureGeluTanhQuant(); err != nil {
		t.Fatal(err)
	}
	const N = 1400 // non-multiple of 32
	kp := PadK32(N)
	rng := rand.New(rand.NewPCG(31, 37))
	up := make([]float32, N)
	for i := range N {
		up[i] = float32(rng.NormFloat64() * 3.0)
	}
	// Pin extreme values to exercise the ±15 tanh clamp and negative lobe.
	up[0], up[1], up[2], up[3] = -25.0, -0.7, 0.0, 25.0

	dev := ctx.device
	stor := wgpu.BufferUsageStorage
	upB, _ := dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(up), Usage: stor})
	qB, _ := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: uint64(kp), Usage: stor | wgpu.BufferUsageCopySrc})
	sB, _ := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: 4, Usage: stor | wgpu.BufferUsageCopySrc})
	pB, _ := dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes([]uint32{uint32(N), uint32(kp), 0, 0}),
		Usage:    wgpu.BufferUsageUniform,
	})
	qStag, _ := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: uint64(kp), Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst})
	sStag, _ := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: 4, Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst})
	bg, _ := dev.TryCreateBindGroup(&wgpu.BindGroupDescriptor{
		Layout: ctx.geluTanhQuant.ly,
		Entries: []wgpu.BindGroupEntry{
			{Binding: 0, Buffer: upB, Size: upB.GetSize()},
			{Binding: 1, Buffer: qB, Size: qB.GetSize()},
			{Binding: 2, Buffer: sB, Size: sB.GetSize()},
			{Binding: 3, Buffer: pB, Size: pB.GetSize()},
		},
	})
	enc, _ := dev.TryCreateCommandEncoder(nil)
	pass := enc.BeginComputePass(nil)
	pass.SetPipeline(ctx.geluTanhQuant.pl)
	pass.SetBindGroup(0, bg, nil)
	pass.DispatchWorkgroups(1, 1, 1)
	pass.TryEnd()
	pass.Release()
	enc.TryCopyBufferToBuffer(qB, 0, qStag, 0, uint64(kp))
	enc.TryCopyBufferToBuffer(sB, 0, sStag, 0, 4)
	cmd, _ := enc.TryFinish(nil)
	ctx.queue.Submit(cmd)
	cmd.Release()
	enc.Release()
	bg.Release()

	var stQ, stS wgpu.MapAsyncStatus
	qStag.TryMapAsync(wgpu.MapModeRead, 0, uint64(kp), func(s wgpu.MapAsyncStatus) { stQ = s })
	sStag.TryMapAsync(wgpu.MapModeRead, 0, 4, func(s wgpu.MapAsyncStatus) { stS = s })
	dev.Poll(true, nil)
	if stQ != wgpu.MapAsyncStatusSuccess || stS != wgpu.MapAsyncStatusSuccess {
		t.Fatalf("map failed: q=%v s=%v", stQ, stS)
	}
	qBytes := append([]byte(nil), qStag.GetMappedRange(0, uint(kp))...)
	scale := wgpu.FromBytes[float32](sStag.GetMappedRange(0, 4))[0]
	qStag.TryUnmap()
	sStag.TryUnmap()
	for _, buf := range []*wgpu.Buffer{upB, qB, sB, pB, qStag, sStag} {
		buf.Release()
	}

	geluTanh := func(x float64) float64 {
		a := 0.7978845608028654 * (x + 0.044715*x*x*x)
		return 0.5 * x * (1.0 + math.Tanh(a))
	}
	want := make([]float64, N)
	var maxAbs float64
	for i, v := range up {
		want[i] = geluTanh(float64(v))
		if a := math.Abs(want[i]); a > maxAbs {
			maxAbs = a
		}
	}
	wantScale := maxAbs / 127.0
	if math.Abs(float64(scale)-wantScale) > 1e-4*wantScale {
		t.Errorf("scale mismatch: got %.6g want %.6g", scale, wantScale)
	}
	var maxErr float64
	for i := range N {
		got := float64(int8(qBytes[i])) * float64(scale)
		if math.IsNaN(got) || math.IsInf(got, 0) {
			t.Fatalf("non-finite output at i=%d (up=%v): %v", i, up[i], got)
		}
		if d := math.Abs(got - want[i]); d > maxErr {
			maxErr = d
		}
	}
	if maxErr > 0.6*wantScale {
		t.Errorf("GeluTanhQuant max abs err %.6g > 0.6*scale (%.6g)", maxErr, 0.6*wantScale)
	}
}

// TestRunModelToPrefill_declinesNonGatedMLP verifies the batched prefill declines a non-gated MLP model even when
// LayerNorm is false.
func TestRunModelToPrefill_declinesNonGatedMLP(t *testing.T) {
	base := RunModel{LmHead: &ResidentW8A8{}}
	if _, _, ok := RunModelToPrefill(&base, 64); !ok {
		t.Fatal("plain dense baseline declined")
	}
	ng := base
	ng.NonGatedMLP = true
	ng.NonGatedGELUTanh = true
	if _, _, ok := RunModelToPrefill(&ng, 64); ok {
		t.Error("RunModelToPrefill admitted a non-gated MLP model")
	}
}
