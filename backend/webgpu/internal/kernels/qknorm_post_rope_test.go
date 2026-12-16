//go:build gpu

package kernels

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// TestQKNormPostRoPE_chainCPUParity verifies the post-RoPE QK-norm dispatch chain used by DecodeRunner for K
// (in-place rope -> per-head qkNorm -> kvStore) against a CPU reference at pos > 0 with non-uniform norm weights,
// and confirms the output differs from pre-RoPE QK-norm order.
func TestQKNormPostRoPE_chainCPUParity(t *testing.T) {
	ctx := newOrSkipHW(t)
	defer ctx.Close()
	for _, fn := range []func() error{ctx.ensureAttn, ctx.ensureQKNorm} {
		if err := fn(); err != nil {
			t.Fatal(err)
		}
	}

	const (
		nKV     = 2
		headDim = 16
		half    = headDim / 2
		kvDim   = nKV * headDim
		pos     = 7
		maxLen  = 16
		eps     = float32(1e-5)
	)
	rng := rand.New(rand.NewPCG(42, 7))
	kIn := make([]float32, kvDim)
	wgt := make([]float32, headDim)
	invFreq := make([]float32, half)
	for i := range kIn {
		kIn[i] = float32(rng.NormFloat64())
	}
	for d := range headDim {
		// Distinct weights across the (d, d+half) rotary pair so RoPE and QK-norm do not commute.
		wgt[d] = 0.4 + 0.15*float32(d)
	}
	for d := range half {
		invFreq[d] = float32(1.0 / math.Pow(10000.0, float64(2*d)/float64(headDim)))
	}

	cpuRope := func(v []float32) []float32 {
		out := append([]float32(nil), v...)
		for h := range nKV {
			off := h * headDim
			for d := range half {
				theta := float64(pos) * float64(invFreq[d])
				c, s := float32(math.Cos(theta)), float32(math.Sin(theta))
				x1, x2 := out[off+d], out[off+half+d]
				out[off+d] = x1*c - x2*s
				out[off+half+d] = x2*c + x1*s
			}
		}
		return out
	}
	cpuNorm := func(v []float32) []float32 {
		out := append([]float32(nil), v...)
		for h := range nKV {
			off := h * headDim
			var ss float64
			for d := range headDim {
				ss += float64(out[off+d]) * float64(out[off+d])
			}
			inv := float32(1.0 / math.Sqrt(ss/float64(headDim)+float64(eps)))
			for d := range headDim {
				out[off+d] = out[off+d] * inv * wgt[d]
			}
		}
		return out
	}

	wantPost := cpuNorm(cpuRope(kIn))
	wantPre := cpuRope(cpuNorm(kIn))

	var orderDiff float64
	for i := range wantPost {
		orderDiff = math.Max(orderDiff, math.Abs(float64(wantPost[i]-wantPre[i])))
	}
	if orderDiff < 0.05 {
		t.Fatalf("non-vacuity: pre-RoPE and post-RoPE differ by only %g", orderDiff)
	}

	kb, err := ctx.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes(kIn), Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopySrc,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer kb.Release()
	invB, err := ctx.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes(invFreq), Usage: wgpu.BufferUsageStorage,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer invB.Release()
	wb, err := ctx.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes(wgt), Usage: wgpu.BufferUsageStorage,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer wb.Release()
	kCache, err := ctx.device.TryCreateBuffer(&wgpu.BufferDescriptor{
		Size: uint64(maxLen * kvDim * 4), Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopySrc,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer kCache.Release()

	// Uniforms matching decodeRunnerBuild's ropeKUniFor, qkNorm, and vStoreUni.
	ropeUni, err := ctx.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes([]uint32{nKV, headDim, half, pos, F32bits(1), pos * kvDim, nKV, pos}),
		Usage:    wgpu.BufferUsageUniform,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer ropeUni.Release()
	normUni, err := ctx.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes([]uint32{nKV, headDim, F32bits(eps), 0}),
		Usage:    wgpu.BufferUsageUniform,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer normUni.Release()
	storeUni, err := ctx.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes([]uint32{kvDim, pos * kvDim, 0, 0}),
		Usage:    wgpu.BufferUsageUniform,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer storeUni.Release()

	bgRope, err := ctx.device.TryCreateBindGroup(&wgpu.BindGroupDescriptor{
		Layout: ctx.ropeLayout,
		Entries: []wgpu.BindGroupEntry{
			{Binding: 0, Buffer: kb, Size: kb.GetSize()},
			{Binding: 1, Buffer: invB, Size: invB.GetSize()},
			{Binding: 2, Buffer: ropeUni, Size: ropeUni.GetSize()},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer bgRope.Release()
	bgNorm, err := ctx.device.TryCreateBindGroup(&wgpu.BindGroupDescriptor{
		Layout: ctx.qkNormLayout,
		Entries: []wgpu.BindGroupEntry{
			{Binding: 0, Buffer: kb, Size: kb.GetSize()},
			{Binding: 1, Buffer: wb, Size: wb.GetSize()},
			{Binding: 2, Buffer: normUni, Size: normUni.GetSize()},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer bgNorm.Release()
	bgStore, err := ctx.device.TryCreateBindGroup(&wgpu.BindGroupDescriptor{
		Layout: ctx.kvStoreLayout,
		Entries: []wgpu.BindGroupEntry{
			{Binding: 0, Buffer: kb, Size: kb.GetSize()},
			{Binding: 1, Buffer: kCache, Size: kCache.GetSize()},
			{Binding: 2, Buffer: storeUni, Size: storeUni.GetSize()},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer bgStore.Release()

	stag, err := ctx.device.TryCreateBuffer(&wgpu.BufferDescriptor{
		Size: uint64(kvDim * 4), Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer stag.Release()

	enc, err := ctx.device.TryCreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	pass := enc.BeginComputePass(nil)
	pass.SetPipeline(ctx.ropePipeline)
	pass.SetBindGroup(0, bgRope, nil)
	pass.DispatchWorkgroups(uint32(nKV*half+63)/64, 1, 1)
	pass.SetPipeline(ctx.qkNormPipeline)
	pass.SetBindGroup(0, bgNorm, nil)
	pass.DispatchWorkgroups(nKV, 1, 1)
	pass.SetPipeline(ctx.kvStorePipeline)
	pass.SetBindGroup(0, bgStore, nil)
	pass.DispatchWorkgroups(uint32(kvDim+63)/64, 1, 1)
	if err := pass.TryEnd(); err != nil {
		t.Fatal(err)
	}
	pass.Release()
	if err := enc.TryCopyBufferToBuffer(kCache, uint64(pos*kvDim*4), stag, 0, uint64(kvDim*4)); err != nil {
		t.Fatal(err)
	}
	cmd, err := enc.TryFinish(nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx.queue.Submit(cmd)
	cmd.Release()
	enc.Release()

	st := wgpu.MapAsyncStatus(0)
	if err := stag.TryMapAsync(wgpu.MapModeRead, 0, uint64(kvDim*4), func(s wgpu.MapAsyncStatus) { st = s }); err != nil {
		t.Fatal(err)
	}
	ctx.device.Poll(true, nil)
	if st != wgpu.MapAsyncStatusSuccess {
		t.Fatalf("map staging buffer: status %v", st)
	}
	got := append([]float32(nil), wgpu.FromBytes[float32](stag.GetMappedRange(0, uint(kvDim*4)))...)
	stag.Unmap()

	var maxPostErr, maxPreErr float64
	for i := range wantPost {
		maxPostErr = math.Max(maxPostErr, math.Abs(float64(got[i]-wantPost[i])))
		maxPreErr = math.Max(maxPreErr, math.Abs(float64(got[i]-wantPre[i])))
	}
	t.Logf("maxAbs vs post-RoPE CPU = %.3g, vs pre-RoPE CPU = %.3g", maxPostErr, maxPreErr)
	if maxPostErr > 1e-5 {
		t.Errorf("post-RoPE chain differs from CPU reference: maxAbs %.3g > 1e-5", maxPostErr)
	}
	if maxPreErr < 0.05 {
		t.Errorf("output matches pre-RoPE order too closely: maxAbs %.3g", maxPreErr)
	}
}
