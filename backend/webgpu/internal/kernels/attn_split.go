//go:build gpu

package kernels

import (
	"math"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// AttnSplitMinKeys is the depth, in cached keys, from which decode attention takes the split-KV lane (wgsl.AttnSplits) where
// it is on. Below it the exact key-split kernel runs, so a shorter context's output is that kernel's bit for bit.
const AttnSplitMinKeys = 2048

// AttnSplitOff is the split floor that keeps the exact kernel at every depth.
const AttnSplitOff = math.MaxInt

// attnSplitFloorFor is the lane's floor on an adapter. The lane rounds differently from the exact kernel, so it is on only
// where it passed its fidelity gate against the float32 model (docs/measurements/webgpu-larger-gates-2026-12).
func attnSplitFloorFor(backend wgpu.BackendType, vendor uint32) int {
	if backend == wgpu.BackendTypeMetal || backend == wgpu.BackendTypeVulkan && vendor == vendorNVIDIA {
		return AttnSplitMinKeys
	}
	return AttnSplitOff
}

// attnSplit is a Context's split-KV lane: its two pipelines and the depth it starts at.
type attnSplit struct {
	partials, merge tiledPipes
	minKeys         int
}

// ensureAttnSplit compiles the lane's two pipelines.
func (c *Context) ensureAttnSplit() error {
	for _, k := range []struct {
		dst        *tiledPipes
		label, src string
	}{
		{&c.attnSplit.partials, "attn-split", wgsl.AttnSplitShaderWGSL},
		{&c.attnSplit.merge, "attn-split-merge", wgsl.AttnSplitMergeShaderWGSL},
	} {
		if k.dst.Pl != nil {
			continue
		}
		sh, pl, layout, err := c.mkPipeline(k.label, k.src)
		if err != nil {
			return err
		}
		*k.dst = tiledPipes{sh: sh, Pl: pl, Layout: layout}
	}
	return nil
}

// stepLane says at which depths a plan's step is recorded.
type stepLane uint8

const (
	laneAlways  stepLane = iota
	laneShallow          // below the split-KV floor
	laneDeep             // from the floor on
)

// addAttention records decode attention for one layer: the exact kernel, and beside it the split-KV pair when the geometry
// can take the lane and the cache is deep enough to reach it. live picks one of the two by depth.
func (b *decodeRunnerBuild) addAttention(g *attnGeom, q, k, v, ctx, sinks, uni, hasSink *wgpu.Buffer) {
	pl, ly := b.c.attnKernel(g.hd, g.kvDim, b.m.KvF16)
	b.add(pl, b.bind(ly, q, k, v, ctx, sinks, uni, hasSink), uint32(b.nH), 1)
	if b.buildErr != nil || pl != b.c.attnKeysPipeline || k.GetSize()/uint64(4*g.kvDim) < uint64(b.c.attnSplit.minKeys) {
		return
	}
	if err := b.c.ensureAttnSplit(); err != nil {
		b.buildErr = err
		return
	}
	b.r.steps[len(b.r.steps)-1].lane = laneShallow
	defer b.inRole("attnSplit")()
	n := b.nH * wgsl.AttnSplits * wgsl.AttnSplitPartialWidth(g.hd)
	if b.splitPart[n] == nil {
		if b.splitPart == nil {
			b.splitPart = map[int]*wgpu.Buffer{}
		}
		b.splitPart[n] = b.storF(n) // one for the runner: a layer's partials are merged before the next layer writes its own
	}
	part := b.splitPart[n]
	sp, mg := b.c.attnSplit.partials, b.c.attnSplit.merge
	b.add(sp.Pl, b.bind(sp.Layout, q, k, v, part, sinks, uni, hasSink), uint32(b.nH), wgsl.AttnSplits)
	b.add(mg.Pl, b.bind(mg.Layout, part, ctx, uni), uint32((b.nH*g.hd+63)/64), 1)
	for i := range 2 {
		b.r.steps[len(b.r.steps)-1-i].lane = laneDeep
	}
	b.r.hasSplit = true
}

// setDepth picks the plan's lane for the token at position pos.
func (r *DecodeRunner) setDepth(pos int) { r.deep = r.hasSplit && pos+1 >= r.c.attnSplit.minKeys }

// live is the plan's steps at the depth setDepth last chose. The slice is reused by the next call.
func (r *DecodeRunner) live() []RunStep {
	if !r.hasSplit {
		return r.steps
	}
	r.liveSteps = r.liveSteps[:0]
	for _, s := range r.steps {
		if s.lane == laneAlways || (s.lane == laneDeep) == r.deep {
			r.liveSteps = append(r.liveSteps, s)
		}
	}
	return r.liveSteps
}
