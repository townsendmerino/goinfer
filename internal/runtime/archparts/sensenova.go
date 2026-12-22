package archparts

import (
	"fmt"
	"math"
)

// SenseNovaLoopParams describes the looped layer execution schedule and optional
// Manifold-Constrained Hyper-Connections (mHC) of sensenova_loop checkpoints.
// Architecture.NumLayers counts execution visits; physical layers [LoopStart, LoopEnd)
// are executed LoopPasses times with shared weights and independent per-visit KV/DeltaNet state.
type SenseNovaLoopParams struct {
	PhysLayers       int
	LoopStart        int
	LoopEnd          int
	LoopPasses       int
	MHCEnabled       bool
	MHCStart         int
	MHCEnd           int
	MHCStreams       int
	MHCIterations    int
	MHCFixedIdentity bool
	MHCPreScale      float64
}

// SenseNovaVisit maps one execution step to its physical layer index and loop pass (0 outside the loop).
type SenseNovaVisit struct {
	Phys int
	Pass int
}

// Visits returns the ordered execution visits: prelude [0, LoopStart), core [LoopStart, LoopEnd)
// repeated LoopPasses times, then epilogue [LoopEnd, PhysLayers).
func (p *SenseNovaLoopParams) Visits() []SenseNovaVisit {
	vs := make([]SenseNovaVisit, 0, p.LoopStart+(p.LoopEnd-p.LoopStart)*p.LoopPasses+(p.PhysLayers-p.LoopEnd))
	for l := range p.LoopStart {
		vs = append(vs, SenseNovaVisit{Phys: l, Pass: 0})
	}
	for pass := range p.LoopPasses {
		for l := p.LoopStart; l < p.LoopEnd; l++ {
			vs = append(vs, SenseNovaVisit{Phys: l, Pass: pass})
		}
	}
	for l := p.LoopEnd; l < p.PhysLayers; l++ {
		vs = append(vs, SenseNovaVisit{Phys: l, Pass: 0})
	}
	return vs
}

// HasMHC reports whether physical layer phys carries mhc_attn and mhc_ffn routers.
func (p *SenseNovaLoopParams) HasMHC(phys int) bool {
	return p.MHCEnabled && phys >= p.MHCStart && phys < p.MHCEnd
}

// MHCRouterOutSize returns the output row count of mhc_attn / mhc_ffn: 2*S + (0 or S*S).
func (p *SenseNovaLoopParams) MHCRouterOutSize() int {
	out := 2 * p.MHCStreams
	if !p.MHCFixedIdentity {
		out += p.MHCStreams * p.MHCStreams
	}
	return out
}

// Validate checks SenseNovaLoopParams invariants.
func (p *SenseNovaLoopParams) Validate() error {
	if p.PhysLayers <= 0 || p.LoopStart < 0 || p.LoopStart >= p.LoopEnd || p.LoopEnd > p.PhysLayers || p.LoopPasses < 1 {
		return fmt.Errorf("sensenova_loop: invalid loop geometry phys=%d [%d,%d)x%d",
			p.PhysLayers, p.LoopStart, p.LoopEnd, p.LoopPasses)
	}
	if p.MHCEnabled {
		if p.MHCStart < 0 || p.MHCStart >= p.MHCEnd || p.MHCEnd > p.PhysLayers ||
			(p.MHCStreams != 2 && p.MHCStreams != 4) || p.MHCIterations < 1 ||
			math.IsNaN(p.MHCPreScale) || math.IsInf(p.MHCPreScale, 0) || p.MHCPreScale <= 0 {
			return fmt.Errorf("sensenova_loop: invalid mhc geometry [%d,%d) streams=%d iters=%d pre_scale=%v",
				p.MHCStart, p.MHCEnd, p.MHCStreams, p.MHCIterations, p.MHCPreScale)
		}
		inPhase := (0 <= p.MHCStart && p.MHCEnd <= p.LoopStart) ||
			(p.LoopStart <= p.MHCStart && p.MHCEnd <= p.LoopEnd) ||
			(p.LoopEnd <= p.MHCStart && p.MHCEnd <= p.PhysLayers)
		if !inPhase {
			return fmt.Errorf("sensenova_loop: mhc [%d,%d) crosses loop phase boundary", p.MHCStart, p.MHCEnd)
		}
	}
	return nil
}

// MHCRouterWeights holds one FP32 mHC routing linear layer (weight [outSize, streams*hidden], bias [outSize]).
type MHCRouterWeights struct {
	Weight []float32
	Bias   []float32
}

// SenseNovaMHCLayerWeights holds a physical layer's attention and FFN mHC routers.
type SenseNovaMHCLayerWeights struct {
	Attn MHCRouterWeights
	FFN  MHCRouterWeights
}
