package config

import (
	"encoding/json"
	"fmt"
	"math"
)

// SenseNovaLoopConfig holds the outer loop_settings and optional Manifold-Constrained
// Hyper-Connections (mhc) configuration for sensenova_loop checkpoints.
type SenseNovaLoopConfig struct {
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

type rawSenseNovaOuter struct {
	LoopSettings *struct {
		Counts    []int `json:"counts"`
		Start     *int  `json:"start"`
		End       *int  `json:"end"`
		EvalCount *int  `json:"eval_count"`
	} `json:"loop_settings"`
	MHC *struct {
		Start         *int     `json:"start"`
		End           *int     `json:"end"`
		Streams       *int     `json:"streams"`
		Iterations    *int     `json:"iterations"`
		FixedIdentity *bool    `json:"fixed_identity"`
		PreScale      *float64 `json:"pre_scale"`
	} `json:"mhc"`
}

// parseSenseNovaLoopConfig parses outer loop_settings and mhc blocks for sensenova_loop.
func parseSenseNovaLoopConfig(data []byte, numLayers int) (*SenseNovaLoopConfig, error) {
	var outer rawSenseNovaOuter
	if err := json.Unmarshal(data, &outer); err != nil {
		return nil, fmt.Errorf("decoder(sensenova_loop): parse outer config: %w", err)
	}
	ls := outer.LoopSettings
	if ls == nil || ls.Start == nil || ls.End == nil || ls.EvalCount == nil {
		return nil, fmt.Errorf("decoder(sensenova_loop): loop_settings (start, end, eval_count) required")
	}
	start, end, count := *ls.Start, *ls.End, *ls.EvalCount
	if start < 0 || start >= end || end > numLayers || count < 1 {
		return nil, fmt.Errorf("decoder(sensenova_loop): invalid loop_settings start=%d end=%d eval_count=%d (num_hidden_layers=%d)",
			start, end, count, numLayers)
	}
	if len(ls.Counts) != 1 || ls.Counts[0] != count {
		return nil, fmt.Errorf("decoder(sensenova_loop): only fixed-count loop_settings supported (counts=%v, eval_count=%d)",
			ls.Counts, count)
	}
	out := &SenseNovaLoopConfig{
		LoopStart:  start,
		LoopEnd:    end,
		LoopPasses: count,
	}
	if outer.MHC != nil {
		m := outer.MHC
		if m.Start == nil || m.End == nil || m.Streams == nil || m.Iterations == nil || m.FixedIdentity == nil {
			return nil, fmt.Errorf("decoder(sensenova_loop): mhc requires start, end, streams, iterations, fixed_identity")
		}
		ms, me, streams, iters := *m.Start, *m.End, *m.Streams, *m.Iterations
		if ms < 0 || ms >= me || me > numLayers || (streams != 2 && streams != 4) || iters < 1 {
			return nil, fmt.Errorf("decoder(sensenova_loop): invalid mhc start=%d end=%d streams=%d iterations=%d",
				ms, me, streams, iters)
		}
		preScale := 1.0
		if m.PreScale != nil {
			preScale = *m.PreScale
		}
		if math.IsNaN(preScale) || math.IsInf(preScale, 0) || preScale <= 0 {
			return nil, fmt.Errorf("decoder(sensenova_loop): invalid mhc pre_scale=%v", preScale)
		}
		inPhase := (0 <= ms && me <= start) || (start <= ms && me <= end) || (end <= ms && me <= numLayers)
		if !inPhase {
			return nil, fmt.Errorf("decoder(sensenova_loop): mhc [%d,%d) crosses loop phase boundary (0, %d, %d, %d)",
				ms, me, start, end, numLayers)
		}
		out.MHCEnabled = true
		out.MHCStart = ms
		out.MHCEnd = me
		out.MHCStreams = streams
		out.MHCIterations = iters
		out.MHCFixedIdentity = *m.FixedIdentity
		out.MHCPreScale = preScale
	}
	return out, nil
}
