package mtp

import (
	"context"
	"fmt"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/resident"
)

// Head is a loaded built-in Multi-Token Prediction (MTP) draft head for any supported family
// (Qwen3.5 or DeepSeek-V3).
type Head struct {
	kind string
	q35  *Qwen35Weights
	ds3  *DeepSeekV3Weights
}

// Open auto-detects and loads a checkpoint's built-in MTP draft head in float32.
// Returns ErrNoMTP when the family has no built-in MTP support or the checkpoint omits MTP tensors.
func Open(dir string, arch *darch.Architecture) (*Head, error) {
	if arch == nil {
		return nil, ErrNoMTP
	}
	switch {
	case arch.Qwen35 != nil:
		w, err := LoadQwen35Safetensors(dir, arch)
		if err != nil {
			return nil, err
		}
		return &Head{kind: "qwen3_5", q35: w}, nil
	case arch.MLA != nil:
		w, err := LoadDeepSeekV3Safetensors(dir, arch)
		if err != nil {
			return nil, err
		}
		return &Head{kind: "deepseek_v3", ds3: w}, nil
	default:
		return nil, ErrNoMTP
	}
}

// Kind returns the MTP head family ("qwen3_5" or "deepseek_v3").
func (h *Head) Kind() string {
	if h == nil {
		return ""
	}
	return h.kind
}

// Close releases the underlying mmap'd safetensors file(s).
func (h *Head) Close() error {
	if h == nil {
		return nil
	}
	if h.q35 != nil {
		return h.q35.Close()
	}
	if h.ds3 != nil {
		return h.ds3.Close()
	}
	return nil
}

// ResidentWeights returns a GPU-resident weight view for h when supported by a resident
// backend (currently Qwen3.5), or nil when h must run on the host stepper path.
func (h *Head) ResidentWeights() resident.MTPWeights {
	if h == nil || h.q35 == nil {
		return nil
	}
	return h.q35
}

// NewStepper allocates a fresh per-generation Stepper state for h.
func (h *Head) NewStepper() Stepper {
	if h == nil {
		return nil
	}
	if h.q35 != nil {
		return &qwen35Stepper{w: h.q35, st: NewQwen35State(h.q35)}
	}
	if h.ds3 != nil {
		return &deepSeekV3Stepper{w: h.ds3, st: NewDeepSeekV3State(h.ds3)}
	}
	return nil
}

// RunSpecLoop runs lossless greedy speculative decoding over target using h.
func (h *Head) RunSpecLoop(
	ctx context.Context,
	target Target,
	prompt []int,
	maxTokens, K int,
	isStop func(int) bool,
	emit func(int) bool,
) (SpecStats, error) {
	if h == nil {
		return SpecStats{}, fmt.Errorf("mtp.Head.RunSpecLoop: nil head")
	}
	return RunSpecLoopWith(ctx, target, h.NewStepper(), prompt, maxTokens, K, isStop, emit)
}
