package memprice

import (
	"slices"
	"strings"

	"github.com/townsendmerino/aikit/v2/gguf"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

// MetalDirectBytes is what a Metal resident built straight from a .gguf at --quant q4k does with the weights, beyond their size
// at that quant.
type MetalDirectBytes struct {
	InPlace int64 // Q4_K blocks the weights slice from the mapped file: the weight estimate and the file's size both count them
	Copied  int64 // weight bytes the build copies into Metal buffers beside the loader's own, for as long as the model is loaded
	// Prompt is the scratch the longest prompt of a context takes (MetalQ4KPromptBytes); nil for a load the lane declines.
	Prompt func(ctx int) int64
}

// offMetalQ4KLane are the features whose models Metal's q4k lane declines (backend/metal's q4kLaneShapeOK): such a load
// decodes on the CPU, so nothing is copied for it.
var offMetalQ4KLane = []darch.ResidentFeature{darch.FeatQKNorm, darch.FeatQKNormWhole, darch.FeatSandwichNorm, darch.FeatPostOnlyNorm,
	darch.FeatParallelBlock, darch.FeatOutBias, darch.FeatLayerNorm, darch.FeatLearnedPos, darch.FeatMoE, darch.FeatMLA,
	darch.FeatAttnSink, darch.FeatSSM, darch.FeatDeltaNet, darch.FeatShortConv, darch.FeatKDA, darch.FeatGemma4EModel,
	darch.FeatInkling2, darch.FeatQwen4}

// MetalDirectQ4K prices a direct q4k load of g, a model of arch, on Metal. binds says whether the build can bind the file's
// mapping; kvF16 whether the KV is f16, the only one the q4k lane runs. It follows the build tensor by tensor: wbuild's
// wrapGGUFRows for what is sliced, the q4k lane's uploads (q4kLaneProjOn, uploadHead) for what is copied.
// TestMetalDirectQ4K_pricesWhatTheBuildCopies, in backend/metal, holds it equal to a build's own count.
func MetalDirectQ4K(g *gguf.GGUFFile, arch *darch.Architecture, binds, kvF16 bool) MetalDirectBytes {
	var b MetalDirectBytes
	// A llama-ordered q or k is un-permuted into the heap. A v of the same kind is uploaded in one run with them.
	permuted := wbuild.GGUFQKPermuted(arch.Name)

	head := "token_embd.weight"
	if g.Has("output.weight") {
		head = "output.weight"
	}
	var q5k int64 // Q5_K blocks, bound in place only when a Q4_K slice keeps the mapping open (ContiguousQ5KRaw)
	for _, name := range g.Names() {
		dims, ok := g.Dims(name)
		if !ok || len(dims) != 2 || !wbuild.IsDenseProj(name) && name != head {
			continue
		}
		int8Bytes := int64(dims[0])*int64(dims[1]) + 4*int64(dims[1]) // codes and one f32 scale a row
		if name == head {
			b.Copied += int8Bytes
			continue
		}
		heap, inRun := qkPlacement(g, name, permuted)
		switch kind, n := kquantStored(g, name); kind {
		case "q4k":
			if !heap {
				b.InPlace += n
			}
			if !binds || heap || inRun {
				b.Copied += n
			}
		case "q5k":
			if !binds || heap || inRun {
				b.Copied += n
			} else {
				q5k += n
			}
		case "q6k": // rearranged into planes, never bound
			b.Copied += n
		default:
			b.Copied += int8Bytes
		}
	}
	if b.InPlace == 0 {
		b.Copied += q5k
	}
	if !kvF16 || slices.ContainsFunc(arch.ResidentFeatures(), func(f darch.ResidentFeature) bool { return slices.Contains(offMetalQ4KLane, f) }) {
		b.Copied = 0
		return b
	}
	b.Prompt = func(ctx int) int64 { return MetalQ4KPromptBytes(arch, ctx) }
	return b
}

// kquantStored is the K-quant g stores tensor name in, "q4k", "q5k" or "q6k", and its bytes there; "" for any other type. It
// only slices the mapping.
func kquantStored(g *gguf.GGUFFile, name string) (kind string, stored int64) {
	for _, k := range []struct {
		kind string
		raw  func(string) ([]int, []byte, bool, error)
	}{{"q4k", g.Q4KRaw}, {"q5k", g.Q5KRaw}, {"q6k", g.Q6KRaw}} {
		if _, raw, ok, err := k.raw(name); err == nil && ok {
			return k.kind, int64(len(raw))
		}
	}
	return "", 0
}

// qkPlacement is what llama.cpp's q/k permutation (permuted) does to projection name in a build for a GPU, which undoes it:
// heap when the projection is a q or k copied out of the file row by row, and inRun when it is a v stored in its layer's k's
// kind, which the q4k lane uploads in one run with that k.
func qkPlacement(g *gguf.GGUFFile, name string, permuted bool) (heap, inRun bool) {
	if !permuted {
		return false, false
	}
	if strings.HasSuffix(name, ".attn_q.weight") || strings.HasSuffix(name, ".attn_k.weight") {
		return true, false
	}
	layer, isV := strings.CutSuffix(name, ".attn_v.weight")
	if !isV {
		return false, false
	}
	v, _ := kquantStored(g, name)
	k, _ := kquantStored(g, layer+".attn_k.weight")
	return false, v == k
}
