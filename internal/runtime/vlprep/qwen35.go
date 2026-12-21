package vlprep

import (
	"context"
	"fmt"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// PrefillQwen35VL prefills a Gated-DeltaNet hybrid (qwen3_5 / qwen3_5_moe) multimodal prompt under m-RoPE positions,
// taking the batched chunked path when eligible and !forcePerToken, or falling back to per-token recurrence.
func PrefillQwen35VL(ctx context.Context, eng *cpuengine.Engine, forcePerToken bool, ids []int, imageFeats []float32, spans []ImageSpan, mropePos [][3]int, cache *cpuengine.Cache) ([]float32, error) {
	arch := eng.W.Arch
	hidden := arch.HiddenDim
	if err := CheckSpans(spans, len(ids), imageFeats, hidden); err != nil {
		return nil, err
	}
	if len(mropePos) != len(ids) {
		return nil, fmt.Errorf("decoder: mropePos len %d, want %d (one per token)", len(mropePos), len(ids))
	}
	if err := CheckQwen35VLReady(arch); err != nil {
		return nil, err
	}
	cache.MRopePos = mropePos
	cache.MRopeDelta = rope.MRoPEDelta(mropePos, len(ids))
	fill := QwenFill(eng, ids, spans, imageFeats)
	if arch.Qwen4 != nil {
		// Qwen4-MoE PLE takes the prompt's token ids (including image_token_id at image positions)
		// alongside the spliced embeddings, and runs per-token through OpQwen4.
		return prefillPerTokenPLE(ctx, eng, ids, fill, cache)
	}
	return PrefillQwenVLAt(ctx, eng, forcePerToken, len(ids), fill, cache)
}

// QwenFill is the row source of a Qwen VL prefill over the prompt ids (SplicedFill), except that a Qwen3.5 hybrid's rows are
// the raw embedding rows.
func QwenFill(eng *cpuengine.Engine, ids []int, spans []ImageSpan, feats []float32) func(dst []float32, lo, hi int) {
	if eng.W.Arch.Qwen35 == nil {
		return SplicedFill(eng, ids, spans, feats)
	}
	hidden := eng.W.Arch.HiddenDim
	return func(dst []float32, lo, hi int) {
		for r, id := range ids[lo:hi] {
			eng.W.Embed.Row(id, dst[r*hidden:(r+1)*hidden])
		}
		SpliceRange(dst, spans, feats, hidden, lo, hi)
	}
}

// SplicedFill is the row source of a multimodal prefill over the prompt ids: it writes rows [lo, hi) into dst, embedded
// (EmbedNInto) and with the image spans' features spliced in (spans absolute in ids, feats every span's rows in order).
func SplicedFill(eng *cpuengine.Engine, ids []int, spans []ImageSpan, feats []float32) func(dst []float32, lo, hi int) {
	hidden := eng.W.Arch.HiddenDim
	return func(dst []float32, lo, hi int) {
		eng.EmbedNInto(dst, ids[lo:hi])
		SpliceRange(dst, spans, feats, hidden, lo, hi)
	}
}

// PrefillQwenVLAt prefills n rows of a Qwen VL prompt at the cache's position and returns the last row's logits. fill writes
// rows [lo, hi) of the n (QwenFill). The rotary positions are cache.MRopePos, indexed by absolute position, so a prefill that
// resumes past rows the cache holds sees the whole prompt's positions. A Qwen3.5 hybrid takes the batched chunked path when
// eligible and !forcePerToken, else the per-token recurrence; another Qwen VL takes the batched passes, or the per-token walker
// for a single row.
func PrefillQwenVLAt(ctx context.Context, eng *cpuengine.Engine, forcePerToken bool, n int, fill func(dst []float32, lo, hi int), cache *cpuengine.Cache) ([]float32, error) {
	if eng.W.Arch.Qwen35 != nil {
		if eng.W.Arch.Qwen4 == nil && !forcePerToken && eng.Qwen35BatchNAnyPos(n, cache) {
			return prefillQwen35Batched(ctx, eng, n, fill, cache)
		}
		return prefillPerToken(ctx, eng, n, fill, cache)
	}
	if n == 1 {
		return prefillPerToken(ctx, eng, n, fill, cache)
	}
	if !eng.CanBatchN(n) {
		return nil, fmt.Errorf("decoder: Qwen2.5-VL prefill needs the batched path (canBatchN false)")
	}
	hidden := eng.W.Arch.HiddenDim
	hN, err := eng.PrefillPassesN(ctx, n, cache, fill, nil)
	if err != nil {
		return nil, err
	}
	return eng.LMHeadNInto(hN[len(hN)-hidden:], 1, cache.HeadLogits(eng.W.Arch.VocabSize)), nil
}

// PrefillQwen35VLBatched runs a Qwen3.5 multimodal prefill in passes of cpuengine.PrefillChunkRows rows, splicing raw
// image features into each pass while preserving sequential Gated-DeltaNet recurrence inside RunLayersQwen35N.
func PrefillQwen35VLBatched(ctx context.Context, eng *cpuengine.Engine, ids []int, imageFeats []float32, spans []ImageSpan, cache *cpuengine.Cache) ([]float32, error) {
	return prefillQwen35Batched(ctx, eng, len(ids), QwenFill(eng, ids, spans, imageFeats), cache)
}

// PrefillQwen35VLPerToken runs a Qwen3.5 multimodal prefill one token at a time through RunLayersFromEmbed.
func PrefillQwen35VLPerToken(ctx context.Context, eng *cpuengine.Engine, ids []int, imageFeats []float32, spans []ImageSpan, cache *cpuengine.Cache) ([]float32, error) {
	return prefillPerToken(ctx, eng, len(ids), QwenFill(eng, ids, spans, imageFeats), cache)
}

func prefillQwen35Batched(ctx context.Context, eng *cpuengine.Engine, n int, fill func(dst []float32, lo, hi int), cache *cpuengine.Cache) ([]float32, error) {
	last, err := prefillQwen35BatchedHidden(ctx, eng, n, fill, cache, false)
	if err != nil {
		return nil, err
	}
	return eng.LogitsFromNormed(last, cache), nil
}

func prefillQwen35BatchedHidden(ctx context.Context, eng *cpuengine.Engine, n int, fill func(dst []float32, lo, hi int), cache *cpuengine.Cache, all bool) ([]float32, error) {
	hidden := eng.W.Arch.HiddenDim
	if cache.Scr == nil {
		cache.Knobs, cache.Scr = eng.Knobs, cpuengine.NewDecodeScratch(eng.W.Arch, eng.Knobs)
	}
	C := n
	if cache.CaptureLayers == nil && !cache.SubCapture && cache.TreeRowPos == nil && cache.TreeMask == nil {
		C = cpuengine.PrefillChunkRows
	}
	var out []float32
	if all {
		out = make([]float32, n*hidden)
	}
	start := cache.Pos()
	var hn []float32
	for c0, i := 0, 0; c0 < n; i++ {
		c1 := min(c0+C, n)
		if i == 1 {
			cache.ReserveRows(max(start+n, cache.PlanRows) - cache.Pos())
			if cpuengine.PrefillChunkDone != nil {
				cpuengine.PrefillChunkDone(-1)
			}
		}
		h := make([]float32, (c1-c0)*hidden)
		fill(h, c0, c1)
		atomic.AddInt64(&cpuengine.PrefillPasses, 1)
		var err error
		if hn, err = eng.RunLayersQwen35N(ctx, h, cache); err != nil {
			return nil, err
		}
		if all {
			copy(out[c0*hidden:c1*hidden], hn)
		}
		if cpuengine.PrefillChunkDone != nil {
			cpuengine.PrefillChunkDone(i)
		}
		c0 = c1
	}
	if all {
		return out, nil
	}
	return hn[len(hn)-hidden:], nil
}

// PrefillHiddenAllQwenVL prefills a Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL / Qwen4-VL multimodal prompt under 3D m-RoPE
// positions and returns every position's post-final-norm hidden row as a flat [len(ids)*HiddenDim] slice.
func PrefillHiddenAllQwenVL(ctx context.Context, eng *cpuengine.Engine, forcePerToken bool, ids []int, spans []ImageSpan, imageFeats []float32, mropePos [][3]int, cache *cpuengine.Cache) ([]float32, error) {
	arch := eng.W.Arch
	hidden := arch.HiddenDim
	if len(ids) == 0 {
		return nil, fmt.Errorf("decoder: empty prompt")
	}
	if err := CheckSpans(spans, len(ids), imageFeats, hidden); err != nil {
		return nil, err
	}
	if len(mropePos) != len(ids) {
		return nil, fmt.Errorf("decoder: mropePos len %d, want %d (one per token)", len(mropePos), len(ids))
	}
	if arch.Qwen35 != nil {
		if err := CheckQwen35VLReady(arch); err != nil {
			return nil, err
		}
	}
	cache.MRopePos = mropePos
	cache.MRopeDelta = rope.MRoPEDelta(mropePos, len(ids))
	fill := QwenFill(eng, ids, spans, imageFeats)
	if arch.Qwen4 != nil {
		return prefillPerTokenPLEHiddenAll(ctx, eng, ids, fill, cache)
	}
	if arch.Qwen35 != nil {
		if !forcePerToken && eng.Qwen35BatchNAnyPos(len(ids), cache) {
			return prefillQwen35BatchedHidden(ctx, eng, len(ids), fill, cache, true)
		}
		return prefillPerTokenHiddenAll(ctx, eng, len(ids), fill, cache)
	}
	if len(ids) == 1 {
		return prefillPerTokenHiddenAll(ctx, eng, len(ids), fill, cache)
	}
	if !eng.CanBatchN(len(ids)) {
		return nil, fmt.Errorf("decoder: Qwen-VL prefill needs the batched path (canBatchN false)")
	}
	out := make([]float32, len(ids)*hidden)
	_, err := eng.PrefillPassesN(ctx, len(ids), cache, fill, func(lo int, rows []float32) {
		copy(out[lo*hidden:], rows)
	})
	return out, err
}

func prefillPerTokenHiddenAll(ctx context.Context, eng *cpuengine.Engine, n int, fill func(dst []float32, lo, hi int), cache *cpuengine.Cache) ([]float32, error) {
	hidden := eng.W.Arch.HiddenDim
	out := make([]float32, n*hidden)
	row := make([]float32, hidden)
	for i := range n {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		fill(row, i, i+1)
		h, err := eng.RunLayersFromEmbed(row, cache)
		if err != nil {
			return nil, err
		}
		dst := out[i*hidden : (i+1)*hidden]
		copy(dst, h[:hidden])
		eng.FinalNorm(dst)
	}
	return out, nil
}

func prefillPerTokenPLEHiddenAll(ctx context.Context, eng *cpuengine.Engine, ids []int, fill func(dst []float32, lo, hi int), cache *cpuengine.Cache) ([]float32, error) {
	hidden := eng.W.Arch.HiddenDim
	out := make([]float32, len(ids)*hidden)
	row := make([]float32, hidden)
	for i, id := range ids {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		fill(row, i, i+1)
		h, err := eng.RunLayersFromEmbedPLE(row, id, cache)
		if err != nil {
			return nil, err
		}
		dst := out[i*hidden : (i+1)*hidden]
		copy(dst, h[:hidden])
		eng.FinalNorm(dst)
	}
	return out, nil
}

// prefillPerTokenPLE runs len(ids) rows one at a time through RunLayersFromEmbedPLE, passing ids[i]
// as the PLE token id (for Qwen4-MoE multimodal prefill, matching HF's ple_input_ids = input_ids).
func prefillPerTokenPLE(ctx context.Context, eng *cpuengine.Engine, ids []int, fill func(dst []float32, lo, hi int), cache *cpuengine.Cache) ([]float32, error) {
	hidden := eng.W.Arch.HiddenDim
	var last []float32
	for i, id := range ids {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		h := make([]float32, hidden)
		fill(h, i, i+1)
		var err error
		if last, err = eng.RunLayersFromEmbedPLE(h, id, cache); err != nil {
			return nil, err
		}
	}
	return eng.LogitsFromHidden(last, cache), nil
}

// prefillPerToken runs n rows one at a time through RunLayersFromEmbed, checking ctx before each.
func prefillPerToken(ctx context.Context, eng *cpuengine.Engine, n int, fill func(dst []float32, lo, hi int), cache *cpuengine.Cache) ([]float32, error) {
	hidden := eng.W.Arch.HiddenDim
	var last []float32
	for i := range n {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		h := make([]float32, hidden)
		fill(h, i, i+1)
		var err error
		if last, err = eng.RunLayersFromEmbed(h, cache); err != nil {
			return nil, err
		}
	}
	return eng.LogitsFromHidden(last, cache), nil
}
