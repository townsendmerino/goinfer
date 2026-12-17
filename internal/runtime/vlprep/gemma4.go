package vlprep

import (
	"context"
	"fmt"
	"slices"
	"sync/atomic"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

// Gemma4MediaRow builds the resident row for one image or audio position of a Gemma 4 E-model: the unscaled projected
// feature followed by PLE inputs computed from PadTokenID.
func Gemma4MediaRow(arch *darch.Architecture, embedLen int, ple func(row []float32, tokenID int, dst []float32), feature []float32) []float32 {
	hidden := arch.HiddenDim
	row := make([]float32, embedLen)
	copy(row[:hidden], feature)
	if len(row) > hidden {
		ple(row[:hidden], arch.Gemma4.PadTokenID, row[hidden:])
	}
	return row
}

// Gemma4EModelImageRows builds the resident rows of a Gemma 4 E-model multimodal prompt. defect is 0 in production and
// non-zero only under planted-defect gate tests (1: placeholder ID for PLE, 2: scaled feature, 3: zero PLE tail, 4: text row).
func Gemma4EModelImageRows(arch *darch.Architecture, embedLen int, ple func(row []float32, tokenID int, dst []float32), embedResident func(int) []float32, ids []int, feats []float32, spans []ImageSpan, defect int) ([][]float32, error) {
	if arch.Gemma4 == nil {
		return nil, fmt.Errorf("decoder: gemma4EModelImageRows on a non-gemma4 model")
	}
	hidden := arch.HiddenDim
	if err := CheckSpans(spans, len(ids), feats, hidden); err != nil {
		return nil, err
	}
	rows := make([][]float32, len(ids))
	for i, id := range ids {
		r, in := SpanRow(spans, i)
		if !in || defect == 4 {
			rows[i] = embedResident(id)
			continue
		}
		f := feats[r*hidden : (r+1)*hidden]
		switch defect {
		case 1:
			row := make([]float32, embedLen)
			copy(row[:hidden], f)
			ple(row[:hidden], id, row[hidden:])
			rows[i] = row
		case 2:
			sc := float32(1)
			if e := arch.EmbedScale; e != 0 && e != 1 {
				sc = float32(e)
			}
			g := make([]float32, hidden)
			for k := range g {
				g[k] = f[k] * sc
			}
			rows[i] = Gemma4MediaRow(arch, embedLen, ple, g)
		case 3:
			row := Gemma4MediaRow(arch, embedLen, ple, f)
			clear(row[hidden:])
			rows[i] = row
		default:
			rows[i] = Gemma4MediaRow(arch, embedLen, ple, f)
		}
	}
	return rows, nil
}

// Gemma4BidirImageRows builds the resident rows of a bidirectional (non-E) Gemma 4 multimodal prompt. defect is 0 in
// production and 2 when a planted-defect test scales image features by embedScale.
func Gemma4BidirImageRows(arch *darch.Architecture, embedScale float64, embedN func([]int) []float32, ids []int, feats []float32, spans []ImageSpan, defect int) ([][]float32, error) {
	if arch.Gemma4 == nil {
		return nil, fmt.Errorf("decoder: gemma4BidirImageRows on a non-gemma4 model")
	}
	hidden := arch.HiddenDim
	if err := CheckSpans(spans, len(ids), feats, hidden); err != nil {
		return nil, err
	}
	h := embedN(ids)
	Splice(h, spans, feats, hidden)
	if defect == 2 && embedScale != 0 && embedScale != 1 {
		for _, s := range spans {
			for i := s.Pos * hidden; i < (s.Pos+s.Len)*hidden; i++ {
				h[i] *= float32(embedScale)
			}
		}
	}
	rows := make([][]float32, len(ids))
	for i := range rows {
		rows[i] = h[i*hidden : (i+1)*hidden : (i+1)*hidden]
	}
	return rows, nil
}

// PrefillGemma4VLSpans sequentially prefills a causal Gemma 4 multimodal prompt (E-model shape, substituting PadTokenID
// for PLE on media positions) and returns the last position's logits.
func PrefillGemma4VLSpans(ctx context.Context, eng *cpuengine.Engine, ids []int, imageEmbeds []float32, spans []ImageSpan, cache *cpuengine.Cache) ([]float32, error) {
	if err := checkGemma4(eng, ids, imageEmbeds, spans); err != nil {
		return nil, err
	}
	return PrefillGemma4At(ctx, eng, false, ids, imageEmbeds, spans, 0, len(ids), cache)
}

// PrefillGemma4VLBidirectionalSpans prefills a bidirectional Gemma 4 multimodal prompt in block-aligned chunk passes
// and returns the last position's logits.
func PrefillGemma4VLBidirectionalSpans(ctx context.Context, eng *cpuengine.Engine, ids []int, imageEmbeds []float32, spans []ImageSpan, cache *cpuengine.Cache) ([]float32, error) {
	if err := checkGemma4(eng, ids, imageEmbeds, spans); err != nil {
		return nil, err
	}
	return PrefillGemma4At(ctx, eng, true, ids, imageEmbeds, spans, 0, len(ids), cache)
}

func checkGemma4(eng *cpuengine.Engine, ids []int, imageEmbeds []float32, spans []ImageSpan) error {
	if eng.W.Arch.Gemma4 == nil {
		return fmt.Errorf("decoder: a Gemma 4 image prefill on a non-gemma4 model")
	}
	return CheckSpans(spans, len(ids), imageEmbeds, eng.W.Arch.HiddenDim)
}

// PrefillGemma4At prefills rows [a, b) of a Gemma 4 multimodal prompt at the cache's position a and returns the last row's
// logits. spans are absolute in ids and imageEmbeds holds every span's rows. A causal (E-model) prompt runs one row at a
// time, a media row on its feature with PadTokenID for PLE; a bidirectional one runs chunk passes cut outside image blocks.
func PrefillGemma4At(ctx context.Context, eng *cpuengine.Engine, bidirectional bool, ids []int, imageEmbeds []float32, spans []ImageSpan, a, b int, cache *cpuengine.Cache) ([]float32, error) {
	hidden := eng.W.Arch.HiddenDim
	if !bidirectional {
		padID := eng.W.Arch.Gemma4.PadTokenID
		var h []float32
		var err error
		for i := a; i < b; i++ {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
			if r, in := SpanRow(spans, i); in {
				off := r * hidden
				row := slices.Clone(imageEmbeds[off : off+hidden])
				h, err = eng.RunLayersFromEmbedPLE(row, padID, cache)
			} else {
				h, err = eng.RunLayers(ids[i], cache)
			}
			if err != nil {
				return nil, err
			}
		}
		return eng.LogitsFromHidden(h, cache), nil
	}
	n, C := b-a, b-a
	if cache.CaptureLayers == nil && !cache.SubCapture && cache.TreeRowPos == nil && cache.TreeMask == nil {
		C = cpuengine.PrefillChunkRows
	}
	blocks, start := Blocks(spans), cache.Pos() // the cache holds rows [0, a): its position is the prompt position
	var buf, hLast []float32
	for c0, i := 0, 0; c0 < n; i++ {
		c1 := cpuengine.CutOutsideBlocks(blocks, start, c0, min(c0+C, n))
		if i == 1 {
			cache.ReserveRows(max(start+n, cache.PlanRows) - cache.Pos())
			if cpuengine.PrefillChunkDone != nil {
				cpuengine.PrefillChunkDone(-1)
			}
		}
		if cap(buf) < (c1-c0)*hidden {
			buf = make([]float32, (c1-c0)*hidden)
		}
		h := eng.EmbedNInto(buf[:(c1-c0)*hidden], ids[a+c0:a+c1])
		SpliceRange(h, spans, imageEmbeds, hidden, a+c0, a+c1)
		atomic.AddInt64(&cpuengine.PrefillPasses, 1)
		var err error
		if hLast, err = eng.RunLayersGemma4FromEmbedN(ctx, h, ids[a+c0:a+c1], spans, cache); err != nil {
			return nil, err
		}
		if cpuengine.PrefillChunkDone != nil {
			cpuengine.PrefillChunkDone(i)
		}
		c0 = c1
	}
	t0 := cpuengine.CostStart(cache)
	lg := eng.LogitsFromNormed(hLast, cache)
	if cache.Cost != nil {
		eng.CountHead(cache, 1, t0)
	}
	return lg, nil
}
