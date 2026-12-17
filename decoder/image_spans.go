package decoder

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
)

// ImageSpan is one image's or video's placeholder run in a prompt: ids[Pos, Pos+Len)
// are replaced by its projected features. Hash identifies the media for resident prefix reuse; 0 makes no claim
// and never matches. Video and TimeStep apply to the Qwen-VL m-RoPE generators only.
type ImageSpan = cpuengine.ImageSpan

// qwenMRoPEPositions is a Qwen-VL prompt's m-RoPE positions, one grid per span. With images only they are found by
// imageToken runs (rope.MRoPEPositions); a video among the spans is another placeholder token with another temporal
// rule, so then every span is laid out where it lies (rope.MRoPESpanPositions).
func qwenMRoPEPositions(ids []int, spans []ImageSpan, gridTHW [][3]int, merge, imageToken int) ([][3]int, error) {
	if !slices.ContainsFunc(spans, func(s ImageSpan) bool { return s.Video }) {
		return rope.MRoPEPositions(ids, imageToken, gridTHW, merge)
	}
	if len(gridTHW) != len(spans) {
		return nil, fmt.Errorf("decoder: %d spans and %d grids; each span needs its own grid", len(spans), len(gridTHW))
	}
	rs := make([]rope.MRoPESpan, len(spans))
	for i, s := range spans {
		rs[i] = rope.MRoPESpan{Pos: s.Pos, Len: s.Len, Grid: gridTHW[i], Video: s.Video, TimeStep: s.TimeStep}
	}
	return rope.MRoPESpanPositions(len(ids), rs, merge)
}

var (
	imageSpansTotal       = vlprep.TotalTokens
	checkImageSpans       = vlprep.CheckSpans
	spliceImageSpans      = vlprep.Splice
	imageSpanBlocks       = vlprep.Blocks
	residentImageBlocksOf = vlprep.ResidentBlocks
	residentImageClaimsOf = vlprep.ResidentClaims
)
