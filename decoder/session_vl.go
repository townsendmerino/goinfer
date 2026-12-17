package decoder

import "context"

// GenerateQwenVLDeepstackSpans is Model.GenerateQwenVLDeepstackSpans on the session's CPU cache.
func (s *Session) GenerateQwenVLDeepstackSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, [][]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return s.m.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, gridTHW, merge, imageToken, maxTokens, sp)
}
