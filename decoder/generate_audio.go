package decoder

import "context"

// GenerateAudio streams a continuation for a prompt whose ids hold a run of audioLen placeholders at audioPos, replaced by
// the embeddings features returns. Audio rows attend causally at plain 1-D positions, so this is GenerateVLCausalSpans over
// that one span; it claims no content hash, so a resent clip is prefilled again. Pass the span with its hash to
// GenerateVLCausalSpans for reuse.
func (m *Model) GenerateAudio(ctx context.Context, ids []int, audioPos, audioLen int, features func() ([]float32, error), maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.GenerateVLCausalSpans(ctx, ids, []ImageSpan{{Pos: audioPos, Len: audioLen}}, features, maxTokens, sp)
}
