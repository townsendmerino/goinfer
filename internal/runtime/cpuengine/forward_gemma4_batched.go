package cpuengine

import (
	"context"
	"fmt"
)

// WalkBatchLastRow runs K pre-embedded rows (h, [K*HiddenDim]) with per-row token IDs and bidirectional spans through
// WalkBatch as one prefill pass, returning the last row after the head's norm.
func (m *Engine) WalkBatchLastRow(reqCtx context.Context, h []float32, ids []int, spans []ImageSpan, cache *Cache) ([]float32, error) {
	hidden := m.W.Arch.HiddenDim
	K := len(ids)
	if len(h) != K*hidden {
		return nil, fmt.Errorf("decoder: WalkBatchLastRow: h len %d, want %d (%d rows x %d hidden)", len(h), K*hidden, K, hidden)
	}
	out, err := m.WalkBatch(reqCtx, m.Program(), h, cache, false, K, nil, &BatchRows{IDs: ids, spans: spans})
	if err != nil {
		return nil, err
	}
	return out[(K-1)*hidden:], nil
}
