package vlprep

import "fmt"

// SplitPackedDeepstack unpacks flat features of length (1+k)*imgLen*hiddenDim into the base image rows plus k
// DeepStack sets (the flat layout engine.Media uses for Granite Docling v2 and Qwen3-VL). When len(feats) <= imgLen*hiddenDim
// or is not an exact multiple, it returns (feats, nil, nil) so downstream CheckSpans reports any shape mismatch.
func SplitPackedDeepstack(feats []float32, imgLen, hiddenDim, numLayers int) ([]float32, [][]float32, error) {
	n := imgLen * hiddenDim
	if n <= 0 || len(feats) <= n || len(feats)%n != 0 {
		return feats, nil, nil
	}
	k := len(feats)/n - 1
	if k > numLayers {
		return nil, nil, fmt.Errorf("decoder: %d DeepStack sets for %d layers", k, numLayers)
	}
	deep := make([][]float32, k)
	for i := range k {
		deep[i] = feats[(i+1)*n : (i+2)*n]
	}
	return feats[:n], deep, nil
}

// PackedDeepstack wraps a flat causal-VL features closure so packed DeepStack sets are unpacked lazily.
func PackedDeepstack(fn func() ([]float32, error), spans []ImageSpan, hiddenDim, numLayers int) func() ([]float32, [][]float32, error) {
	total := 0
	for _, sp := range spans {
		total += sp.Len
	}
	return func() ([]float32, [][]float32, error) {
		f, err := fn()
		if err != nil {
			return nil, nil, err
		}
		return SplitPackedDeepstack(f, total, hiddenDim, numLayers)
	}
}
