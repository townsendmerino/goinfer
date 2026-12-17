package config

import "fmt"

// mlpLayerTypesDensePrefix is the number of leading "dense" entries of mlp_layer_types (["dense","sparse",...]), which must
// have one entry per layer with the dense layers a contiguous prefix: that prefix is all FirstKDense can express, so another
// layout is refused rather than truncated. family names the model in the error.
func (c *Config) mlpLayerTypesDensePrefix(family string) (int, error) {
	if n := len(c.MlpLayerTypes); n != c.NumLayers {
		return 0, fmt.Errorf("decoder(%s): mlp_layer_types has %d entries, want %d (num_hidden_layers)", family, n, c.NumLayers)
	}
	k := 0
	for i, t := range c.MlpLayerTypes {
		switch t {
		case "dense":
			if i != k {
				return 0, fmt.Errorf("decoder(%s): mlp_layer_types has a non-prefix dense layer at %d; FirstKDense cannot express it", family, i)
			}
			k++
		case "sparse":
		default:
			return 0, fmt.Errorf("decoder(%s): mlp_layer_types[%d]=%q unsupported (dense / sparse)", family, i, t)
		}
	}
	return k, nil
}
