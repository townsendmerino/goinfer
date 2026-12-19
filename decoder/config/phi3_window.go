package config

// WindowNone is the SlidingWindow of a config whose source declares that it has no window, where 0 says only that nothing
// was recorded. A family's adapter reads any value below 1 as full attention.
const WindowNone = -1

// phi3Window4K is the sliding_window both Phi-3 4k releases declare in their config.json.
const phi3Window4K = 2047

// DefaultPhi3Window sets c's window to the released one when c records none and is one of the two Phi-3 releases trained with
// a window shorter than their context, and reports whether it did. What decides is the 4,096-token context, which no other
// release of the phi3 model type has (the 128k ones, Phi-3.5 and Phi-4-mini have 131,072, Phi-4 16,384 or 32,768), with the
// shape of Phi-3-mini-4k or Phi-3-medium-4k. It is for a config read from a GGUF, where conversions older than llama.cpp #8627
// dropped the key; a config.json without sliding_window says the model has none.
func DefaultPhi3Window(c *Config) bool {
	if c.ModelType != "phi3" || c.SlidingWindow != 0 || c.MaxPositions != 4096 {
		return false
	}
	type shape struct{ layers, hidden, heads, kvHeads, ffn int }
	switch (shape{c.NumLayers, c.HiddenDim, c.NumHeads, c.NumKVHeads, c.IntermediateDim}) {
	case shape{32, 3072, 32, 32, 8192}, shape{40, 5120, 40, 10, 17920}:
		c.SlidingWindow = phi3Window4K
		return true
	}
	return false
}

// Phi3WindowNote is the load note for a model DefaultPhi3Window changed.
const Phi3WindowNote = "phi3: this file does not declare the 2,047-token sliding window its model was trained with; using 2,047, as the released config does"
