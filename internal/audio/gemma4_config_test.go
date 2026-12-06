package audio

import "testing"

func TestGemma4AudioConfig_rejectsContextLeftOne(t *testing.T) {
	c := Gemma4AudioConfig{
		HiddenSize:        64,
		NumHiddenLayers:   1,
		NumAttentionHeads: 2,
		SubsampleChannels: []int{gemma4Mels, 32},
		ContextLeft:       1,
		ContextRight:      0,
		ConvKernelSize:    3,
		OutputProjDims:    64,
	}
	if err := c.validate(); err == nil {
		t.Fatalf("Gemma4AudioConfig.validate accepted ContextLeft=1 (Window=%d)", c.Window())
	}
}
