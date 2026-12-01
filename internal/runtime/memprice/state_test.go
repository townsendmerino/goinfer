package memprice

import (
	"slices"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// TestStateBuffers_granite: no tracked fixture holds Granite-4.0-H's Mamba-2 layers, so its branch is read on a hand-built architecture whose
// five dimensions all differ. Each layer has a window of (DConv-1) rows of DInner+2*NGroups*DState and an SSM of NHeads*HeadDim*DState, in
// floats, and only the Mamba layers hold them.
func TestStateBuffers_granite(t *testing.T) {
	a := &darch.Architecture{NumLayers: 3, Granite: &archparts.GraniteParams{NHeads: 2, HeadDim: 8, DState: 3, NGroups: 5, DConv: 4},
		LayerIsMamba: func(l int) bool { return l != 1 }}
	win, ssm := int64((4-1)*(2*8+2*5*3))*4, int64(2*8*3)*4
	if got, want := StateBuffers(a), []int64{win, ssm, win, ssm}; !slices.Equal(got, want) {
		t.Errorf("Granite's state buffers: %v, want %v", got, want)
	}
}
