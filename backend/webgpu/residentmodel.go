//go:build gpu

package webgpu

import (
	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// residentModel is what BuildResident and its helpers read of a model: exactly the methods they call, the slot pricing's
// (slotModel) among them. *decoder.Model satisfies it. BuildResident takes the registry's *decoder.Model, calls nothing on
// it and passes it on as this, so a new read the build needs is added here. TestResidentModel_everyMethodIsCalled holds
// both halves: a method no production code calls through the interface, or a call BuildResident makes on m itself, is red.
type residentModel interface {
	slotModel

	ActQuantGroup() int
	AttnScale() float32
	BackendView() decoder.BackendModelView
	Config() *decoder.Config
	DecodeRunnerEligible() bool
	Gemma4MoEOK(backend string) bool
	KVDeliveredFor(backend string) string
	LayerBuffers(l int) []program.Buf
	MLALayerInt8(l int) (qA, qB, q, kvA, o *linalg.WeightMat)
	MissingResidentFeatures(implemented map[darch.ResidentFeature]bool) []darch.ResidentFeature
	NormEps() float32
	PerLayerGeomOK(backend string) bool
	Program() *program.Program
	ResidentContextRequest() int
	Weights() *darch.Weights
}

// residentModel must stay a subset of the model the registry hands BuildResident.
var _ residentModel = (*decoder.Model)(nil)
