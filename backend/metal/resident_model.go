//go:build darwin

package metal

import (
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// residentModel is what the Metal resident builder and its pricing read from a loaded model: exactly the *decoder.Model
// methods they call, and no more (TestResidentModel_everyMethodIsCalled). BuildResident and PriceResident take the
// *decoder.Model the registry hands them and pass it on as this, so a helper's dependence on the model is this list.
type residentModel interface {
	AttnScale() float32
	BackendView() decoder.BackendModelView
	Config() *decoder.Config
	ExactPrefill() bool
	ExtraResidentBytes() int64
	ExtraResidentKVPerPosition() int64
	FeaturesOutsideProgram() []decoder.ResidentFeature
	FlashDecodeHD96() bool
	FlashDecodeHD96Default() bool
	GiwPath() string
	HasPerLayerGeometry() bool
	KVDeliveredFor(backend string) string
	KVGeometry() darch.KVGeometry
	Knob(name string) (string, bool)
	LayerBuffers(l int) []program.Buf
	MLALayerInt8(l int) (qA, qB, q, kvA, o *linalg.WeightMat)
	MetalDecodeRowWidths() map[string]int
	MetalFitCtx(in decoder.MetalFitInput) decoder.MetalFit
	MetalKVBytes(slots, ctx int) int64
	MetalKVCap(slots, share int) int
	MetalKVSlotBytes(ctx int) int64
	MetalKVSlotsWanted() int
	MetalKVTableRaiseBytes(slots, ctx int) int64
	MissingResidentFeatures(implemented map[darch.ResidentFeature]bool) []darch.ResidentFeature
	MmapAliasWindow(b []byte, pageSize int) (base unsafe.Pointer, n, off int, ok bool)
	MmapByteOffset(b []byte) (int64, bool)
	MoECacheExperts() bool
	MoECacheExpertsDefault() bool
	MoECacheSlotsRequest() int
	NormEps() float32
	OpenKQuant() (*decoder.KQuantReader, error)
	PostNormEps() float32
	Program() *program.Program
	Quant() string
	ResidentContextPinned() bool
	ResidentContextRequest() int
	ResidentGemma4StepOn(slots int) bool
	ResidentHostCopyBytes(slots int) int64
	ResidentKVBytes(backend string, ctx int, kvF16, kvI8 bool) int64
	ResidentKVSlotsIsDefault() bool
	ResidentKVSlotsRequestFor(backend string) int
	ResidentMoEStep() bool
	ResidentNeedBytes(backend string, slots, ctx int, kvF16, kvI8 bool) int64
	ResidentProjsInt4() bool
	ResidentRecurrentStepOn(slots int) bool
	Shape() decoder.ResidentDims
	StateSpecs(l int) []decoder.StateSpec
	Weights() *darch.Weights
}
