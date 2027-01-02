//go:build cuda

package cuda

import (
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/fit"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// residentModel is what this backend's resident build and pricing read of a loaded model: *decoder.Model satisfies it, and
// BuildResident, PriceResident and planSlack, which the decoder registry calls with one, pass it on as this. It lists exactly the
// methods the production code calls through it, no more: TestResidentModel_methodsAllCalled fails on one nothing calls.
type residentModel interface {
	ActQuantGroup() int
	BackendView() decoder.BackendModelView
	CUDAKVSlotBytes(ctx int, kvF16, kvI8 bool) int64
	Config() *decoder.Config
	ExactPrefill() bool
	ExtraResidentBytes() int64
	ExtraResidentKVPerPosition() int64
	FeaturesOutsideProgram() []darch.ResidentFeature
	FitDisabled() bool
	FlashDecodeHD96() bool
	FlashDecodeHD96Default() bool
	FlashDecodeSoftcap() bool
	KQuantNative(backend string, wm *linalg.WeightMat) string
	KVCacheF16() bool
	KVDeliveredFor(backend string) string
	Knob(name string) (string, bool)
	LayerBuffers(l int) []program.Buf
	MLALayerInt8(l int) (qA, qB, q, kvA, o *linalg.WeightMat)
	MoECacheExperts() bool
	MoECacheExpertsDefault() bool
	MoECPUMisses() bool
	MoEWidePrefill() bool
	MoECacheSlotsRequest() int
	MoEExpertsUnpinned() bool
	MmapByteOffset(b []byte) (int64, bool)
	GiwPath() string
	OpenKQuant() (*decoder.KQuantReader, error)
	Plan(backend string, freeBytes int64, req fit.PlanRequest) fit.Plan
	PlanSlack(backend string) int64
	Program() *program.Program
	Quant() string
	ResidentContextPinned() bool
	ResidentContextRequest() int
	ResidentDenseWeightBytesFor(backend string) int64
	ResidentKVSlotsRequestFor(backend string) int
	ResidentWindowedKV() bool
	SourcePath() string
	StateSpecs(l int) []decoder.StateSpec
	WindowedKVLayer(l int) bool
}

var _ residentModel = (*decoder.Model)(nil)
