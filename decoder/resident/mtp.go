package resident

import (
	"errors"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// ErrMTPSpanLimit is returned by MTPDrafter.StepArgmax when the attended span exceeds the
// drafter's attention kernel limit so the caller can finish remaining tokens on plain decode.
var ErrMTPSpanLimit = errors.New("resident mtp: attended span exceeds attention kernel limit")

// MTPWeights is the read-only view a resident backend needs to upload a built-in
// single-layer Multi-Token Prediction (MTP) draft head onto the target's device.
// Returned matrices alias the head's storage and must be treated as read-only.
type MTPWeights interface {
	MTPGeometry() MTPGeometry
	MTPPreFCNorms() (emb, hidden []float32)
	MTPFC() *linalg.WeightMat
	MTPLayer() MTPLayerWeights
	MTPFinalNorm() []float32
}

// MTPGeometry describes the shape and normalization parameters of a single-layer MTP head.
type MTPGeometry struct {
	Hidden       int
	NumHeads     int
	NumKVHeads   int
	HeadDim      int
	RotaryDim    int
	Intermediate int
	NormEps      float64
	RMSAddOne    bool
	GatedAttn    bool
	InvFreq      []float64
}

// MTPLayerWeights holds the single transformer block weights of a built-in MTP head.
type MTPLayerWeights struct {
	InputNorm      []float32
	Q, K, V, O     *linalg.WeightMat
	QNorm, KNorm   []float32
	PostAttnNorm   []float32
	Gate, Up, Down *linalg.WeightMat
}

// MTPDrafter is a built-in MTP draft head living on a backend's device, attached to that
// backend's resident target. Obtained from RuntimeSubsystem.AttachMTPDrafter.
type MTPDrafter interface {
	// Reset clears the MTP head's single-layer KV cache back to position 0.
	Reset()
	// Truncate rewinds the MTP KV cache to pos positions.
	Truncate(pos int)
	// Pos returns the next KV position in the MTP head's cache.
	Pos() int
	// StepArgmax advances the MTP head over len(embs) consecutive rows starting at startPos,
	// fusing each row's (emb, hidden) pair through the MTP block, writing its KV cache, and
	// running the target's shared LM head and argmax on the last row only.
	StepArgmax(embs, hiddens [][]float32, startPos int) (int, error)
	// DeviceBytes reports the device memory allocated for the attached MTP head.
	DeviceBytes() int64
}
