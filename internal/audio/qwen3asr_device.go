package audio

// QwenASRDevice runs Qwen3-ASR's encoder layer stack and ln_post on another device, from the weights the encoder exports. The
// convolutional front end, the per-chunk positions, the packing and the projector stay on the host (Tower, Forward).
type QwenASRDevice interface {
	// Layers runs every encoder layer over h [n][DModel], attention within consecutive windows of window positions, then
	// ln_post, and returns [n][DModel]; h is not modified.
	Layers(h []float32, n, window int) ([]float32, error)
	Close() error
}

// QwenASRLayerWeights is one encoder layer's tensors, row-major as the checkpoint stores them ([out][in] for the projections).
// Every projection has a bias.
type QwenASRLayerWeights struct {
	LN1W, LN1B, LN2W, LN2B         []float32
	QW, QB, KW, KB, VW, VB, OW, OB []float32
	FC1W, FC1B, FC2W, FC2B         []float32
}

// QwenASRWeights is a read-only view of the loaded encoder's layer stack and ln_post for a device to upload. The slices alias the
// encoder's own and must not be written; they are readable until the encoder's Close.
type QwenASRWeights struct {
	Cfg              QwenASRConfig
	Layers           []QwenASRLayerWeights
	LNPostW, LNPostB []float32
	LayerNormEps     float32
}

// Weights exports the layer stack's tensors.
func (e *QwenASREncoder) Weights() QwenASRWeights {
	w := QwenASRWeights{Cfg: e.Cfg, LNPostW: e.lnPostW, LNPostB: e.lnPostB, LayerNormEps: 1e-5}
	for i := range e.layers {
		l := &e.layers[i]
		w.Layers = append(w.Layers, QwenASRLayerWeights{LN1W: l.ln1W, LN1B: l.ln1B, LN2W: l.ln2W, LN2B: l.ln2B,
			QW: l.qW, QB: l.qB, KW: l.kW, KB: l.kB, VW: l.vW, VB: l.vB, OW: l.oW, OB: l.oB,
			FC1W: l.fc1W, FC1B: l.fc1B, FC2W: l.fc2W, FC2B: l.fc2B})
	}
	return w
}

// SetDevice routes the layer stack through d (nil returns to the CPU). A planted defect (SetDefectForTest) always runs on the
// CPU: the defects are the CPU computation's. The caller owns d and closes it.
func (e *QwenASREncoder) SetDevice(d QwenASRDevice) { e.device = d }

// Device is the device set with SetDevice, or nil.
func (e *QwenASREncoder) Device() QwenASRDevice { return e.device }
