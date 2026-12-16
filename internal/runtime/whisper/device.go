package whisper

import "sync"

// DecoderDevice runs the decoder's layer stack and head on another device, from the weights the decoder exports. It holds one request's caches: Begin
// starts the next request over them, so a decoder with a device steps one State at a time (a State that another has replaced returns an error).
type DecoderDevice interface {
	// Begin computes the cross-attention keys and values from the encoder's last hidden state ([nSrc][D]) and starts at position 0.
	Begin(enc []float32) error
	// Forward runs m embedded tokens ([m][D], the token and position embeddings added) at positions pos .. pos+m-1 and returns the last one's logits
	// [vocab], or every one's [m*vocab] when all is set.
	Forward(x []float32, pos int, all bool) ([]float32, error)
	Close() error
}

// DecoderLayerWeights is one decoder layer's tensors, row-major as the checkpoint stores them ([out][in] for the projections). Neither k_proj has a bias.
type DecoderLayerWeights struct {
	SelfLNW, SelfLNB, CrossLNW, CrossLNB, FinalLNW, FinalLNB []float32
	QW, QB, KW, VW, VB, OW, OB                               []float32
	CrossQW, CrossQB, CrossKW, CrossVW, CrossVB              []float32
	CrossOW, CrossOB                                         []float32
	FC1W, FC1B, FC2W, FC2B                                   []float32
}

// DecoderWeights is a read-only view of the loaded decoder for a device to upload. Embed [vocab][D] is also the head, transposed. The slices alias the
// decoder's own and must not be written; from an F32 checkpoint they are views into its mapping, readable until the decoder's Close.
type DecoderWeights struct {
	Cfg          Config
	Embed        []float32
	Layers       []DecoderLayerWeights
	LNW, LNB     []float32
	LayerNormEps float32
}

// Weights exports the loaded tensors.
func (d *Decoder) Weights() DecoderWeights {
	w := DecoderWeights{Cfg: d.Cfg, Embed: d.embed, LNW: d.lnW, LNB: d.lnB, LayerNormEps: layerNormEps}
	for i := range d.layers {
		l := &d.layers[i]
		w.Layers = append(w.Layers, DecoderLayerWeights{
			SelfLNW: l.saLnW, SelfLNB: l.saLnB, CrossLNW: l.caLnW, CrossLNB: l.caLnB, FinalLNW: l.fLnW, FinalLNB: l.fLnB,
			QW: l.qW, QB: l.qB, KW: l.kW, VW: l.vW, VB: l.vB, OW: l.oW, OB: l.oB,
			CrossQW: l.cqW, CrossQB: l.cqB, CrossKW: l.ckW, CrossVW: l.cvW, CrossVB: l.cvB, CrossOW: l.coW, CrossOB: l.coB,
			FC1W: l.fc1W, FC1B: l.fc1B, FC2W: l.fc2W, FC2B: l.fc2B})
	}
	return w
}

// SetDevice moves every State started afterwards to dev (nil returns to the CPU). The decoder owns dev: Close closes it. A planted defect always runs on
// the CPU: the defects are the CPU computation's.
func (d *Decoder) SetDevice(dev DecoderDevice) { d.dev = dev }

var (
	devicesMu sync.Mutex
	devices   = map[string]func(*Decoder) (DecoderDevice, error){}
)

// RegisterDevice makes a decoder device available by name, from a backend module's init.
func RegisterDevice(name string, factory func(*Decoder) (DecoderDevice, error)) {
	devicesMu.Lock()
	defer devicesMu.Unlock()
	devices[name] = factory
}

// UseDevice builds the named device over the loaded decoder and sets it. It reports false when the binary has no decoder device by that name; an error (the
// device declining: no memory, no kernel) also leaves the decoder on the CPU.
func (d *Decoder) UseDevice(name string) (bool, error) {
	devicesMu.Lock()
	f, ok := devices[name]
	devicesMu.Unlock()
	if !ok {
		return false, nil
	}
	dev, err := f(d)
	if err != nil {
		return false, err
	}
	d.SetDevice(dev)
	return true, nil
}
