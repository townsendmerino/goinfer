package whisper

import (
	"errors"
	"maps"
	"slices"
	"sync"
)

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
	StoredF16    bool // the checkpoint stores every tensor of the decoder as F16
}

// Weights exports the loaded tensors.
func (d *Decoder) Weights() DecoderWeights {
	w := DecoderWeights{Cfg: d.Cfg, Embed: d.embed, LNW: d.lnW, LNB: d.lnB, LayerNormEps: layerNormEps, StoredF16: d.storedF16}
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

// deviceSlot is a device and the one request it holds. Its lock makes a step's check that the device still holds the State's request, and the step, one act:
// States of several goroutines take the device from each other with errStateReplaced, never with another request's logits.
type deviceSlot struct {
	mu  sync.Mutex
	dev DecoderDevice // nil once closed
	run int           // counts the requests begun; the device holds the last
}

func (s *deviceSlot) begin(enc []float32) (run int, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dev == nil {
		return 0, errDecoderClosed
	}
	s.run++ // also when Begin fails: the request before it is gone
	return s.run, s.dev.Begin(enc)
}

func (s *deviceSlot) forward(run int, x []float32, pos int, all bool) ([]float32, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dev == nil || run != s.run {
		return nil, errStateReplaced
	}
	return s.dev.Forward(x, pos, all)
}

func (s *deviceSlot) close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	dev := s.dev
	s.dev = nil
	if dev == nil {
		return nil
	}
	return dev.Close()
}

// SetDevice moves every State started afterwards to dev (nil returns to the CPU) and closes the device it replaces, whose States then return an error. The
// decoder owns dev: Close closes it, and a closed decoder closes it at once. Call it before the decoder is shared. A planted defect always runs on the CPU:
// the defects are the CPU computation's.
func (d *Decoder) SetDevice(dev DecoderDevice) error {
	var err error
	if d.dev != nil {
		err = d.dev.close()
	}
	d.dev = nil
	if dev == nil {
		return err
	}
	if d.closed {
		return errors.Join(errDecoderClosed, dev.Close())
	}
	d.dev = &deviceSlot{dev: dev}
	return err
}

// DevicePlacement says how the device holds the weights, when there is one and it says.
func (d *Decoder) DevicePlacement() string {
	if d.dev == nil {
		return ""
	}
	if p, ok := d.dev.dev.(interface{ Placement() string }); ok {
		return p.Placement()
	}
	return ""
}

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

// Devices lists the registered decoder device names, sorted.
func Devices() []string {
	devicesMu.Lock()
	defer devicesMu.Unlock()
	return slices.Sorted(maps.Keys(devices))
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
	if err := d.SetDevice(dev); err != nil {
		return false, err
	}
	return true, nil
}
