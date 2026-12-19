//go:build darwin

package towers

import (
	"fmt"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/kernels"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// The Whisper-style audio encoder on Metal: audio.WhisperEncoder (Whisper's, and Voxtral's tower) in float32 on the grid
// towers' machinery (gridVAccel). The two Conv1d stems run as im2col + GEMM, then the learned positions are added, the
// layers run as audio.WhisperProgram through gridVAccel.walkBlock, and a final LayerNorm closes it. Nothing is quantized
// or rounded to f16: the result is held to the CPU encoder by cosine, not by bits.

// audioDefect numbers the planted defects as audio.WhisperEncoder's are (SetDefectForTest), so one list drives both encoders.
type audioDefect int

const (
	audioDefectNone audioDefect = iota
	audioDefectNoPos
	audioDefectPosShifted
	audioDefectNoScale
	audioDefectTanhGELU
	audioDefectNoFinalNorm
	audioDefectWindowed
	audioDefectPostNorm
)

// audioDefectWindow is the windowed-attention defect's window in positions, the CPU encoder's.
const audioDefectWindow = 400

// AudioTower is the Whisper-style encoder on the device. One window at a time, under the grid tower's lock.
type AudioTower struct {
	g            *gridVAccel
	cfg          audio.WhisperEncoderConfig
	pos          []float32
	conv1, conv2 gvProj
	lnW, lnB     Buffer
	im2col       Pipeline
	feats        Buffer // [mels, 3000]
	col1, x1     Buffer // the first stem's im2col and its output, [3000, 3*mels] and [3000, DModel]
	col2         Buffer // the second stem's im2col, [1500, 3*DModel]
	weightBytes  int64
	planted      audioDefect
}

// windowSegs is n rows cut into consecutive windows of window rows, as cumulative offsets.
func windowSegs(n, window int) []int {
	segs := []int{0}
	for lo := window; lo < n; lo += window {
		segs = append(segs, lo)
	}
	return append(segs, n)
}

// allocGuard runs fn and returns a refused device allocation (mem.DeviceAllocFailed) as its error; any other panic goes on.
func allocGuard(fn func() error) (err error) {
	defer func() {
		if r := recover(); r != nil {
			mem.RepanicBug(r)
			if !mem.DeviceAllocFailed(r) {
				panic(r)
			}
			var ok bool
			if err, ok = r.(error); !ok {
				err = fmt.Errorf("%v", r)
			}
		}
	}()
	return fn()
}

// CheckBudget refuses a tower whose device memory is over budget, the resident memory guard's, so the caller keeps it on
// the CPU. Unified memory pages to swap where a discrete card refuses the allocation, so waiting for a failed allocation
// would be too late. An unreadable budget (ok false) refuses nothing, as the resident guard does.
func CheckBudget(need, budget int64, ok bool) error {
	if !ok || need <= budget {
		return nil
	}
	return fmt.Errorf("it needs %s of device memory, over this machine's budget of %s", mem.GiB(need), mem.GiB(budget))
}

// AudioTowerBytes is the device memory NewAudioTower takes for enc: the float32 weights and the activations.
func AudioTowerBytes(enc *audio.WhisperEncoder) int64 {
	w := enc.Weights()
	c := w.Cfg
	n := len(w.Conv1W) + len(w.Conv1B) + len(w.Conv2W) + len(w.Conv2B) + len(w.FinalLNW) + len(w.FinalLNB)
	for _, l := range w.Layers {
		for _, x := range [][]float32{l.LN1W, l.LN1B, l.LN2W, l.LN2B, l.QW, l.QB, l.KW, l.VW, l.VB, l.OW, l.OB, l.FC1W, l.FC1B, l.FC2W, l.FC2B} {
			n += len(x)
		}
	}
	const T = audio.WhisperFrames
	n += 4*T*c.MelBins + T*c.DModel + c.MaxPositions*(11*c.DModel+c.FFN) // the stems' buffers; x, xn, pos, q, k, v, ctx, o and f1
	return 4 * int64(n)
}

// NewAudioTower uploads every weight and allocates the activations, so a device that cannot hold the encoder declines
// here and not on the first clip.
func NewAudioTower(enc *audio.WhisperEncoder) (*AudioTower, error) {
	w := enc.Weights()
	c := w.Cfg
	if len(w.Layers) != c.Layers || len(w.Pos) != c.MaxPositions*c.DModel {
		return nil, fmt.Errorf("metal: Whisper encoder export: %d layers for %d, %d position values for %d x %d", len(w.Layers), c.Layers, len(w.Pos), c.MaxPositions, c.DModel)
	}
	var t *AudioTower
	err := allocGuard(func() error {
		g, err := newGridVAccel(gvkAudio, c.DModel, c.FFN, c.Heads, 0, float64(w.LayerNormEps))
		if err != nil {
			return err
		}
		t = &AudioTower{g: g, cfg: c, pos: w.Pos}
		lib, err := g.d.CompileLibraryPrecise(kernels.AudioEncoderMSL, gpu.MSL3_1)
		if err != nil {
			return fmt.Errorf("metal: compile the audio encoder kernel: %w", err)
		}
		if t.im2col, err = g.d.NewComputePipeline(lib, "audio_im2col_k3"); err != nil {
			return err
		}
		D, F := c.DModel, c.FFN
		up := func(v []float32) Buffer {
			t.weightBytes += 4 * int64(len(v))
			return g.up(v)
		}
		p := func(wt, b []float32, out, in int) gvProj { return gvProj{w: up(wt), b: up(b), out: out, in: in} }
		t.conv1, t.conv2 = p(w.Conv1W, w.Conv1B, D, c.MelBins*3), p(w.Conv2W, w.Conv2B, D, D*3)
		for _, l := range w.Layers {
			g.blocks = append(g.blocks, gvBlock{norm1w: up(l.LN1W), norm1b: up(l.LN1B), norm2w: up(l.LN2W), norm2b: up(l.LN2B),
				q: p(l.QW, l.QB, D, D), k: p(l.KW, nil, D, D), v: p(l.VW, l.VB, D, D), proj: p(l.OW, l.OB, D, D),
				fc1: p(l.FC1W, l.FC1B, F, D), fc2: p(l.FC2W, l.FC2B, D, F)})
		}
		t.lnW, t.lnB = up(w.FinalLNW), up(w.FinalLNB)
		const T = audio.WhisperFrames
		n := func(v int) Buffer { return g.d.NewBufferLenOn(mem.LineCompanion, v) }
		t.feats, t.col1, t.x1, t.col2 = n(c.MelBins*T), n(T*c.MelBins*3), n(T*D), n(c.MaxPositions*D*3)
		return g.grow(c.MaxPositions, c.MaxPositions)
	})
	if err != nil {
		if t != nil {
			_ = t.Close()
		}
		return nil, err
	}
	return t, nil
}

// Placement says where the weights live, for the line serve prints about the encoder.
func (t *AudioTower) Placement() string { return "weights resident" }

// WeightBytes is the device memory the weights hold.
func (t *AudioTower) WeightBytes() int64 { return t.weightBytes }

// conv queues one k=3 pad=1 Conv1d: im2col from src (channel c at chStride, frame i at tStride) into col, then
// col x W transposed plus the bias into out.
func (t *AudioTower) conv(e *Encoder, src, col, out Buffer, p *gvProj, Tin, Tout, stride, chStride, tStride int) {
	g := t.g
	n := Tout * p.in
	e.Dispatch(t.im2col, n, 256, src, col, g.u32(uint32(Tin)), g.u32(uint32(stride)), g.u32(uint32(p.in/3)),
		g.u32(uint32(chStride)), g.u32(uint32(tStride)), g.u32(uint32(n)))
	g.linear(e, col, p, out, Tout)
}

// Forward is audio.WhisperDevice: feats [mels][3000] to the [1500][DModel] last hidden state.
func (t *AudioTower) Forward(feats []float32) (out []float32, err error) {
	g, c := t.g, t.cfg
	g.mu.Lock()
	defer g.mu.Unlock()
	const T = audio.WhisperFrames
	if len(feats) != c.MelBins*T {
		return nil, fmt.Errorf("metal: %d feature values, want %d mels x %d frames", len(feats), c.MelBins, T)
	}
	D, N := c.DModel, c.MaxPositions
	err = allocGuard(func() error {
		if err := g.grow(N, N); err != nil {
			return err
		}
		copy(t.feats.Floats()[:len(feats)], feats)
		pos := g.pos.Floats()[:N*D]
		copy(pos, t.pos)
		if t.planted == audioDefectPosShifted {
			copy(pos[copy(pos, t.pos[D:]):], t.pos[:D])
		}
		g.planted = gvDefect{noScale: t.planted == audioDefectNoScale, tanhGELU: t.planted == audioDefectTanhGELU}
		prog := audio.WhisperProgram(c)
		if t.planted == audioDefectPostNorm {
			prog = audio.WhisperPostNormProgramForTest(c)
		}
		segs := []int{0, N}
		if t.planted == audioDefectWindowed {
			segs = windowSegs(N, audioDefectWindow)
		}
		out, err = g.runBlocks(N, func(int) []int { return segs }, prog, gvEnds{
			front: func(e func() *Encoder, mark func(string)) {
				mark("gemm")
				t.conv(e(), t.feats, t.col1, t.x1, &t.conv1, T, T, 1, T, 1)
				g.geluErf(e(), t.x1, T*D)
				t.conv(e(), t.x1, t.col2, g.x, &t.conv2, T, N, 2, 1, D)
				g.geluErf(e(), g.x, N*D)
				if t.planted != audioDefectNoPos {
					e().Dispatch(g.p.add, N*D, 256, g.x, g.pos, g.u32(uint32(N*D)))
				}
			},
			back: func(e func() *Encoder, mark func(string)) Buffer {
				if t.planted == audioDefectNoFinalNorm {
					return g.x
				}
				mark("norm")
				g.layerNorm(e(), g.x, t.lnW, t.lnB, g.xn, N, g.lnEps)
				return g.xn
			}})
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("metal: Whisper encoder: %w", err)
	}
	return out, nil
}

// Close frees the encoder's device memory; a Forward after it is an error.
func (t *AudioTower) Close() error { return t.g.Close() }

// Uploaded is the bytes the constructor wrote to the device, and onClose runs once when Close has freed them.
func (t *AudioTower) Uploaded(onClose func()) int64 {
	t.g.mu.Lock()
	defer t.g.mu.Unlock()
	t.g.onClose = onClose
	return t.g.uploaded
}
