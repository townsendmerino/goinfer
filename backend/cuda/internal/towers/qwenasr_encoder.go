//go:build cuda

package towers

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// Qwen3-ASR's encoder on CUDA (audio.QwenASRClipDevice), in float32 from the encoder's export. The layers are the program
// audio.QwenASRProgram walked by the grid towers' walker (LayerNorm, biased GEMMs, attention per window segment), with the exact
// GELU of audio_encoder.cu. The front end is each Conv2d as im2col + GEMM (qwenasr_front.cu), qwenASRFrontChunks chunks at a time; the projector is
// two GEMMs. Nothing is quantized: the result is held to the CPU encoder by cosine, not by bits.

// qwenASRFrontChunks is how many 100-frame chunks the front end takes at once. Its buffers grow with it (conv 2's im2col is most of them); at four, conv
// 2 fills the device with gemm_f32_wide's tiles.
const qwenASRFrontChunks = 4

// QwenASRTower is the encoder on the device. One clip at a time (mu): the layers' activations are per call, the front end's are held.
type QwenASRTower struct {
	mu          sync.Mutex
	g           *GridTower
	cfg         audio.QwenASRConfig
	layers      []gridBlock
	lnW, lnB    Buffer
	geluErf     Pipeline
	front       *qwenASRFront // nil when the device had no room for it: the front end and the projector stay on the host
	frontErr    error         // why front is nil
	weightBytes int64
}

// qwenASRFront is the front end's and the projector's weights, and the front end's buffers for qwenASRFrontChunks chunks.
type qwenASRFront struct {
	im2col, flatten Pipeline
	conv            [3]gridProj
	convOut         gridProj
	pos             Buffer // a chunk's positions, repeated for every chunk of a batch
	proj1, proj2    gridProj
	col, img        [3]Buffer // conv i's im2col and output
	flat            Buffer
	hf, steps       int // conv_out's rows per chunk and the frequency rows behind each
	held            []Buffer
	bytes           int64
}

// NewQwenASRTower uploads the encoder's weights. When the layers fit and the front end and projector do not, the tower runs the layers alone (WholeClip).
func NewQwenASRTower(enc *audio.QwenASREncoder, ptx PTX) (*QwenASRTower, error) {
	w := enc.Weights()
	c := w.Cfg
	if len(w.Layers) != c.Layers || len(w.Layers) == 0 {
		return nil, fmt.Errorf("cuda: Qwen3-ASR encoder export: %d layers for %d", len(w.Layers), c.Layers)
	}
	g, err := newGridTower(gridSiglip, c.DModel, c.FFN, c.Heads, 0, float64(w.LayerNormEps), ptx)
	if err != nil {
		return nil, err
	}
	t := &QwenASRTower{g: g, cfg: c}
	o := g.ops
	if _, err := g.build(func() error {
		lib, e := o.dev.CompileLibrary(ptx.AudioEncoder)
		if e != nil {
			return fmt.Errorf("compile audio_encoder: %w", e)
		}
		if t.geluErf, e = o.dev.NewComputePipeline(lib, "audio_gelu_erf"); e != nil {
			return e
		}
		up := func(v []float32) Buffer {
			t.weightBytes += 4 * int64(len(v))
			return o.up(v)
		}
		p := func(wt, b []float32, out, in int) gridProj { return gridProj{w: up(wt), b: up(b), out: out, in: in} }
		D, F := c.DModel, c.FFN
		for _, l := range w.Layers {
			t.layers = append(t.layers, gridBlock{norm1w: up(l.LN1W), norm1b: up(l.LN1B), norm2w: up(l.LN2W), norm2b: up(l.LN2B),
				q: p(l.QW, l.QB, D, D), k: p(l.KW, l.KB, D, D), v: p(l.VW, l.VB, D, D), proj: p(l.OW, l.OB, D, D),
				fc1: p(l.FC1W, l.FC1B, F, D), fc2: p(l.FC2W, l.FC2B, D, F)})
		}
		t.lnW, t.lnB = up(w.LNPostW), up(w.LNPostB)
		return nil
	}); err != nil {
		return nil, err
	}
	// After the layers, so that a card with room for those alone keeps them.
	if err := o.do(func() error { return t.buildFront(w, ptx) }); err != nil {
		t.frontErr = err
	}
	return t, nil
}

// buildFront uploads the front end and the projector and takes the front end's buffers, or releases what it took and leaves t.front nil.
func (t *QwenASRTower) buildFront(w audio.QwenASRWeights, ptx PTX) (err error) {
	o, c := t.g.ops, t.cfg
	f := &qwenASRFront{hf: w.MelRows}
	defer func() { // an allocation that fails panics (gpu.NewBufferLenOfOn), so the release is deferred and the panic goes on to do()
		if t.front == nil {
			f.release(o)
		}
	}()
	lib, err := o.dev.CompileLibrary(ptx.QwenASRFront)
	if err != nil {
		return fmt.Errorf("compile qwenasr_front: %w", err)
	}
	if f.im2col, err = o.dev.NewComputePipeline(lib, "qwenasr_im2col_k3s2"); err != nil {
		return err
	}
	if f.flatten, err = o.dev.NewComputePipeline(lib, "qwenasr_flatten"); err != nil {
		return err
	}
	hold := func(b Buffer, n int) Buffer {
		f.held = append(f.held, b)
		f.bytes += 4 * int64(n)
		return b
	}
	up := func(v []float32) Buffer {
		if len(v) == 0 {
			return Buffer{}
		}
		return hold(o.up(v), len(v))
	}
	buf := func(n int) Buffer { return hold(gpu.NewBufferLenOfOn[float32](o.dev, mem.LineCompanion, n), n) }
	const B = qwenASRFrontChunks
	H, W, C := c.MelBins, 2*c.NWindow, 1
	for i, cw := range w.Conv {
		// The GEMMs take K in steps of 16: the im2col's rows and the weights are padded with zeros to one.
		K := (9*C + 15) / 16 * 16
		f.conv[i] = gridProj{w: up(padRows(cw.W, 9*C, K)), b: up(cw.B), out: c.Downsample, in: K}
		H, W, C = (H+1)/2, (W+1)/2, c.Downsample
		f.col[i], f.img[i] = buf(B*H*W*K), buf(B*H*W*C)
	}
	if H != f.hf {
		return fmt.Errorf("%d frequency rows after the convolutions, the encoder has %d", H, f.hf)
	}
	f.steps = W
	f.flat = buf(B * W * C * H)
	f.convOut = gridProj{w: up(w.ConvOutW), out: c.DModel, in: C * H}
	f.pos = up(slices.Repeat(audio.QwenASRPositions(W, c.DModel), B))
	f.proj1 = gridProj{w: up(w.Proj1W), b: up(w.Proj1B), out: c.DModel, in: c.DModel}
	f.proj2 = gridProj{w: up(w.Proj2W), b: up(w.Proj2B), out: c.OutputDim, in: c.DModel}
	if err := o.finish(); err != nil {
		return err
	}
	t.front = f
	return nil
}

func (f *qwenASRFront) release(o *towerOps) {
	for _, b := range f.held {
		o.dev.ReleaseBuf(b)
	}
	f.held = nil
}

// padRows widens the rows of w from n to k values with zeros.
func padRows(w []float32, n, k int) []float32 {
	if n == k {
		return w
	}
	out := make([]float32, len(w)/n*k)
	for r := range len(w) / n {
		copy(out[r*k:], w[r*n:(r+1)*n])
	}
	return out
}

// WeightBytes is the device memory the layer weights and ln_post hold; a clip's activations add (7·DModel + FFN)·n float32
// values per call.
func (t *QwenASRTower) WeightBytes() int64 { return t.weightBytes }

// FrontBytes is the device memory the front end and the projector hold, weights and buffers; 0 when they run on the host.
func (t *QwenASRTower) FrontBytes() int64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.front == nil {
		return 0
	}
	return t.front.bytes
}

// WholeClip is audio.QwenASRClipDevice's.
func (t *QwenASRTower) WholeClip() bool { return t.FrontBytes() != 0 }

// Placement says what runs on the device, for the one line serve prints about the encoder.
func (t *QwenASRTower) Placement() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.front == nil {
		why, _, _ := strings.Cut(t.frontErr.Error(), "\n") // an allocation failure carries the executor's stack after its first line
		return "the front end and projector on the CPU: " + why
	}
	return "the front end and projector too"
}

func (t *QwenASRTower) gelu(x Buffer, n int) {
	t.g.ops.launch(t.geluErf, gpu.Grid1D(n, 256), Arg(x), i64(int64(n)))
}

// Layers is audio.QwenASRDevice: every layer over h [n][DModel], attention within consecutive windows of window positions, then
// ln_post.
func (t *QwenASRTower) Layers(h []float32, n, window int) ([]float32, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(h) != n*t.cfg.DModel {
		return nil, fmt.Errorf("cuda: %d values for %d rows of %d", len(h), n, t.cfg.DModel)
	}
	return t.run(n, window, t.cfg.DModel,
		func(x Buffer) error { return gpu.Upload(x, h) },
		func(h, _ Buffer) Buffer { return h })
}

// Encode is audio.QwenASRClipDevice's: the front end, the layers and the projector, with one upload and one download. A clip whose activations do not fit
// beside the front end releases it, and that clip and the later ones go through Layers, which needs less.
func (t *QwenASRTower) Encode(feats []float32, T, n, window int) ([]float32, error) {
	c := t.cfg
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.front == nil {
		return nil, fmt.Errorf("cuda: Qwen3-ASR's front end is not on the device")
	}
	if len(feats) != c.MelBins*T || n > T/(2*c.NWindow)*t.front.steps {
		return nil, fmt.Errorf("cuda: %d feature values and %d positions for %d mels x %d frames", len(feats), n, c.MelBins, T)
	}
	out, err := t.run(n, window, c.OutputDim,
		func(x Buffer) error { return t.frontEnd(feats, T, n, x) },
		func(h, tmp Buffer) Buffer {
			out := t.g.ops.af(n * c.OutputDim)
			t.g.linear(h, &t.front.proj1, tmp, n)
			t.gelu(tmp, n*c.DModel)
			t.g.linear(tmp, &t.front.proj2, out, n)
			return out
		})
	var full *gpu.AllocFailure
	if errors.As(err, &full) {
		f := t.front
		t.front, t.frontErr = nil, err
		logs.Warnf("audio: Qwen3-ASR's front end and projector move to the CPU: a clip of %d positions does not fit beside them (%v)", n, full)
		if e := t.g.ops.do(func() error { f.release(t.g.ops); return nil }); e != nil {
			return nil, e
		}
	}
	return out, err
}

// frontEnd fills x [n][DModel] with the packed positions of feats [MelBins][T]: the chunks' rows in order, of which the last chunk may keep only its first.
func (t *QwenASRTower) frontEnd(feats []float32, T, n int, x Buffer) error {
	o, f, c := t.g.ops, t.front, t.cfg
	src := o.af(len(feats))
	if err := gpu.Upload(src, feats); err != nil {
		return err
	}
	D, chunk := c.DModel, 2*c.NWindow
	chunks := (n + f.steps - 1) / f.steps
	for lo := 0; lo < chunks; lo += qwenASRFrontChunks {
		B := min(qwenASRFrontChunks, chunks-lo)
		in, sB, sH, sW := src.At(4*lo*chunk), chunk, T, 1 // the features are mel-major over the whole clip
		H, W, C := c.MelBins, chunk, 1
		for i := range f.conv {
			Ho, Wo, K := (H+1)/2, (W+1)/2, f.conv[i].in
			rows := B * Ho * Wo
			o.launch(f.im2col, gpu.Grid1D(rows*K, 256), Arg(in), Arg(f.col[i]), i32(int32(H)), i32(int32(W)), i32(int32(C)), i32(int32(K)),
				i32(int32(sB)), i32(int32(sH)), i32(int32(sW)), i32(int32(rows*K)))
			t.g.linear(f.col[i], &f.conv[i], f.img[i], rows)
			H, W, C = Ho, Wo, c.Downsample
			t.gelu(f.img[i], rows*C)
			in, sB, sH, sW = f.img[i], H*W*C, W*C, C
		}
		m := B * W * C * H
		o.launch(f.flatten, gpu.Grid1D(m, 256), Arg(in), Arg(f.flat), i32(int32(H)), i32(int32(W)), i32(int32(C)), i32(int32(m)))
		rows := min(B*f.steps, n-lo*f.steps)
		out := x.At(4 * lo * f.steps * D)
		t.g.linear(f.flat, &f.convOut, out, rows)
		o.addVec(out, f.pos, rows*D)
	}
	return nil
}

// run is one clip on the device: fill writes the packed positions [n][DModel], the layers and ln_post run over them, and tail launches what follows on
// the last hidden state and a [n][DModel] scratch buffer, and names the buffer whose [n][width] values are the result. The caller holds mu.
func (t *QwenASRTower) run(n, window, width int, fill func(x Buffer) error, tail func(h, tmp Buffer) Buffer) ([]float32, error) {
	D, F := t.cfg.DModel, t.cfg.FFN
	if n <= 0 || window <= 0 {
		return nil, fmt.Errorf("cuda: %d rows in windows of %d", n, window)
	}
	if t.layers == nil {
		return nil, fmt.Errorf("cuda: the Qwen3-ASR encoder is closed")
	}
	segs := []int{0}
	for lo := window; lo < n; lo += window {
		segs = append(segs, lo)
	}
	segs = append(segs, n)
	var out []float32
	err := t.g.ops.do(func() error {
		o, a := t.g.ops, t.g
		defer o.releaseScratch()
		x, xn := o.af(n*D), o.af(n*D)
		regs := &towerRegs{x: x, xn: xn, q: o.af(n * D), k: o.af(n * D), v: o.af(n * D), ctx: o.af(n * D), tmp: o.af(n * D), mid: o.af(n * F)}
		if e := fill(x); e != nil {
			return e
		}
		env := &towerWalkEnv{geluErf: t.gelu, segs: segs}
		prog := audio.QwenASRProgram(t.cfg)
		for li := range t.layers {
			if e := a.walkBlock(prog, &t.layers[li], regs, n, env); e != nil {
				return fmt.Errorf("layer %d: %w", li, e)
			}
		}
		o.layerNorm(x, t.lnW, t.lnB, xn, n, D, a.eps)
		res := tail(xn, regs.tmp)
		if e := o.finish(); e != nil {
			return e
		}
		out = make([]float32, n*width)
		return gpu.Download(res, out)
	})
	if err != nil {
		return nil, fmt.Errorf("cuda: Qwen3-ASR encoder: %w", err)
	}
	return out, nil
}

// Close releases the device; Layers after it is an error.
func (t *QwenASRTower) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.layers = nil
	return t.g.Close()
}
