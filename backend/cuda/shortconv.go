//go:build cuda

package cuda

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

type shortConvParams struct {
	convDim, convK int
}

type hostShortConv struct {
	in, out hostW
	convW   []float32
}

type cudaShortConv struct {
	in, out cudaWQ
	convW   Buffer
	win     Buffer // rolling conv window of depth convK-1 (oldest first, mem.LineState)
}

type shortConvState struct {
	sconv          *shortConvParams
	scStep         Pipeline
	scOutW8F32     Pipeline
	dnAttnGateHead Pipeline
	scProj, scY    Buffer
}

func buildShortConvParams(m residentModel) (*shortConvParams, error) {
	g := m.BackendView().Weights().Arch.LFM2
	if g == nil {
		return nil, nil
	}
	if g.ConvDim <= 0 || g.ConvLCache <= 0 {
		return nil, fmt.Errorf("short-conv invalid geometry dim=%d K=%d", g.ConvDim, g.ConvLCache)
	}
	return &shortConvParams{convDim: g.ConvDim, convK: g.ConvLCache}, nil
}

func quantizeShortConvMatCUDA(wm *linalg.WeightMat) (linalg.WeightMat, error) {
	if _, _, _, ok := wm.Int8(); ok {
		return *wm, nil
	}
	rows, cols := wm.Rows(), wm.Cols()
	if rows <= 0 || cols <= 0 {
		return linalg.WeightMat{}, fmt.Errorf("empty short-conv projection %dx%d", rows, cols)
	}
	f32 := make([]float32, rows*cols)
	for r := range rows {
		wm.Row(r, f32[r*cols:(r+1)*cols])
	}
	return linalg.QuantizeInt8(f32, rows, cols, false), nil
}

func packShortConvLayer(m residentModel, l, hidden int, p *shortConvParams) (hostShortConv, error) {
	sc := m.BackendView().Weights().Layers[l].ShortConv
	if sc == nil {
		return hostShortConv{}, fmt.Errorf("layer %d: short-conv weights are nil", l)
	}
	if sc.InProj.Rows() != 3*p.convDim || sc.InProj.Cols() != hidden ||
		sc.OutProj.Rows() != hidden || sc.OutProj.Cols() != p.convDim {
		return hostShortConv{}, fmt.Errorf("layer %d: short-conv projections %dx%d and %dx%d, want %dx%d and %dx%d",
			l, sc.InProj.Rows(), sc.InProj.Cols(), sc.OutProj.Rows(), sc.OutProj.Cols(),
			3*p.convDim, hidden, hidden, p.convDim)
	}
	if len(sc.ConvW) != p.convDim*p.convK {
		return hostShortConv{}, fmt.Errorf("layer %d: short-conv conv_w len %d, want %d", l, len(sc.ConvW), p.convDim*p.convK)
	}
	inWM, err := quantizeShortConvMatCUDA(&sc.InProj)
	if err != nil {
		return hostShortConv{}, fmt.Errorf("layer %d in_proj: %w", l, err)
	}
	outWM, err := quantizeShortConvMatCUDA(&sc.OutProj)
	if err != nil {
		return hostShortConv{}, fmt.Errorf("layer %d out_proj: %w", l, err)
	}
	var h hostShortConv
	if h.in, err = planWeight(&inWM); err != nil {
		return hostShortConv{}, fmt.Errorf("layer %d in_proj: %w", l, err)
	}
	if h.out, err = planWeight(&outWM); err != nil {
		return hostShortConv{}, fmt.Errorf("layer %d out_proj: %w", l, err)
	}
	h.convW = sc.ConvW
	return h, nil
}

func (r *cudaResident) loadShortConvKernels(p *shortConvParams, needHeadGate, needGeluErf bool) error {
	defer r.onLine(mem.LineScratch)()
	mod, err := r.dev.CompileLibrary(shortConvPTX)
	if err != nil {
		return fmt.Errorf("cuda: JIT shortconv.ptx: %w", err)
	}
	if p != nil {
		if r.scStep, err = r.dev.NewComputePipeline(mod, "short_conv_step"); err != nil {
			return fmt.Errorf("cuda: shortconv kernel %q: %w", "short_conv_step", err)
		}
		if r.scOutW8F32, err = r.dev.NewComputePipeline(mod, "gemv_w8f32_sc"); err != nil {
			return fmt.Errorf("cuda: shortconv kernel %q: %w", "gemv_w8f32_sc", err)
		}
		r.scProj = r.af(3 * p.convDim)
		r.scY = r.af(p.convDim)
	}
	if needHeadGate {
		if r.dnAttnGateHead, err = r.dev.NewComputePipeline(mod, "delta_attn_gate_head"); err != nil {
			return fmt.Errorf("cuda: shortconv kernel %q: %w", "delta_attn_gate_head", err)
		}
	}
	if needGeluErf {
		name := "glu_quant_erf"
		if r.actG32 {
			name = "glu_quant_g32_erf"
		}
		if r.fSw, err = r.dev.NewComputePipeline(mod, name); err != nil {
			return fmt.Errorf("cuda: shortconv kernel %q: %w", name, err)
		}
	}
	return nil
}

func (r *cudaResident) shortConvMixer(Ly *cudaLayer, l int) error {
	p, S := r.sconv, Ly.sconv
	nullBias := ArgNull()
	if e := r.rms(r.x, Ly.preNorm, r.aq, r.aSc); e != nil {
		return e
	}
	if e := r.doG(S.in, r.aq, r.aSc, nullBias, r.scProj, 0); e != nil {
		return e
	}
	if e := r.launch(r.scStep, g1cfg(p.convDim, 256),
		Arg(r.scProj), Arg(S.convW), Arg(S.win), Arg(r.scY),
		gpu.ArgValue(int32(p.convDim)), gpu.ArgValue(int32(p.convK))); e != nil {
		return e
	}
	outCfg := LaunchConfig{GridX: uint32((r.hidden + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
	if Ly.walk.MixerOutMode == program.OutPostNormResidual {
		if e := r.launch(r.scOutW8F32, outCfg,
			Arg(S.out.W), Arg(S.out.ws), Arg(r.scY), Arg(r.oO),
			gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(int32(p.convDim/4)), gpu.ArgValue(int32(0))); e != nil {
			return e
		}
		if e := r.normPostF32(r.oO, Ly.postAttnNorm); e != nil {
			return e
		}
		return r.launch(r.fRes, g1cfg(r.hidden, 256), Arg(r.x), Arg(r.oO), gpu.ArgValue(int32(r.hidden)))
	}
	return r.launch(r.scOutW8F32, outCfg,
		Arg(S.out.W), Arg(S.out.ws), Arg(r.scY), Arg(r.x),
		gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(int32(p.convDim/4)), gpu.ArgValue(int32(1)))
}

// resetShortConvState zeroes every short-conv layer's bound window, the whole of each buffer as the state list sized it.
func (r *cudaResident) resetShortConvState() error {
	if r.sconv == nil {
		return nil
	}
	zero := zeroFloats()
	for i := range r.layers {
		L := &r.layers[i]
		if L.mixer != decoder.MixerShortConv || L.sconv == nil {
			continue
		}
		if e := gpu.Upload(L.sconv.win, zero(L.sconv.win.Len())); e != nil {
			return e
		}
	}
	return nil
}
