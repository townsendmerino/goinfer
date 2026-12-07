package wbuild

import (
	"errors"
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// qwen3_5_moe (qwen35moe): the Gated DeltaNet / gated-softmax hybrid. The GGUF
// converter bakes layout transforms the HF safetensors path never sees — V
// heads tiled (num_v>num_k), A_log stored as −exp(A_log), the standard norms
// (1+w)'d (ssm_norm exempt) — all reversed here so the shared forward runs
// unchanged. Attention stays f32 (parity-first, like the safetensors path);
// experts/embeddings quantize. Only blk.{0..NumLayers-1} load — the trailing
// NextN/MTP block is excluded by ggufQwen35Config's NumLayers.
func (b *ggufBuild) loadQwen35(q *archparts.Qwen35Params) (*darch.Weights, error) {
	arch, g, w, quant, needCanonical, skipRow4, sink, abort, hidden := b.arch, b.g, b.w, b.quant, b.needCanonical, b.skipRow4, b.sink, b.abort, b.hidden
	streamMat, mat, vec, vnorm, stackedExperts := b.streamMat, b.mat, b.vec, b.vnorm, b.stackedExperts
	numK, numV := q.NumKeyHeads, q.NumValueHeads
	vpk := numV / numK
	hkd, hvd := q.KeyHeadDim, q.ValueHeadDim
	keyDim, valueDim := hkd*numK, hvd*numV
	convDim := 2*keyDim + valueDim
	// f32mat dequantizes a [out, in] tensor to a row-major f32 slice. Some of these need a
	// layout transform (untileVHeads) before they can be used, so the f32 form is still the
	// working intermediate; wmQ below wraps the result and applies Options.Quant.
	f32mat := func(name string, out, in int) ([]float32, error) {
		defer b.release(name)
		dims, data, derr := g.Tensor(name)
		if derr != nil {
			return nil, derr
		}
		if len(dims) != 2 || dims[0] != in || dims[1] != out {
			return nil, fmt.Errorf("decoder(gguf-qwen35): %q dims %v, want [in=%d, out=%d]", name, dims, in, out)
		}
		return data, nil
	}
	wrapQ := func(name string, f []float32, out, in int) linalg.WeightMat {
		return b.h.QuantizeLayerWM(linalg.WrapF32(f, out, in), MatmulQuant(quant, name), needCanonical, skipRow4)
	}
	// wmQ is f32mat + Options.Quant, for the projections that dominate decode bandwidth. Transform-then-quantize: the untile
	// below has to see f32. These are the projections for which the row4 side-copy is waste, so both route through the
	// skip-aware wrapper like every other family's layer projections. The precision is resolved per tensor (MatmulQuant), so
	// int4mix gives these attention projections int8, as the fit guard prices them.
	wmQ := func(name string, out, in int) (linalg.WeightMat, error) {
		f, e := f32mat(name, out, in)
		if e != nil {
			return linalg.WeightMat{}, e
		}
		return wrapQ(name, f, out, in), nil
	}
	loadQ35 := func(i int) error {
		l := &w.Layers[i]
		p := fmt.Sprintf("blk.%d.", i)
		var e error
		// attn_norm = input_layernorm (pre-attn); post_attention_norm =
		// post_attention_layernorm (pre-MLP, Pre2). Both (1+w)'d → vnorm subtracts.
		if l.PreAttnNorm, e = vnorm(p+"attn_norm.weight", hidden); e != nil {
			return e
		}
		if l.PreMLPNorm, e = vnorm(p+"post_attention_norm.weight", hidden); e != nil {
			return e
		}
		if arch.IsLinearLayer(i) {
			d := &archparts.DeltaNetWeights{}
			// in_proj_qkv (attn_qkv): only the V output rows are tiled; q/k untouched.
			qkv, err := f32mat(p+"attn_qkv.weight", convDim, hidden)
			if err != nil {
				return err
			}
			vOff := 2 * keyDim * hidden
			copy(qkv[vOff:], UntileVHeads(qkv[vOff:], 1, numK, vpk, hvd, hidden))
			d.InProjQKV = wrapQ(p+"attn_qkv.weight", qkv, convDim, hidden)
			// in_proj_z (attn_gate): all rows tiled.
			z, err := f32mat(p+"attn_gate.weight", valueDim, hidden)
			if err != nil {
				return err
			}
			d.InProjZ = wrapQ(p+"attn_gate.weight", UntileVHeads(z, 1, numK, vpk, hvd, hidden), valueDim, hidden)
			// in_proj_a / in_proj_b (ssm_alpha/ssm_beta): one row per value head (hd=1).
			a, err := f32mat(p+"ssm_alpha.weight", numV, hidden)
			if err != nil {
				return err
			}
			d.InProjA = UntileVHeads(a, 1, numK, vpk, 1, hidden)
			b, err := f32mat(p+"ssm_beta.weight", numV, hidden)
			if err != nil {
				return err
			}
			d.InProjB = UntileVHeads(b, 1, numK, vpk, 1, hidden)
			// conv1d (ssm_conv1d): only the V channel block tiled; trail = kernel width.
			cw, err := f32mat(p+"ssm_conv1d.weight", convDim, q.ConvKernel)
			if err != nil {
				return err
			}
			vOffC := 2 * keyDim * q.ConvKernel
			copy(cw[vOffC:], UntileVHeads(cw[vOffC:], 1, numK, vpk, hvd, q.ConvKernel))
			d.ConvW = cw
			// ssm_a is already −exp(A_log); reorder by value head (1-D).
			av, err := vec(p+"ssm_a", numV)
			if err != nil {
				return err
			}
			d.NegExpA = UntileVHeads(av, 1, numK, vpk, 1, 1)
			// dt_bias (ssm_dt.bias): reorder by value head (1-D).
			dt, err := vec(p+"ssm_dt.bias", numV)
			if err != nil {
				return err
			}
			d.DtBias = UntileVHeads(dt, 1, numK, vpk, 1, 1)
			// ssm_norm: per-head_v_dim gated-RMSNorm weight — NOT tiled and NOT
			// (1+w)'d by the converter, so load raw (vec, not vnorm).
			if d.NormW, err = vec(p+"ssm_norm.weight", hvd); err != nil {
				return err
			}
			// out_proj (ssm_out): the value/input columns are tiled.
			op, err := f32mat(p+"ssm_out.weight", hidden, valueDim)
			if err != nil {
				return err
			}
			d.OutProj = wrapQ(p+"ssm_out.weight", UntileVHeads(op, hidden, numK, vpk, hvd, 1), hidden, valueDim)
			l.Delta = d
		} else {
			// Gated softmax layer: double-width q_proj (query ‖ gate per head, kept
			// fused in attn_q), per-head QK-norm. NEOX rope ⇒ no q/k permute.
			a := &archparts.QwenAttnWeights{}
			shd := arch.HeadDim
			kvDim := arch.NumKVHeads * shd
			if a.QProj, e = wmQ(p+"attn_q.weight", arch.NumHeads*shd*2, hidden); e != nil {
				return e
			}
			if a.KProj, e = wmQ(p+"attn_k.weight", kvDim, hidden); e != nil {
				return e
			}
			if a.VProj, e = wmQ(p+"attn_v.weight", kvDim, hidden); e != nil {
				return e
			}
			if a.OProj, e = wmQ(p+"attn_output.weight", hidden, arch.NumHeads*shd); e != nil {
				return e
			}
			if a.QNorm, e = vnorm(p+"attn_q_norm.weight", shd); e != nil {
				return e
			}
			if a.KNorm, e = vnorm(p+"attn_k_norm.weight", shd); e != nil {
				return e
			}
			l.QAttn = a
		}
		// DENSE (Qwen3.8, llama.cpp arch "qwen35"): a plain SwiGLU where the MoE sibling has a router. The rest of this loader (the
		// V un-tile, the -exp(A_log) un-bake, the (1+w) norms) is shared.
		if arch.MoE == nil {
			if l.GateProj, e = mat(p+"ffn_gate.weight", arch.IntermediateDim, hidden); e != nil {
				return e
			}
			if l.UpProj, e = mat(p+"ffn_up.weight", arch.IntermediateDim, hidden); e != nil {
				return e
			}
			if l.DownProj, e = mat(p+"ffn_down.weight", hidden, arch.IntermediateDim); e != nil {
				return e
			}
			return nil
		}
		// MoE FFN (every layer): router f32 (matching safetensors), 256 stacked
		// experts quantized, shared expert quantized + f32 sigmoid gate.
		if l.Router, e = streamMat(p+"ffn_gate_inp.weight", arch.MoE.NumExperts, hidden, QuantNone, func(r int) int { return r * hidden }); e != nil {
			return e
		}
		expInter := arch.MoE.IntermediateDim
		gate, gerr := stackedExperts(p+"ffn_gate_exps.weight", expInter, hidden, arch.MoE.NumExperts)
		up, uerr := stackedExperts(p+"ffn_up_exps.weight", expInter, hidden, arch.MoE.NumExperts)
		down, derr := stackedExperts(p+"ffn_down_exps.weight", hidden, expInter, arch.MoE.NumExperts)
		if gerr != nil || uerr != nil || derr != nil {
			return fmt.Errorf("decoder(gguf-qwen35): experts layer %d: %w", i, errors.Join(gerr, uerr, derr))
		}
		l.Experts = make([]archparts.ExpertWeights, arch.MoE.NumExperts)
		for ei := range arch.MoE.NumExperts {
			l.Experts[ei] = archparts.ExpertWeights{Gate: gate[ei], Up: up[ei], Down: down[ei]}
		}
		sInter := arch.MoE.SharedIntermediateDim
		if l.SharedExpert.Gate, e = mat(p+"ffn_gate_shexp.weight", sInter, hidden); e != nil {
			return e
		}
		if l.SharedExpert.Up, e = mat(p+"ffn_up_shexp.weight", sInter, hidden); e != nil {
			return e
		}
		if l.SharedExpert.Down, e = mat(p+"ffn_down_shexp.weight", hidden, sInter); e != nil {
			return e
		}
		// shared_expert_gate (ffn_gate_inp_shexp): 1-D [hidden] → [1, hidden] f32.
		sg, err := vec(p+"ffn_gate_inp_shexp.weight", hidden)
		if err != nil {
			return err
		}
		l.SharedGate = linalg.WrapF32(sg, 1, hidden)
		return nil
	}
	// Streaming (sink != nil, e.g. cmd/prequant): loadQ35 builds one layer's data independently of every other layer
	// (parallelLayers's concurrency is a speed choice, not a correctness dependency), so streamLayers' build, write and
	// release, a window of layers at a time, writes bit-identical per-layer output while bounding peak RSS to about one
	// window. Non-streaming (sink == nil): all layers in parallel.
	if sink != nil {
		if err := StreamLayers(w, arch, sink, loadQ35); err != nil {
			return nil, err
		}
		return w, nil
	}
	if err := ParallelLayers(arch.NumLayers, abort, loadQ35); err != nil {
		return nil, err
	}
	return w, nil
}
