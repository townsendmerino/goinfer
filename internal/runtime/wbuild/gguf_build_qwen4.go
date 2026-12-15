package wbuild

import (
	"errors"
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// loadQwen4 loads a qwen4_moe checkpoint from llama.cpp's "qwen4exp" GGUF format.
// It reverses the GGUF converter's transforms (V-head tiling on GDN layers, (1+w)
// norm bake on all zero-centered norms except ssm_norm, fused HC down+inject, fused
// GDN qkv+gate and beta+alpha, and split QSA indexer q/k projections) so the shared
// qwen4 forward pass runs unchanged. Large PLE n-gram tables stay demand-paged from
// the mmap'd GGUF via RowDequantizer rather than being loaded into RAM.
func (b *ggufBuild) loadQwen4(q4 *archparts.Qwen4Params) (*darch.Weights, error) {
	if b.arch.Qwen35 == nil {
		return nil, fmt.Errorf("decoder(gguf-qwen4): missing Qwen35 linear-attention parameters")
	}
	hd := b.hidden
	hcDim := q4.HCCount * hd

	head := &archparts.Qwen4HeadWeights{Layers: make([]*archparts.Qwen4LayerWeights, b.arch.NumLayers)}
	var err error
	if head.FinalMixer, err = b.loadQwen4HCGGUF(q4, "output_hc_norm.weight", "", "output_hc_down.weight", "", "output_hc_up.weight", false); err != nil {
		return nil, err
	}

	loadLayer := func(i int) error {
		l := &b.w.Layers[i]
		ql := &archparts.Qwen4LayerWeights{}
		p := fmt.Sprintf("blk.%d.", i)
		var e error

		if ql.AttnHC, e = b.loadQwen4HCGGUF(q4, p+"hc_attn_norm.weight", p+"hc_attn_down_inject.weight", p+"hc_attn_down.weight", p+"hc_attn_inject.weight", p+"hc_attn_up.weight", true); e != nil {
			return e
		}
		if ql.MLPHC, e = b.loadQwen4HCGGUF(q4, p+"hc_ffn_norm.weight", p+"hc_ffn_down_inject.weight", p+"hc_ffn_down.weight", p+"hc_ffn_inject.weight", p+"hc_ffn_up.weight", true); e != nil {
			return e
		}
		if e = b.loadQwen4AttnGGUF(i, p, l, ql, q4); e != nil {
			return e
		}
		if e = b.loadQwen4MoEGGUF(i, p, l); e != nil {
			return e
		}
		if q4.PLEIndexOf(i) >= 0 {
			ple, err := b.loadQwen4PLEGGUF(p, q4, hd, hcDim)
			if err != nil {
				return err
			}
			ql.PLE = ple
		}
		head.Layers[i] = ql
		return nil
	}

	if err := ParallelLayers(b.arch.NumLayers, b.abort, loadLayer); err != nil {
		return nil, err
	}
	b.arch.Qwen4Head = head
	if b.sink != nil {
		if err := b.sink.WriteHeadGlobals(b.w, b.id); err != nil {
			return nil, err
		}
		if err := StreamLayers(b.w, b.arch, b.sink, func(int) error { return nil }); err != nil {
			return nil, err
		}
	}
	return b.w, nil
}

func (b *ggufBuild) qwen4F32Mat(name string, out, in int) ([]float32, error) {
	defer b.release(name)
	dims, data, err := b.g.Tensor(name)
	if err != nil {
		return nil, err
	}
	if len(dims) != 2 || dims[0] != in || dims[1] != out {
		return nil, fmt.Errorf("decoder(gguf-qwen4): %q dims %v, want [in=%d, out=%d]", name, dims, in, out)
	}
	return data, nil
}

func (b *ggufBuild) qwen4WrapQ(name string, f []float32, out, in int) linalg.WeightMat {
	return b.h.QuantizeLayerWM(linalg.WrapF32(f, out, in), MatmulQuant(b.quant, name), b.needCanonical, b.skipRow4)
}

func (b *ggufBuild) qwen4WMQ(name string, out, in int) (linalg.WeightMat, error) {
	f, err := b.qwen4F32Mat(name, out, in)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	return b.qwen4WrapQ(name, f, out, in), nil
}

func (b *ggufBuild) loadQwen4HCGGUF(q4 *archparts.Qwen4Params, normName, downInjectName, downName, injectName, upName string, withInject bool) (archparts.Qwen4GatedResidualWeights, error) {
	hcDim := q4.HCCount * b.hidden
	hcLR := q4.HCLowrank
	var out archparts.Qwen4GatedResidualWeights
	var err error
	if out.HCNorm, err = b.vnorm(normName, hcDim); err != nil {
		return out, err
	}
	if withInject && b.g.Has(downInjectName) {
		merged, err := b.qwen4F32Mat(downInjectName, hcLR+q4.HCCount, hcDim)
		if err != nil {
			return out, err
		}
		split := hcLR * hcDim
		downData := make([]float32, split)
		copy(downData, merged[:split])
		injectData := make([]float32, q4.HCCount*hcDim)
		copy(injectData, merged[split:])
		out.InputMixDown = b.qwen4WrapQ(downInjectName, downData, hcLR, hcDim)
		out.BlockInject = b.qwen4WrapQ(downInjectName, injectData, q4.HCCount, hcDim)
	} else {
		if out.InputMixDown, err = b.qwen4WMQ(downName, hcLR, hcDim); err != nil {
			return out, err
		}
		if withInject {
			if out.BlockInject, err = b.qwen4WMQ(injectName, q4.HCCount, hcDim); err != nil {
				return out, err
			}
		}
	}
	if out.InputMixUp, err = b.qwen4WMQ(upName, hcDim, hcLR); err != nil {
		return out, err
	}
	return out, nil
}

func (b *ggufBuild) loadQwen4AttnGGUF(i int, p string, l *darch.LayerWeights, ql *archparts.Qwen4LayerWeights, q4 *archparts.Qwen4Params) error {
	hd := b.hidden
	if b.arch.IsLinearLayer(i) {
		q35 := b.arch.Qwen35
		numK, numV := q35.NumKeyHeads, q35.NumValueHeads
		vpk := numV / numK
		hkd, hvd := q35.KeyHeadDim, q35.ValueHeadDim
		keyDim, valueDim := hkd*numK, hvd*numV
		convDim := 2*keyDim + valueDim

		d := &archparts.DeltaNetWeights{}
		var qkv, z []float32
		var err error
		if b.g.Has(p + "attn_qkv_gate.weight") {
			merged, err := b.qwen4F32Mat(p+"attn_qkv_gate.weight", convDim+valueDim, hd)
			if err != nil {
				return err
			}
			split := convDim * hd
			qkv = make([]float32, split)
			copy(qkv, merged[:split])
			z = make([]float32, valueDim*hd)
			copy(z, merged[split:])
		} else {
			if qkv, err = b.qwen4F32Mat(p+"attn_qkv.weight", convDim, hd); err != nil {
				return err
			}
			if z, err = b.qwen4F32Mat(p+"attn_gate.weight", valueDim, hd); err != nil {
				return err
			}
		}
		vOff := 2 * keyDim * hd
		copy(qkv[vOff:], UntileVHeads(qkv[vOff:], 1, numK, vpk, hvd, hd))
		d.InProjQKV = b.qwen4WrapQ(p+"attn_qkv.weight", qkv, convDim, hd)
		d.InProjZ = b.qwen4WrapQ(p+"attn_gate.weight", UntileVHeads(z, 1, numK, vpk, hvd, hd), valueDim, hd)

		var beta, alpha []float32
		if b.g.Has(p + "ssm_beta_alpha.weight") {
			merged, err := b.qwen4F32Mat(p+"ssm_beta_alpha.weight", 2*numV, hd)
			if err != nil {
				return err
			}
			split := numV * hd
			beta, alpha = merged[:split], merged[split:]
		} else {
			if beta, err = b.qwen4F32Mat(p+"ssm_beta.weight", numV, hd); err != nil {
				return err
			}
			if alpha, err = b.qwen4F32Mat(p+"ssm_alpha.weight", numV, hd); err != nil {
				return err
			}
		}
		d.InProjB = UntileVHeads(beta, 1, numK, vpk, 1, hd)
		d.InProjA = UntileVHeads(alpha, 1, numK, vpk, 1, hd)

		cw, err := b.qwen4F32Mat(p+"ssm_conv1d.weight", convDim, q35.ConvKernel)
		if err != nil {
			return err
		}
		vOffC := 2 * keyDim * q35.ConvKernel
		copy(cw[vOffC:], UntileVHeads(cw[vOffC:], 1, numK, vpk, hvd, q35.ConvKernel))
		d.ConvW = cw

		av, err := b.vec(p+"ssm_a", numV)
		if err != nil {
			return err
		}
		d.NegExpA = UntileVHeads(av, 1, numK, vpk, 1, 1)

		dt, err := b.vec(p+"ssm_dt.bias", numV)
		if err != nil {
			return err
		}
		d.DtBias = UntileVHeads(dt, 1, numK, vpk, 1, 1)

		if d.NormW, err = b.vec(p+"ssm_norm.weight", hvd); err != nil {
			return err
		}
		op, err := b.qwen4F32Mat(p+"ssm_out.weight", hd, valueDim)
		if err != nil {
			return err
		}
		d.OutProj = b.qwen4WrapQ(p+"ssm_out.weight", UntileVHeads(op, hd, numK, vpk, hvd, 1), hd, valueDim)
		l.Delta = d
		return nil
	}

	a := &archparts.QwenAttnWeights{}
	shd := b.arch.HeadDim
	kvDim := b.arch.NumKVHeads * shd
	var e error
	if a.QProj, e = b.qwen4WMQ(p+"attn_q.weight", b.arch.NumHeads*shd*2, hd); e != nil {
		return e
	}
	if a.KProj, e = b.qwen4WMQ(p+"attn_k.weight", kvDim, hd); e != nil {
		return e
	}
	if a.VProj, e = b.qwen4WMQ(p+"attn_v.weight", kvDim, hd); e != nil {
		return e
	}
	if a.OProj, e = b.qwen4WMQ(p+"attn_output.weight", hd, b.arch.NumHeads*shd); e != nil {
		return e
	}
	if a.QNorm, e = b.vnorm(p+"attn_q_norm.weight", shd); e != nil {
		return e
	}
	if a.KNorm, e = b.vnorm(p+"attn_k_norm.weight", shd); e != nil {
		return e
	}
	l.QAttn = a

	idx := &archparts.Qwen4QSAIndexerWeights{}
	qRows := q4.IndexerNHeads * q4.IndexerHeadDim
	kRows := q4.IndexerKVHeads * q4.IndexerHeadDim
	iq, err := b.qwen4F32Mat(p+"indexer.q_proj.weight", qRows, hd)
	if err != nil {
		return err
	}
	ik, err := b.qwen4F32Mat(p+"indexer.k_proj.weight", kRows, hd)
	if err != nil {
		return err
	}
	qk := make([]float32, len(iq)+len(ik))
	copy(qk, iq)
	copy(qk[len(iq):], ik)
	idx.IndexQKProj = b.qwen4WrapQ(p+"indexer.q_proj.weight", qk, qRows+kRows, hd)
	if idx.QLayerNorm, e = b.vnorm(p+"indexer.q_norm.weight", q4.IndexerHeadDim); e != nil {
		return e
	}
	if idx.KLayerNorm, e = b.vnorm(p+"indexer.k_norm.weight", q4.IndexerHeadDim); e != nil {
		return e
	}
	ql.Indexer = idx
	return nil
}

func (b *ggufBuild) loadQwen4MoEGGUF(i int, p string, l *darch.LayerWeights) error {
	hd := b.hidden
	var e error
	if l.Router, e = b.streamMat(p+"ffn_gate_inp.weight", b.arch.MoE.NumExperts, hd, QuantNone, func(r int) int { return r * hd }); e != nil {
		return e
	}
	expInter := b.arch.MoE.IntermediateDim
	gate, gerr := b.stackedExperts(p+"ffn_gate_exps.weight", expInter, hd, b.arch.MoE.NumExperts)
	up, uerr := b.stackedExperts(p+"ffn_up_exps.weight", expInter, hd, b.arch.MoE.NumExperts)
	down, derr := b.stackedExperts(p+"ffn_down_exps.weight", hd, expInter, b.arch.MoE.NumExperts)
	if gerr != nil || uerr != nil || derr != nil {
		return fmt.Errorf("decoder(gguf-qwen4): experts layer %d: %w", i, errors.Join(gerr, uerr, derr))
	}
	l.Experts = make([]archparts.ExpertWeights, b.arch.MoE.NumExperts)
	for ei := range b.arch.MoE.NumExperts {
		l.Experts[ei] = archparts.ExpertWeights{Gate: gate[ei], Up: up[ei], Down: down[ei]}
	}
	sInter := b.arch.MoE.SharedIntermediateDim
	if sInter > 0 {
		if l.SharedExpert.Gate, e = b.mat(p+"ffn_gate_shexp.weight", sInter, hd); e != nil {
			return e
		}
		if l.SharedExpert.Up, e = b.mat(p+"ffn_up_shexp.weight", sInter, hd); e != nil {
			return e
		}
		if l.SharedExpert.Down, e = b.mat(p+"ffn_down_shexp.weight", hd, sInter); e != nil {
			return e
		}
		sg, err := b.vec(p+"ffn_gate_inp_shexp.weight", hd)
		if err != nil {
			return err
		}
		l.SharedGate = linalg.WrapF32(sg, 1, hd)
	}
	return nil
}

func (b *ggufBuild) loadQwen4PLEGGUF(prefix string, q4 *archparts.Qwen4Params, hd, hcDim int) (*archparts.Qwen4PLEWeights, error) {
	p := &archparts.Qwen4PLEWeights{}
	var err error
	if p.KeyProj, err = b.qwen4WMQ(prefix+"ple_key.weight", hcDim, q4.PLEEmbedDim); err != nil {
		return nil, err
	}
	if p.ValueProj, err = b.qwen4WMQ(prefix+"ple_value.weight", hd, q4.PLEEmbedDim); err != nil {
		return nil, err
	}
	if p.NormKey, err = b.vnorm(prefix+"ple_norm_key.weight", hcDim); err != nil {
		return nil, err
	}
	if p.NormQuery, err = b.vnorm(prefix+"ple_norm_query.weight", hcDim); err != nil {
		return nil, err
	}
	if p.NormConv, err = b.vnorm(prefix+"ple_norm_conv.weight", hcDim); err != nil {
		return nil, err
	}
	if p.Conv1D, err = b.qwen4F32Mat(prefix+"ple_conv1d.weight", hcDim, q4.PLEConvKernelSize); err != nil {
		return nil, err
	}

	var ok bool
	if p.LayerMultipliers, ok = ggufInt64Array(b.g.Metadata["qwen4exp.ple.layer_multipliers"]); !ok {
		return nil, fmt.Errorf("decoder(gguf-qwen4): missing qwen4exp.ple.layer_multipliers metadata")
	}
	if p.HeadVocabSizes, ok = ggufInt64Array(b.g.Metadata["qwen4exp.ple.head_vocab_sizes"]); !ok {
		return nil, fmt.Errorf("decoder(gguf-qwen4): missing qwen4exp.ple.head_vocab_sizes metadata")
	}
	if p.HeadOffsets, ok = ggufInt64Array(b.g.Metadata["qwen4exp.ple.head_offsets"]); !ok {
		return nil, fmt.Errorf("decoder(gguf-qwen4): missing qwen4exp.ple.head_offsets metadata")
	}
	ngramHeads := (q4.NgramSize - 1) * q4.HeadsPerNgram
	p.HeadDim = q4.PLEEmbedDim / ngramHeads
	need, err := qwen4NgramRowsIndexed(p.HeadOffsets, p.HeadVocabSizes, ngramHeads)
	if err != nil {
		return nil, fmt.Errorf("decoder(gguf-qwen4): ple metadata: %w", err)
	}

	const tableName = "per_layer_token_embd.weight"
	dims, ok := b.g.Dims(tableName)
	if !ok {
		return nil, fmt.Errorf("decoder(gguf-qwen4): missing %s", tableName)
	}
	if len(dims) != 2 || dims[0] != p.HeadDim {
		return nil, fmt.Errorf("decoder(gguf-qwen4): %s dims %v, want [in=%d, rows]", tableName, dims, p.HeadDim)
	}
	rows := dims[1]
	if int64(rows) < need {
		return nil, fmt.Errorf("decoder(gguf-qwen4): %s has %d rows, the hash heads index %d", tableName, rows, need)
	}
	p.NgramRows = rows

	var scale float32
	if b.g.Has("per_layer_token_embd.scale") {
		sv, err := b.vec("per_layer_token_embd.scale", 1)
		if err != nil {
			return nil, err
		}
		scale = sv[0]
		b.scales.claim(tableName)
	}

	if !Qwen4NgramPaged(tableName, dims) {
		tbl, err := b.qwen4F32Mat(tableName, rows, p.HeadDim)
		if err != nil {
			return nil, err
		}
		if scale != 0 && scale != 1 {
			for i := range tbl {
				tbl[i] *= scale
			}
		}
		p.NgramTable = tbl
		return p, nil
	}

	_, into, err := b.g.RowDequantizer(tableName)
	if err != nil {
		return nil, fmt.Errorf("decoder(gguf-qwen4): %s RowDequantizer: %w", tableName, err)
	}
	b.release(tableName) // advisory MADV_DONTNEED; demand-paged reads re-fault only the accessed row's page
	b.w.GGUF = b.g       // keep the GGUF mapping open for the lifetime of Weights (Model.Close closes it)
	p.DiskShards = []archparts.Qwen4NgramShard{{
		RowInto:  into,
		Scale:    scale,
		RowStart: 0,
		Rows:     int64(rows),
		Cols:     p.HeadDim,
	}}
	return p, nil
}

func ggufInt64Array(v any) ([]int64, bool) {
	a, ok := v.([]any)
	if !ok || len(a) == 0 {
		return nil, false
	}
	out := make([]int64, len(a))
	for i, e := range a {
		switch n := e.(type) {
		case int64:
			out[i] = n
		case uint64:
			out[i] = int64(n)
		case int32:
			out[i] = int64(n)
		case uint32:
			out[i] = int64(n)
		case int:
			out[i] = int64(n)
		default:
			return nil, false
		}
	}
	return out, true
}
