package wbuild

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// LoadQwen4MTPSafetensors loads Qwen4-MoE's Multi-Token Prediction (MTP) block (mtp.*) from a
// safetensors checkpoint directory (single-file or sharded via model.safetensors.index.json).
func LoadQwen4MTPSafetensors(dir string, arch *darch.Architecture, quant QuantMode, needCanonical, skipRow4 bool, h *Hooks) (*archparts.Qwen4MTPWeights, error) {
	if arch == nil || arch.Qwen4 == nil || arch.MoE == nil {
		return nil, fmt.Errorf("wbuild(qwen4-mtp): model is not a Qwen4-MoE architecture")
	}
	var st *safetensors.SafetensorsFile
	var err error
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	if _, statErr := os.Stat(indexPath); statErr == nil {
		st, err = safetensors.OpenSafetensorsShardedMmap(indexPath)
	} else {
		st, err = safetensors.OpenSafetensorsMmap(filepath.Join(dir, "model.safetensors"))
	}
	if err != nil {
		return nil, fmt.Errorf("wbuild(qwen4-mtp): open %s: %w", dir, err)
	}
	defer st.Close()

	q4 := arch.Qwen4
	hd := arch.HiddenDim
	hcDim := q4.HCCount * hd
	f32 := func(name string, dims ...int) ([]float32, error) { return st.TensorF32(name, dims...) }
	mkF32 := func(name string, rows, cols int) (linalg.WeightMat, error) {
		v, e := f32(name, rows, cols)
		if e != nil {
			return linalg.WeightMat{}, e
		}
		return linalg.WrapF32(v, rows, cols), nil
	}
	mkQ := func(name string, rows, cols int) (linalg.WeightMat, error) {
		m, e := mkF32(name, rows, cols)
		if e != nil {
			return linalg.WeightMat{}, e
		}
		return h.QuantizeLayerWM(m, quant, needCanonical, skipRow4), nil
	}
	loadHC := func(prefix string, useCombine bool) (archparts.Qwen4GatedResidualWeights, error) {
		var hc archparts.Qwen4GatedResidualWeights
		var e error
		if hc.HCNorm, e = f32(prefix+"hc_norm.weight", hcDim); e != nil {
			return hc, e
		}
		if hc.InputMixDown, e = mkQ(prefix+"input_mix_weight_down.weight", q4.HCLowrank, hcDim); e != nil {
			return hc, e
		}
		if hc.InputMixUp, e = mkQ(prefix+"input_mix_weight_up.weight", hcDim, q4.HCLowrank); e != nil {
			return hc, e
		}
		if useCombine {
			if hc.BlockInject, e = mkQ(prefix+"block_inject_weight.weight", q4.HCCount, hcDim); e != nil {
				return hc, e
			}
		}
		return hc, nil
	}

	out := &archparts.Qwen4MTPWeights{}
	if out.PreFCNormEmbed, err = f32("mtp.pre_fc_norm_embedding.weight", hd); err != nil {
		return nil, err
	}
	if out.PreFCNormHidden, err = f32("mtp.pre_fc_norm_hidden.weight", hcDim); err != nil {
		return nil, err
	}
	if out.FCEmbed, err = mkQ("mtp.fc_embedding.weight", hd, hd); err != nil {
		return nil, err
	}
	if out.FCHidden, err = mkQ("mtp.fc_hidden.weight", hd, hd); err != nil {
		return nil, err
	}
	if out.FinalMixer, err = loadHC("mtp.hyper_connection_mixer.", false); err != nil {
		return nil, err
	}
	const lp = "mtp.layers.0."
	if out.AttnHC, err = loadHC(lp+"attn_hyper_connection.", true); err != nil {
		return nil, err
	}
	if out.MLPHC, err = loadHC(lp+"mlp_hyper_connection.", true); err != nil {
		return nil, err
	}
	if err = loadQwen4MTPSafetensorsAttnMoE(st, lp, arch, quant, needCanonical, skipRow4, h, f32, mkF32, mkQ, out); err != nil {
		return nil, err
	}
	return out, nil
}

func loadQwen4MTPSafetensorsAttnMoE(
	st *safetensors.SafetensorsFile, lp string, arch *darch.Architecture,
	quant QuantMode, needCanonical, skipRow4 bool, h *Hooks,
	f32 func(string, ...int) ([]float32, error),
	mkF32, mkQ func(string, int, int) (linalg.WeightMat, error),
	out *archparts.Qwen4MTPWeights,
) error {
	q4 := arch.Qwen4
	hd, shd := arch.HiddenDim, arch.HeadDim
	kvDim := arch.NumKVHeads * shd
	var err error

	qa := &archparts.QwenAttnWeights{}
	if qa.QProj, err = mkQ(lp+"self_attn.q_proj.weight", arch.NumHeads*shd*2, hd); err != nil {
		return err
	}
	if qa.KProj, err = mkQ(lp+"self_attn.k_proj.weight", kvDim, hd); err != nil {
		return err
	}
	if qa.VProj, err = mkQ(lp+"self_attn.v_proj.weight", kvDim, hd); err != nil {
		return err
	}
	if qa.OProj, err = mkQ(lp+"self_attn.o_proj.weight", hd, arch.NumHeads*shd); err != nil {
		return err
	}
	if qa.QNorm, err = f32(lp+"self_attn.q_norm.weight", shd); err != nil {
		return err
	}
	if qa.KNorm, err = f32(lp+"self_attn.k_norm.weight", shd); err != nil {
		return err
	}
	out.QAttn = qa

	idx := &archparts.Qwen4QSAIndexerWeights{}
	idxRows := (q4.IndexerNHeads + q4.IndexerKVHeads) * q4.IndexerHeadDim
	if idx.IndexQKProj, err = mkQ(lp+"self_attn.indexer.index_qk_proj.weight", idxRows, hd); err != nil {
		return err
	}
	if idx.QLayerNorm, err = f32(lp+"self_attn.indexer.q_layernorm.weight", q4.IndexerHeadDim); err != nil {
		return err
	}
	if idx.KLayerNorm, err = f32(lp+"self_attn.indexer.k_layernorm.weight", q4.IndexerHeadDim); err != nil {
		return err
	}
	out.Indexer = idx

	if out.Router, err = mkF32(lp+"mlp.gate.weight", arch.MoE.NumExperts, hd); err != nil {
		return err
	}
	if out.Experts, err = LoadFusedExperts(st, lp+"mlp.experts.gate_up_proj", lp+"mlp.experts.down_proj",
		arch.MoE.NumExperts, arch.MoE.IntermediateDim, hd, quant, needCanonical, skipRow4, nil, h); err != nil {
		return err
	}
	if sInter := arch.MoE.SharedIntermediateDim; sInter > 0 {
		if out.SharedExpert.Gate, err = mkQ(lp+"mlp.shared_expert.gate_proj.weight", sInter, hd); err != nil {
			return err
		}
		if out.SharedExpert.Up, err = mkQ(lp+"mlp.shared_expert.up_proj.weight", sInter, hd); err != nil {
			return err
		}
		if out.SharedExpert.Down, err = mkQ(lp+"mlp.shared_expert.down_proj.weight", hd, sInter); err != nil {
			return err
		}
		if out.SharedGate, err = mkF32(lp+"mlp.shared_expert_gate.weight", 1, hd); err != nil {
			return err
		}
	}
	return nil
}

type qwen4MTPGGUFReader struct {
	g             *gguf.GGUFFile
	arch          *darch.Architecture
	quant         QuantMode
	needCanonical bool
	skipRow4      bool
	h             *Hooks
}

func (r *qwen4MTPGGUFReader) vec(name string, n int) ([]float32, error) {
	defer releaseTensor(r.g, name)
	dims, data, err := r.g.Tensor(name)
	if err != nil {
		return nil, err
	}
	if len(dims) != 1 || dims[0] != n {
		return nil, fmt.Errorf("wbuild(gguf-qwen4-mtp): %q dims %v, want [%d]", name, dims, n)
	}
	return data, nil
}

func (r *qwen4MTPGGUFReader) vnorm(name string, n int) ([]float32, error) {
	v, err := r.vec(name, n)
	if err != nil {
		return nil, err
	}
	for i := range v {
		v[i] -= 1.0
	}
	return v, nil
}

func (r *qwen4MTPGGUFReader) f32Mat(name string, out, in int) ([]float32, error) {
	defer releaseTensor(r.g, name)
	dims, data, err := r.g.Tensor(name)
	if err != nil {
		return nil, err
	}
	if len(dims) != 2 || dims[0] != in || dims[1] != out {
		return nil, fmt.Errorf("wbuild(gguf-qwen4-mtp): %q dims %v, want [in=%d, out=%d]", name, dims, in, out)
	}
	return data, nil
}

func (r *qwen4MTPGGUFReader) wrapQ(name string, f []float32, out, in int) linalg.WeightMat {
	return r.h.QuantizeLayerWM(linalg.WrapF32(f, out, in), MatmulQuant(r.quant, name), r.needCanonical, r.skipRow4)
}

func (r *qwen4MTPGGUFReader) wmq(name string, out, in int) (linalg.WeightMat, error) {
	f, err := r.f32Mat(name, out, in)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	return r.wrapQ(name, f, out, in), nil
}

func (r *qwen4MTPGGUFReader) loadHC(normName, downInjectName, downName, injectName, upName string, withInject bool) (archparts.Qwen4GatedResidualWeights, error) {
	q4 := r.arch.Qwen4
	hcDim := q4.HCCount * r.arch.HiddenDim
	var out archparts.Qwen4GatedResidualWeights
	var e error
	if out.HCNorm, e = r.vnorm(normName, hcDim); e != nil {
		return out, e
	}
	if withInject && r.g.Has(downInjectName) {
		merged, e := r.f32Mat(downInjectName, q4.HCLowrank+q4.HCCount, hcDim)
		if e != nil {
			return out, e
		}
		split := q4.HCLowrank * hcDim
		out.InputMixDown = r.wrapQ(downInjectName, append([]float32(nil), merged[:split]...), q4.HCLowrank, hcDim)
		out.BlockInject = r.wrapQ(downInjectName, append([]float32(nil), merged[split:]...), q4.HCCount, hcDim)
	} else {
		if out.InputMixDown, e = r.wmq(downName, q4.HCLowrank, hcDim); e != nil {
			return out, e
		}
		if withInject {
			if out.BlockInject, e = r.wmq(injectName, q4.HCCount, hcDim); e != nil {
				return out, e
			}
		}
	}
	if out.InputMixUp, e = r.wmq(upName, hcDim, q4.HCLowrank); e != nil {
		return out, e
	}
	return out, nil
}

func (r *qwen4MTPGGUFReader) loadStackedExperts(name string, rows, cols int) ([]linalg.WeightMat, error) {
	defer releaseTensor(r.g, name)
	dims, data, err := r.g.Tensor(name)
	if err != nil {
		return nil, err
	}
	nE := r.arch.MoE.NumExperts
	if len(dims) != 3 || dims[0] != cols || dims[1] != rows || dims[2] != nE {
		return nil, fmt.Errorf("wbuild(gguf-qwen4-mtp): %q dims %v, want [%d, %d, %d]", name, dims, cols, rows, nE)
	}
	stride := rows * cols
	mats := make([]linalg.WeightMat, nE)
	for ei := range nE {
		mats[ei] = r.wrapQ(name, append([]float32(nil), data[ei*stride:(ei+1)*stride]...), rows, cols)
	}
	return mats, nil
}

// LoadQwen4MTPGGUF loads Qwen4-MoE's trailing NextN/MTP block (blk.<NumLayers>.*) from an open qwen4exp GGUF file.
// It reverses the GGUF converter's (1+w) norm bake, splits fused nextn.eh_proj [2*H, H] into
// FCEmbed + FCHidden, and reuses the same HC/QSA/MoE layout as the trunk loader.
func LoadQwen4MTPGGUF(g *gguf.GGUFFile, arch *darch.Architecture, quant QuantMode, needCanonical, skipRow4 bool, h *Hooks) (*archparts.Qwen4MTPWeights, error) {
	if arch == nil || arch.Qwen4 == nil || arch.MoE == nil {
		return nil, fmt.Errorf("wbuild(gguf-qwen4-mtp): model is not a Qwen4-MoE architecture")
	}
	if g == nil {
		return nil, fmt.Errorf("wbuild(gguf-qwen4-mtp): nil GGUF file")
	}
	r := &qwen4MTPGGUFReader{g: g, arch: arch, quant: quant, needCanonical: needCanonical, skipRow4: skipRow4, h: h}
	hd := arch.HiddenDim
	hcDim := arch.Qwen4.HCCount * hd
	p := fmt.Sprintf("blk.%d.", arch.NumLayers)

	out := &archparts.Qwen4MTPWeights{}
	var err error
	if out.PreFCNormEmbed, err = r.vnorm(p+"nextn.enorm.weight", hd); err != nil {
		return nil, err
	}
	if out.PreFCNormHidden, err = r.vnorm(p+"nextn.hnorm.weight", hcDim); err != nil {
		return nil, err
	}
	eh, err := r.f32Mat(p+"nextn.eh_proj.weight", hd, 2*hd)
	if err != nil {
		return nil, err
	}
	fcEmb := make([]float32, hd*hd)
	fcHid := make([]float32, hd*hd)
	for row := range hd {
		copy(fcEmb[row*hd:(row+1)*hd], eh[row*2*hd:row*2*hd+hd])
		copy(fcHid[row*hd:(row+1)*hd], eh[row*2*hd+hd:(row+1)*2*hd])
	}
	out.FCEmbed = r.wrapQ(p+"nextn.eh_proj.weight", fcEmb, hd, hd)
	out.FCHidden = r.wrapQ(p+"nextn.eh_proj.weight", fcHid, hd, hd)

	if out.FinalMixer, err = r.loadHC(p+"nextn.hc_head_norm.weight", "", p+"nextn.hc_head_down.weight", "", p+"nextn.hc_head_up.weight", false); err != nil {
		return nil, err
	}
	if out.AttnHC, err = r.loadHC(p+"hc_attn_norm.weight", p+"hc_attn_down_inject.weight", p+"hc_attn_down.weight", p+"hc_attn_inject.weight", p+"hc_attn_up.weight", true); err != nil {
		return nil, err
	}
	if out.MLPHC, err = r.loadHC(p+"hc_ffn_norm.weight", p+"hc_ffn_down_inject.weight", p+"hc_ffn_down.weight", p+"hc_ffn_inject.weight", p+"hc_ffn_up.weight", true); err != nil {
		return nil, err
	}
	if err = r.loadAttnMoE(p, out); err != nil {
		return nil, err
	}
	return out, nil
}

func (r *qwen4MTPGGUFReader) loadAttnMoE(p string, out *archparts.Qwen4MTPWeights) error {
	arch, q4 := r.arch, r.arch.Qwen4
	hd, shd := arch.HiddenDim, arch.HeadDim
	kvDim := arch.NumKVHeads * shd
	var err error

	qa := &archparts.QwenAttnWeights{}
	if qa.QProj, err = r.wmq(p+"attn_q.weight", arch.NumHeads*shd*2, hd); err != nil {
		return err
	}
	if qa.KProj, err = r.wmq(p+"attn_k.weight", kvDim, hd); err != nil {
		return err
	}
	if qa.VProj, err = r.wmq(p+"attn_v.weight", kvDim, hd); err != nil {
		return err
	}
	if qa.OProj, err = r.wmq(p+"attn_output.weight", hd, arch.NumHeads*shd); err != nil {
		return err
	}
	if qa.QNorm, err = r.vnorm(p+"attn_q_norm.weight", shd); err != nil {
		return err
	}
	if qa.KNorm, err = r.vnorm(p+"attn_k_norm.weight", shd); err != nil {
		return err
	}
	out.QAttn = qa

	idx := &archparts.Qwen4QSAIndexerWeights{}
	qRows := q4.IndexerNHeads * q4.IndexerHeadDim
	kRows := q4.IndexerKVHeads * q4.IndexerHeadDim
	iq, err := r.f32Mat(p+"indexer.q_proj.weight", qRows, hd)
	if err != nil {
		return err
	}
	ik, err := r.f32Mat(p+"indexer.k_proj.weight", kRows, hd)
	if err != nil {
		return err
	}
	qk := make([]float32, len(iq)+len(ik))
	copy(qk, iq)
	copy(qk[len(iq):], ik)
	idx.IndexQKProj = r.wrapQ(p+"indexer.q_proj.weight", qk, qRows+kRows, hd)
	if idx.QLayerNorm, err = r.vnorm(p+"indexer.q_norm.weight", q4.IndexerHeadDim); err != nil {
		return err
	}
	if idx.KLayerNorm, err = r.vnorm(p+"indexer.k_norm.weight", q4.IndexerHeadDim); err != nil {
		return err
	}
	out.Indexer = idx

	routerF32, err := r.f32Mat(p+"ffn_gate_inp.weight", arch.MoE.NumExperts, hd)
	if err != nil {
		return err
	}
	out.Router = linalg.WrapF32(routerF32, arch.MoE.NumExperts, hd)

	expInter := arch.MoE.IntermediateDim
	gate, err := r.loadStackedExperts(p+"ffn_gate_exps.weight", expInter, hd)
	if err != nil {
		return err
	}
	up, err := r.loadStackedExperts(p+"ffn_up_exps.weight", expInter, hd)
	if err != nil {
		return err
	}
	down, err := r.loadStackedExperts(p+"ffn_down_exps.weight", hd, expInter)
	if err != nil {
		return err
	}
	out.Experts = make([]archparts.ExpertWeights, arch.MoE.NumExperts)
	for ei := range arch.MoE.NumExperts {
		out.Experts[ei] = archparts.ExpertWeights{Gate: gate[ei], Up: up[ei], Down: down[ei]}
	}
	if sInter := arch.MoE.SharedIntermediateDim; sInter > 0 {
		if out.SharedExpert.Gate, err = r.wmq(p+"ffn_gate_shexp.weight", sInter, hd); err != nil {
			return err
		}
		if out.SharedExpert.Up, err = r.wmq(p+"ffn_up_shexp.weight", sInter, hd); err != nil {
			return err
		}
		if out.SharedExpert.Down, err = r.wmq(p+"ffn_down_shexp.weight", hd, sInter); err != nil {
			return err
		}
		sg, err := r.vec(p+"ffn_gate_inp_shexp.weight", hd)
		if err != nil {
			return err
		}
		out.SharedGate = linalg.WrapF32(sg, 1, hd)
	}
	return nil
}
