package wbuild

import (
	"errors"
	"fmt"
	"github.com/townsendmerino/goinfer/decoder/config"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// ggufBuild is the state buildWeightsFromGGUF hands a family builder: the load's inputs, the weight bundle it fills, and the
// tensor readers every family shares. A builder reads them under the names the shared body uses and returns the finished
// bundle; it drives the streaming sink itself when one is set.
type ggufBuild struct {
	arch                    *darch.Architecture
	g                       *gguf.GGUFFile
	w                       *darch.Weights
	quant                   QuantMode
	needCanonical, skipRow4 bool
	native                  bool // keep native-kind expert tensors as the file's blocks (openNativeExperts)
	sink                    *StreamWriter
	abort                   <-chan struct{}
	hidden                  int
	streamMat               func(name string, out, in int, mode QuantMode, rowSrc func(r int) int) (linalg.WeightMat, error)
	mat                     func(name string, out, in int) (linalg.WeightMat, error)
	vec, vnorm              func(name string, n int) ([]float32, error)
	stackedExperts          func(name string, out, in, nExpert int) ([]linalg.WeightMat, error)
	hd                      int
	id                      string
	permMat                 func(name string, out, in, nHead int) (linalg.WeightMat, error)
	cfg                     *config.Config
	embInto                 func(dst *linalg.WeightMat, name string, out, in int, q QuantMode) error
	fusedSplit              func(name string, outTotal, in, rowStart, rows int) (linalg.WeightMat, error)
	h                       Hooks
	scales                  *ggufScales // the file's weight scales: applied by the readers above, or claimed by the family
}

// release drops a converted tensor's mapped pages (releaseTensor); a family builder defers it beside each direct read.
func (b *ggufBuild) release(name string) { releaseTensor(b.g, name) }

// load refuses a file whose weight scales are ambiguous, runs the family's loader, then refuses a weight scale no reader
// applied or claimed (ggufScales.unconsumed), so no weight loads without its scale.
func (b *ggufBuild) load() (*darch.Weights, error) {
	if b.scales.err != nil {
		return nil, b.scales.err
	}
	w, err := b.loadFamily()
	if err != nil {
		return nil, err
	}
	if err := b.scales.unconsumed(); err != nil {
		return nil, err
	}
	return w, nil
}

// loadFamily runs the family's own layer loader, or the shared loadLayers for a family without one.
func (b *ggufBuild) loadFamily() (*darch.Weights, error) {
	if q4 := b.arch.Qwen4; q4 != nil {
		return b.loadQwen4(q4)
	}
	if q := b.arch.Qwen35; q != nil {
		return b.loadQwen35(q)
	}
	if b.arch.GPTOSS != nil {
		return b.loadGptOss()
	}
	if b.arch.Laguna != nil {
		return b.loadLaguna()
	}
	if gp := b.arch.Granite; gp != nil {
		return b.loadGranite(gp)
	}
	if npar := b.arch.Nemotron; npar != nil {
		return b.loadNemotron(npar)
	}
	if g4 := b.arch.Gemma4; g4 != nil {
		return b.loadGemma4(g4)
	}
	if lp := b.arch.Llama4; lp != nil {
		return b.loadLlama4(lp)
	}
	if ip := b.arch.Inkling2; ip != nil {
		return b.loadInkling2(ip)
	}

	return b.loadLayers()
}

// loadLayers is the loader every family without its own branch takes: the shared per-layer tensor set (attention, MLA or the
// standard q/k/v/o; the dense or MoE feed-forward), loaded in parallel and streamed to the sink when one is set.
func (b *ggufBuild) loadLayers() (*darch.Weights, error) {
	arch, g, w, quant, sink, abort, hidden, hd, streamMat, mat, vec, vnorm, stackedExperts, permMat, fusedSplit := b.arch, b.g, b.w, b.quant, b.sink, b.abort, b.hidden, b.hd, b.streamMat, b.mat, b.vec, b.vnorm, b.stackedExperts, b.permMat, b.fusedSplit
	qDim, kvDim := arch.NumHeads*hd, arch.NumKVHeads*hd
	// llama.cpp permutes the q/k weights (and their per-row biases / head-dim
	// norms) only for the NORM rope type (ggufQKPermuted); the NEOX rope type
	// leaves q/k in HF order, so no un-permutation is needed there.
	permuteQK := GGUFQKPermuted(arch.Name)
	loadQK := func(name string, out, nHead int) (linalg.WeightMat, error) {
		if permuteQK {
			return permMat(name, out, hidden, nHead)
		}
		return mat(name, out, hidden)
	}
	// Load the layers in parallel: each is independent (its own linalg.WeightMat slots over the read-only mmap), and the
	// per-tensor dequant and re-quant is the load's cost.
	loadLayer := func(i int) error {
		l := &w.Layers[i]
		phys := i
		if arch.LoopLayers > 0 {
			phys = i % arch.LoopLayers
		}
		p := fmt.Sprintf("blk.%d.", phys)
		var err error
		if err = b.loadPreAttnNormGGUF(p, l); err != nil {
			return err
		}
		if arch.MLA != nil {
			// DeepSeek MLA: the latent-attention tensor set (q-LoRA / kv down+up + the
			// two latent norms), loaded f32 — not the standard q/k/v/o. The FFN block
			// below is shared with the other DeepSeek-style MoE families.
			if err = loadDeepseekAttnGGUF(g, p, l, arch); err != nil {
				return err
			}
			if b.h.MLAProjInt8(quant) {
				l.MLA.QuantizeProjections(arch.MLA, arch.NumHeads, arch.HiddenDim, b.h.mlaProjF32())
			}
		} else if arch.Name == "phi3" {
			// Phi-3/Phi-4: fused attn_qkv [qDim+2*kvDim, hidden] → Q ‖ K ‖ V by output
			// rows (NEOX rope ⇒ no permute). o_proj is unfused.
			if l.QProj, err = fusedSplit(p+"attn_qkv.weight", qDim+2*kvDim, hidden, 0, qDim); err != nil {
				return err
			}
			if l.KProj, err = fusedSplit(p+"attn_qkv.weight", qDim+2*kvDim, hidden, qDim, kvDim); err != nil {
				return err
			}
			if l.VProj, err = fusedSplit(p+"attn_qkv.weight", qDim+2*kvDim, hidden, qDim+kvDim, kvDim); err != nil {
				return err
			}
			if l.OProj, err = mat(p+"attn_output.weight", hidden, qDim); err != nil {
				return err
			}
			if arch.AttnGate != darch.GateNone && g.Has(p+"attn_gate.weight") {
				if l.GProj, err = mat(p+"attn_gate.weight", qDim, hidden); err != nil {
					return err
				}
			}
			if arch.OutBias && g.Has(p+"attn_output.bias") {
				if l.OBias, err = vec(p+"attn_output.bias", hidden); err != nil {
					return err
				}
			}
		} else {
			if l.QProj, err = loadQK(p+"attn_q.weight", qDim, arch.NumHeads); err != nil {
				return err
			}
			if l.KProj, err = loadQK(p+"attn_k.weight", kvDim, arch.NumKVHeads); err != nil {
				return err
			}
			if l.VProj, err = mat(p+"attn_v.weight", kvDim, hidden); err != nil {
				return err
			}
			if l.OProj, err = mat(p+"attn_output.weight", hidden, qDim); err != nil {
				return err
			}
			if arch.AttnGate != darch.GateNone && g.Has(p+"attn_gate.weight") {
				if l.GProj, err = mat(p+"attn_gate.weight", qDim, hidden); err != nil {
					return err
				}
			}
			if arch.OutBias && g.Has(p+"attn_output.bias") {
				if l.OBias, err = vec(p+"attn_output.bias", hidden); err != nil {
					return err
				}
			}
			// q/k/v projection bias (Qwen2): the q and k biases are per-output-row, so
			// llama.cpp's RoPE row permutation applies to them exactly as to the q/k
			// weight rows (ggufInvPermute with in=1); the v bias is not permuted.
			if arch.QKVBias {
				qb, qe := vec(p+"attn_q.bias", qDim)
				kb, ke := vec(p+"attn_k.bias", kvDim)
				vb, ve := vec(p+"attn_v.bias", kvDim)
				if qe != nil || ke != nil || ve != nil {
					return fmt.Errorf("decoder(gguf): qkv bias layer %d: %w", i, errors.Join(qe, ke, ve))
				}
				if permuteQK {
					qb = GGUFInvPermute(qb, qDim, 1, arch.NumHeads)
					kb = GGUFInvPermute(kb, kvDim, 1, arch.NumKVHeads)
				}
				l.QBias, l.KBias, l.VBias = qb, kb, vb
			}
			// QK-norm (Mellum, Qwen3): per-head RMSNorm over head_dim, before RoPE.
			// llama.cpp permutes the q/k weights for its RoPE, so the matching
			// per-head-dim norm weights are un-permuted the same way.
			if arch.QKNorm {
				qLen, kLen := hd, hd
				if arch.QKNormWhole {
					qLen, kLen = qDim, kvDim
				}
				qn, kerr := vnorm(p+"attn_q_norm.weight", qLen)
				if kerr != nil {
					return kerr
				}
				kn, kerr := vnorm(p+"attn_k_norm.weight", kLen)
				if kerr != nil {
					return kerr
				}
				if permuteQK && !arch.QKNormWhole {
					qn, kn = GGUFInvPermuteVec(qn), GGUFInvPermuteVec(kn)
				}
				l.QNorm, l.KNorm = qn, kn
			}
			if arch.AttnGate == darch.GateSigmoid && g.Has(p+"attn_gate.weight") {
				if l.GProj, err = mat(p+"attn_gate.weight", qDim, hidden); err != nil {
					return err
				}
			}
			if arch.HasAttnSinks() {
				if l.AttnSinks, err = vec(p+"attn_sinks.weight", arch.NumHeads); err != nil {
					return err
				}
			}
		}
		if err = b.loadPostAndMLPNormsGGUF(p, l); err != nil {
			return err
		}
		if arch.MoE != nil && i >= arch.FirstKDense {
			// Sparse MoE: router + stacked per-expert SwiGLU at the narrower
			// moe_intermediate_size. Mellum stops there; GLM/DeepSeek add an
			// e_score_correction_bias (exp_probs_b) and an always-on shared expert
			// (ffn_*_shexp, ungated). GLM's first_k_dense_replace prefix (i < FirstKDense)
			// has no router and falls through to the dense FFN below.
			expInter := arch.MoE.IntermediateDim
			// Router stays f32; see the Laguna site above.
			if l.Router, err = streamMat(p+"ffn_gate_inp.weight", arch.MoE.NumExperts, hidden, QuantNone, func(r int) int { return r * hidden }); err != nil {
				return err
			}
			if arch.MoE.RouterSigmoid && arch.Name != "flint" { // DeepSeek/GLM e_score_correction_bias (a bias term; Flint has none)
				if l.RouterBias, err = vec(p+"exp_probs_b.bias", arch.MoE.NumExperts); err != nil {
					return err
				}
			}
			gate, gerr := stackedExperts(p+"ffn_gate_exps.weight", expInter, hidden, arch.MoE.NumExperts)
			up, uerr := stackedExperts(p+"ffn_up_exps.weight", expInter, hidden, arch.MoE.NumExperts)
			down, derr := stackedExperts(p+"ffn_down_exps.weight", hidden, expInter, arch.MoE.NumExperts)
			if gerr != nil || uerr != nil || derr != nil {
				return fmt.Errorf("decoder(gguf): experts layer %d: %w", i, errors.Join(gerr, uerr, derr))
			}
			l.Experts = make([]archparts.ExpertWeights, arch.MoE.NumExperts)
			for e := range arch.MoE.NumExperts {
				l.Experts[e] = archparts.ExpertWeights{Gate: gate[e], Up: up[e], Down: down[e]}
			}
			// Shared always-on expert (GLM: ffn_*_shexp). Ungated for GLM/DeepSeek;
			// Qwen2-MoE-style families would also carry a sigmoid gate (not in GGUF here).
			if arch.MoE.SharedIntermediateDim > 0 {
				sInter := arch.MoE.SharedIntermediateDim
				if l.SharedExpert.Gate, err = mat(p+"ffn_gate_shexp.weight", sInter, hidden); err != nil {
					return err
				}
				if l.SharedExpert.Up, err = mat(p+"ffn_up_shexp.weight", sInter, hidden); err != nil {
					return err
				}
				if l.SharedExpert.Down, err = mat(p+"ffn_down_shexp.weight", hidden, sInter); err != nil {
					return err
				}
				if !arch.MoE.SharedUngated {
					sg, serr := vec(p+"ffn_gate_inp_shexp.weight", hidden)
					if serr != nil {
						return serr
					}
					l.SharedGate = linalg.WrapF32(sg, 1, hidden)
				}
			}
			return nil
		}
		return b.loadDenseFFNGGUF(p, l)
	}
	if sink != nil {
		// Build, write and free a window of layers at a time (streamLayers): peak RAM is one window, not the model.
		if err := StreamLayers(w, arch, sink, loadLayer); err != nil {
			return nil, err
		}
		return w, nil
	}
	loadN := arch.NumLayers
	if arch.LoopLayers > 0 && arch.LoopLayers < loadN {
		loadN = arch.LoopLayers
	}
	if err := ParallelLayers(loadN, abort, loadLayer); err != nil {
		return nil, err
	}
	for i := loadN; i < arch.NumLayers; i++ {
		w.Layers[i] = w.Layers[i%loadN]
	}
	return w, nil
}

func (b *ggufBuild) loadPreAttnNormGGUF(p string, l *darch.LayerWeights) error {
	arch, g, hidden := b.arch, b.g, b.hidden
	if arch.NormPlacement == darch.NormPostOnly {
		return nil
	}
	if arch.Name == "olmo" && !g.Has(p+"attn_norm.weight") {
		l.PreAttnNorm = make([]float32, hidden)
		for j := range hidden {
			l.PreAttnNorm[j] = 1
		}
		return nil
	}
	var err error
	if l.PreAttnNorm, err = b.vnorm(p+"attn_norm.weight", hidden); err != nil {
		return err
	}
	if arch.Norm == darch.NormLayer && g.Has(p+"attn_norm.bias") {
		if l.PreAttnNormBias, err = b.vec(p+"attn_norm.bias", hidden); err != nil {
			return err
		}
	}
	return nil
}

func (b *ggufBuild) loadPostAndMLPNormsGGUF(p string, l *darch.LayerWeights) error {
	arch, g, hidden := b.arch, b.g, b.hidden
	var err error
	if arch.NormPlacement != darch.NormPostOnly {
		if arch.Name == "olmo" && !g.Has(p+"ffn_norm.weight") {
			l.PreMLPNorm = make([]float32, hidden)
			for j := range hidden {
				l.PreMLPNorm[j] = 1
			}
		} else {
			preMLPNorm := "ffn_norm.weight"
			if arch.Name == "glm4_moe" || arch.Name == "seed_oss" {
				preMLPNorm = "post_attention_norm.weight"
			}
			if l.PreMLPNorm, err = b.vnorm(p+preMLPNorm, hidden); err != nil {
				return err
			}
			if arch.Norm == darch.NormLayer && g.Has(p+"ffn_norm.bias") {
				if l.PreMLPNormBias, err = b.vec(p+"ffn_norm.bias", hidden); err != nil {
					return err
				}
			}
		}
	}
	if arch.NormPlacement == darch.NormSandwich4 || arch.NormPlacement == darch.NormPostOnly {
		if l.PostAttnNorm, err = b.vnorm(p+"post_attention_norm.weight", hidden); err != nil {
			return err
		}
		if l.PostMLPNorm, err = b.vnorm(p+"post_ffw_norm.weight", hidden); err != nil {
			return err
		}
	}
	return nil
}

func (b *ggufBuild) loadDenseFFNGGUF(p string, l *darch.LayerWeights) error {
	arch, g, hidden := b.arch, b.g, b.hidden
	inter := arch.IntermediateDim
	var err error
	if arch.NonGatedMLP {
		if l.UpProj, err = b.mat(p+"ffn_up.weight", inter, hidden); err != nil {
			return err
		}
		if l.DownProj, err = b.mat(p+"ffn_down.weight", hidden, inter); err != nil {
			return err
		}
		if g.Has(p + "ffn_up.bias") {
			if l.UpBias, err = b.vec(p+"ffn_up.bias", inter); err != nil {
				return err
			}
			if l.DownBias, err = b.vec(p+"ffn_down.bias", hidden); err != nil {
				return err
			}
		}
		return nil
	}
	if arch.Name == "phi3" || (arch.Name == "glm4" && !g.Has(p+"ffn_gate.weight")) {
		if l.GateProj, err = b.fusedSplit(p+"ffn_up.weight", 2*inter, hidden, 0, inter); err != nil {
			return err
		}
		if l.UpProj, err = b.fusedSplit(p+"ffn_up.weight", 2*inter, hidden, inter, inter); err != nil {
			return err
		}
		if l.DownProj, err = b.mat(p+"ffn_down.weight", hidden, inter); err != nil {
			return err
		}
		return nil
	}
	if l.GateProj, err = b.mat(p+"ffn_gate.weight", inter, hidden); err != nil {
		return err
	}
	if l.UpProj, err = b.mat(p+"ffn_up.weight", inter, hidden); err != nil {
		return err
	}
	if l.DownProj, err = b.mat(p+"ffn_down.weight", hidden, inter); err != nil {
		return err
	}
	return nil
}
