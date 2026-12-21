package mtp

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// DeepSeekV3Expert holds one routed SwiGLU expert's F32 projections in a DeepSeek-V3 MTP layer.
type DeepSeekV3Expert struct {
	GateProj linalg.WeightMat // [moeInter, H]
	UpProj   linalg.WeightMat // [moeInter, H]
	DownProj linalg.WeightMat // [H, moeInter]
}

// DeepSeekV3Weights holds the weights of a DeepSeek-V3 / DeepSeek-R1 built-in Multi-Token
// Prediction (MTP) layer stored at model.layers.<num_hidden_layers>.*:
//   - enorm / hnorm RMSNorms and eh_proj ([H, 2*H]) fusing [emb || prevHidden]
//   - one MLA attention sublayer (with optional Q-LoRA bottleneck)
//   - one DeepSeekMoE (or dense SwiGLU) FFN sublayer
//   - shared_head.norm RMSNorm before the trunk's shared LM head.
type DeepSeekV3Weights struct {
	st *safetensors.SafetensorsFile

	ENorm  []float32        // [H]
	HNorm  []float32        // [H]
	EHProj linalg.WeightMat // [H, 2*H]

	InputNorm []float32 // [H]
	// MLA projections: either (QAProj, QALayernorm, QBProj) when QLoRARank > 0, or QProj.
	QAProj       linalg.WeightMat
	QALayernorm  []float32
	QBProj       linalg.WeightMat
	QProj        linalg.WeightMat
	KVAProj      linalg.WeightMat
	KVALayernorm []float32
	KVBProj      linalg.WeightMat
	OProj        linalg.WeightMat

	PostAttnNorm []float32 // [H]
	// MoE FFN (used when len(Experts) > 0)
	Gate           linalg.WeightMat // [nE, H]
	GateBias       []float32        // optional [nE] e_score_correction_bias
	Experts        []DeepSeekV3Expert
	SharedGateProj linalg.WeightMat // optional [sharedInter, H]
	SharedUpProj   linalg.WeightMat // optional [sharedInter, H]
	SharedDownProj linalg.WeightMat // optional [H, sharedInter]
	HasShared      bool
	// Dense SwiGLU fallback (used when len(Experts) == 0)
	DenseGateProj linalg.WeightMat
	DenseUpProj   linalg.WeightMat
	DenseDownProj linalg.WeightMat

	SharedHeadNorm []float32 // [H]

	// Geometry derived from the trunk architecture.
	Hidden     int
	NumH       int
	QLoRARank  int
	KVLoRARank int
	QKNope     int
	QKRope     int
	VHead      int
	Scale      float64
	Mscale     float64
	Interleave bool
	InvFreq    []float64
	NormEps    float64

	MoE         *darch.MoEConfig
	MoEInter    int
	SharedInter int
	DenseInter  int
}

// Close releases the underlying mmap'd safetensors file(s).
func (w *DeepSeekV3Weights) Close() error {
	if w == nil || w.st == nil {
		return nil
	}
	err := w.st.Close()
	w.st = nil
	return err
}

// LoadDeepSeekV3Safetensors loads the built-in MTP layer at model.layers.<arch.NumLayers>.*
// from a DeepSeek-V3 safetensors checkpoint in float32. Returns ErrNoMTP when the checkpoint
// has no MTP layer.
func LoadDeepSeekV3Safetensors(dir string, arch *darch.Architecture) (*DeepSeekV3Weights, error) {
	if arch == nil || arch.MLA == nil {
		return nil, fmt.Errorf("mtp: not a DeepSeek MLA architecture")
	}
	st, err := openSafetensors(dir)
	if err != nil {
		return nil, fmt.Errorf("mtp: open safetensors: %w", err)
	}
	lp := fmt.Sprintf("model.layers.%d.", arch.NumLayers)
	if _, err := st.Tensor(lp + "eh_proj.weight"); err != nil {
		_ = st.Close()
		return nil, ErrNoMTP
	}

	p := arch.MLA
	h := arch.HiddenDim
	nH := arch.NumHeads
	qkHead := p.QKNopeHeadDim + p.QKRopeHeadDim
	latDim := p.KVLoRARank + p.QKRopeHeadDim
	kvUpDim := nH * (p.QKNopeHeadDim + p.VHeadDim)

	scale := arch.AttnScale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(qkHead))
	}
	refLayer := max(0, arch.NumLayers-1)
	invFreq := slices.Clone(arch.RoPEInvFreq(refLayer))
	if len(invFreq) == 0 {
		half := p.QKRopeHeadDim / 2
		invFreq = make([]float64, half)
		base := arch.RoPEBase(refLayer)
		for d := range half {
			invFreq[d] = 1.0 / math.Pow(base, float64(2*d)/float64(p.QKRopeHeadDim))
		}
	}
	mscale := arch.RoPEMscale(refLayer)
	if mscale == 0 {
		mscale = 1.0
	}

	w := &DeepSeekV3Weights{
		st:         st,
		Hidden:     h,
		NumH:       nH,
		QLoRARank:  p.QLoRARank,
		KVLoRARank: p.KVLoRARank,
		QKNope:     p.QKNopeHeadDim,
		QKRope:     p.QKRopeHeadDim,
		VHead:      p.VHeadDim,
		Scale:      scale,
		Mscale:     mscale,
		Interleave: p.RoPEInterleave,
		InvFreq:    invFreq,
		NormEps:    arch.NormEps,
		MoE:        arch.MoE,
		DenseInter: arch.IntermediateDim,
	}

	loadVec := func(name string, n int) ([]float32, error) {
		v, err := st.TensorF32(name, n)
		if err != nil {
			return nil, fmt.Errorf("mtp: %s: %w", name, err)
		}
		return v, nil
	}
	loadMat := func(name string, rows, cols int) (linalg.WeightMat, error) {
		v, err := st.TensorF32(name, rows, cols)
		if err != nil {
			return linalg.WeightMat{}, fmt.Errorf("mtp: %s: %w", name, err)
		}
		return linalg.WrapF32(v, rows, cols), nil
	}
	fail := func(err error) (*DeepSeekV3Weights, error) {
		_ = st.Close()
		return nil, err
	}

	if w.ENorm, err = loadVec(lp+"enorm.weight", h); err != nil {
		return fail(err)
	}
	if w.HNorm, err = loadVec(lp+"hnorm.weight", h); err != nil {
		return fail(err)
	}
	if w.EHProj, err = loadMat(lp+"eh_proj.weight", h, 2*h); err != nil {
		return fail(err)
	}
	if w.InputNorm, err = loadVec(lp+"input_layernorm.weight", h); err != nil {
		return fail(err)
	}
	if p.QLoRARank > 0 {
		if w.QAProj, err = loadMat(lp+"self_attn.q_a_proj.weight", p.QLoRARank, h); err != nil {
			return fail(err)
		}
		if w.QALayernorm, err = loadVec(lp+"self_attn.q_a_layernorm.weight", p.QLoRARank); err != nil {
			return fail(err)
		}
		if w.QBProj, err = loadMat(lp+"self_attn.q_b_proj.weight", nH*qkHead, p.QLoRARank); err != nil {
			return fail(err)
		}
	} else {
		if w.QProj, err = loadMat(lp+"self_attn.q_proj.weight", nH*qkHead, h); err != nil {
			return fail(err)
		}
	}
	if w.KVAProj, err = loadMat(lp+"self_attn.kv_a_proj_with_mqa.weight", latDim, h); err != nil {
		return fail(err)
	}
	if w.KVALayernorm, err = loadVec(lp+"self_attn.kv_a_layernorm.weight", p.KVLoRARank); err != nil {
		return fail(err)
	}
	if w.KVBProj, err = loadMat(lp+"self_attn.kv_b_proj.weight", kvUpDim, p.KVLoRARank); err != nil {
		return fail(err)
	}
	if w.OProj, err = loadMat(lp+"self_attn.o_proj.weight", h, nH*p.VHeadDim); err != nil {
		return fail(err)
	}
	if w.PostAttnNorm, err = loadVec(lp+"post_attention_layernorm.weight", h); err != nil {
		return fail(err)
	}

	// Load MoE if mlp.gate.weight is present, else dense SwiGLU.
	if _, gateErr := st.Tensor(lp + "mlp.gate.weight"); gateErr == nil && arch.MoE != nil {
		moe := arch.MoE
		w.MoEInter = moe.IntermediateDim
		w.SharedInter = moe.SharedIntermediateDim
		if w.Gate, err = loadMat(lp+"mlp.gate.weight", moe.NumExperts, h); err != nil {
			return fail(err)
		}
		if _, bErr := st.Tensor(lp + "mlp.gate.e_score_correction_bias"); bErr == nil {
			if w.GateBias, err = loadVec(lp+"mlp.gate.e_score_correction_bias", moe.NumExperts); err != nil {
				return fail(err)
			}
		}
		w.Experts = make([]DeepSeekV3Expert, moe.NumExperts)
		for e := range moe.NumExperts {
			ep := fmt.Sprintf("%smlp.experts.%d.", lp, e)
			if w.Experts[e].GateProj, err = loadMat(ep+"gate_proj.weight", w.MoEInter, h); err != nil {
				return fail(err)
			}
			if w.Experts[e].UpProj, err = loadMat(ep+"up_proj.weight", w.MoEInter, h); err != nil {
				return fail(err)
			}
			if w.Experts[e].DownProj, err = loadMat(ep+"down_proj.weight", h, w.MoEInter); err != nil {
				return fail(err)
			}
		}
		if _, sErr := st.Tensor(lp + "mlp.shared_experts.gate_proj.weight"); sErr == nil && w.SharedInter > 0 {
			sp := lp + "mlp.shared_experts."
			if w.SharedGateProj, err = loadMat(sp+"gate_proj.weight", w.SharedInter, h); err != nil {
				return fail(err)
			}
			if w.SharedUpProj, err = loadMat(sp+"up_proj.weight", w.SharedInter, h); err != nil {
				return fail(err)
			}
			if w.SharedDownProj, err = loadMat(sp+"down_proj.weight", h, w.SharedInter); err != nil {
				return fail(err)
			}
			w.HasShared = true
		}
	} else {
		if w.DenseGateProj, err = loadMat(lp+"mlp.gate_proj.weight", w.DenseInter, h); err != nil {
			return fail(err)
		}
		if w.DenseUpProj, err = loadMat(lp+"mlp.up_proj.weight", w.DenseInter, h); err != nil {
			return fail(err)
		}
		if w.DenseDownProj, err = loadMat(lp+"mlp.down_proj.weight", h, w.DenseInter); err != nil {
			return fail(err)
		}
	}

	if w.SharedHeadNorm, err = loadVec(lp+"shared_head.norm.weight", h); err != nil {
		return fail(err)
	}
	return w, nil
}

// DeepSeekV3State holds the single-layer compressed MLA latent cache and scratch buffers
// for DeepSeek-V3's built-in MTP head.
type DeepSeekV3State struct {
	Pos    int
	latDim int
	latent []float32 // [cap * latDim]

	ws     linalg.Workspace
	concat []float32 // [2*H]
	x      []float32 // [H]
	normed []float32 // [H]
	qa     []float32 // [qLoRARank]
	q      []float32 // [nH * (qkNope+qkRope)]
	qRope  []float32 // [nH * qkRope]
	kvDown []float32 // [latDim]
	cn     []float32 // [kvLoRARank]
	kvUp   []float32 // [nH * (qkNope+vHead)]
	krj    []float32 // [qkRope]
	ctx    []float32 // [nH * vHead]
	oOut   []float32 // [H]
	scores []float32
	vKeys  []float32
	logits []float32 // [nE]
	gBuf   []float32 // [max(moeInter, sharedInter, denseInter)]
	uBuf   []float32
	expOut []float32 // [H]
}

// NewDeepSeekV3State allocates an MTP latent cache and scratch buffers for w.
func NewDeepSeekV3State(w *DeepSeekV3Weights) *DeepSeekV3State {
	qkHead := w.QKNope + w.QKRope
	latDim := w.KVLoRARank + w.QKRope
	kvUpDim := w.NumH * (w.QKNope + w.VHead)
	maxInter := max(w.MoEInter, w.SharedInter, w.DenseInter)
	nE := len(w.Experts)
	return &DeepSeekV3State{
		latDim: latDim,
		concat: make([]float32, 2*w.Hidden),
		x:      make([]float32, w.Hidden),
		normed: make([]float32, w.Hidden),
		qa:     make([]float32, w.QLoRARank),
		q:      make([]float32, w.NumH*qkHead),
		qRope:  make([]float32, w.NumH*w.QKRope),
		kvDown: make([]float32, latDim),
		cn:     make([]float32, w.KVLoRARank),
		kvUp:   make([]float32, kvUpDim),
		krj:    make([]float32, w.QKRope),
		ctx:    make([]float32, w.NumH*w.VHead),
		oOut:   make([]float32, w.Hidden),
		logits: make([]float32, nE),
		gBuf:   make([]float32, maxInter),
		uBuf:   make([]float32, maxInter),
		expOut: make([]float32, w.Hidden),
	}
}

// Truncate rewinds the MTP MLA latent cache to pos tokens.
func (s *DeepSeekV3State) Truncate(pos int) {
	if pos < 0 {
		pos = 0
	}
	if pos < s.Pos {
		s.Pos = pos
	}
}

func (s *DeepSeekV3State) ensureCap(pos int) {
	need := (pos + 1) * s.latDim
	if len(s.latent) >= need {
		return
	}
	newCap := max(64, (pos+1)*2) * s.latDim
	nl := make([]float32, newCap)
	copy(nl, s.latent[:s.Pos*s.latDim])
	s.latent = nl
}

func applyMLARope(vec []float32, heads, headDim, pos int, invFreq []float64, mscale float64, interleave bool) {
	if interleave {
		rope.ApplyInterleaved(vec, heads, headDim, pos, invFreq, mscale)
	} else {
		rope.Apply(vec, heads, headDim, pos, invFreq, mscale)
	}
}

// StepDeepSeekV3 runs one position of DeepSeek-V3's MTP head at position pos, fusing next-token
// embedding emb with previous hidden state prevHidden. Returns (normedOut for trunk LMHead,
// nextHidden for chained drafting).
func StepDeepSeekV3(emb, prevHidden []float32, pos int, w *DeepSeekV3Weights, st *DeepSeekV3State) (normedOut, nextHidden []float32) {
	h, nH := w.Hidden, w.NumH
	qkNope, qkRope, vHead := w.QKNope, w.QKRope, w.VHead
	qkHead := qkNope + qkRope
	rank, latDim := w.KVLoRARank, st.latDim
	eps := w.NormEps

	// 1. Fusion: eh_proj(cat([enorm(emb), hnorm(prevHidden)])).
	copy(st.concat[:h], emb)
	copy(st.concat[h:2*h], prevHidden)
	normact.RMS(st.concat[:h], w.ENorm, 1, h, eps, false)
	normact.RMS(st.concat[h:2*h], w.HNorm, 1, h, eps, false)
	w.EHProj.MatmulBTInto(&st.ws, st.concat, st.x, 1)

	// 2. MLA attention sublayer.
	copy(st.normed, st.x)
	normact.RMS(st.normed, w.InputNorm, 1, h, eps, false)
	if w.QLoRARank > 0 {
		w.QAProj.MatmulBTInto(&st.ws, st.normed, st.qa, 1)
		normact.RMS(st.qa, w.QALayernorm, 1, w.QLoRARank, eps, false)
		w.QBProj.MatmulBTInto(&st.ws, st.qa, st.q, 1)
	} else {
		w.QProj.MatmulBTInto(&st.ws, st.normed, st.q, 1)
	}
	w.KVAProj.MatmulBTInto(&st.ws, st.normed, st.kvDown, 1)
	st.ensureCap(pos)
	copy(st.latent[pos*latDim:(pos+1)*latDim], st.kvDown)
	if pos >= st.Pos {
		st.Pos = pos + 1
	}

	for hh := range nH {
		copy(st.qRope[hh*qkRope:(hh+1)*qkRope], st.q[hh*qkHead+qkNope:hh*qkHead+qkHead])
	}
	applyMLARope(st.qRope, nH, qkRope, pos, w.InvFreq, w.Mscale, w.Interleave)

	nKeys := pos + 1
	if len(st.scores) < nH*nKeys {
		st.scores = make([]float32, nH*nKeys)
	}
	if len(st.vKeys) < nKeys*nH*vHead {
		st.vKeys = make([]float32, nKeys*nH*vHead)
	}
	scores := st.scores[:nH*nKeys]
	vKeys := st.vKeys[:nKeys*nH*vHead]
	scale := float32(w.Scale)
	for j := range nKeys {
		lat := st.latent[j*latDim : (j+1)*latDim]
		copy(st.cn, lat[:rank])
		normact.RMS(st.cn, w.KVALayernorm, 1, rank, eps, false)
		w.KVBProj.MatmulBTInto(&st.ws, st.cn, st.kvUp, 1)
		copy(st.krj, lat[rank:latDim])
		applyMLARope(st.krj, 1, qkRope, j, w.InvFreq, w.Mscale, w.Interleave)
		for hh := range nH {
			base := hh * (qkNope + vHead)
			kNope := st.kvUp[base : base+qkNope]
			v := st.kvUp[base+qkNope : base+qkNope+vHead]
			var dot float32
			for d := range qkNope {
				dot += st.q[hh*qkHead+d] * kNope[d]
			}
			for d := range qkRope {
				dot += st.qRope[hh*qkRope+d] * st.krj[d]
			}
			scores[hh*nKeys+j] = dot * scale
			copy(vKeys[(j*nH+hh)*vHead:(j*nH+hh+1)*vHead], v)
		}
	}
	for hh := range nH {
		row := scores[hh*nKeys : (hh+1)*nKeys]
		mx := float32(math.Inf(-1))
		for _, s := range row {
			if s > mx {
				mx = s
			}
		}
		var sum float64
		for j, s := range row {
			e := math.Exp(float64(s - mx))
			row[j] = float32(e)
			sum += e
		}
		inv := float32(1.0 / sum)
		out := st.ctx[hh*vHead : (hh+1)*vHead]
		clear(out)
		for j := range nKeys {
			wt := row[j] * inv
			v := vKeys[(j*nH+hh)*vHead : (j*nH+hh+1)*vHead]
			for d := range vHead {
				out[d] += wt * v[d]
			}
		}
	}
	w.OProj.MatmulBTInto(&st.ws, st.ctx, st.oOut, 1)
	for i := range h {
		st.x[i] += st.oOut[i]
	}

	// 3. DeepSeekMoE (or dense SwiGLU) FFN + residual.
	copy(st.normed, st.x)
	normact.RMS(st.normed, w.PostAttnNorm, 1, h, eps, false)
	if len(w.Experts) > 0 {
		w.Gate.MatmulBTInto(&st.ws, st.normed, st.logits, 1)
		idx, wts := routeDeepSeekExperts(st.logits, w.GateBias, w.MoE)
		clear(st.oOut)
		for j, e := range idx {
			runSwiGLU(&st.ws, st.normed, w.Experts[e].GateProj, w.Experts[e].UpProj, w.Experts[e].DownProj,
				w.MoEInter, st.gBuf[:w.MoEInter], st.uBuf[:w.MoEInter], st.expOut)
			wt := wts[j]
			for i := range h {
				st.oOut[i] += wt * st.expOut[i]
			}
		}
		if w.HasShared {
			runSwiGLU(&st.ws, st.normed, w.SharedGateProj, w.SharedUpProj, w.SharedDownProj,
				w.SharedInter, st.gBuf[:w.SharedInter], st.uBuf[:w.SharedInter], st.expOut)
			for i := range h {
				st.oOut[i] += st.expOut[i]
			}
		}
	} else {
		runSwiGLU(&st.ws, st.normed, w.DenseGateProj, w.DenseUpProj, w.DenseDownProj,
			w.DenseInter, st.gBuf[:w.DenseInter], st.uBuf[:w.DenseInter], st.oOut)
	}
	for i := range h {
		st.x[i] += st.oOut[i]
	}

	nextHidden = slices.Clone(st.x)
	normedOut = slices.Clone(st.x)
	normact.RMS(normedOut, w.SharedHeadNorm, 1, h, eps, false)
	return normedOut, nextHidden
}

func runSwiGLU(ws *linalg.Workspace, in []float32, gate, up, down linalg.WeightMat, inter int, gBuf, uBuf, out []float32) {
	gate.MatmulBTInto(ws, in, gBuf, 1)
	up.MatmulBTInto(ws, in, uBuf, 1)
	for i := range inter {
		g := gBuf[i]
		gBuf[i] = (g / (1.0 + float32(math.Exp(float64(-g))))) * uBuf[i]
	}
	down.MatmulBTInto(ws, gBuf, out, 1)
}

func routeDeepSeekExperts(logits, bias []float32, moe *darch.MoEConfig) (idx []int, wts []float32) {
	n := len(logits)
	scores := make([]float32, n)
	if moe.RouterSigmoid {
		for i, l := range logits {
			scores[i] = float32(1.0 / (1.0 + math.Exp(-float64(l))))
		}
	} else {
		mx := logits[0]
		for _, l := range logits[1:] {
			if l > mx {
				mx = l
			}
		}
		var sum float64
		for i, l := range logits {
			e := math.Exp(float64(l - mx))
			scores[i] = float32(e)
			sum += e
		}
		inv := float32(1.0 / sum)
		for i := range scores {
			scores[i] *= inv
		}
	}
	sel := slices.Clone(scores)
	if len(bias) == n {
		for i := range sel {
			sel[i] += bias[i]
		}
	}
	if moe.NGroup > 1 && moe.TopkGroup > 0 && moe.TopkGroup < moe.NGroup && n%moe.NGroup == 0 {
		sel = groupLimitMTP(sel, moe.NGroup, moe.TopkGroup, moe.GroupMaxScore)
	}
	k := min(moe.TopK, n)
	idx = topKIndices(sel, k)
	wts = make([]float32, k)
	for j, e := range idx {
		wts[j] = scores[e]
	}
	if moe.NormTopKProb {
		var s float32
		for _, wt := range wts {
			s += wt
		}
		if s > 0 {
			for j := range wts {
				wts[j] /= s
			}
		}
	}
	if moe.RoutedScale != 0 && moe.RoutedScale != 1 {
		for j := range wts {
			wts[j] *= float32(moe.RoutedScale)
		}
	}
	return idx, wts
}

func groupLimitMTP(sel []float32, nGroup, topkGroup int, maxScore bool) []float32 {
	gsz := len(sel) / nGroup
	gScore := make([]float32, nGroup)
	for g := range nGroup {
		base := g * gsz
		b1, b2 := float32(math.Inf(-1)), float32(math.Inf(-1))
		for i := range gsz {
			v := sel[base+i]
			if v > b1 {
				b2, b1 = b1, v
			} else if v > b2 {
				b2 = v
			}
		}
		if maxScore || gsz < 2 {
			gScore[g] = b1
		} else {
			gScore[g] = b1 + b2
		}
	}
	keep := make([]bool, nGroup)
	for _, g := range topKIndices(gScore, topkGroup) {
		keep[g] = true
	}
	out := slices.Clone(sel)
	negInf := float32(math.Inf(-1))
	for g := range nGroup {
		if !keep[g] {
			base := g * gsz
			for i := range gsz {
				out[base+i] = negInf
			}
		}
	}
	return out
}

func topKIndices(vals []float32, k int) []int {
	idx := make([]int, k)
	used := make([]bool, len(vals))
	for j := range k {
		best := -1
		bestV := float32(math.Inf(-1))
		for i, v := range vals {
			if used[i] {
				continue
			}
			if best == -1 || v > bestV {
				best, bestV = i, v
			}
		}
		used[best] = true
		idx[j] = best
	}
	return idx
}

type deepSeekV3Stepper struct {
	w  *DeepSeekV3Weights
	st *DeepSeekV3State
}

func (s *deepSeekV3Stepper) Step(emb, prevHidden []float32, pos int) ([]float32, []float32) {
	return StepDeepSeekV3(emb, prevHidden, pos, s.w, s.st)
}
func (s *deepSeekV3Stepper) Pos() int       { return s.st.Pos }
func (s *deepSeekV3Stepper) Truncate(p int) { s.st.Truncate(p) }
func (s *deepSeekV3Stepper) Hidden() int    { return s.w.Hidden }

// RunDeepSeekV3SpecLoop runs lossless greedy speculative decoding over target using
// DeepSeek-V3's built-in MTP layer. Every emitted token is verified against
// target.ForwardToken, rolling back target and MTP state on any rejected draft so the
// emitted sequence is bit-identical to plain greedy decoding.
func RunDeepSeekV3SpecLoop(
	ctx context.Context,
	target Target,
	w *DeepSeekV3Weights,
	prompt []int,
	maxTokens, K int,
	isStop func(int) bool,
	emit func(int) bool,
) (SpecStats, error) {
	if w == nil {
		return SpecStats{}, fmt.Errorf("mtp.RunDeepSeekV3SpecLoop: nil MTP weights")
	}
	return RunSpecLoopWith(ctx, target, &deepSeekV3Stepper{w: w, st: NewDeepSeekV3State(w)}, prompt, maxTokens, K, isStop, emit)
}
