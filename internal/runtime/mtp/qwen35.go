package mtp

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// ErrNoMTP is returned by LoadQwen35Safetensors when a checkpoint carries no built-in mtp.* head.
var ErrNoMTP = errors.New("mtp: checkpoint has no mtp.* tensors")

// Qwen35Weights holds the 15 tensors of Qwen3.5's built-in Multi-Token Prediction (MTP) block:
// pre-FC RMSNorms on the next token's embedding and the trunk's hidden state, the [H, 2*H]
// fusion projection, one Qwen3.5 full-attention gated decoder layer, and the output RMSNorm
// before the trunk's shared LM head.
type Qwen35Weights struct {
	st *safetensors.SafetensorsFile

	PreFCNormEmb    []float32 // [H]
	PreFCNormHidden []float32 // [H]
	FC              linalg.WeightMat

	InputNorm []float32 // [H]
	QProj     linalg.WeightMat
	KProj     linalg.WeightMat
	VProj     linalg.WeightMat
	OProj     linalg.WeightMat
	QNorm     []float32 // [headDim]
	KNorm     []float32 // [headDim]

	PostAttnNorm []float32 // [H]
	GateProj     linalg.WeightMat
	UpProj       linalg.WeightMat
	DownProj     linalg.WeightMat

	Norm []float32 // [H]

	// Geometry derived from the loaded MTP tensors and trunk arch.
	Hidden  int
	NumH    int
	NumKV   int
	HeadDim int
	Inter   int
	Rotary  int
	InvFreq []float64
	NormEps float64
}

// Close releases the underlying mmap'd safetensors file(s).
func (w *Qwen35Weights) Close() error {
	if w == nil || w.st == nil {
		return nil
	}
	err := w.st.Close()
	w.st = nil
	return err
}

// LoadQwen35Safetensors loads the built-in mtp.* draft head from a Qwen3.5 safetensors checkpoint.
// Projections are kept in float32 (or mmap-backed F32) so draft acceptance is not degraded by quantization.
func LoadQwen35Safetensors(dir string, arch *darch.Architecture) (*Qwen35Weights, error) {
	if arch == nil || arch.Qwen35 == nil {
		return nil, fmt.Errorf("mtp: not a Qwen3.5 architecture")
	}
	st, err := openSafetensors(dir)
	if err != nil {
		return nil, fmt.Errorf("mtp: open safetensors: %w", err)
	}
	if _, err := st.Tensor("mtp.fc.weight"); err != nil {
		_ = st.Close()
		return nil, ErrNoMTP
	}
	h := arch.HiddenDim
	hd := arch.HeadDim
	nH, nKV := arch.NumHeads, arch.NumKVHeads
	inter := arch.IntermediateDim
	if t, err := st.Tensor("mtp.layers.0.mlp.gate_proj.weight"); err == nil && len(t.Shape) == 2 {
		inter = t.Shape[0]
	}
	if t, err := st.Tensor("mtp.layers.0.self_attn.k_proj.weight"); err == nil && len(t.Shape) == 2 && hd > 0 {
		nKV = t.Shape[0] / hd
	}
	if t, err := st.Tensor("mtp.layers.0.self_attn.o_proj.weight"); err == nil && len(t.Shape) == 2 && hd > 0 {
		nH = t.Shape[1] / hd
	}
	w := &Qwen35Weights{
		st:      st,
		Hidden:  h,
		NumH:    nH,
		NumKV:   nKV,
		HeadDim: hd,
		Inter:   inter,
		Rotary:  arch.RotaryDim,
		NormEps: arch.NormEps,
	}
	// Find a full-attention layer's RoPE invFreq on the trunk arch.
	for l := range arch.NumLayers {
		if inv := arch.RoPEInvFreq(l); len(inv) > 0 {
			w.InvFreq = slices.Clone(inv)
			break
		}
	}
	if len(w.InvFreq) == 0 {
		rot := w.Rotary
		if rot <= 0 {
			rot = hd
		}
		half := rot / 2
		w.InvFreq = make([]float64, half)
		base := arch.RoPEBase(0)
		for d := range half {
			w.InvFreq[d] = 1.0 / math.Pow(base, float64(2*d)/float64(rot))
		}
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

	fail := func(err error) (*Qwen35Weights, error) {
		_ = st.Close()
		return nil, err
	}
	if w.PreFCNormEmb, err = loadVec("mtp.pre_fc_norm_embedding.weight", h); err != nil {
		return fail(err)
	}
	if w.PreFCNormHidden, err = loadVec("mtp.pre_fc_norm_hidden.weight", h); err != nil {
		return fail(err)
	}
	if w.FC, err = loadMat("mtp.fc.weight", h, 2*h); err != nil {
		return fail(err)
	}
	const lp = "mtp.layers.0."
	if w.InputNorm, err = loadVec(lp+"input_layernorm.weight", h); err != nil {
		return fail(err)
	}
	if w.QProj, err = loadMat(lp+"self_attn.q_proj.weight", 2*nH*hd, h); err != nil {
		return fail(err)
	}
	if w.KProj, err = loadMat(lp+"self_attn.k_proj.weight", nKV*hd, h); err != nil {
		return fail(err)
	}
	if w.VProj, err = loadMat(lp+"self_attn.v_proj.weight", nKV*hd, h); err != nil {
		return fail(err)
	}
	if w.OProj, err = loadMat(lp+"self_attn.o_proj.weight", h, nH*hd); err != nil {
		return fail(err)
	}
	if w.QNorm, err = loadVec(lp+"self_attn.q_norm.weight", hd); err != nil {
		return fail(err)
	}
	if w.KNorm, err = loadVec(lp+"self_attn.k_norm.weight", hd); err != nil {
		return fail(err)
	}
	if w.PostAttnNorm, err = loadVec(lp+"post_attention_layernorm.weight", h); err != nil {
		return fail(err)
	}
	if w.GateProj, err = loadMat(lp+"mlp.gate_proj.weight", inter, h); err != nil {
		return fail(err)
	}
	if w.UpProj, err = loadMat(lp+"mlp.up_proj.weight", inter, h); err != nil {
		return fail(err)
	}
	if w.DownProj, err = loadMat(lp+"mlp.down_proj.weight", h, inter); err != nil {
		return fail(err)
	}
	if w.Norm, err = loadVec("mtp.norm.weight", h); err != nil {
		return fail(err)
	}
	return w, nil
}

func openSafetensors(dir string) (*safetensors.SafetensorsFile, error) {
	idx := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(idx); err == nil {
		return safetensors.OpenSafetensorsShardedMmap(idx)
	}
	return safetensors.OpenSafetensorsMmap(filepath.Join(dir, "model.safetensors"))
}

// Qwen35State holds the single-layer KV cache and scratch buffers for Qwen3.5's MTP head.
type Qwen35State struct {
	Pos   int
	kvDim int
	k     []float32 // [cap * kvDim]
	v     []float32 // [cap * kvDim]

	ws     linalg.Workspace
	concat []float32 // [2*H]
	x      []float32 // [H]
	normed []float32 // [H]
	qg     []float32 // [2*nH*hd]
	q      []float32 // [nH*hd]
	gate   []float32 // [nH*hd]
	kCur   []float32 // [nKV*hd]
	vCur   []float32 // [nKV*hd]
	ctx    []float32 // [nH*hd]
	oOut   []float32 // [H]
	gBuf   []float32 // [inter]
	uBuf   []float32 // [inter]
	scores []float32
}

// NewQwen35State allocates an MTP KV cache and scratch buffers for w.
func NewQwen35State(w *Qwen35Weights) *Qwen35State {
	qDim := w.NumH * w.HeadDim
	kvDim := w.NumKV * w.HeadDim
	return &Qwen35State{
		kvDim:  kvDim,
		concat: make([]float32, 2*w.Hidden),
		x:      make([]float32, w.Hidden),
		normed: make([]float32, w.Hidden),
		qg:     make([]float32, 2*qDim),
		q:      make([]float32, qDim),
		gate:   make([]float32, qDim),
		kCur:   make([]float32, kvDim),
		vCur:   make([]float32, kvDim),
		ctx:    make([]float32, qDim),
		oOut:   make([]float32, w.Hidden),
		gBuf:   make([]float32, w.Inter),
		uBuf:   make([]float32, w.Inter),
	}
}

// Truncate rewinds the MTP KV cache to pos tokens (used when speculative drafts are rejected).
func (s *Qwen35State) Truncate(pos int) {
	if pos < 0 {
		pos = 0
	}
	if pos < s.Pos {
		s.Pos = pos
	}
}

func (s *Qwen35State) ensureCap(pos int) {
	need := (pos + 1) * s.kvDim
	if len(s.k) >= need {
		return
	}
	newCap := max(64, (pos+1)*2) * s.kvDim
	nk := make([]float32, newCap)
	nv := make([]float32, newCap)
	copy(nk, s.k[:s.Pos*s.kvDim])
	copy(nv, s.v[:s.Pos*s.kvDim])
	s.k, s.v = nk, nv
}

// Step runs one position of Qwen3.5's MTP head at position pos, fusing next-token embedding emb
// with trunk hidden state prevHidden. Returns (normedOut for trunk LMHead, nextHidden for chained drafting).
func Step(emb, prevHidden []float32, pos int, w *Qwen35Weights, st *Qwen35State) (normedOut, nextHidden []float32) {
	h, nH, nKV, hd := w.Hidden, w.NumH, w.NumKV, w.HeadDim
	qDim, kvDim := nH*hd, nKV*hd
	eps := w.NormEps

	// 1. Pre-FC RMSNorm(1+w) on [emb || prevHidden] -> fc -> x.
	copy(st.concat[:h], emb)
	copy(st.concat[h:2*h], prevHidden)
	normact.RMS(st.concat[:h], w.PreFCNormEmb, 1, h, eps, true)
	normact.RMS(st.concat[h:2*h], w.PreFCNormHidden, 1, h, eps, true)
	w.FC.MatmulBTInto(&st.ws, st.concat, st.x, 1)

	// 2. Qwen3.5 full-attention gated decoder layer.
	copy(st.normed, st.x)
	normact.RMS(st.normed, w.InputNorm, 1, h, eps, true)
	w.QProj.MatmulBTInto(&st.ws, st.normed, st.qg, 1)
	w.KProj.MatmulBTInto(&st.ws, st.normed, st.kCur, 1)
	w.VProj.MatmulBTInto(&st.ws, st.normed, st.vCur, 1)

	// Deinterleave [head: q_hd | gate_hd] into st.q and st.gate.
	for hi := range nH {
		src := hi * 2 * hd
		dst := hi * hd
		copy(st.q[dst:dst+hd], st.qg[src:src+hd])
		copy(st.gate[dst:dst+hd], st.qg[src+hd:src+2*hd])
	}
	normact.RMS(st.q, w.QNorm, nH, hd, eps, true)
	normact.RMS(st.kCur, w.KNorm, nKV, hd, eps, true)
	rope.Apply(st.q, nH, hd, pos, w.InvFreq, 1.0)
	rope.Apply(st.kCur, nKV, hd, pos, w.InvFreq, 1.0)

	st.ensureCap(pos)
	copy(st.k[pos*kvDim:(pos+1)*kvDim], st.kCur)
	copy(st.v[pos*kvDim:(pos+1)*kvDim], st.vCur)
	if pos >= st.Pos {
		st.Pos = pos + 1
	}

	// Causal GQA attention over 0..pos.
	nKeys := pos + 1
	if len(st.scores) < nKeys {
		st.scores = make([]float32, nKeys)
	}
	scores := st.scores[:nKeys]
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	group := nH / nKV
	for hi := range nH {
		qRow := st.q[hi*hd : (hi+1)*hd]
		kvh := hi / group
		maxS := float32(math.Inf(-1))
		for p := range nKeys {
			kRow := st.k[p*kvDim+kvh*hd : p*kvDim+(kvh+1)*hd]
			var dot float32
			for d := range hd {
				dot += qRow[d] * kRow[d]
			}
			s := dot * scale
			scores[p] = s
			if s > maxS {
				maxS = s
			}
		}
		var sum float64
		for p := range nKeys {
			e := math.Exp(float64(scores[p] - maxS))
			scores[p] = float32(e)
			sum += e
		}
		inv := float32(1.0 / sum)
		outRow := st.ctx[hi*hd : (hi+1)*hd]
		for d := range hd {
			outRow[d] = 0
		}
		for p := range nKeys {
			wt := scores[p] * inv
			vRow := st.v[p*kvDim+kvh*hd : p*kvDim+(kvh+1)*hd]
			for d := range hd {
				outRow[d] += wt * vRow[d]
			}
		}
	}
	// Attention output gate: ctx *= sigmoid(gate).
	for i := range qDim {
		st.ctx[i] /= 1.0 + float32(math.Exp(float64(-st.gate[i])))
	}
	w.OProj.MatmulBTInto(&st.ws, st.ctx, st.oOut, 1)
	for i := range h {
		st.x[i] += st.oOut[i]
	}

	// 3. SwiGLU MLP + residual.
	copy(st.normed, st.x)
	normact.RMS(st.normed, w.PostAttnNorm, 1, h, eps, true)
	w.GateProj.MatmulBTInto(&st.ws, st.normed, st.gBuf, 1)
	w.UpProj.MatmulBTInto(&st.ws, st.normed, st.uBuf, 1)
	for i := range w.Inter {
		g := st.gBuf[i]
		st.gBuf[i] = (g / (1.0 + float32(math.Exp(float64(-g))))) * st.uBuf[i]
	}
	w.DownProj.MatmulBTInto(&st.ws, st.gBuf, st.oOut, 1)
	for i := range h {
		st.x[i] += st.oOut[i]
	}

	nextHidden = slices.Clone(st.x)
	normedOut = slices.Clone(st.x)
	normact.RMS(normedOut, w.Norm, 1, h, eps, true)
	return normedOut, nextHidden
}

// Target is the narrow host interface RunSpecLoop needs from a trunk decoder.
type Target interface {
	// ForwardToken advances the trunk by one token and returns (logits, pre-final-norm hidden state).
	ForwardToken(id int) (logits, hidden []float32, err error)
	EmbedRow(id int, dst []float32)
	LMHead(normedHidden []float32) []float32
	Snapshot() any
	Restore(any)
}

// SpecStats reports per-generation speculative decoding counters for RunSpecLoop.
type SpecStats struct {
	Rounds   int
	Drafted  int
	Accepted int
}

func argmaxF32(logits []float32) int {
	best, bestV := 0, logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestV {
			best, bestV = i, logits[i]
		}
	}
	return best
}

// RunSpecLoop runs lossless greedy speculative decoding over target using Qwen3.5's MTP head.
// Every emitted token is verified against target.ForwardToken, rolling back target and MTP
// state on any rejected draft so the emitted sequence is bit-identical to plain greedy decoding.
func RunSpecLoop(
	ctx context.Context,
	target Target,
	w *Qwen35Weights,
	prompt []int,
	maxTokens, K int,
	isStop func(int) bool,
	emit func(int) bool,
) (SpecStats, error) {
	var stats SpecStats
	if w == nil {
		return stats, fmt.Errorf("mtp.RunSpecLoop: nil MTP weights")
	}
	if len(prompt) == 0 {
		return stats, fmt.Errorf("mtp.RunSpecLoop: empty prompt")
	}
	if maxTokens <= 0 {
		return stats, nil
	}
	if K < 1 {
		K = 1
	}

	st := NewQwen35State(w)
	embBuf := make([]float32, w.Hidden)

	// 1. Prefill prompt through trunk and align MTP KV cache on positions 0..len(prompt)-2.
	var logits, prevHid []float32
	for i, id := range prompt {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		var err error
		var curHid []float32
		if logits, curHid, err = target.ForwardToken(id); err != nil {
			return stats, err
		}
		if i > 0 {
			target.EmbedRow(id, embBuf)
			Step(embBuf, prevHid, i-1, w, st)
		}
		prevHid = curHid
	}

	curTok := argmaxF32(logits)
	if isStop(curTok) {
		return stats, nil
	}
	if !emit(curTok) {
		return stats, ctx.Err()
	}
	emitted := 1
	curHid := prevHid
	drafts := make([]int, K)
	acceptedHids := make([][]float32, K+1)
	acceptedSnaps := make([]any, K+1)

	// 2. Speculative decode rounds.
	for emitted < maxTokens {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		kStep := min(K, maxTokens-emitted)
		mtpBasePos := st.Pos

		dTok := curTok
		dHid := curHid
		for j := range kStep {
			target.EmbedRow(dTok, embBuf)
			normed, nextH := Step(embBuf, dHid, mtpBasePos+j, w, st)
			dTok = argmaxF32(target.LMHead(normed))
			drafts[j] = dTok
			dHid = nextH
		}
		stats.Rounds++
		stats.Drafted += kStep

		trunkLogits, h0, err := target.ForwardToken(curTok)
		if err != nil {
			return stats, err
		}
		acceptedHids[0] = h0
		acceptedSnaps[0] = target.Snapshot()
		targetTok := argmaxF32(trunkLogits)

		accepted := 0
		stopped := false
		for j := range kStep {
			if targetTok != drafts[j] {
				break
			}
			accepted++
			if isStop(targetTok) {
				stopped = true
				break
			}
			if !emit(targetTok) {
				return stats, ctx.Err()
			}
			emitted++
			if emitted >= maxTokens {
				stopped = true
				break
			}
			var hj []float32
			trunkLogits, hj, err = target.ForwardToken(targetTok)
			if err != nil {
				return stats, err
			}
			acceptedHids[accepted] = hj
			acceptedSnaps[accepted] = target.Snapshot()
			targetTok = argmaxF32(trunkLogits)
		}
		stats.Accepted += accepted
		if stopped {
			break
		}

		// Rewind MTP KV cache to mtpBasePos and advance cleanly over the accepted tokens.
		st.Truncate(mtpBasePos)
		target.Restore(acceptedSnaps[accepted])
		prevH := curHid
		prevT := curTok
		for j := range accepted {
			target.EmbedRow(prevT, embBuf)
			Step(embBuf, prevH, mtpBasePos+j, w, st)
			prevH = acceptedHids[j]
			prevT = drafts[j]
		}
		// Emit the trunk's correction/bonus token and sync MTP on the last verified token.
		if isStop(targetTok) {
			break
		}
		if !emit(targetTok) {
			return stats, ctx.Err()
		}
		emitted++
		target.EmbedRow(prevT, embBuf)
		Step(embBuf, prevH, mtpBasePos+accepted, w, st)
		curTok = targetTok
		curHid = acceptedHids[accepted]
	}
	return stats, nil
}
