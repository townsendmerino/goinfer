package decoder

import (
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/diag/sb2census"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// metalDecodeScratchByFamily is the family-keyed price of Metal's decode scratch that the operations' per-row declarations replace:
// the oracle TestMetalDecodeScratch_fromTheDeclarations holds MetalDecodeScratchBytes to.
func (m *Model) metalDecodeScratchByFamily(slots int) int64 {
	H, nL, nH, _, _, I, V := m.Dims()
	if H <= 0 || V <= 0 {
		return 0
	}
	var f32, bytes, u32s int64 // f32 elements, bytes, and 4-byte uniforms
	w := m.Weights()
	type geomKey struct {
		lnH, hd, nKV, half int
		kEqV               bool
	}
	geoms := map[geomKey]bool{}
	nHhd, kvDim, fa, attn, layerFFN := 0, 0, 0, 0, 0
	maxFFNI := I
	mo, moeOK := m.BackendView().MoE()
	nE, k, inter, sharedInter := mo.NumExperts, mo.TopK, mo.IntermediateDim, mo.SharedIntermediateDim
	g4 := m.BackendView().HasGemma4MoE()
	ink := m.Weights().Arch.Inkling2 != nil
	q4 := m.Weights().Arch.Qwen4 != nil
	moeOK = moeOK && !g4 && !ink && !q4
	q4k := m.Quant() == "q4k"
	for l := range nL {
		mixer, hasFFN := m.BackendView().Layer(l).Ops()
		if mixer == MixerAttention {
			lnH, hd, kv := w.Arch.HeadsAt(l), m.BackendView().Layer(l).HeadDim(), m.BackendView().Layer(l).KVHeads()
			kEqV := m.BackendView().Layer(l).VFromK() && m.BackendView().Layer(l).KVSrc() == l
			geoms[geomKey{lnH, hd, kv, len(m.BackendView().Layer(l).RopeInvFreq()), kEqV}] = true
			nHhd, kvDim = max(nHhd, lnH*hd), max(kvDim, kv*hd)
			fa = max(fa, memprice.MetalAttnFAPartialFloats(hd, lnH, kv))
			attn++
		}
		if l >= len(w.Layers) {
			continue
		}
		lw := &w.Layers[l]
		_, isG4 := m.BackendView().Layer(l).Gemma4MoEBundle()
		denseFFN := hasFFN && !isG4 && !q4 && !(moeOK && len(lw.Experts) > 0) && !m.BackendView().NonGatedMLP()
		if denseFFN {
			if fi := lw.GateProj.Rows(); fi != 0 {
				maxFFNI = max(maxFFNI, fi)
				if fi != I {
					layerFFN++
				}
			}
		}
		// The q4k lane's segments, one row-count uniform a run of parts of one kind in each fused group, on the dense attention
		// and SwiGLU layers it runs (buildResident refuses a q4k load with any other).
		if q4k && mixer == MixerAttention && denseFFN {
			kquantKind := func(wm *linalg.WeightMat) string { return m.KQuantNative("metal", wm) }
			for _, group := range [][]*linalg.WeightMat{{&lw.QProj, &lw.KProj, &lw.VProj}, {&lw.OProj}, {&lw.DownProj}, {&lw.GateProj, &lw.UpProj}} {
				u32s += int64(memprice.MetalQ4KRuns(group, kquantKind))
			}
		}
	}
	if nHhd == 0 { // no attention layer: the attention rows are sized at 4, never dispatched
		nHhd, kvDim = 4, 4
	}
	gu := maxFFNI
	if moeOK {
		gu = max(gu, inter, sharedInter)
	}
	if ink {
		gu = max(gu, inter)
	}
	var g4b Gemma4MoEResidentBundle
	if g4 {
		for l := range nL {
			if b, ok := m.BackendView().Layer(l).Gemma4MoEBundle(); ok {
				g4b = b
				break
			}
		}
		gu = max(gu, g4b.DenseInter, g4b.MoeInter)
	}
	// The core: x, aSc; the fused q | k | v; the fused gate | up; ctx, cSc; oO, mSc; dSc, dO; the logits, the argmax partials, tok;
	// the sampler's block keys and indices and its draw; and the fused attention's partial.
	f32 += int64(H + 1 + nHhd + 2*kvDim + 2*gu + nHhd + 1 + H + 1 + 1 + H + V + 2*((V+7)/8) + 1 + 2*((V+1023)/1024) + 1 + fa)
	aq := H
	if q4k {
		aq = 4 * H
		f32 += int64(H + gu) // the lane's f32 activation rows
	}
	bytes += int64(aq + nHhd + H + 2*H + 2*H + 2*nHhd + gu) // aq, cq, mq; the f16 twins of aq, mq and cq; dq
	u32s += 22                                              // the core's eleven, uAct, uAddOne, uWindow, uLNHasBias, and the sampler's seven
	if arch := m.BackendView().Weights().Arch; arch.PostEps(m.NormEps()) != m.NormEps() {
		f32++ // the post norms' own epsilon uniform
	}
	if fa > 0 {
		u32s += 2
	}
	if m.BackendView().QKNormWhole() {
		u32s += 2
	}
	u32s += int64(8*len(geoms) + 2*attn + layerFFN) // each geometry's eight; each attention layer's sink flag and window; a distinct FFN width's
	if P := m.BackendView().Gemma4PLEDim(); P > 0 {
		f32 += int64(nL*P + P + 1)
		bytes += int64(P)
		u32s++
	}
	if !q4 {
		if q, ok := m.BackendView().Qwen35(); ok {
			hk, hv, nk, nv, attnGate := q.KeyHeadDim, q.ValueHeadDim, q.NumKeyHeads, q.NumValueHeads, q.AttnGate // the Gated DeltaNet mixer and gated attention's [query ‖ gate]
			keyDim, valueDim := nk*hk, nv*hv
			f32 += int64(2*(2*keyDim+valueDim) + 2*nv + 2*nv + 2*keyDim + 3*valueDim + 1)
			if attnGate {
				f32 += int64(2*nHhd + nHhd)
			}
			bytes += int64(valueDim)
			u32s += 12
			if eps, oEps := m.metalDeltaNetEpsByFamily(); oEps != 0 && oEps != eps {
				u32s++
			}
		}
	}
	if q, qOK := m.BackendView().Qwen35(); !qOK || !q.AttnGate {
		for _, ops := range m.Program().Layers {
			found := false
			for _, o := range ops {
				if o.Kind == program.OpOutGate {
					f32 += int64(nHhd)
					found = true
					break
				}
			}
			if found {
				break
			}
		}
	}
	if sc := w.Arch.LFM2; sc != nil && sc.ConvDim > 0 {
		f32 += int64(3*sc.ConvDim + sc.ConvDim + 1)
		bytes += int64(sc.ConvDim)
		u32s += 2
	}
	if np, ok := m.BackendView().Nemotron(); ok && np.NormGroups > 0 {
		nh, hd, ds, ng := np.NHeads, np.HeadDim, np.DState, np.NGroups // the Mamba-2 mixer
		dInner, gSize := nh*hd, ng*ds
		f32 += int64(2*dInner + 2*gSize + nh + dInner + 2*gSize + 2*dInner + 1)
		bytes += int64(dInner)
		u32s += 13
	}
	if mla, ok := m.BackendView().MLA(); ok {
		qLoRA, rank, nope, rope, vHead := mla.QLoRARank, mla.KVLoRARank, mla.QKNopeHeadDim, mla.QKRopeHeadDim, mla.VHeadDim // Multi-head Latent Attention
		qkHead, latDim := nope+rope, rank+rope
		f32 += int64(max(qLoRA, 1) + 1 + nH*qkHead + latDim + nH*latDim + nH*rank + nH*vHead + 1)
		bytes += int64(max(qLoRA, 4) + nH*vHead + 4*(3+5+5+7+3)) // qaQ, ctxQ, and the five packed shapes
		u32s += 5
	}
	if kp := w.Arch.KDA; kp != nil { // KDA mixer's per-token rows, int8 gated input, and uniforms
		dim := kp.NumHeads * kp.HeadDim
		f32 += int64(13*dim + kp.NumHeads + 1)
		bytes += int64(dim)
		u32s += 7
	}
	if moeOK { // the generic MoE's router, shared expert and k slots
		_, _, gptOss := m.BackendView().GptOssAct()
		f32 += int64(nE + k + 1 + H)
		bytes += int64(4 * k)
		u32s += int64(10 + k)
		if gptOss {
			u32s += 3
		}
		if !gptOss && w.Arch.Nemotron == nil && (2*inter)%8 == 0 && H%8 == 0 {
			f32 += int64(k*2*inter + k + k*H)
			bytes += int64(k * inter)
		}
		if memprice.MetalMoEPaged(slots, nE) {
			bytes += int64(4 * k)
		}
	}
	if g4 { // Gemma 4's parallel dense ‖ MoE block
		f32 += int64(2*g4b.NE + 2*g4b.TopK + 4*H)
		bytes += int64(8 * g4b.TopK)
		u32s += int64(10 + g4b.TopK)
		if memprice.MetalMoEPaged(slots, g4b.NE) {
			bytes += int64(4 * g4b.TopK)
		}
	}
	if ink { // Inkling 2's depth-mix states, projections, short-conv inputs and SITU MoE router
		p := w.Arch.Inkling2
		qDim, ikKV := w.Arch.NumHeads*w.Arch.HeadDim, w.Arch.NumKVHeads*w.Arch.HeadDim
		maxStates := p.PhysLayers + 1
		maxBank := 0
		if p.LoopPasses > 1 {
			maxBank = p.LoopEnd - p.LoopStart + 1
		}
		f32 += int64(maxStates*H + 3*H + qDim + 2*ikKV + nH*p.DRel + nH + 2*w.Arch.NumKVHeads*p.ConvK + 2*qDim + 3*H + nE + 2*k + 2)
		if maxBank > 0 {
			f32 += int64(H + maxBank*H + 4*H)
		}
		bytes += int64(max(H, qDim))
		if memprice.MetalMoEPaged(slots, nE) {
			bytes += int64(4 * k)
		}
		u32s += int64(27 + max(4, k, maxStates, maxBank))
	}
	if q4 { // Qwen4-MoE's 4-stream HC, GDN/QSA, sparse MoE, and PLE scratch buffers and uniforms
		a := w.Arch
		p, g := a.Qwen4, a.Qwen35
		hcDim := p.HCCount * H
		firstQSA, nQSA := -1, 0
		for l := range nL {
			if !a.IsLinearLayer(l) {
				if firstQSA < 0 {
					firstQSA = l
				}
				nQSA++
			}
		}
		if g != nil && firstQSA >= 0 && p.IndexerCompressRatio > 0 && p.IndexerBudget > 0 {
			ropeHalf := len(a.RoPEInvFreq(firstQSA))
			maxCtx := memprice.MetalCtxCeiling
			if a.MaxPositions > 0 {
				maxCtx = min(maxCtx, a.MaxPositions)
			}
			scoresCap := max(1, (maxCtx+p.IndexerCompressRatio-1)/p.IndexerCompressRatio)
			idxGroupBudget := p.IndexerBudget / p.IndexerCompressRatio
			maxSel := max(1, idxGroupBudget*p.IndexerCompressRatio+p.IndexerCompressRatio)
			dnKeyDim := g.NumKeyHeads * g.KeyHeadDim
			dnValDim := g.NumValueHeads * g.ValueHeadDim
			dnConvDim := 2*dnKeyDim + dnValDim
			qDim := a.NumHeads * a.HeadDim
			q4KV := a.NumKVHeads * a.HeadDim
			moeMaxInter := max(inter, sharedInter)
			pleEmbTotal := len(p.PLELayerIDs) * p.PLEEmbedDim

			f32 += int64(
				hcDim + hcDim + 1 + p.HCLowrank + 1 + hcDim + p.HCCount + H + H + max(1, 4*ropeHalf) +
					2*dnConvDim + 4*g.NumValueHeads + 2*dnKeyDim + 3*dnValDim + 1 +
					2*qDim + (qDim + 2*q4KV) + 2*qDim + 1 +
					(p.IndexerNHeads+p.IndexerKVHeads)*p.IndexerHeadDim + scoresCap +
					nE + k + 2*moeMaxInter + 1 + 1 + 6)
			if sharedInter > 0 {
				f32 += int64(1 + H)
			}
			if pleEmbTotal > 0 {
				f32 += int64(pleEmbTotal + 1 + 4*hcDim + H)
			}
			bytes += int64(hcDim + p.HCLowrank + dnValDim + qDim + moeMaxInter)
			if pleEmbTotal > 0 {
				bytes += int64(p.PLEEmbedDim)
			}
			u32s += int64(maxSel + k + 31 + k + 6*nQSA)
			if pleEmbTotal > 0 {
				u32s += int64(4 + len(p.PLELayerIDs))
			}
			if memprice.MetalMoEPaged(slots, nE) {
				u32s += int64(k)
			}
		}
	}
	f32 += int64(memprice.MetalScratchBatchRows * (H + V)) // batchX, batchLogits
	u32s += 3 * memprice.MetalScratchBatchRows             // each batch row's position uniforms
	u32s += 12 + 7                                         // the greedy chain's two tokens and position sets; a sampled chain's temperature, keys and draws
	f32 += int64(2 * V)                                    // a sampled chain's two logits rows
	return 4*f32 + bytes + 4*u32s
}

// metalDeltaNetEps is the model's Gated DeltaNet operation's norm epsilons (program.DeltaNetOpParams): Metal holds a uniform of its own
// for the output norm's where that differs from the model's.
func (m *Model) metalDeltaNetEpsByFamily() (eps, oEps float64) {
	for _, ops := range m.Program().Layers {
		for _, o := range ops {
			if o.Kind == program.OpDeltaNet {
				return o.Delta.Eps, o.Delta.ONormEps
			}
		}
	}
	return 0, 0
}

// TestMetalDecodeScratch_fromTheDeclarations is MM5b's derivation: Metal's
// decode scratch priced from the program's per-row declarations (MetalDecodeScratchBytes) is the family-keyed price it replaces, on
// every fixture and option cell layer D built resident on Metal (TestMemGate_metal's rows), unpaged and at a paged slot count. Each
// is loaded on the CPU without its KV options. Each router row such a load declares has Metal's MoE terms; the MoE forms with none
// (Llama 4's and Nemotron-H's) are on families Metal's admission declines, so Plan("metal") never prices them.
func TestMetalDecodeScratch_fromTheDeclarations(t *testing.T) {
	d, err := sb2census.ReadLayerD("..", "metal")
	if err != nil {
		t.Fatal(err)
	}
	rows := 0
	for _, f := range d.Fixtures {
		path, err := sb2census.Path("..", f)
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range sb2census.Cells {
			if !d.Resident[f+" "+c.Name] {
				continue
			}
			o := Options{Quant: c.Quant, ActQuantGroup: c.ActGroup} // the KV's precision is not decode's scratch, and the CPU delivers no int8 KV
			if c.SSM != "" {
				o.Knobs = &Knobs{"GOINFER_SSM_RESIDENT": c.SSM}
			}
			m, err := Load(path, o)
			if err != nil {
				t.Errorf("%s %s: %v", f, c.Name, err)
				continue
			}
			for name := range m.MetalDecodeRowWidths() { // a router row Metal builds with, with no term, would price its MoE short
				if strings.HasSuffix(name, "-router") && memprice.MetalRowTerms[name] == nil {
					t.Errorf("%s %s: Metal builds a load declaring %s, which MetalRowTerms prices no term for", f, c.Name, name)
				}
			}
			slotCounts := []int{0}
			if nE, k, _ := m.moeGeometry(); k > 0 && k < nE {
				slotCounts = append(slotCounts, k) // a paged slot count
			}
			for _, slots := range slotCounts {
				if got, want := m.MetalDecodeScratchBytes(slots), m.metalDecodeScratchByFamily(slots); got != want {
					t.Errorf("%s %s at %d slots: priced from the declarations %d bytes, by family %d (%+d)", f, c.Name, slots, got, want, got-want)
				}
			}
			rows += len(slotCounts)
			m.Close()
		}
	}
	if rows < 300 {
		t.Errorf("only %d prices compared", rows)
	}
	t.Logf("%d prices compared", rows)
}
