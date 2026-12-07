package qwen4

import (
	"math"
	"sort"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// gdnForward runs Qwen4MoeTextGatedDeltaNet for one token. Identical to qwen3_5 Gated DeltaNet
// except the gated output RMSNorm activation is configurable (sigmoid on Qwen4-35B-A3B, silu otherwise).
func gdnForward(ws *linalg.Workspace, dst, x []float32, a *darch.Architecture, lw *darch.LayerWeights, ls *layerState) {
	g := a.Qwen35
	d := lw.Delta
	nKH, nVH := g.NumKeyHeads, g.NumValueHeads
	kHD, vHD := g.KeyHeadDim, g.ValueHeadDim
	kDim, vDim := nKH*kHD, nVH*vHD
	convDim := 2*kDim + vDim
	kSize := g.ConvKernel

	qkv := make([]float32, convDim)
	z := make([]float32, vDim)
	d.InProjQKV.MatmulBTInto(ws, x, qkv, 1)
	d.InProjZ.MatmulBTInto(ws, x, z, 1)

	// Depthwise causal conv1d + SiLU over [convDim].
	convOut := make([]float32, convDim)
	for c := range convDim {
		wOff := c * kSize
		acc := d.ConvW[wOff+kSize-1] * qkv[c]
		for k := 0; k < kSize-1; k++ {
			acc += d.ConvW[wOff+k] * ls.convBuf[k*convDim+c]
		}
		convOut[c] = silu32(acc)
	}
	if kSize > 1 {
		for k := 0; k < kSize-2; k++ {
			copy(ls.convBuf[k*convDim:(k+1)*convDim], ls.convBuf[(k+1)*convDim:(k+2)*convDim])
		}
		copy(ls.convBuf[(kSize-2)*convDim:(kSize-1)*convDim], qkv)
	}

	qAll := convOut[:kDim]
	kAll := convOut[kDim : 2*kDim]
	vAll := convOut[2*kDim:]

	// L2-norm q and k per key head (eps = 1e-6), scale q by 1/sqrt(kHD).
	qScale := float32(1.0 / math.Sqrt(float64(kHD)))
	for h := range nKH {
		qh := qAll[h*kHD : (h+1)*kHD]
		kh := kAll[h*kHD : (h+1)*kHD]
		var sq, sk float64
		for j := range kHD {
			sq += float64(qh[j]) * float64(qh[j])
			sk += float64(kh[j]) * float64(kh[j])
		}
		invQ := float32(1.0/math.Sqrt(sq+1e-6)) * qScale
		invK := float32(1.0 / math.Sqrt(sk+1e-6))
		for j := range kHD {
			qh[j] *= invQ
			kh[j] *= invK
		}
	}

	// Per-value-head decay g and write gate beta.
	out := make([]float32, vDim)
	kvRep := nVH / nKH
	hidden := a.HiddenDim
	for vh := range nVH {
		var bDot, aDot float64
		bRow := d.InProjB[vh*hidden : (vh+1)*hidden]
		aRow := d.InProjA[vh*hidden : (vh+1)*hidden]
		for j := range hidden {
			xv := float64(x[j])
			bDot += float64(bRow[j]) * xv
			aDot += float64(aRow[j]) * xv
		}
		beta := float32(1.0 / (1.0 + math.Exp(-bDot)))
		sp := math.Log1p(math.Exp(aDot + float64(d.DtBias[vh])))
		decay := float32(math.Exp(float64(d.NegExpA[vh]) * sp))

		kh := vh / kvRep
		qh := qAll[kh*kHD : (kh+1)*kHD]
		kVec := kAll[kh*kHD : (kh+1)*kHD]
		vVec := vAll[vh*vHD : (vh+1)*vHD]
		st := ls.ssm[vh*kHD*vHD : (vh+1)*kHD*vHD]

		// Decay state: S *= decay
		for i := range st {
			st[i] *= decay
		}
		// kv_mem = S^T @ k -> [vHD]; delta = (v - kv_mem) * beta; S += outer(k, delta); o = S^T @ q
		oVec := out[vh*vHD : (vh+1)*vHD]
		for j := range vHD {
			var mem float32
			for i := range kHD {
				mem += st[i*vHD+j] * kVec[i]
			}
			delta := (vVec[j] - mem) * beta
			var acc float32
			for i := range kHD {
				nv := st[i*vHD+j] + kVec[i]*delta
				st[i*vHD+j] = nv
				acc += nv * qh[i]
			}
			oVec[j] = acc
		}
	}

	// Gated RMSNorm per value head (standard w * rms(o), NOT 1+w!) * act(z).
	useSig := a.Qwen4.OutputGateSigmoid
	for vh := range nVH {
		oh := out[vh*vHD : (vh+1)*vHD]
		zh := z[vh*vHD : (vh+1)*vHD]
		var ss float64
		for j := range vHD {
			v := float64(oh[j])
			ss += v * v
		}
		inv := float32(1.0 / math.Sqrt(ss/float64(vHD)+a.NormEps))
		for j := range vHD {
			var gAct float32
			if useSig {
				gAct = sigmoid32(zh[j])
			} else {
				gAct = silu32(zh[j])
			}
			oh[j] = oh[j] * inv * d.NormW[j] * gAct
		}
	}

	d.OutProj.MatmulBTInto(ws, out, dst, 1)
}

// moeForward runs Qwen4MoeTextSparseMoeBlock (softmax top-k router + SwiGLU experts + sigmoid-gated shared expert).
func moeForward(ws *linalg.Workspace, dst, x []float32, a *darch.Architecture, lw *darch.LayerWeights) {
	mo := a.MoE
	nE, topK := mo.NumExperts, mo.TopK
	hd := a.HiddenDim

	// Router logits -> softmax -> top-k.
	logitsF32 := make([]float32, nE)
	lw.Router.MatmulBTInto(ws, x, logitsF32, 1)
	logits := make([]float64, nE)
	maxL := math.Inf(-1)
	for e := range nE {
		v := float64(logitsF32[e])
		logits[e] = v
		if v > maxL {
			maxL = v
		}
	}
	var sumExp float64
	for e := range nE {
		v := math.Exp(logits[e] - maxL)
		logits[e] = v
		sumExp += v
	}
	type pair struct {
		idx int
		val float64
	}
	ps := make([]pair, nE)
	for e := range nE {
		ps[e] = pair{idx: e, val: logits[e] / sumExp}
	}
	sort.SliceStable(ps, func(i, j int) bool { return ps[i].val > ps[j].val })

	var topSum float64
	for k := range topK {
		topSum += ps[k].val
	}

	clear(dst)
	inter := mo.IntermediateDim
	gateBuf := make([]float32, inter)
	upBuf := make([]float32, inter)
	eOut := make([]float32, hd)
	for k := range topK {
		w := ps[k].val
		if mo.NormTopKProb && topSum > 0 {
			w /= topSum
		}
		exp := &lw.Experts[ps[k].idx]
		exp.Gate.MatmulBTInto(ws, x, gateBuf, 1)
		exp.Up.MatmulBTInto(ws, x, upBuf, 1)
		for i := range inter {
			gateBuf[i] = silu32(gateBuf[i]) * upBuf[i]
		}
		exp.Down.MatmulBTInto(ws, gateBuf, eOut, 1)
		wf := float32(w)
		for j := range hd {
			dst[j] += wf * eOut[j]
		}
	}

	// Sigmoid-gated shared expert.
	if mo.SharedIntermediateDim > 0 {
		sInter := mo.SharedIntermediateDim
		sg := make([]float32, sInter)
		su := make([]float32, sInter)
		lw.SharedExpert.Gate.MatmulBTInto(ws, x, sg, 1)
		lw.SharedExpert.Up.MatmulBTInto(ws, x, su, 1)
		for i := range sInter {
			sg[i] = silu32(sg[i]) * su[i]
		}
		lw.SharedExpert.Down.MatmulBTInto(ws, sg, eOut, 1)
		var gOut [1]float32
		lw.SharedGate.MatmulBTInto(ws, x, gOut[:], 1)
		gSig := sigmoid32(gOut[0])
		for j := range hd {
			dst[j] += gSig * eOut[j]
		}
	}
}
