package qwen4

import (
	"math"
	"runtime"
	"sync"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// gdnForward runs Qwen4MoeTextGatedDeltaNet for one token. Identical to qwen3_5 Gated DeltaNet
// except the gated output RMSNorm activation is configurable (sigmoid on Qwen4-35B-A3B, silu otherwise).
func gdnForward(s *State, dst, x []float32, a *darch.Architecture, lw *darch.LayerWeights, ls *layerState) {
	ws := &s.ws
	g := a.Qwen35
	d := lw.Delta
	nKH, nVH := g.NumKeyHeads, g.NumValueHeads
	kHD, vHD := g.KeyHeadDim, g.ValueHeadDim
	kDim, vDim := nKH*kHD, nVH*vHD
	convDim := 2*kDim + vDim
	kSize := g.ConvKernel

	qkv := s.gdnQKV
	z := s.gdnZ
	d.InProjQKV.MatmulBTInto(ws, x, qkv, 1)
	d.InProjZ.MatmulBTInto(ws, x, z, 1)

	// Depthwise causal conv1d + SiLU over [convDim].
	convOut := s.gdnConv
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

	// Per-value-head decay g, write gate beta, row-major state update, and gated RMSNorm.
	// Parallelized across value heads when the per-head state is large enough to amortize dispatch.
	out := s.gdnOut
	kvRep := nVH / nKH
	hidden := a.HiddenDim
	useSig := a.Qwen4.OutputGateSigmoid
	normEps := a.NormEps

	runHeads := func(lo, hi int) {
		var kvMemStack, deltaStack [256]float32
		var kvMem, delta []float32
		if vHD <= len(kvMemStack) {
			kvMem, delta = kvMemStack[:vHD], deltaStack[:vHD]
		} else {
			kvMem, delta = make([]float32, vHD), make([]float32, vHD)
		}
		for vh := lo; vh < hi; vh++ {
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
			oVec := out[vh*vHD : (vh+1)*vHD]

			// Pass 1 (row-major): S *= decay and kvMem = S^T @ k.
			clear(kvMem)
			for i := range kHD {
				row := st[i*vHD : (i+1)*vHD]
				ki := kVec[i]
				for j := range vHD {
					v := row[j] * decay
					row[j] = v
					kvMem[j] += v * ki
				}
			}
			for j := range vHD {
				delta[j] = (vVec[j] - kvMem[j]) * beta
			}
			// Pass 2 (row-major): S += outer(k, delta) and o = S^T @ q.
			clear(oVec)
			for i := range kHD {
				row := st[i*vHD : (i+1)*vHD]
				ki := kVec[i]
				qi := qh[i]
				for j := range vHD {
					nv := row[j] + ki*delta[j]
					row[j] = nv
					oVec[j] += nv * qi
				}
			}

			// Gated RMSNorm per value head (standard w * rms(o), NOT 1+w!) * act(z).
			zh := z[vh*vHD : (vh+1)*vHD]
			var ss float64
			for j := range vHD {
				v := float64(oVec[j])
				ss += v * v
			}
			inv := float32(1.0 / math.Sqrt(ss/float64(vHD)+normEps))
			for j := range vHD {
				var gAct float32
				if useSig {
					gAct = sigmoid32(zh[j])
				} else {
					gAct = silu32(zh[j])
				}
				oVec[j] = oVec[j] * inv * d.NormW[j] * gAct
			}
		}
	}

	nWorkers := min(runtime.GOMAXPROCS(0), nVH)
	if nWorkers > 1 && nVH >= 4 && kHD*vHD >= 2048 {
		var wg sync.WaitGroup
		wg.Add(nWorkers - 1)
		for w := 1; w < nWorkers; w++ {
			lo := w * nVH / nWorkers
			hi := (w + 1) * nVH / nWorkers
			go func(lo, hi int) {
				defer wg.Done()
				runHeads(lo, hi)
			}(lo, hi)
		}
		runHeads(0, nVH/nWorkers)
		wg.Wait()
	} else {
		runHeads(0, nVH)
	}

	d.OutProj.MatmulBTInto(ws, out, dst, 1)
}

// moeForward runs Qwen4MoeTextSparseMoeBlock (softmax top-k router + SwiGLU experts + sigmoid-gated shared expert).
func moeForward(s *State, dst, x []float32, a *darch.Architecture, lw *darch.LayerWeights) {
	ws := &s.ws
	mo := a.MoE
	nE, topK := mo.NumExperts, mo.TopK
	hd := a.HiddenDim

	// Router logits -> softmax -> zero-alloc top-k selection (stable on ties).
	logitsF32 := s.moeLogits
	lw.Router.MatmulBTInto(ws, x, logitsF32, 1)
	maxL := math.Inf(-1)
	for e := range nE {
		if v := float64(logitsF32[e]); v > maxL {
			maxL = v
		}
	}
	var sumExp float64
	var topIdxStack [16]int
	var topValStack [16]float64
	var topIdx []int
	var topVal []float64
	if topK <= len(topIdxStack) {
		topIdx, topVal = topIdxStack[:topK], topValStack[:topK]
	} else {
		topIdx, topVal = make([]int, topK), make([]float64, topK)
	}
	for k := range topK {
		topIdx[k] = -1
		topVal[k] = math.Inf(-1)
	}
	for e := range nE {
		v := math.Exp(float64(logitsF32[e]) - maxL)
		sumExp += v
		if v > topVal[topK-1] {
			pos := topK - 1
			for pos > 0 && v > topVal[pos-1] {
				topVal[pos] = topVal[pos-1]
				topIdx[pos] = topIdx[pos-1]
				pos--
			}
			topVal[pos] = v
			topIdx[pos] = e
		}
	}
	invSumExp := 1.0 / sumExp
	var topSum float64
	for k := range topK {
		topVal[k] *= invSumExp
		topSum += topVal[k]
	}

	clear(dst)
	inter := mo.IntermediateDim
	gateBuf := s.moeGate
	upBuf := s.moeUp
	eOut := s.moeOut
	for k := range topK {
		w := topVal[k]
		if mo.NormTopKProb && topSum > 0 {
			w /= topSum
		}
		exp := &lw.Experts[topIdx[k]]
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
		sg := s.moeSharedGate
		su := s.moeSharedUp
		lw.SharedExpert.Gate.MatmulBTInto(ws, x, sg, 1)
		lw.SharedExpert.Up.MatmulBTInto(ws, x, su, 1)
		for i := range sInter {
			sg[i] = silu32(sg[i]) * su[i]
		}
		lw.SharedExpert.Down.MatmulBTInto(ws, sg, s.moeSharedOut, 1)
		var gOut [1]float32
		lw.SharedGate.MatmulBTInto(ws, x, gOut[:], 1)
		gSig := sigmoid32(gOut[0])
		for j := range hd {
			dst[j] += gSig * s.moeSharedOut[j]
		}
	}
}
