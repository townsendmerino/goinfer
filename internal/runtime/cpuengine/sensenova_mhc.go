package cpuengine

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

func sinkhornLogSpaceF64(logits []float64, s, iters int) []float64 {
	buf := make([]float64, s*s)
	copy(buf, logits)
	for range iters {
		for r := range s {
			mx := math.Inf(-1)
			for c := range s {
				if v := buf[r*s+c]; v > mx {
					mx = v
				}
			}
			var sum float64
			for c := range s {
				sum += math.Exp(buf[r*s+c] - mx)
			}
			lse := mx + math.Log(sum)
			for c := range s {
				buf[r*s+c] -= lse
			}
		}
		for c := range s {
			mx := math.Inf(-1)
			for r := range s {
				if v := buf[r*s+c]; v > mx {
					mx = v
				}
			}
			var sum float64
			for r := range s {
				sum += math.Exp(buf[r*s+c] - mx)
			}
			lse := mx + math.Log(sum)
			for r := range s {
				buf[r*s+c] -= lse
			}
		}
	}
	for i := range buf {
		buf[i] = math.Exp(buf[i])
	}
	return buf
}

// senseNovaMHCRoute computes branch input [hidden], post gates [streams], and Sinkhorn
// mixing matrix [streams*streams] from the multi-stream residual [streams][hidden].
func senseNovaMHCRoute(res [][]float32, rw archparts.MHCRouterWeights, sn *archparts.SenseNovaLoopParams) (branch []float32, post, mix []float32) {
	s := sn.MHCStreams
	d := len(res[0])
	inSize := s * d

	var sq float64
	for si := range s {
		for j := range d {
			v := float64(res[si][j])
			sq += v * v
		}
	}
	invRMS := float32(1.0 / math.Sqrt(sq/float64(inSize)+1e-6))

	outSize := len(rw.Bias)
	logits := make([]float64, outSize)
	for o := range outSize {
		sum := float64(rw.Bias[o])
		wRow := rw.Weight[o*inSize : (o+1)*inSize]
		for si := range s {
			off := si * d
			for j := range d {
				sum += float64(wRow[off+j]) * float64(res[si][j]*invRMS)
			}
		}
		logits[o] = sum
	}

	pre := make([]float32, s)
	post = make([]float32, s)
	for si := range s {
		pre[si] = float32(1.0 / (1.0 + math.Exp(-logits[si])))
		post[si] = float32(2.0 / (1.0 + math.Exp(-logits[s+si])))
	}
	mix = make([]float32, s*s)
	if sn.MHCFixedIdentity {
		for si := range s {
			mix[si*s+si] = 1
		}
	} else {
		m64 := sinkhornLogSpaceF64(logits[2*s:], s, sn.MHCIterations)
		for i, v := range m64 {
			mix[i] = float32(v)
		}
	}

	branch = make([]float32, d)
	preScale := float32(sn.MHCPreScale)
	for si := range s {
		p := pre[si] * preScale
		for j := range d {
			branch[j] += p * res[si][j]
		}
	}
	return branch, post, mix
}

// senseNovaMHCMerge mixes res [streams][hidden] in-place: res' = mix @ res + post[:,None] * branch[None,:].
func senseNovaMHCMerge(res [][]float32, branch, post, mix []float32) {
	s := len(res)
	d := len(branch)
	next := make([][]float32, s)
	for si := range s {
		row := make([]float32, d)
		for ti := range s {
			mv := mix[si*s+ti]
			for j := range d {
				row[j] += mv * res[ti][j]
			}
		}
		ps := post[si]
		for j := range d {
			row[j] += ps * branch[j]
		}
		next[si] = row
	}
	copy(res, next)
}

type senseNovaToken struct {
	visits []archparts.SenseNovaVisit
	mhcRes [][]float32
}

func newSenseNovaToken(arch *darch.Architecture) *senseNovaToken {
	if arch.SenseNovaLoop == nil || !arch.SenseNovaLoop.MHCEnabled {
		return nil
	}
	return &senseNovaToken{visits: arch.SenseNovaLoop.Visits()}
}

// walkSenseNovaVisit handles one SenseNova-Loop visit inside WalkToken when the visit's
// physical layer carries mHC routers, returning handled=true when it executed the visit.
func (m *Engine) walkSenseNovaVisit(
	arch *darch.Architecture,
	lw *darch.LayerWeights,
	ops []op,
	snTok *senseNovaToken,
	l, pos int,
	h []float32,
	cache *Cache,
	scr *DecodeScratch,
) (bool, error) {
	if snTok == nil || l >= len(snTok.visits) {
		return false, nil
	}
	sn := arch.SenseNovaLoop
	phys := snTok.visits[l].Phys
	if !sn.HasMHC(phys) {
		return false, nil
	}
	if phys == sn.MHCStart {
		res := make([][]float32, sn.MHCStreams)
		for s := range res {
			row := make([]float32, arch.HiddenDim)
			copy(row, h)
			res[s] = row
		}
		snTok.mhcRes = res
	}
	if err := m.walkSenseNovaMHCLayer(arch, lw, ops, snTok.mhcRes, l, pos, cache, scr); err != nil {
		return true, err
	}
	if phys == sn.MHCEnd-1 {
		invS := float32(1.0 / float64(sn.MHCStreams))
		for j := range arch.HiddenDim {
			var sum float32
			for s := range sn.MHCStreams {
				sum += snTok.mhcRes[s][j]
			}
			h[j] = sum * invS
		}
		snTok.mhcRes = nil
	}
	if cache.Seams.SeamPlant != PlantCaptureEarly {
		m.captureLayer(cache, l, h)
	}
	return true, nil
}

// walkSenseNovaMHCLayer executes one SenseNova-Loop mHC layer visit over the multi-stream residual mhcRes.
func (m *Engine) walkSenseNovaMHCLayer(
	arch *darch.Architecture,
	lw *darch.LayerWeights,
	ops []op,
	mhcRes [][]float32,
	l, pos int,
	cache *Cache,
	scr *DecodeScratch,
) error {
	if lw.SenseNovaMHC == nil {
		return fmt.Errorf("decoder(sensenova_loop): visit %d missing SenseNovaMHC router weights", l)
	}
	sn := arch.SenseNovaLoop
	hd := arch.HiddenDim
	xBuf := m.reg(regX, nil, scr)
	aBuf := m.reg(regA, nil, scr)

	// 1. Attention / Gated-DeltaNet sublayer wrapped by mhc_attn.
	branchIn, post, mix := senseNovaMHCRoute(mhcRes, lw.SenseNovaMHC.Attn, sn)
	var attnOut []float32
	for i := range ops {
		o := &ops[i]
		switch o.Kind {
		case opNorm:
			if o.Norm.Slot == slotPreAttn {
				w, b := lw.NormWeights(o.Norm)
				ApplyNorm(o.Norm, xBuf, branchIn, w, b, hd)
			}
		case opDeltaNet:
			dp := *arch.Qwen35
			dp.ONormEps, dp.NegEigval = o.Delta.ONormEps, o.Delta.NegEigval
			attnOut = GatedDeltaNetStep(m.Be, xBuf, lw.Delta, dp, hd, o.Delta.Eps, cache.Delta[l])
		case opGatedAttn:
			attnOut = m.qwen35AttentionWith(&o.Gated, xBuf, lw, arch, cache, l, pos)
		}
	}
	senseNovaMHCMerge(mhcRes, attnOut, post, mix)

	// 2. FFN sublayer wrapped by mhc_ffn.
	branchIn, post, mix = senseNovaMHCRoute(mhcRes, lw.SenseNovaMHC.FFN, sn)
	for i := range ops {
		o := &ops[i]
		switch o.Kind {
		case opNorm:
			if o.Norm.Slot == slotPreMLP {
				w, b := lw.NormWeights(o.Norm)
				ApplyNorm(o.Norm, xBuf, branchIn, w, b, hd)
			}
		case opFFN:
			if err := m.ffnToken(&o.FFN, xBuf, aBuf, lw, scr, nil, cache, l); err != nil {
				return err
			}
		}
	}
	senseNovaMHCMerge(mhcRes, aBuf, post, mix)
	return nil
}
