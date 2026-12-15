//go:build cuda && goinfer_testhooks

package kernels

import (
	"math"
	"math/rand"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
)

var (
	adQwen4     = adMod{"qwen4", qwen4PTX}
	adQwen4KV16 = adMod{"qwen4_kv16", qwen4KV16PTX}
)

func q4Rand(rng *rand.Rand, n int, scale float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = (rng.Float32()*2 - 1) * scale
	}
	return v
}

func q4Close(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	worst, at := 0.0, -1
	for i := range got {
		d := math.Abs(float64(got[i])-float64(want[i])) / math.Max(math.Abs(float64(want[i])), 1)
		if d > worst || math.IsNaN(d) {
			worst, at = d, i
		}
	}
	if worst > tol || math.IsNaN(worst) {
		t.Errorf("%s: element %d is %g, want %g (rel err %.3g, tol %.3g)", what, at, got[at], want[at], worst, tol)
	}
}

func q4I32(r *adRig, vals []int32) *gc.Buffer[int32] {
	r.t.Helper()
	b := mustAlloc[int32](r.t, r.cx, max(len(vals), 1))
	r.free = append(r.free, func() { b.Close() })
	if err := copyHtoD(r.bg, b, vals); err != nil {
		r.t.Fatalf("H2D i32: %v", err)
	}
	return b
}

func q4U32(r *adRig, vals []uint32) *gc.Buffer[uint32] {
	r.t.Helper()
	b := mustAlloc[uint32](r.t, r.cx, max(len(vals), 1))
	r.free = append(r.free, func() { b.Close() })
	if err := copyHtoD(r.bg, b, vals); err != nil {
		r.t.Fatalf("H2D u32: %v", err)
	}
	return b
}

func q4Sigmoid(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }
func q4SiLU(x float64) float64    { return x / (1.0 + math.Exp(-x)) }

func q4RMSAddOne(src, w []float32, eps float64) []float32 {
	var ss float64
	for _, v := range src {
		ss += float64(v) * float64(v)
	}
	inv := 1.0 / math.Sqrt(ss/float64(len(src))+eps)
	out := make([]float32, len(src))
	for i, v := range src {
		out[i] = float32(float64(v) * inv * (1.0 + float64(w[i])))
	}
	return out
}

func q4RoPEPartial(v []float32, cos, sin []float32, half int) {
	for d := range half {
		x0, x1 := float64(v[d]), float64(v[d+half])
		c, s := float64(cos[d]), float64(sin[d])
		v[d] = float32(x0*c - x1*s)
		v[d+half] = float32(x1*c + x0*s)
	}
}

func TestQwen4Kernels_hyperConnections(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(101))
	const hcCount, H, lowrank = 4, 64, 16
	const hcDim = hcCount * H
	const invHC = float32(1.0 / float64(hcCount))
	const eps = float32(1e-6)

	// 1. qwen4_rep_streams
	x := q4Rand(rng, H, 2)
	hyper := r.zeros(hcDim)
	r.launch(adQwen4, "qwen4_rep_streams", adCfg((hcDim+255)/256, 1, 1, 256, 0),
		gc.Arg(r.f32(x)), gc.Arg(hyper), adI(hcCount), adI(H))
	wantHyper := make([]float32, hcDim)
	for s := range hcCount {
		copy(wantHyper[s*H:], x)
	}
	q4Close(t, "rep_streams", r.read(hyper, hcDim), wantHyper, 1e-6)

	// 2. qwen4_grouped_rmsnorm_addone
	src := q4Rand(rng, hcDim, 3)
	w := q4Rand(rng, hcDim, 0.5)
	normDst := r.zeros(hcDim)
	r.launch(adQwen4, "qwen4_grouped_rmsnorm_addone", adCfg(hcCount, 1, 1, 256, 0),
		gc.Arg(r.f32(src)), gc.Arg(r.f32(w)), gc.Arg(normDst), adI(hcCount), adI(H), gc.ArgValue(eps))
	wantNorm := make([]float32, hcDim)
	for s := range hcCount {
		copy(wantNorm[s*H:], q4RMSAddOne(src[s*H:(s+1)*H], w[s*H:(s+1)*H], float64(eps)))
	}
	q4Close(t, "grouped_rmsnorm_addone", r.read(normDst, hcDim), wantNorm, 1e-5)

	// 3. qwen4_hc_silu_scale
	down := q4Rand(rng, lowrank, 4)
	downB := r.f32(down)
	r.launch(adQwen4, "qwen4_hc_silu_scale", adCfg((lowrank+255)/256, 1, 1, 256, 0),
		gc.Arg(downB), adI(lowrank), gc.ArgValue(invHC))
	wantDown := make([]float32, lowrank)
	for i, v := range down {
		wantDown[i] = float32(q4SiLU(float64(v) * float64(invHC)))
	}
	q4Close(t, "hc_silu_scale", r.read(downB, lowrank), wantDown, 1e-5)

	// 4. qwen4_hc_mix_combine
	up := q4Rand(rng, hcDim, 3)
	mixed := r.zeros(H)
	r.launch(adQwen4, "qwen4_hc_mix_combine", adCfg((H+255)/256, 1, 1, 256, 0),
		gc.Arg(r.f32(up)), gc.Arg(normDst), gc.Arg(mixed), adI(hcCount), adI(H), gc.ArgValue(invHC))
	wantMixed := make([]float32, H)
	for j := range H {
		var acc float64
		for s := range hcCount {
			acc += q4Sigmoid(float64(up[s*H+j])) * float64(wantNorm[s*H+j])
		}
		wantMixed[j] = float32(acc * float64(invHC))
	}
	q4Close(t, "hc_mix_combine", r.read(mixed, H), wantMixed, 1e-5)

	// 5. qwen4_hc_inject_gate
	inj := q4Rand(rng, hcCount, 3)
	injB := r.f32(inj)
	r.launch(adQwen4, "qwen4_hc_inject_gate", adCfg(1, 1, 1, 64, 0),
		gc.Arg(injB), adI(hcCount), gc.ArgValue(invHC))
	wantInj := make([]float32, hcCount)
	for s, v := range inj {
		wantInj[s] = float32(2.0 * q4Sigmoid(float64(v)*float64(invHC)))
	}
	q4Close(t, "hc_inject_gate", r.read(injB, hcCount), wantInj, 1e-5)

	// 6. qwen4_inject_residual
	subOut := q4Rand(rng, H, 2)
	r.launch(adQwen4, "qwen4_inject_residual", adCfg((hcDim+255)/256, 1, 1, 256, 0),
		gc.Arg(hyper), gc.Arg(r.f32(subOut)), gc.Arg(injB), adI(hcCount), adI(H))
	for s := range hcCount {
		for j := range H {
			wantHyper[s*H+j] += subOut[j] * wantInj[s]
		}
	}
	q4Close(t, "inject_residual", r.read(hyper, hcDim), wantHyper, 1e-5)
}

func TestQwen4Kernels_deltaGNorm(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(102))
	const nv, hv = 4, 32
	const eps = float32(1e-6)
	core := q4Rand(rng, nv*hv, 3)
	z := q4Rand(rng, nv*hv, 3)
	normW := q4Rand(rng, hv, 1.5)

	for _, useSig := range []int{0, 1} {
		out := r.zeros(nv * hv)
		r.launch(adQwen4, "qwen4_delta_gnorm", adCfg(nv, 1, 1, 128, 0),
			gc.Arg(r.f32(core)), gc.Arg(r.f32(z)), gc.Arg(r.f32(normW)), gc.Arg(out),
			adI(nv), adI(hv), gc.ArgValue(eps), adI(useSig))
		want := make([]float32, nv*hv)
		for h := range nv {
			var ss float64
			for i := range hv {
				c := float64(core[h*hv+i])
				ss += c * c
			}
			inv := 1.0 / math.Sqrt(ss/float64(hv)+float64(eps))
			for i := range hv {
				g := float64(core[h*hv+i]) * inv * float64(normW[i])
				zv := float64(z[h*hv+i])
				act := q4SiLU(zv)
				if useSig != 0 {
					act = q4Sigmoid(zv)
				}
				want[h*hv+i] = float32(g * act)
			}
		}
		name := "delta_gnorm_silu"
		if useSig != 0 {
			name = "delta_gnorm_sigmoid"
		}
		q4Close(t, name, r.read(out, nv*hv), want, 1e-5)
	}
}

func TestQwen4Kernels_qsaIndexer(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(103))
	const idxNH, idxHD, half, cr, nGroups = 4, 32, 8, 4, 5
	const eps = float32(1e-6)
	invSqrtIdx := float32(1.0 / math.Sqrt(float64(idxHD)))

	cosQ := make([]float32, half)
	sinQ := make([]float32, half)
	for d := range half {
		ang := 7.0 * math.Pow(10000.0, -float64(2*d)/float64(2*half))
		cosQ[d] = float32(math.Cos(ang))
		sinQ[d] = float32(math.Sin(ang))
	}

	// qwen4_qsa_iq_norm_rope
	iq := q4Rand(rng, idxNH*idxHD, 2)
	qNormW := q4Rand(rng, idxHD, 0.5)
	iqB := r.f32(iq)
	r.launch(adQwen4, "qwen4_qsa_iq_norm_rope", adCfg(idxNH, 1, 1, 128, 0),
		gc.Arg(iqB), gc.Arg(r.f32(qNormW)), gc.Arg(r.f32(cosQ)), gc.Arg(r.f32(sinQ)),
		adI(idxNH), adI(idxHD), adI(half), gc.ArgValue(eps))
	wantIQ := make([]float32, idxNH*idxHD)
	for h := range idxNH {
		normed := q4RMSAddOne(iq[h*idxHD:(h+1)*idxHD], qNormW, float64(eps))
		q4RoPEPartial(normed, cosQ, sinQ, half)
		copy(wantIQ[h*idxHD:], normed)
	}
	q4Close(t, "qsa_iq_norm_rope", r.read(iqB, idxNH*idxHD), wantIQ, 1e-5)

	// qwen4_qsa_ik_compress over nGroups*cr tokens
	kNormW := q4Rand(rng, idxHD, 0.5)
	idxTail := r.zeros(cr * idxHD)
	idxComp := r.zeros(nGroups * idxHD)
	kNormB := r.f32(kNormW)
	wantComp := make([]float32, nGroups*idxHD)
	for g := range nGroups {
		cosB := make([]float32, half)
		sinB := make([]float32, half)
		for d := range half {
			ang := float64(g*cr) * math.Pow(10000.0, -float64(2*d)/float64(2*half))
			cosB[d] = float32(math.Cos(ang))
			sinB[d] = float32(math.Sin(ang))
		}
		cosBB, sinBB := r.f32(cosB), r.f32(sinB)
		mean := make([]float32, idxHD)
		for tIdx := range cr {
			ikRaw := q4Rand(rng, idxHD, 2)
			for j := range idxHD {
				mean[j] += ikRaw[j] / float32(cr)
			}
			doComp := 0
			if tIdx == cr-1 {
				doComp = 1
			}
			r.launch(adQwen4, "qwen4_qsa_ik_compress", adCfg(1, 1, 1, 128, 0),
				gc.Arg(r.f32(ikRaw)), gc.Arg(idxTail), gc.Arg(idxComp), gc.Arg(kNormB),
				gc.Arg(cosBB), gc.Arg(sinBB), adI(idxHD), adI(half), adI(cr),
				adI(tIdx), adI(doComp), adI(g), gc.ArgValue(eps))
		}
		normed := q4RMSAddOne(mean, kNormW, float64(eps))
		q4RoPEPartial(normed, cosB, sinB, half)
		copy(wantComp[g*idxHD:], normed)
	}
	q4Close(t, "qsa_ik_compress", r.read(idxComp, nGroups*idxHD), wantComp, 1e-5)

	// qwen4_qsa_score_groups
	scoresB := r.zeros(nGroups)
	r.launch(adQwen4, "qwen4_qsa_score_groups", adCfg((nGroups+255)/256, 1, 1, 256, 0),
		gc.Arg(iqB), gc.Arg(idxComp), gc.Arg(scoresB),
		adI(nGroups), adI(idxNH), adI(idxHD), gc.ArgValue(invSqrtIdx))
	wantScores := make([]float32, nGroups)
	for g := range nGroups {
		var sum float64
		for h := range idxNH {
			var dot float64
			for j := range idxHD {
				dot += float64(wantIQ[h*idxHD+j]) * float64(wantComp[g*idxHD+j])
			}
			if dot > 0 {
				sum += dot
			}
		}
		wantScores[g] = float32(sum * float64(invSqrtIdx))
	}
	q4Close(t, "qsa_score_groups", r.read(scoresB, nGroups), wantScores, 1e-5)
}

func q4AttendRef(q, keys, vals, gate []float32, selPos []int32, nH, nKV, hd int, scale float32) []float32 {
	out := make([]float32, nH*hd)
	kvDim := nKV * hd
	gqa := nH / nKV
	nSel := len(selPos)
	for h := range nH {
		kvh := h / gqa
		scores := make([]float64, nSel)
		maxS := -math.MaxFloat64
		for s, p := range selPos {
			var dot float64
			for d := range hd {
				dot += float64(q[h*hd+d]) * float64(keys[int(p)*kvDim+kvh*hd+d])
			}
			sc := dot * float64(scale)
			scores[s] = sc
			if sc > maxS {
				maxS = sc
			}
		}
		var sumW float64
		for s := range nSel {
			scores[s] = math.Exp(scores[s] - maxS)
			sumW += scores[s]
		}
		for d := range hd {
			var acc float64
			for s, p := range selPos {
				acc += scores[s] * float64(vals[int(p)*kvDim+kvh*hd+d])
			}
			out[h*hd+d] = float32((acc / sumW) * q4Sigmoid(float64(gate[h*hd+d])))
		}
	}
	return out
}

func TestQwen4Kernels_qsaAttend(t *testing.T) {
	for _, tc := range []struct {
		name string
		mod  adMod
		half bool
		tol  float64
	}{
		{"f32", adQwen4, false, 1e-4},
		{"kv16", adQwen4KV16, true, 2e-3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, _ := newAdRig(t)
			defer r.release()
			rng := rand.New(rand.NewSource(104))
			const nH, nKV, hd, half, nKeys = 4, 2, 160, 16, 140
			kvDim := nKV * hd
			scale := float32(1.0 / math.Sqrt(float64(hd)))

			blocks := (nKeys + 63) / 64
			table := make([]int32, blocks)
			for i := range table {
				table[i] = int32(blocks - i) // scrambled non-null block ids
			}
			tb := q4I32(r, table)

			var kcArg, vcArg gc.KernelArg
			if tc.half {
				kb := mustAlloc[uint16](t, r.cx, (blocks+1)*64*kvDim)
				vb := mustAlloc[uint16](t, r.cx, (blocks+1)*64*kvDim)
				defer kb.Close()
				defer vb.Close()
				kcArg, vcArg = gc.Arg(kb), gc.Arg(vb)
			} else {
				kcArg = gc.Arg(r.zeros((blocks + 1) * 64 * kvDim))
				vcArg = gc.Arg(r.zeros((blocks + 1) * 64 * kvDim))
			}

			rotKeys := make([]float32, nKeys*kvDim)
			rawVals := make([]float32, nKeys*kvDim)
			var lastQ []float32
			for p := range nKeys {
				q := q4Rand(rng, nH*hd, 1)
				k := q4Rand(rng, kvDim, 1)
				v := q4Rand(rng, kvDim, 1)
				cosP := make([]float32, half)
				sinP := make([]float32, half)
				for d := range half {
					ang := float64(p) * math.Pow(10000.0, -float64(2*d)/float64(2*half))
					cosP[d] = float32(math.Cos(ang))
					sinP[d] = float32(math.Sin(ang))
				}
				qb, kb := r.f32(q), r.f32(k)
				r.launch(tc.mod, "qwen4_qsa_rope_kv_store", adCfg(nH+nKV, 1, 1, 256, 0),
					gc.Arg(qb), gc.Arg(kb), gc.Arg(r.f32(v)), kcArg, vcArg, gc.Arg(tb),
					gc.Arg(r.f32(cosP)), gc.Arg(r.f32(sinP)),
					adI(nH), adI(nKV), adI(hd), adI(half), adI(p))
				for h := range nH {
					q4RoPEPartial(q[h*hd:(h+1)*hd], cosP, sinP, half)
				}
				for h := range nKV {
					q4RoPEPartial(k[h*hd:(h+1)*hd], cosP, sinP, half)
				}
				if tc.half {
					kh, vh := make([]uint16, kvDim), make([]uint16, kvDim)
					wpack.F32SliceToF16RNE(kh, k)
					wpack.F32SliceToF16RNE(vh, v)
					for i := range kvDim {
						k[i] = linalg.F16ToF32(kh[i])
						v[i] = linalg.F16ToF32(vh[i])
					}
				}
				copy(rotKeys[p*kvDim:], k)
				copy(rawVals[p*kvDim:], v)
				if p == nKeys-1 {
					lastQ = r.read(qb, nH*hd)
					q4Close(t, "rope_q", lastQ, q, 1e-5)
				}
			}

			gate := q4Rand(rng, nH*hd, 2)
			gateB := r.f32(gate)
			qB := r.f32(lastQ)

			// Dense path (selPos == NULL, nSel = nKeys > 128 -> multi-tile online softmax)
			denseOut := r.zeros(nH * hd)
			r.launch(tc.mod, "qwen4_qsa_attend_sparse", adCfg(nH, 1, 1, 128, 0),
				gc.Arg(qB), kcArg, vcArg, gc.Arg(tb), gc.ArgValue(uint64(0)), gc.Arg(gateB), gc.Arg(denseOut),
				adI(nH), adI(nKV), adI(hd), adI(nKeys), gc.ArgValue(scale))
			allPos := make([]int32, nKeys)
			for i := range nKeys {
				allPos[i] = int32(i)
			}
			wantDense := q4AttendRef(lastQ, rotKeys, rawVals, gate, allPos, nH, nKV, hd, scale)
			q4Close(t, "attend_dense", r.read(denseOut, nH*hd), wantDense, tc.tol)

			// Sparse path (non-contiguous selected positions across block boundaries)
			sel := []int32{0, 1, 2, 3, 60, 61, 62, 63, 64, 65, 127, 128, 137, 138, 139}
			selOut := r.zeros(nH * hd)
			r.launch(tc.mod, "qwen4_qsa_attend_sparse", adCfg(nH, 1, 1, 128, 0),
				gc.Arg(qB), kcArg, vcArg, gc.Arg(tb), gc.Arg(q4I32(r, sel)), gc.Arg(gateB), gc.Arg(selOut),
				adI(nH), adI(nKV), adI(hd), adI(len(sel)), gc.ArgValue(scale))
			wantSparse := q4AttendRef(lastQ, rotKeys, rawVals, gate, sel, nH, nKV, hd, scale)
			q4Close(t, "attend_sparse", r.read(selOut, nH*hd), wantSparse, tc.tol)
		})
	}
}

func TestQwen4Kernels_ple(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(105))
	const hcCount, H, kSize, dil = 4, 64, 4, 3
	const hcDim = hcCount * H
	const histLen = (kSize - 1) * dil
	invSqrtH := float32(1.0 / math.Sqrt(float64(H)))

	// qwen4_ple_gate: craft stream 0 positive, stream 1 negative, stream 2 exact zero, stream 3 tiny (<1e-6)
	pleKey := q4Rand(rng, hcDim, 1)
	pleQuery := q4Rand(rng, hcDim, 1)
	for j := range H {
		pleKey[0*H+j] = 1.0
		pleQuery[0*H+j] = 0.5
		pleKey[1*H+j] = -1.0
		pleQuery[1*H+j] = 0.5
		pleKey[2*H+j] = 0.0
		pleQuery[2*H+j] = 1.0
		pleKey[3*H+j] = 1e-5
		pleQuery[3*H+j] = 1e-5
	}
	pleVal := q4Rand(rng, H, 2)
	pleGatedB := r.zeros(hcDim)
	r.launch(adQwen4, "qwen4_ple_gate", adCfg(hcCount, 1, 1, 256, 0),
		gc.Arg(r.f32(pleKey)), gc.Arg(r.f32(pleQuery)), gc.Arg(r.f32(pleVal)), gc.Arg(pleGatedB),
		adI(hcCount), adI(H), gc.ArgValue(invSqrtH))
	wantGated := make([]float32, hcDim)
	for st := range hcCount {
		var dot float64
		for j := range H {
			dot += float64(pleKey[st*H+j]) * float64(pleQuery[st*H+j])
		}
		g := dot * float64(invSqrtH)
		var signedSqrt float64
		if g != 0 {
			absG := math.Abs(g)
			if absG < 1e-6 {
				absG = 1e-6
			}
			signedSqrt = math.Sqrt(absG)
			if g < 0 {
				signedSqrt = -signedSqrt
			}
		}
		sg := q4Sigmoid(signedSqrt)
		for j := range H {
			wantGated[st*H+j] = float32(sg * float64(pleVal[j]))
		}
	}
	q4Close(t, "ple_gate", r.read(pleGatedB, hcDim), wantGated, 1e-5)

	// qwen4_ple_dilated_conv_add over 12 sequential positions (past histLen=9)
	convW := q4Rand(rng, hcDim*kSize, 0.5)
	convWB := r.f32(convW)
	convBufB := r.zeros(histLen * hcDim)
	cpuConvBuf := make([]float32, histLen*hcDim)
	for step := range 12 {
		hyper := q4Rand(rng, hcDim, 1)
		gated := q4Rand(rng, hcDim, 1)
		gnorm := q4Rand(rng, hcDim, 1)
		hyperB := r.f32(hyper)
		r.launch(adQwen4, "qwen4_ple_dilated_conv_add", adCfg((hcDim+255)/256, 1, 1, 256, 0),
			gc.Arg(hyperB), gc.Arg(r.f32(gated)), gc.Arg(r.f32(gnorm)), gc.Arg(convWB), gc.Arg(convBufB),
			adI(hcDim), adI(kSize), adI(dil), adI(histLen), adI(step))
		want := append([]float32(nil), hyper...)
		for c := range hcDim {
			wOff := c * kSize
			acc := float64(convW[wOff+kSize-1]) * float64(gnorm[c])
			for k := range kSize - 1 {
				lag := (kSize - 1 - k) * dil
				if step >= lag {
					ringIdx := (step - lag) % histLen
					acc += float64(convW[wOff+k]) * float64(cpuConvBuf[ringIdx*hcDim+c])
				}
			}
			want[c] += gated[c] + float32(q4SiLU(acc))
			cpuConvBuf[(step%histLen)*hcDim+c] = gnorm[c]
		}
		q4Close(t, "ple_dilated_conv_add", r.read(hyperB, hcDim), want, 1e-5)
	}
}

func packInt8Words(q []int8) []int32 {
	out := make([]int32, len(q)/4)
	for i := range out {
		u := uint32(uint8(q[4*i])) | uint32(uint8(q[4*i+1]))<<8 | uint32(uint8(q[4*i+2]))<<16 | uint32(uint8(q[4*i+3]))<<24
		out[i] = int32(u)
	}
	return out
}

func quantizeRowInt8(src []float32, rows, cols int) ([]int8, []float32) {
	q := make([]int8, rows*cols)
	sc := make([]float32, rows)
	for r := range rows {
		var mx float32
		for c := range cols {
			if v := float32(math.Abs(float64(src[r*cols+c]))); v > mx {
				mx = v
			}
		}
		s := mx / 127.0
		if s == 0 {
			s = 1
		}
		sc[r] = s
		for c := range cols {
			v := int(math.Round(float64(src[r*cols+c] / s)))
			v = max(-127, min(127, v))
			q[r*cols+c] = int8(v)
		}
	}
	return q, sc
}

func TestQwen4Kernels_w8a8MoE(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(106))
	const nE, rowsPerE, K = 4, 32, 64
	rawW := q4Rand(rng, nE*rowsPerE*K, 1)
	rawA := q4Rand(rng, K, 1)
	qw, wSc := quantizeRowInt8(rawW, nE*rowsPerE, K)
	qa, aSc := quantizeRowInt8(rawA, 1, K)

	wB := q4I32(r, packInt8Words(qw))
	aB := q4I32(r, packInt8Words(qa))
	wScB := r.f32(wSc)
	aScB := r.f32(aSc)
	idx := []uint32{2, 0}
	wgt := []float32{0.6, 0.4}
	idxB := q4U32(r, idx)
	wgtB := r.f32(wgt)

	// qwen4_w8a8_moe
	dst := r.zeros(rowsPerE)
	r.launch(adQwen4, "qwen4_w8a8_moe", adCfg((rowsPerE+7)/8, 1, 1, 256, 0),
		gc.Arg(wB), gc.Arg(aB), gc.Arg(wScB), gc.Arg(aScB), gc.Arg(idxB),
		adI(0), adI(rowsPerE), adI(rowsPerE), adI(K/4), gc.Arg(dst))
	want := make([]float32, rowsPerE)
	for row := range rowsPerE {
		wrow := int(idx[0])*rowsPerE + row
		var acc int32
		for k := range K {
			acc += int32(qw[wrow*K+k]) * int32(qa[k])
		}
		want[row] = float32(acc) * wSc[wrow] * aSc[0]
	}
	q4Close(t, "w8a8_moe", r.read(dst, rowsPerE), want, 1e-5)

	// qwen4_w8a8_moe_wacc over both slots accumulating into initDst
	initDst := q4Rand(rng, rowsPerE, 1)
	accDst := r.f32(initDst)
	wantAcc := append([]float32(nil), initDst...)
	for slot := range len(idx) {
		r.launch(adQwen4, "qwen4_w8a8_moe_wacc", adCfg((rowsPerE+7)/8, 1, 1, 256, 0),
			gc.Arg(wB), gc.Arg(aB), gc.Arg(wScB), gc.Arg(aScB), gc.Arg(idxB), gc.Arg(wgtB),
			adI(slot), adI(rowsPerE), adI(rowsPerE), adI(K/4), gc.Arg(accDst))
		for row := range rowsPerE {
			wrow := int(idx[slot])*rowsPerE + row
			var acc int32
			for k := range K {
				acc += int32(qw[wrow*K+k]) * int32(qa[k])
			}
			wantAcc[row] += wgt[slot] * float32(acc) * wSc[wrow] * aSc[0]
		}
	}
	q4Close(t, "w8a8_moe_wacc", r.read(accDst, rowsPerE), wantAcc, 1e-5)
}
