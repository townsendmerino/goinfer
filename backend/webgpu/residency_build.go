//go:build gpu

//lint:file-ignore SA1019 Release is Close's deprecated alias, called here as before; it is deprecated for new code only.

package webgpu

import (
	"fmt"
	"slices"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// webgpuBuild is the state of one webgpuBackend.BuildResident: the model, the device context and the resident decoder being
// assembled. Its methods are the build's phases and upload helpers; each registers what it allocates with keep, so a failed
// build releases everything through rd.release.
type webgpuBuild struct {
	m  residentModel
	c  *Context
	rd *residentDecoder
	w  *darch.Weights

	// The geometry newBuild reads from the model: hidden width, query and KV heads, head dim, FFN width, half the rotary dim, the
	// norm epsilon, the delivered KV precision, the resident context cap and the KV row width kvDim = nKV*hd.
	hidden, nH, nKV, hd, inter, half int
	eps                              float32
	kvF16, kvI8                      bool
	ctxCap, kvDim                    int

	// What uploadModelLevel records for the per-layer phase: the Granite and Nemotron-H hybrids (rmul is Granite's ResidMul),
	// the MoE shared-expert shape, MLA's geometry, the Gated-DeltaNet flags, and the norm placements.
	granOK, nemoOK                bool
	rmul                          float32
	nemoZeroInvFreq, dnZeroConvB  *wgpu.Buffer
	moeOK, shUngated              bool
	shInter                       int
	mlaOK                         bool
	qLoRA, kvLoRA, qkNope, qkRope int
	vHead                         int
	mlaAttnScale                  float64
	dnetOK, dnAttnGate            bool
	sconvOK                       bool
	sandwichOK, postOnlyOK        bool
	qkNormWhole                   bool

	// ropeInvCache holds the invFreq tables uploaded so far; a layer whose table is equal reuses the buffer.
	ropeInvCache []ropeEntry
}

type ropeEntry struct {
	invf []float32
	buf  *wgpu.Buffer
}

// newBuild reads m's geometry and resolves the KV precision and the resident context cap, which an unpinned build lets give way to
// the requested KV slots. It allocates no device memory. avail0 is the host memory read before the build's first upload.
func (b *webgpuBackend) newBuild(m residentModel, avail0 int64) *webgpuBuild {
	c := b.ctx
	w := m.Weights()
	dims := m.BackendView().Dims() // arch-backed (Cfg may be zero for GGUF/.giw)
	hidden, nH, nKV, hd, inter, vocab := dims.Hidden, dims.Heads, dims.KVHeads, dims.HeadDim, dims.Inter, dims.Vocab
	half := len(m.BackendView().Layer(0).RopeInvFreq())
	if half == 0 {
		half = m.BackendView().RotaryDim() / 2
	}
	eps := m.NormEps()
	kvDelivered := m.KVDeliveredFor("webgpu") // the resolver's answer, not the raw request (decoder.ResolveKV)
	kvF16, kvI8 := kvDelivered == "f16", kvDelivered == "i8"

	ctxCap := webgpuCtxBeforeSlots(m, kvF16, kvI8)
	// An unpinned context gives way to the requested KV slots (darwin; slotsBeforeContext in gpu/kv_slots.go).
	ctxCap = slotsBeforeContext(m, ctxCap, kvF16, kvI8, avail0)
	kvDim := nKV * hd

	rd := &residentDecoder{c: c, nKV: nKV, hd: hd, ctxCap: ctxCap, finalSoftcap: m.BackendView().FinalLogitSoftcap(), hidden: hidden, inter: inter, nH: nH, vocab: vocab}
	return &webgpuBuild{
		m: m, c: c, rd: rd, w: w,
		hidden: hidden, nH: nH, nKV: nKV, hd: hd, inter: inter, half: half, eps: eps,
		kvF16: kvF16, kvI8: kvI8, ctxCap: ctxCap, kvDim: kvDim,
	}
}

// keep registers a release for rd.Close to run.
func (bs *webgpuBuild) keep(f func()) { bs.rd.keep = append(bs.rd.keep, f) }

// keepAll keeps every non-nil buffer in bufs for release with the resident. A KV site calls it on both halves of a pair before
// it checks either allocation's error, so a failure on one side still releases the other with the rest of a failed build. A
// constructor that fails returns nil, having released what it made.
func (bs *webgpuBuild) keepAll(bufs ...*DeviceBuffer) {
	for _, b := range bufs {
		if b != nil {
			bs.keep(func() { _ = b.Close() })
		}
	}
}

// up32 uploads v as a dense f32 buffer.
func (bs *webgpuBuild) up32(v []float32) (*wgpu.Buffer, error) {
	d, err := bs.c.UploadF32On(mem.LineDense, v)
	if err != nil {
		return nil, err
	}
	bs.keep(d.Release)
	return (*kernels.DeviceBufferBuf(d)), nil
}

// proj uploads one projection at its native precision (uploadProj).
func (bs *webgpuBuild) proj(pw *linalg.WeightMat) (kernels.DecodeWeight, error) {
	dw, err := uploadProj(bs.c, pw)
	if err != nil {
		return nil, err
	}
	switch t := dw.(type) {
	case *ResidentW4A8:
		bs.keep(t.Release)
	case *ResidentW8A8:
		bs.keep(t.Release)
	}
	return dw, nil
}

// projF32 quantizes a raw f32 [N,K] weight to int8 row-wise and uploads it (the MLA
// projections are stored f32 in the decoder; the resident GEMVs are W8A8).
func (bs *webgpuBuild) projF32(w []float32, N, K int) (kernels.DecodeWeight, error) {
	q8, scales := linalg.QuantizeRowsInt8(w, N, K)
	rm, err := bs.c.UploadW8A8(q8, scales, N, K)
	if err != nil {
		return nil, err
	}
	bs.keep(rm.Release)
	return rm, nil
}

// projInt8 uploads an already-int8 weight matrix (per-row scales) as projF32 uploads its quantized f32.
func (bs *webgpuBuild) projInt8(w *linalg.WeightMat, N, K int) (kernels.DecodeWeight, error) {
	q8, scales, _, ok := w.Int8()
	if !ok || w.Rows() != N || w.Cols() != K {
		return nil, fmt.Errorf("gpu: an int8 projection of %d×%d (int8 %v), want %d×%d", w.Rows(), w.Cols(), ok, N, K)
	}
	rm, err := bs.c.UploadW8A8(q8, scales, N, K)
	if err != nil {
		return nil, err
	}
	bs.keep(rm.Release)
	return rm, nil
}

// Granite multiplier folding: ResidMul scales every residual-add weight (o-proj / mamba out-proj / MoE expert-down /
// shared-down); 1/LogitScale folds into the lm_head; EmbMul applies to the embedding in decoder.embedResident. mult==1 ⇒
// the plain proj path, byte-identical for non-granite models.
func scaleCopy(s []float32, m float32) []float32 {
	out := make([]float32, len(s))
	for i, v := range s {
		out[i] = v * m
	}
	return out
}

// projMul is proj with mult folded into the row scales; mult == 1 is proj itself.
func (bs *webgpuBuild) projMul(pw *linalg.WeightMat, mult float32) (kernels.DecodeWeight, error) {
	if mult == 1 {
		return bs.proj(pw)
	}
	N, K := pw.Rows(), pw.Cols()
	var q8 []int8
	var scales []float32
	switch pw.Kind() {
	case "int4": // the group scales carry the factor; K a whole number of groups uploads the decoder's bytes as uploadProj does
		q4, q4s, group, _ := decoder.Int4F32(pw)
		if group != kernels.W4a8GroupSize || K%kernels.W4a8GroupSize != 0 {
			return nil, fmt.Errorf("gpu: mult-fold of an int4 head needs whole %d-wide groups (group %d, K %d)", kernels.W4a8GroupSize, group, K)
		}
		rm, err := bs.c.UploadW4A8Packed(q4, scaleCopy(q4s, mult), N, K)
		if err != nil {
			return nil, err
		}
		bs.keep(rm.Release)
		return rm, nil
	case "int8":
		q8, scales, _, _ = pw.Int8()
	case "f32":
		f32, ok := pw.F32()
		if !ok {
			return nil, fmt.Errorf("gpu: granite mult-fold f32 has no data")
		}
		q8, scales = linalg.QuantizeRowsInt8(f32, N, K)
	default:
		return nil, fmt.Errorf("gpu: granite mult-fold unsupported kind %q", pw.Kind())
	}
	rm, err := bs.c.UploadW8A8(q8, scaleCopy(scales, mult), N, K)
	if err != nil {
		return nil, err
	}
	bs.keep(rm.Release)
	return rm, nil
}

// projF32Mul is projF32 with mult folded into the row scales.
func (bs *webgpuBuild) projF32Mul(w []float32, N, K int, mult float32) (kernels.DecodeWeight, error) {
	q8, scales := linalg.QuantizeRowsInt8(w, N, K)
	if mult != 1 {
		scales = scaleCopy(scales, mult)
	}
	rm, err := bs.c.UploadW8A8(q8, scales, N, K)
	if err != nil {
		return nil, err
	}
	bs.keep(rm.Release)
	return rm, nil
}

// stateBuf allocates a build-once, zeroed, in-place-updatable Mamba state buffer
// (Storage|CopyDst so Reset can re-zero it per generation).
func (bs *webgpuBuild) stateBuf(n int) (*wgpu.Buffer, error) {
	b2, err := kernels.CreateBufferOn(bs.c, mem.LineState, &wgpu.BufferDescriptor{Label: "mamba-state", Size: uint64(n * 4), Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst})
	if err != nil {
		return nil, err
	}
	(*kernels.ContextQueue(bs.c)).TryWriteBuffer(b2, 0, wgpu.ToBytes(make([]float32, n)))
	bs.keep(kernels.BufferReleaser(b2))
	return b2, nil
}

// buildStacked packs one projection (gate/up/down) across all nE experts into a resident stacked buffer (int8 or int4; a
// mixed set is an error) that the indexed expert GEMV reads. mult folds Granite's ResidMul into the scales.
func (bs *webgpuBuild) buildStacked(nE int, get func(e int) *linalg.WeightMat, mult float32) (*ResidentStackedW8A8, error) {
	w0 := get(0)
	N, K := w0.Rows(), w0.Cols()
	switch w0.Kind() {
	case "int8":
		q8 := make([][]int8, nE)
		sc := make([][]float32, nE)
		for e := range nE {
			w := get(e)
			if w.Kind() != "int8" {
				return nil, fmt.Errorf("gpu: MoE residency expert %d kind %q (mixed; want int8)", e, w.Kind())
			}
			q, s, _, _ := w.Int8()
			if mult != 1 { // Granite ResidMul fold into the expert-down residual add
				s = scaleCopy(s, mult)
			}
			q8[e], sc[e] = q, s
		}
		return bs.c.UploadStackedExperts(q8, sc, nE, N, K)
	case "int4":
		// int4 stacked experts (W4A8) fit VRAM where int8 would spill. Fast path (K%32==0): the decoder's 2-nibble/byte int4 is
		// byte-identical to the GPU packed layout, so its bytes go straight to the Packed upload, with no per-element unpack and
		// re-pack.
		if K%kernels.W4a8GroupSize == 0 {
			q4s := make([][]byte, nE)
			scs := make([][]float32, nE)
			for e := range nE {
				w := get(e)
				if w.Kind() != "int4" {
					return nil, fmt.Errorf("gpu: MoE residency expert %d kind %q (mixed; want int4)", e, w.Kind())
				}
				q4, q4sc, group, _ := decoder.Int4F32(w)
				if group != kernels.W4a8GroupSize {
					return nil, fmt.Errorf("gpu: MoE residency int4 group %d != %d", group, kernels.W4a8GroupSize)
				}
				s := q4sc
				if mult != 1 { // Granite ResidMul fold (no-op for Mellum)
					s = scaleCopy(s, mult)
				}
				q4s[e], scs[e] = q4, s
			}
			return bs.c.UploadStackedExpertsInt4Packed(q4s, scs, nE, N, K)
		}
		// Fallback (K not a multiple of 32): unpack 2-nibble/byte → one nibble per element.
		nib := make([][]uint8, nE)
		sc := make([][]float32, nE)
		for e := range nE {
			w := get(e)
			if w.Kind() != "int4" {
				return nil, fmt.Errorf("gpu: MoE residency expert %d kind %q (mixed; want int4)", e, w.Kind())
			}
			q4, q4s, group, _ := decoder.Int4F32(w)
			if group != kernels.W4a8GroupSize {
				return nil, fmt.Errorf("gpu: MoE residency int4 group %d != %d", group, kernels.W4a8GroupSize)
			}
			un := make([]uint8, N*K)
			for r := range N {
				row := q4[r*((K+1)/2):]
				d := un[r*K : r*K+K]
				for k := range K {
					b := row[k>>1]
					if k&1 == 0 {
						d[k] = b & 0x0F
					} else {
						d[k] = b >> 4
					}
				}
			}
			s := q4s
			if mult != 1 { // Granite ResidMul fold (no-op for Mellum)
				s = scaleCopy(s, mult)
			}
			nib[e], sc[e] = un, s
		}
		return bs.c.UploadStackedExpertsInt4(nib, sc, nE, N, K)
	default:
		return nil, fmt.Errorf("gpu: MoE residency expert kind %q (int8/int4 only)", w0.Kind())
	}
}

// ropeInvBuf returns the invFreq table buffer layer binds, nil when the layer has none. Most models share one table (the cache is
// keyed on table equality); a family with local/global RoPE has two. Layer 0 resolves a NoPE or NoPositionEncoding layer (SmolLM3,
// Olmo Hybrid) to the rotaryDim/2 zero table rather than an empty slice.
func (bs *webgpuBuild) ropeInvBuf(layer int) (*wgpu.Buffer, error) {
	invf := bs.m.BackendView().Layer(layer).RopeInvFreq()
	if len(invf) == 0 {
		return nil, nil
	}
	if nonzero := bs.m.BackendView().RopeInvFreq(); noPEOffForTest && len(nonzero) > 0 && !slices.ContainsFunc(invf, func(v float32) bool { return v != 0 }) {
		invf = nonzero
	}
	for _, ent := range bs.ropeInvCache {
		if slices.Equal(ent.invf, invf) {
			return ent.buf, nil
		}
	}
	b, err := bs.up32(invf)
	if err != nil {
		return nil, err
	}
	bs.ropeInvCache = append(bs.ropeInvCache, ropeEntry{invf: invf, buf: b})
	return b, nil
}

// uploadModelLevel is the build's model-level phase: the final norm and LM head, the family parameters (Granite and Nemotron-H
// Mamba, MoE, MLA, Gated-DeltaNet) and the checks that refuse an unsupported norm and MoE combination. It records on bs what the
// per-layer phase reads and returns the first error; the caller releases the partly built decoder.
func (bs *webgpuBuild) uploadModelLevel() error {
	m, w, rd := bs.m, bs.w, bs.rd
	hidden, hd := bs.hidden, bs.hd
	invFreq := m.BackendView().Layer(0).RopeInvFreq()
	finalNorm, err := bs.up32(w.FinalNorm)
	if err != nil {
		return err
	}
	if len(w.FinalNormBias) > 0 {
		if rd.rm.FinalNormBias, err = bs.up32(w.FinalNormBias); err != nil {
			return err
		}
	}
	// Granite-4.0-H, the Mamba/attention hybrid: rmul folds ResidMul into every residual-add weight; lmMult folds
	// 1/LogitScale into the head. mambaP carries the model-level SSM geometry (per-layer mixer kind from m.GraniteMambaLayer).
	gNH, gHd, gDS, gNG, gK, _, gResidMul, gLogitScale, _, granOK := graniteParams(m.BackendView().Spec())
	rmul := float32(1)
	lmMult := float32(1)
	if granOK {
		rmul = gResidMul
		if gLogitScale != 0 {
			lmMult = 1 / gLogitScale
		}
		if gNH > 0 && gNG > 0 {
			gIn := gNH * gHd
			rd.rm.Mamba = &kernels.MambaRunParams{
				NHeads: gNH, Hp: gHd, Dn: gDS, NGroups: gNG, DConv: gK,
				DInner: gIn, ConvDim: gIn + 2*gNG*gDS, ProjDim: 2*gIn + 2*gNG*gDS + gNH,
				GSize: gNG * gDS, Repeat: gNH / gNG, NormGroups: 1,
			}
		}
	}
	// Every other family's logit scale (dense Granite's, which divides; Cohere's, which multiplies) is the same fold:
	// LogitScale is the factor applied.
	if inv, ok := m.BackendView().LogitScale(); ok && !granOK {
		lmMult = inv
	}
	// Nemotron-H (dense squared-ReLU hybrid): the same Mamba-2 geometry but the gated RMSNorm
	// is PER GROUP (normGroups = NGroups), and there are NO multipliers (rmul/lmMult stay 1).
	nNH, nHd, nDS, nNG, nK, nNormG, _, nemoOK := nemotronParams(m.BackendView().Spec())
	var nemoZeroInvFreq *wgpu.Buffer // NoPE: a zeroed invFreq makes the rope kernel an identity
	if nemoOK {
		nIn := nNH * nHd
		rd.rm.Mamba = &kernels.MambaRunParams{
			NHeads: nNH, Hp: nHd, Dn: nDS, NGroups: nNG, DConv: nK,
			DInner: nIn, ConvDim: nIn + 2*nNG*nDS, ProjDim: 2*nIn + 2*nNG*nDS + nNH,
			GSize: nNG * nDS, Repeat: nNH / nNG, NormGroups: nNormG,
		}
		var ze error
		if nemoZeroInvFreq, ze = bs.up32(make([]float32, hd/2)); ze != nil {
			return ze
		}
	}
	// LM head: tied (LMHead empty → the Embed matrix is the head) or separate.
	headW := &w.LMHead
	if w.LMHead.Rows() == 0 {
		headW = &w.Embed
	}
	lmHead, err := bs.projMul(headW, lmMult)
	if err != nil {
		return err
	}
	// ropeHalf = len(invFreq) = rotaryDim/2 drives the rope dispatch (partial RoPE rotates only the first rotaryDim dims of
	// each head).
	rd.rm.FinalNorm, rd.rm.LmHead, rd.rm.RopeHalf, rd.rm.SlidingWindow = finalNorm, lmHead, len(invFreq), m.BackendView().SlidingWindow()

	// MoE: models route to stacked experts on-device. moeOK gates the per-layer FFN build below; the params are model-level.
	nExp, topK, moeInter, shInter, sig, normTopK, shUngated, rScale, nGroup, topkGroup, moeOK := moeParams(m.BackendView().Spec())
	if moeOK {
		rd.rm.Moe = &kernels.MoeRunParams{
			NE: nExp, K: topK, Inter: moeInter, Sigmoid: sig, Norm: normTopK, Scale: float32(rScale),
			SharedInter: shInter, SharedUngated: shUngated, NGroup: nGroup, TopkGroup: topkGroup,
		}
		// gpt-oss's clamped-SwiGLU constants, uniform across every gpt-oss layer.
		if alpha, limit, isGptOss := m.BackendView().GptOssAct(); isGptOss {
			rd.rm.Moe.Gptoss = true
			rd.rm.Moe.GptossAlpha, rd.rm.Moe.GptossLimit = alpha, limit
		}
	}
	// MLA: latent attention replaces the q/k/v/o block. mlaOK gates the per-layer MLA build below; the geometry is
	// model-level. attnScale overrides the GQA 1/√HeadDim with the resolved qk_head_dim score scale.
	qLoRA, kvLoRA, qkNope, qkRope, vHead, interleave, mlaAttnScale, mlaRopeScale, mlaOK := mlaParams(m.BackendView().Spec())
	if mlaOK {
		rd.rm.Mla = &kernels.MlaRunParams{
			QLoRARank: qLoRA, KvLoRARank: kvLoRA, QkNope: qkNope, QkRope: qkRope,
			VHead: vHead, Interleave: interleave, RopeScale: float32(mlaRopeScale),
		}
	}
	// Gated-DeltaNet hybrid. Two things make this family its own branch rather than a flag on the generic one: most layers are
	// the recurrent delta rule instead of attention, and its FULL-attention layers carry a per-head output gate fused into a
	// double-width q_proj (when dnAttnGate is true; Olmo Hybrid's full-attention layer uses the plain scheme).
	dnConvK, dnHK, dnHV, dnNK, dnNV, dnAttnGate, dnetOK := qwen35Params(m.BackendView().Spec())
	var dnZeroConvB *wgpu.Buffer // DeltaNet's causal conv is bias-free; mambaConv binds a bias
	if dnetOK {
		dnBetaScale, dnONormEps, dnErr := deltaNetOpParams(m)
		if dnErr != nil {
			return dnErr
		}
		keyDim, valueDim := dnNK*dnHK, dnNV*dnHV
		rd.rm.Dnet = &kernels.DnetRunParams{
			ConvK: dnConvK, Hk: dnHK, Hv: dnHV, Nk: dnNK, Nv: dnNV, Rep: dnNV / dnNK,
			KeyDim: keyDim, ValueDim: valueDim, ConvDim: 2*keyDim + valueDim,
			StateElems: dnNV * dnHV * dnHK, Eps: dnONormEps, BetaScale: dnBetaScale,
		}
		var ze error
		if dnZeroConvB, ze = bs.up32(make([]float32, rd.rm.Dnet.ConvDim)); ze != nil {
			return ze
		}
	}
	// LFM2/LFM3 gated short-convolution hybrid: per-layer rolling conv window (IsShortConv layers)
	// alongside full-attention layers.
	sconvOK := false
	if lfm2 := w.Arch.LFM2; lfm2 != nil {
		if lfm2.ConvDim <= 0 || lfm2.ConvLCache <= 0 {
			return fmt.Errorf("gpu: short-conv invalid geometry dim=%d K=%d", lfm2.ConvDim, lfm2.ConvLCache)
		}
		rd.rm.ShortConv = &kernels.ShortConvRunParams{ConvDim: lfm2.ConvDim, ConvK: lfm2.ConvLCache}
		sconvOK = true
	}
	// Gemma's NormSandwich4 (FeatSandwichNorm) and Olmo 3 / Olmo Hybrid's NormPostOnly (FeatPostOnlyNorm): norms on each
	// sublayer OUTPUT, applied before the residual add.
	sandwichOK := m.BackendView().SandwichNorm()
	postOnlyOK := m.BackendView().PostOnlyNorm()
	qkNormWhole := m.BackendView().QKNormWhole() && !qkNormWholeOffForTest
	rd.rm.QKNormWhole, rd.rm.QKNormPostRoPE, rd.rm.PostOnlyNorm, rd.rm.PostNormEps = qkNormWhole, w.Arch.QKNormPostRoPE, postOnlyOK, float32(w.Arch.PostNormEps)
	g4MoE := m.BackendView().HasGemma4MoE() // some layers' feed-forward is Gemma 4's parallel dense and MoE block, which carries its own norms
	if sandwichOK {
		for i := range w.Layers {
			lw := &w.Layers[i]
			_, moeLayer := m.BackendView().Layer(i).Gemma4MoEBundle()
			if len(lw.PostAttnNorm) != hidden || (!moeLayer && len(lw.PostMLPNorm) != hidden) {
				return fmt.Errorf("gpu: layer %d: arch declares sandwich norms but PostAttnNorm/PostMLPNorm are not len==hidden(%d) (got %d/%d)",
					i, hidden, len(lw.PostAttnNorm), len(lw.PostMLPNorm))
			}
		}
	}
	if (sandwichOK || postOnlyOK) && moeOK && !g4MoE {
		// Sandwich / post-only norms + the generic MoE branch is refused: decoderunner.go's MoE FFN branch writes the expert-down output and
		// the shared-expert add straight into r.xd with no postMLPNorm step (the dense FFN branch applies it before the residual
		// add), so admitting the combination would give silently wrong logits. Gemma 4's own MoE block is a different branch with
		// its norms inside (runLayer.g4moe); refuse any other family loudly so the gap cannot ship silently.
		return fmt.Errorf("gpu: sandwich norms (FeatSandwichNorm) + MoE is not supported — " +
			"the MoE FFN dispatch has no postMLPNorm step")
	}
	bs.granOK, bs.rmul = granOK, rmul
	bs.nemoOK, bs.nemoZeroInvFreq = nemoOK, nemoZeroInvFreq
	bs.moeOK, bs.shInter, bs.shUngated = moeOK, shInter, shUngated
	bs.mlaOK, bs.qLoRA, bs.kvLoRA, bs.qkNope, bs.qkRope, bs.vHead, bs.mlaAttnScale = mlaOK, qLoRA, kvLoRA, qkNope, qkRope, vHead, mlaAttnScale
	bs.dnetOK, bs.dnAttnGate, bs.dnZeroConvB = dnetOK, dnAttnGate, dnZeroConvB
	bs.sconvOK = sconvOK
	bs.sandwichOK, bs.postOnlyOK, bs.qkNormWhole = sandwichOK, postOnlyOK, qkNormWhole
	return nil
}

// takesMediaRows reports whether a model's prompts may carry image or audio rows: its rotary positions have m-RoPE sections, or
// it is the decoder of an audio family. Block attention passed its gate on text and missed the one on image prompts, so these
// models keep the per-row kernel. They keep it for text prompts too: a text turn may extend rows that an image turn cached
// (docs/measurements/webgpu-prefill-attention-block-2026-12/README.md, "Image turns").
func takesMediaRows(a *darch.Architecture) bool {
	return len(a.MRopeSection) == 3 || a.Name == "voxtral" || a.Name == "qwen3_asr"
}

// bindRunner sets the resident model's KV precision and activation flags, binds the closures that build a DecodeRunner and a batched
// prefill over rd.rm, and creates the first runner. The caller releases the partly built decoder on its error.
func (bs *webgpuBuild) bindRunner() error {
	m, rd := bs.m, bs.rd
	rd.rm.KvF16 = bs.kvF16                               // the runner picks the f16 attn/store kernels off this
	rd.rm.KvI8 = bs.kvI8                                 // …or the int8 kernels + scale binds
	rd.rm.GatedGELU = m.BackendView().GatedAct() == 0    // FeatGatedGELU — decoder's ActKind 0=GELU-tanh (Gemma)
	rd.rm.GatedGELUErf = m.BackendView().GatedAct() == 3 // FeatGatedGELUErf — decoder's ActKind 3=exact-erf GELU (Spark-X2.5)
	// FeatAttnTemp: folded into the attention score scale per token.
	if beta, _ := m.BackendView().AttnTempParams(); beta != 0 {
		rd.rm.AttnTemp = m.BackendView().AttnTempScale
	}
	rd.rm.ActG32 = m.ActQuantGroup() == 32           // per-32 activation scales (staticResidentDecline admitted the shape)
	rd.rm.Pairwise = m.BackendView().PairwiseRoPE()  // FeatPairwiseRoPE — the pairwise rope twins
	rd.rm.LayerNorm = m.BackendView().LayerNorm()    // FeatLayerNorm — LayerNormQuantWGSL / LayerNormBiasQuantWGSL
	rd.rm.Parallel = m.BackendView().ParallelBlock() // FeatParallelBlock — the MLP reads the attention's input
	rd.rm.NonGatedMLP = m.BackendView().NonGatedMLP() && !bs.nemoOK
	rd.rm.NonGatedGELUTanh = rd.rm.NonGatedMLP && m.BackendView().GatedAct() == 0
	if m.BackendView().LearnedPos() {
		posEmbed := m.BackendView().PosEmbed()
		if posEmbed == nil || posEmbed.Rows() == 0 {
			return fmt.Errorf("gpu: arch declares learned-pos but PosEmbed is empty")
		}
		if rd.ctxCap > posEmbed.Rows() {
			rd.ctxCap = posEmbed.Rows()
		}
		rd.learnedPos = true
		rd.posEmbed = posEmbed
	}
	scale, addOne := m.AttnScale(), m.BackendView().RMSAddOne()
	if bs.mlaOK { // MLA scores over qk_head_dim, not HeadDim — use the resolved score scale
		scale = float32(bs.mlaAttnScale)
	}
	rd.runnerFor = func(rm kernels.RunModel) (*DecodeRunner, error) {
		return kernels.ContextNewDecodeRunner(bs.c, rm, bs.hidden, bs.nH, bs.nKV, bs.hd, bs.inter, 0, bs.eps, scale, addOne)
	}
	rd.newRunner = func() (*DecodeRunner, error) { return rd.runnerFor(rd.rm) }
	rd.mropeAxis = m.BackendView().MRopeAxis
	rowAttn := takesMediaRows(bs.w.Arch)
	_, pp, ok := kernels.RunModelToPrefill(&rd.rm, bs.hd)
	rd.prefillInt4 = ok && pp.Int4()
	rd.prefillLast = func(xs [][]float32, startPos int, mrope [][3]int) ([]float32, error) {
		mw, pp, ok := kernels.RunModelToPrefill(&rd.rm, bs.hd)
		pp.MropeAxis, pp.RowAttn = rd.mropeAxis, rowAttn
		if !ok {
			return nil, fmt.Errorf("gpu: PrefillLast declines — model uses a feature outside the plain dense pass (MoE/MLA/SSM/sliding-window/pairwise RoPE/per-32 activations/attention temperature/LayerNorm/parallel block/…)")
		}
		// q/k/v bias (Qwen2) on an int8 projection is admitted on Vulkan only: the fused-epilogue tiled GEMM
		// (matmulTiledW8A8BiasKernelWGSL, see runModelToPrefill) is bit-exact there but still diverges on Metal past nKeys~15
		// (cosine ~0.998, a real gap, not float noise). Do not widen this gate to another backend without a bit-exactness check
		// on it, or a check against the real ship gate;
		// docs/code-notes/gpu.md#webgpuBackend.BuildResident.biasgate has the measurements. An int4 projection adds its bias in
		// a separate step, as decode does, and is not behind this gate.
		if pp.Int4() && !kernels.W4MultiVerified[bs.c.Backend()] {
			return nil, fmt.Errorf("gpu: PrefillLast declines — the multi-row int4 kernels are not yet verified bit-exact on backend %q", bs.c.Backend())
		}
		if pp.Int8Bias(mw) && bs.c.Backend() != "vulkan" {
			return nil, fmt.Errorf("gpu: PrefillLast declines — q/k/v bias on backend %q is not yet verified bit-exact (Vulkan only for now)", bs.c.Backend())
		}
		positions := make([]int, len(xs))
		for i := range positions {
			positions[i] = startPos + i
		}
		return kernels.ContextPrefillLastRows(bs.c, xs, mw, pp, mrope, bs.hidden, bs.nH, bs.nKV, bs.hd, bs.inter, positions, 0, bs.eps, scale, addOne)
	}
	runner, err := rd.newRunner()
	if err != nil {
		return err
	}
	rd.runner = runner
	return nil
}
