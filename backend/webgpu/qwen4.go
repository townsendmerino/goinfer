//go:build gpu

//lint:file-ignore SA1019 Release is Close's deprecated alias, called here as before; it is deprecated for new code only.

package webgpu

import (
	"fmt"
	"math"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
)

var _ resident.Forward = (*qwen4Resident)(nil)

// qwen4Resident implements resident.Forward for Qwen4-MoE on WebGPU.
type qwen4Resident struct {
	c      *Context
	runner *kernels.Qwen4Runner
	ctxCap int
	hidden int
	head   *archparts.Qwen4HeadWeights
	q4     *archparts.Qwen4Params

	pleTokens []int
	pleBuf    []float32
	keep      []func()
}

func (qr *qwen4Resident) ContextCap() int { return qr.ctxCap }

func (qr *qwen4Resident) ResidentCaps() resident.Caps {
	return resident.Caps{ContextCap: qr.ctxCap}
}

func (qr *qwen4Resident) PrefillPath() (bool, string) {
	return false, "sequential — Qwen4-MoE runs per-token decode kernels on webgpu"
}

func (qr *qwen4Resident) VerifyPath() (bool, string) {
	return false, "sequential — Qwen4-MoE runs per-token decode kernels on webgpu"
}

func (qr *qwen4Resident) Forward(embedding []float32, pos int) ([]float32, error) {
	if pos < 0 || pos >= qr.ctxCap {
		return nil, fmt.Errorf("gpu(qwen4): KV position %d exceeds resident context cap %d", pos, qr.ctxCap)
	}
	if pos == 0 {
		qr.Reset()
	}
	if len(qr.q4.PLELayerIDs) > 0 {
		if len(embedding) < qr.hidden+1 {
			return nil, fmt.Errorf("gpu(qwen4): embedding len %d missing PLE token-ID trailer (want %d)", len(embedding), qr.hidden+1)
		}
		tokID := int(math.Float32bits(embedding[qr.hidden]))
		if pos < len(qr.pleTokens) {
			qr.pleTokens = qr.pleTokens[:pos]
		}
		qr.pleTokens = append(qr.pleTokens, tokID)
		if err := qwen4.GatherPLEForTokens(qr.pleTokens, qr.head, qr.q4, qr.pleBuf); err != nil {
			return nil, fmt.Errorf("gpu(qwen4): PLE gather at pos %d: %w", pos, err)
		}
	}
	return qr.runner.Run(embedding[:qr.hidden], pos, qr.pleBuf)
}

func (qr *qwen4Resident) ForwardN(embeddings [][]float32, startPos int) ([][]float32, error) {
	if len(embeddings) == 0 {
		return nil, nil
	}
	out := make([][]float32, len(embeddings))
	for i, emb := range embeddings {
		l, err := qr.Forward(emb, startPos+i)
		if err != nil {
			return nil, err
		}
		out[i] = l
	}
	return out, nil
}

func (qr *qwen4Resident) UploadKV(layer, base int, keys, vals []float32) error {
	return fmt.Errorf("gpu(qwen4): UploadKV is not supported for recurrent Qwen4-MoE")
}

func (qr *qwen4Resident) TruncateTo(pos int) {
	if pos == 0 {
		qr.Reset()
		return
	}
	if pos < len(qr.pleTokens) {
		qr.pleTokens = qr.pleTokens[:pos]
	}
}

func (qr *qwen4Resident) Reset() {
	qr.pleTokens = qr.pleTokens[:0]
	qr.runner.Reset()
}

func (qr *qwen4Resident) Close() error {
	if qr.runner != nil {
		qr.runner.Close()
		qr.runner = nil
	}
	for _, f := range qr.keep {
		f()
	}
	qr.keep = nil
	return nil
}

type qwen4Builder struct {
	bs   *webgpuBuild
	keep []func()
}

func (b *qwen4Builder) cleanup() {
	for _, f := range b.keep {
		f()
	}
	b.keep = nil
}

func (b *qwen4Builder) upMat(wm *linalg.WeightMat) (kernels.DecodeWeight, error) {
	dw, err := uploadProj(b.bs.c, wm)
	if err != nil {
		return nil, err
	}
	if cl, ok := dw.(interface{ Close() error }); ok {
		b.keep = append(b.keep, func() { _ = cl.Close() })
	}
	return dw, nil
}

func (b *qwen4Builder) upF32(v []float32) (*wgpu.Buffer, error) {
	return b.bs.up32(v) // tracked in bs.rd.keep; transferred on success or released on error
}

func (b *qwen4Builder) upZero(isKV bool, n int) (*wgpu.Buffer, error) {
	buf, rel, err := b.bs.c.NewQwen4ZeroBuf(isKV, n)
	if err != nil {
		return nil, err
	}
	b.keep = append(b.keep, rel)
	return buf, nil
}

func (b *qwen4Builder) upHC(hc *archparts.Qwen4GatedResidualWeights, withInject bool) (kernels.Qwen4GatedRes, error) {
	var out kernels.Qwen4GatedRes
	var err error
	if out.HCNorm, err = b.upF32(hc.HCNorm); err != nil {
		return out, err
	}
	if out.MixDown, err = b.upMat(&hc.InputMixDown); err != nil {
		return out, err
	}
	if out.MixUp, err = b.upMat(&hc.InputMixUp); err != nil {
		return out, err
	}
	if withInject {
		if out.BlockInject, err = b.upMat(&hc.BlockInject); err != nil {
			return out, err
		}
	}
	return out, nil
}

func (b *qwen4Builder) uploadPLE(src *archparts.Qwen4PLEWeights, histLen, hcDim int) (*kernels.Qwen4PLE, error) {
	ple := &kernels.Qwen4PLE{}
	var err error
	if ple.KeyProj, err = b.upMat(&src.KeyProj); err != nil {
		return nil, err
	}
	if ple.ValProj, err = b.upMat(&src.ValueProj); err != nil {
		return nil, err
	}
	if ple.NormKey, err = b.upF32(src.NormKey); err != nil {
		return nil, err
	}
	if ple.NormQuery, err = b.upF32(src.NormQuery); err != nil {
		return nil, err
	}
	if ple.NormConv, err = b.upF32(src.NormConv); err != nil {
		return nil, err
	}
	if ple.ConvW, err = b.upF32(src.Conv1D); err != nil {
		return nil, err
	}
	if ple.ConvBuf, err = b.upZero(false, max(histLen*hcDim, 4)); err != nil {
		return nil, err
	}
	return ple, nil
}

func (b *qwen4Builder) uploadGDN(kl *kernels.Qwen4Layer, lw *decoder.LayerWeights, g35 *archparts.Qwen35Params, hd, convDim int, zeroConvB *wgpu.Buffer) error {
	d := lw.Delta
	var err error
	if kl.DnQKV, err = b.upMat(&d.InProjQKV); err != nil {
		return err
	}
	if kl.DnZ, err = b.upMat(&d.InProjZ); err != nil {
		return err
	}
	if kl.DnOut, err = b.upMat(&d.OutProj); err != nil {
		return err
	}
	bWM := linalg.WrapF32(d.InProjB, g35.NumValueHeads, hd)
	aWM := linalg.WrapF32(d.InProjA, g35.NumValueHeads, hd)
	if kl.DnB, err = b.upMat(&bWM); err != nil {
		return err
	}
	if kl.DnA, err = b.upMat(&aWM); err != nil {
		return err
	}
	if kl.DnConvW, err = b.upF32(d.ConvW); err != nil {
		return err
	}
	kl.DnConvB = zeroConvB
	if kl.DnDtBias, err = b.upF32(d.DtBias); err != nil {
		return err
	}
	if kl.DnNegExpA, err = b.upF32(d.NegExpA); err != nil {
		return err
	}
	if kl.DnNormW, err = b.upF32(d.NormW); err != nil {
		return err
	}
	if kl.DnWin, err = b.upZero(false, max((g35.ConvKernel-1)*convDim, 4)); err != nil {
		return err
	}
	kl.DnState, err = b.upZero(false, g35.NumValueHeads*g35.KeyHeadDim*g35.ValueHeadDim)
	return err
}

func (b *qwen4Builder) uploadQSA(kl *kernels.Qwen4Layer, lw *decoder.LayerWeights, idx *archparts.Qwen4QSAIndexerWeights, q4 *archparts.Qwen4Params, ctxCap, kvDim, maxGroups int) error {
	qa := lw.QAttn
	var err error
	if kl.QProj, err = b.upMat(&qa.QProj); err != nil {
		return err
	}
	if kl.KProj, err = b.upMat(&qa.KProj); err != nil {
		return err
	}
	if kl.VProj, err = b.upMat(&qa.VProj); err != nil {
		return err
	}
	if kl.OProj, err = b.upMat(&qa.OProj); err != nil {
		return err
	}
	if kl.QNorm, err = b.upF32(qa.QNorm); err != nil {
		return err
	}
	if kl.KNorm, err = b.upF32(qa.KNorm); err != nil {
		return err
	}
	if kl.IdxQK, err = b.upMat(&idx.IndexQKProj); err != nil {
		return err
	}
	if kl.IdxQNorm, err = b.upF32(idx.QLayerNorm); err != nil {
		return err
	}
	if kl.IdxKNorm, err = b.upF32(idx.KLayerNorm); err != nil {
		return err
	}
	if kl.KCache, err = b.upZero(true, ctxCap*kvDim); err != nil {
		return err
	}
	if kl.VCache, err = b.upZero(true, ctxCap*kvDim); err != nil {
		return err
	}
	if kl.IdxTail, err = b.upZero(false, q4.IndexerCompressRatio*q4.IndexerHeadDim); err != nil {
		return err
	}
	kl.IdxCompKeys, err = b.upZero(true, maxGroups*q4.IndexerHeadDim)
	return err
}

func (b *qwen4Builder) uploadMoE(kl *kernels.Qwen4Layer, lw *decoder.LayerWeights, numExperts, sharedInter int) error {
	var err error
	if kl.Router, err = b.upMat(&lw.Router); err != nil {
		return err
	}
	if kl.ExpGate, err = b.bs.buildStacked(numExperts, func(e int) *linalg.WeightMat { return &lw.Experts[e].Gate }, 1); err != nil {
		return err
	}
	b.keep = append(b.keep, func() { _ = kl.ExpGate.Close() })
	if kl.ExpUp, err = b.bs.buildStacked(numExperts, func(e int) *linalg.WeightMat { return &lw.Experts[e].Up }, 1); err != nil {
		return err
	}
	b.keep = append(b.keep, func() { _ = kl.ExpUp.Close() })
	if kl.ExpDown, err = b.bs.buildStacked(numExperts, func(e int) *linalg.WeightMat { return &lw.Experts[e].Down }, 1); err != nil {
		return err
	}
	b.keep = append(b.keep, func() { _ = kl.ExpDown.Close() })
	if sharedInter > 0 {
		kl.HasShared = true
		if kl.ShGate, err = b.upMat(&lw.SharedExpert.Gate); err != nil {
			return err
		}
		if kl.ShUp, err = b.upMat(&lw.SharedExpert.Up); err != nil {
			return err
		}
		if kl.ShDown, err = b.upMat(&lw.SharedExpert.Down); err != nil {
			return err
		}
		if kl.ShGateW, err = b.upMat(&lw.SharedGate); err != nil {
			return err
		}
	}
	return nil
}

func buildQwen4Resident(bs *webgpuBuild) (*qwen4Resident, error) {
	w := bs.w
	a := w.Arch
	q4 := a.Qwen4
	head := a.Qwen4Head
	if q4 == nil || head == nil || a.Qwen35 == nil || a.MoE == nil {
		return nil, fmt.Errorf("gpu(qwen4): incomplete Qwen4-MoE architecture/weights")
	}
	if q4.HCCount <= 0 || q4.HCCount > 32 {
		return nil, fmt.Errorf("gpu(qwen4): hc_count %d out of range [1..32]", q4.HCCount)
	}
	if a.HeadDim > 512 || q4.IndexerHeadDim > 256 {
		return nil, fmt.Errorf("gpu(qwen4): headDim=%d or indexerHeadDim=%d exceeds kernel cap", a.HeadDim, q4.IndexerHeadDim)
	}

	b := &qwen4Builder{bs: bs}
	g35 := a.Qwen35
	hd := a.HiddenDim
	hcDim := q4.HCCount * hd
	convDim := 2*g35.NumKeyHeads*g35.KeyHeadDim + g35.NumValueHeads*g35.ValueHeadDim
	kvDim := a.NumKVHeads * a.HeadDim
	ctxCap := bs.rd.ctxCap
	maxGroups := max(ctxCap/max(q4.IndexerCompressRatio, 1)+1, 1)

	var invFreq []float64
	for l := range a.NumLayers {
		if !a.IsLinearLayer(l) {
			invFreq = a.RoPEInvFreq(l)
			break
		}
	}

	qm := kernels.Qwen4Model{
		Hidden:            hd,
		Vocab:             a.VocabSize,
		NumLayers:         a.NumLayers,
		NumHeads:          a.NumHeads,
		NumKVHeads:        a.NumKVHeads,
		HD:                a.HeadDim,
		HalfDim:           len(invFreq),
		HCCount:           q4.HCCount,
		HCLowrank:         q4.HCLowrank,
		NormEps:           float32(a.NormEps),
		AttnScale:         float32(a.AttnScale),
		InvFreq:           invFreq,
		ConvKernel:        g35.ConvKernel,
		NK:                g35.NumKeyHeads,
		NV:                g35.NumValueHeads,
		HK:                g35.KeyHeadDim,
		HV:                g35.ValueHeadDim,
		OutputGateSigmoid: q4.OutputGateSigmoid,
		IdxNH:             q4.IndexerNHeads,
		IdxHD:             q4.IndexerHeadDim,
		IdxBudget:         q4.IndexerBudget,
		IdxCR:             q4.IndexerCompressRatio,
		PLEEmbedDim:       q4.PLEEmbedDim,
		PLEConvKernel:     q4.PLEConvKernelSize,
		PLEHistLen:        (q4.PLEConvKernelSize - 1) * q4.NgramSize,
		NgramSize:         q4.NgramSize,
		NumExperts:        a.MoE.NumExperts,
		TopK:              a.MoE.TopK,
		MoeInter:          a.MoE.IntermediateDim,
		SharedInter:       a.MoE.SharedIntermediateDim,
		NormTopK:          a.MoE.NormTopKProb,
		Layers:            make([]kernels.Qwen4Layer, a.NumLayers),
	}

	var err error
	if qm.FinalMixer, err = b.upHC(&head.FinalMixer, false); err != nil {
		b.cleanup()
		return nil, err
	}
	lmHead := &w.LMHead
	if lmHead.Rows() == 0 {
		lmHead = &w.Embed
	}
	if qm.LMHead, err = b.upMat(lmHead); err != nil {
		b.cleanup()
		return nil, err
	}
	zeroConvB, err := b.upF32(make([]float32, convDim))
	if err != nil {
		b.cleanup()
		return nil, err
	}

	for l := range a.NumLayers {
		lw := &w.Layers[l]
		ql := head.Layers[l]
		kl := &qm.Layers[l]
		kl.IsLinear = a.IsLinearLayer(l)
		kl.PLESlot = q4.PLEIndexOf(l)
		if kl.AttnHC, err = b.upHC(&ql.AttnHC, true); err != nil {
			b.cleanup()
			return nil, err
		}
		if kl.MLPHC, err = b.upHC(&ql.MLPHC, true); err != nil {
			b.cleanup()
			return nil, err
		}
		if ql.PLE != nil {
			if kl.PLE, err = b.uploadPLE(ql.PLE, qm.PLEHistLen, hcDim); err != nil {
				b.cleanup()
				return nil, err
			}
		}
		if kl.IsLinear {
			err = b.uploadGDN(kl, lw, g35, hd, convDim, zeroConvB)
		} else {
			err = b.uploadQSA(kl, lw, ql.Indexer, q4, ctxCap, kvDim, maxGroups)
		}
		if err != nil {
			b.cleanup()
			return nil, err
		}
		if err = b.uploadMoE(kl, lw, a.MoE.NumExperts, a.MoE.SharedIntermediateDim); err != nil {
			b.cleanup()
			return nil, err
		}
	}

	runner, err := kernels.NewQwen4Runner(bs.c, qm, ctxCap)
	if err != nil {
		b.cleanup()
		return nil, err
	}
	b.keep = append(b.keep, bs.rd.keep...)
	bs.rd.keep = nil
	return &qwen4Resident{
		c:      bs.c,
		runner: runner,
		ctxCap: ctxCap,
		hidden: hd,
		head:   head,
		q4:     q4,
		pleBuf: make([]float32, len(q4.PLELayerIDs)*q4.PLEEmbedDim),
		keep:   b.keep,
	}, nil
}
