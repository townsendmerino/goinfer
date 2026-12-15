package giwcodec

import (
	"fmt"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

func (w *Writer) writeI64Slice(xs []int64) {
	w.U32(uint32(len(xs)))
	for _, v := range xs {
		u := uint64(v)
		w.U32(uint32(u))
		w.U32(uint32(u >> 32))
	}
}

func (r *Reader) readI64Slice() []int64 {
	n := int(r.U32())
	if r.Err != nil || n == 0 {
		return nil
	}
	out := make([]int64, n)
	for i := range n {
		lo := uint64(r.U32())
		hi := uint64(r.U32())
		out[i] = int64(lo | (hi << 32))
	}
	return out
}

func (w *Writer) writeQwen4HC(hc *archparts.Qwen4GatedResidualWeights, withInject bool) {
	w.F32(hc.HCNorm)
	w.WeightMat(&hc.InputMixDown)
	w.WeightMat(&hc.InputMixUp)
	if withInject {
		w.WeightMat(&hc.BlockInject)
	}
}

func (r *Reader) readQwen4HC(hc *archparts.Qwen4GatedResidualWeights, withInject bool) {
	hc.HCNorm = r.F32()
	hc.InputMixDown = r.WeightMat()
	hc.InputMixUp = r.WeightMat()
	if withInject {
		hc.BlockInject = r.WeightMat()
	}
}

func (w *Writer) writeQwen4Head(qh *archparts.Qwen4HeadWeights) {
	if qh == nil {
		w.U32(0)
		return
	}
	w.U32(1)
	w.writeQwen4HC(&qh.FinalMixer, false)
	w.U32(uint32(len(qh.Layers)))
	for _, ql := range qh.Layers {
		if ql == nil {
			w.U32(0)
			continue
		}
		w.U32(1)
		w.writeQwen4HC(&ql.AttnHC, true)
		w.writeQwen4HC(&ql.MLPHC, true)
		if ql.Indexer != nil {
			w.U32(1)
			w.WeightMat(&ql.Indexer.IndexQKProj)
			w.F32(ql.Indexer.QLayerNorm)
			w.F32(ql.Indexer.KLayerNorm)
		} else {
			w.U32(0)
		}
		if ql.PLE != nil {
			w.U32(1)
			w.WeightMat(&ql.PLE.KeyProj)
			w.WeightMat(&ql.PLE.ValueProj)
			w.F32(ql.PLE.NormKey)
			w.F32(ql.PLE.NormQuery)
			w.F32(ql.PLE.NormConv)
			w.F32(ql.PLE.Conv1D)
			w.writeI64Slice(ql.PLE.LayerMultipliers)
			w.writeI64Slice(ql.PLE.HeadVocabSizes)
			w.writeI64Slice(ql.PLE.HeadOffsets)
			w.U32(uint32(ql.PLE.HeadDim))
			w.U32(uint32(ql.PLE.NgramRows))
			w.F32(ql.PLE.NgramTable)
		} else {
			w.U32(0)
		}
	}
}

func (r *Reader) readQwen4Head() *archparts.Qwen4HeadWeights {
	if r.U32() == 0 || r.Err != nil {
		return nil
	}
	qh := &archparts.Qwen4HeadWeights{}
	r.readQwen4HC(&qh.FinalMixer, false)
	n := int(r.U32())
	if r.Err != nil || n < 0 || n > MaxSerializedLayers {
		return nil
	}
	qh.Layers = make([]*archparts.Qwen4LayerWeights, n)
	for i := range n {
		if r.U32() == 0 {
			continue
		}
		ql := &archparts.Qwen4LayerWeights{}
		r.readQwen4HC(&ql.AttnHC, true)
		r.readQwen4HC(&ql.MLPHC, true)
		if r.U32() != 0 {
			idx := &archparts.Qwen4QSAIndexerWeights{
				IndexQKProj: r.WeightMat(),
				QLayerNorm:  r.F32(),
				KLayerNorm:  r.F32(),
			}
			ql.Indexer = idx
		}
		if r.U32() != 0 {
			ple := &archparts.Qwen4PLEWeights{
				KeyProj:          r.WeightMat(),
				ValueProj:        r.WeightMat(),
				NormKey:          r.F32(),
				NormQuery:        r.F32(),
				NormConv:         r.F32(),
				Conv1D:           r.F32(),
				LayerMultipliers: r.readI64Slice(),
				HeadVocabSizes:   r.readI64Slice(),
				HeadOffsets:      r.readI64Slice(),
				HeadDim:          int(r.U32()),
				NgramRows:        int(r.U32()),
				NgramTable:       r.F32(),
			}
			ql.PLE = ple
		}
		qh.Layers[i] = ql
	}
	return qh
}

func validateQwen4Head(arch *darch.Architecture) *SerializeError {
	if arch.Qwen4Head == nil {
		return &SerializeError{"Qwen4Head: absent"}
	}
	q4 := arch.Qwen4
	hcDim := q4.HCCount * arch.HiddenDim
	checkHC := func(prefix string, hc *archparts.Qwen4GatedResidualWeights, withInject bool) *SerializeError {
		if e := shapeReq(prefix+".HCNorm", len(hc.HCNorm), hcDim); e != nil {
			return e
		}
		if e := shapeMat(prefix+".InputMixDown", &hc.InputMixDown, q4.HCLowrank, hcDim, true); e != nil {
			return e
		}
		if e := shapeMat(prefix+".InputMixUp", &hc.InputMixUp, hcDim, q4.HCLowrank, true); e != nil {
			return e
		}
		if withInject {
			if e := shapeMat(prefix+".BlockInject", &hc.BlockInject, q4.HCCount, hcDim, true); e != nil {
				return e
			}
		}
		return nil
	}
	if e := checkHC("Qwen4Head.FinalMixer", &arch.Qwen4Head.FinalMixer, false); e != nil {
		return e
	}
	if len(arch.Qwen4Head.Layers) != arch.NumLayers {
		return &SerializeError{fmt.Sprintf("Qwen4Head.Layers: len %d, arch expects %d", len(arch.Qwen4Head.Layers), arch.NumLayers)}
	}
	for i, ql := range arch.Qwen4Head.Layers {
		if ql == nil {
			return &SerializeError{fmt.Sprintf("Qwen4Head.Layers[%d]: absent", i)}
		}
		if e := checkHC(fmt.Sprintf("Qwen4Head.Layers[%d].AttnHC", i), &ql.AttnHC, true); e != nil {
			return e
		}
		if e := checkHC(fmt.Sprintf("Qwen4Head.Layers[%d].MLPHC", i), &ql.MLPHC, true); e != nil {
			return e
		}
		if !arch.IsLinearLayer(i) {
			if ql.Indexer == nil {
				return &SerializeError{fmt.Sprintf("Qwen4Head.Layers[%d].Indexer: absent", i)}
			}
			qkRows := (q4.IndexerNHeads + q4.IndexerKVHeads) * q4.IndexerHeadDim
			if e := shapeMat(fmt.Sprintf("Qwen4Head.Layers[%d].Indexer.IndexQKProj", i), &ql.Indexer.IndexQKProj, qkRows, arch.HiddenDim, true); e != nil {
				return e
			}
			if e := shapeReq(fmt.Sprintf("Qwen4Head.Layers[%d].Indexer.QLayerNorm", i), len(ql.Indexer.QLayerNorm), q4.IndexerHeadDim); e != nil {
				return e
			}
			if e := shapeReq(fmt.Sprintf("Qwen4Head.Layers[%d].Indexer.KLayerNorm", i), len(ql.Indexer.KLayerNorm), q4.IndexerHeadDim); e != nil {
				return e
			}
		}
		if q4.PLEIndexOf(i) >= 0 {
			if ql.PLE == nil {
				return &SerializeError{fmt.Sprintf("Qwen4Head.Layers[%d].PLE: absent", i)}
			}
			if len(ql.PLE.DiskShards) > 0 && len(ql.PLE.NgramTable) == 0 {
				return &SerializeError{fmt.Sprintf("Qwen4Head.Layers[%d].PLE: disk-paged n-gram table cannot be serialized into a .giw bundle", i)}
			}
			if e := shapeMat(fmt.Sprintf("Qwen4Head.Layers[%d].PLE.KeyProj", i), &ql.PLE.KeyProj, hcDim, q4.PLEEmbedDim, true); e != nil {
				return e
			}
			if e := shapeMat(fmt.Sprintf("Qwen4Head.Layers[%d].PLE.ValueProj", i), &ql.PLE.ValueProj, arch.HiddenDim, q4.PLEEmbedDim, true); e != nil {
				return e
			}
			if e := shapeReq(fmt.Sprintf("Qwen4Head.Layers[%d].PLE.NormKey", i), len(ql.PLE.NormKey), hcDim); e != nil {
				return e
			}
			if e := shapeReq(fmt.Sprintf("Qwen4Head.Layers[%d].PLE.NormQuery", i), len(ql.PLE.NormQuery), hcDim); e != nil {
				return e
			}
			if e := shapeReq(fmt.Sprintf("Qwen4Head.Layers[%d].PLE.NormConv", i), len(ql.PLE.NormConv), hcDim); e != nil {
				return e
			}
		}
	}
	return nil
}
