package wbuild

import (
	"errors"
	"fmt"

	"github.com/townsendmerino/aikit/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// loadInkling2 loads an Inkling 2 GGUF: each physical layer once (inkling2Tensors names its tensors), streamed to b.sink
// when set, or expanded across every visit (Architecture.NumLayers) so looped visits share their physical layer's tensors.
func (b *ggufBuild) loadInkling2(p *archparts.Inkling2Params) (*darch.Weights, error) {
	head := &archparts.Inkling2HeadWeights{}
	var err error
	if head.EmbedNorm, err = b.vnorm("token_embd_norm.weight", b.hidden); err != nil {
		return nil, err
	}
	if head.OutputResQuery, err = b.vec("output_res_query.weight", b.hidden); err != nil {
		return nil, err
	}
	b.arch.Inkling2Head = head
	if b.sink != nil {
		if err := b.sink.WriteHeadGlobals(b.w, b.id); err != nil {
			return nil, err
		}
		b.w.Embed, b.w.LMHead, b.w.PosEmbed = linalg.WeightMat{}, linalg.WeightMat{}, linalg.WeightMat{}
		b.w.Layers = b.w.Layers[:p.PhysLayers]
		if err := StreamLayers(b.w, b.arch, b.sink, func(i int) error { return b.inkling2Layer(&b.w.Layers[i], i) }); err != nil {
			return nil, err
		}
		return b.w, nil
	}
	phys := make([]darch.LayerWeights, p.PhysLayers)
	if err := ParallelLayers(p.PhysLayers, b.abort, func(i int) error { return b.inkling2Layer(&phys[i], i) }); err != nil {
		return nil, err
	}
	for v, vis := range p.Visits() {
		b.w.Layers[v] = phys[vis.Phys]
	}
	return b.w, nil
}

// inkling2Layer loads physical layer i into l: its attention and convolution tensors, the f32 router, and the experts.
func (b *ggufBuild) inkling2Layer(l *darch.LayerWeights, i int) error {
	mats, vecs := inkling2Tensors(b.arch, l, i)
	var err error
	for _, t := range mats {
		if *t.Dst, err = b.mat(t.Name, t.Out, t.In); err != nil {
			return err
		}
	}
	for _, t := range vecs {
		_, data, err := b.g.Tensor(t.Name)
		b.release(t.Name)
		if err == nil && len(data) != t.N {
			err = fmt.Errorf("decoder(gguf-inkling2): %q has %d elements, want %d", t.Name, len(data), t.N)
		}
		if err != nil {
			return err
		}
		*t.Dst = data
	}
	moe, hidden, pf := b.arch.MoE, b.hidden, fmt.Sprintf("blk.%d.", i)
	// The router stays f32: top-k selection is discrete, so quantizing it flips which experts win.
	if l.Router, err = b.streamMat(pf+"ffn_gate_inp.weight", moe.NumExperts, hidden, QuantNone, func(r int) int { return r * hidden }); err != nil {
		return err
	}
	gate, up, ge := b.splitGateUpExperts(pf+"ffn_gate_up_exps.weight", moe.IntermediateDim, hidden, moe.NumExperts)
	down, de := b.inkling2Down(pf+"ffn_down_exps.weight", hidden, moe.IntermediateDim, moe.NumExperts)
	if ge != nil || de != nil {
		return fmt.Errorf("decoder(gguf-inkling2): experts of layer %d: %w", i, errors.Join(ge, de))
	}
	l.Experts = make([]archparts.ExpertWeights, moe.NumExperts)
	for e := range l.Experts {
		l.Experts[e] = archparts.ExpertWeights{Gate: gate[e], Up: up[e], Down: down[e]}
	}
	return nil
}

// splitGateUpExperts loads a fused [in, 2*inter, nExpert] expert tensor whose first inter rows of each expert are the gate
// and the next inter the up projection, as one Gate and one Up WeightMat per expert.
func (b *ggufBuild) splitGateUpExperts(name string, inter, in, nExpert int) (gate, up []linalg.WeightMat, err error) {
	defer b.release(name)
	gate, up = make([]linalg.WeightMat, nExpert), make([]linalg.WeightMat, nExpert)
	if n, err := b.openNativeExperts(name, in, 2*inter, nExpert); n != nil || err != nil {
		if err != nil {
			return nil, nil, err
		}
		for e := range nExpert {
			if gate[e], err = n.mat(e, 0, inter); err != nil {
				return nil, nil, err
			}
			if up[e], err = n.mat(e, inter, inter); err != nil {
				return nil, nil, err
			}
		}
		return gate, up, nil
	}
	dims, into, err := scaledRowDequantizer(b.scales, name)
	if err != nil {
		return nil, nil, err
	}
	if len(dims) != 3 || dims[0] != in || dims[1] != 2*inter || dims[2] != nExpert {
		return nil, nil, fmt.Errorf("decoder(gguf): %q dims %v, want [in=%d, out=%d, experts=%d]", name, dims, in, 2*inter, nExpert)
	}
	mode := MatmulQuant(b.quant, name)
	one := func(e int) error {
		for half, dst := range []*linalg.WeightMat{&gate[e], &up[e]} {
			base := (e*2 + half) * inter
			m, err := b.h.StreamQuantizedLayer(inter, in, mode, b.needCanonical, b.skipRow4, func(r int, row []float32) error {
				return ggufRowFiltered(&b.h, name, into, (base+r)*in, row)
			})
			if err != nil {
				return err
			}
			*dst = m
		}
		return nil
	}
	return gate, up, ForExperts(nExpert, b.sink, one)
}

// inkling2Down loads the stacked down-projection experts: as native experts (openNativeExperts) when the build takes them and
// the file stores them so, else through stackedExperts.
func (b *ggufBuild) inkling2Down(name string, out, in, nExpert int) ([]linalg.WeightMat, error) {
	n, err := b.openNativeExperts(name, in, out, nExpert)
	if n == nil || err != nil {
		if err != nil {
			b.release(name)
			return nil, err
		}
		return b.stackedExperts(name, out, in, nExpert)
	}
	defer b.release(name)
	res := make([]linalg.WeightMat, nExpert)
	for e := range res {
		if res[e], err = n.mat(e, 0, out); err != nil {
			return nil, err
		}
	}
	return res, nil
}

// paddedVocabRows reports whether a table of stored rows is an Inkling 2 embedding or head padded past the vocabulary of out
// rows: the loader then reads its first out rows.
func paddedVocabRows(arch *darch.Architecture, stored, out int) bool {
	return arch.Inkling2 != nil && stored == arch.Inkling2.PaddedVocab && out < stored
}
