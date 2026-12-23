package blockdraft

import (
	"fmt"
	"math"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// DFlashConfig describes a resolved DFlash v1 or DFlash 2 checkpoint config.json.
type DFlashConfig struct {
	Architectures     []string
	HiddenSize        int
	NumHiddenLayers   int
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int
	IntermediateSize  int
	RMSNormEps        float64
	RopeTheta         float64
	BlockSize         int
	MaskTokenID       int
	TargetLayerIDs    []int
	VocabSize         int
	DraftVocabSize    int
	DFlash2           *DFlash2Config // non-nil for DFlash2DraftModel checkpoints
}

// DFlash2Config holds the architectural parameters DFlash 2 adds on top of the
// v1 trunk: grouped dynamic causal convolutions around attention and MLP, a
// low-rank bilinear candidate path selector, optional sliding-window attention,
// and optional embedding/logit scaling.
type DFlash2Config struct {
	ConvKernelSize        int
	ConvGroupSize         int
	SelectorRank          int
	SelectorTopK          int
	SlidingWindow         int
	UseSlidingWindow      bool
	LayerTypes            []string // per-layer "sliding_attention" or "full_attention"; empty means full unless UseSlidingWindow
	IsCausal              bool     // explicit is_causal; when IsCausalExplicit is false, defaults per layer_type
	IsCausalExplicit      bool
	InputEmbeddingScale   float64 // 1 when unspecified
	OutputMultiplier      float64 // 1 when unspecified
	FinalLogitSoftcapping float64 // 0 disables softcapping
	VocabSize             int
}

// LoadDFlashConfig reads and validates dir/config.json in v1, speculators, or
// DFlash 2 form without opening model.safetensors.
func LoadDFlashConfig(dir string) (DFlashConfig, error) {
	c, theta, err := readDFlashConfig(dir, false)
	if err != nil {
		return DFlashConfig{}, err
	}
	out := DFlashConfig{
		Architectures:     slices.Clone(c.Architectures),
		HiddenSize:        c.HiddenSize,
		NumHiddenLayers:   c.NumHiddenLayers,
		NumAttentionHeads: c.NumAttentionHeads,
		NumKeyValueHeads:  c.NumKeyValueHeads,
		HeadDim:           c.HeadDim,
		IntermediateSize:  c.IntermediateSize,
		RMSNormEps:        c.RMSNormEps,
		RopeTheta:         theta,
		BlockSize:         c.BlockSize,
		MaskTokenID:       c.DFlash.MaskTokenID,
		TargetLayerIDs:    slices.Clone(c.DFlash.TargetLayerIDs),
		VocabSize:         c.VocabSize,
		DraftVocabSize:    c.DraftVocabSize,
	}
	if c.isDFlash2() {
		v2 := c.toDFlash2Config()
		out.DFlash2 = &v2
	}
	return out, nil
}

// IsDFlash2 reports whether d was loaded from a DFlash 2 checkpoint.
func (d *DFlash) IsDFlash2() bool { return d.dflash2 != nil }

// DFlash2Config returns the checkpoint's DFlash 2 parameters when IsDFlash2 is true.
func (d *DFlash) DFlash2Config() (DFlash2Config, bool) {
	if d.dflash2 == nil {
		return DFlash2Config{}, false
	}
	cfg := d.dflash2.cfg
	cfg.LayerTypes = slices.Clone(cfg.LayerTypes)
	return cfg, true
}

func (c *dflashConfig) isDFlash2() bool {
	return slices.Contains(c.Architectures, "DFlash2DraftModel") ||
		c.DFlash.ConvKernelSize > 0 ||
		c.DFlash.SelectorRank > 0
}

func (c *dflashConfig) toDFlash2Config() DFlash2Config {
	embScale := c.DFlash.InputEmbeddingScale
	if embScale <= 0 {
		embScale = 1
	}
	outMult := c.DFlash.OutputMultiplier
	if outMult <= 0 {
		outMult = 1
	}
	cfg := DFlash2Config{
		ConvKernelSize:        c.DFlash.ConvKernelSize,
		ConvGroupSize:         c.DFlash.ConvGroupSize,
		SelectorRank:          c.DFlash.SelectorRank,
		SelectorTopK:          c.DFlash.SelectorTopK,
		SlidingWindow:         c.SlidingWindow,
		UseSlidingWindow:      c.UseSlidingWindow,
		LayerTypes:            slices.Clone(c.LayerTypes),
		InputEmbeddingScale:   embScale,
		OutputMultiplier:      outMult,
		FinalLogitSoftcapping: c.DFlash.FinalLogitSoftcapping,
		VocabSize:             c.VocabSize,
	}
	if c.IsCausal != nil {
		cfg.IsCausal = *c.IsCausal
		cfg.IsCausalExplicit = true
	}
	return cfg
}

func (c *dflashConfig) validateDFlash2() error {
	switch {
	case c.DFlash.ConvKernelSize < 1:
		return fmt.Errorf("dflash2: conv_kernel_size must be >= 1, got %d", c.DFlash.ConvKernelSize)
	case c.DFlash.ConvGroupSize < 1:
		return fmt.Errorf("dflash2: conv_group_size must be >= 1, got %d", c.DFlash.ConvGroupSize)
	case c.HiddenSize%c.DFlash.ConvGroupSize != 0:
		return fmt.Errorf("dflash2: conv_group_size=%d must divide hidden_size=%d", c.DFlash.ConvGroupSize, c.HiddenSize)
	case c.DFlash.SelectorRank < 1:
		return fmt.Errorf("dflash2: selector_rank must be >= 1, got %d", c.DFlash.SelectorRank)
	case c.DFlash.SelectorTopK < 1:
		return fmt.Errorf("dflash2: selector_top_k must be >= 1, got %d", c.DFlash.SelectorTopK)
	case c.VocabSize < 1:
		return fmt.Errorf("dflash2: vocab_size must be >= 1 for candidate selector codebooks, got %d", c.VocabSize)
	case c.DFlash.SelectorTopK > c.VocabSize:
		return fmt.Errorf("dflash2: selector_top_k=%d exceeds vocab_size=%d", c.DFlash.SelectorTopK, c.VocabSize)
	case c.SlidingWindow < 0:
		return fmt.Errorf("dflash2: sliding_window must be >= 0, got %d", c.SlidingWindow)
	case len(c.LayerTypes) > 0 && len(c.LayerTypes) != c.NumHiddenLayers:
		return fmt.Errorf("dflash2: layer_types len %d, want num_hidden_layers %d", len(c.LayerTypes), c.NumHiddenLayers)
	}
	return nil
}

// dflash2State holds the weights and config unique to DFlash2DraftModel:
// per-layer grouped dynamic convolutions (attention_conv, mlp_conv) and the
// low-rank bilinear candidate path selector (candidate_selector).
type dflash2State struct {
	cfg      DFlash2Config
	layers   []dflash2LayerConvs
	selector dflash2Selector
}

type dflash2LayerConvs struct {
	attn groupedDynamicConv
	mlp  groupedDynamicConv
}

// groupedDynamicConv implements DFlash 2's two-sided block-local grouped
// dynamic causal convolution. Side 0 runs before the sublayer (attention or
// MLP) and side 1 runs after it; both dynamic deltas are projected once from
// the pre-sublayer normalized hidden state.
type groupedDynamicConv struct {
	kernelSize int
	groupSize  int
	numGroups  int
	hidden     int
	baseKernel []float32        // row-major [2, kernelSize, hidden]
	kernelProj linalg.WeightMat // [2*kernelSize*numGroups, hidden]
}

// dflash2Selector scores adjacent token transitions inside each position's
// top-K unary candidates using low-rank predecessor/successor codebooks gated
// by a projection of the draft hidden state:
//
//	score(a, b) = unary(b) + <predecessor[a] * (hiddenProj * h_t), successor[b]>
type dflash2Selector struct {
	rank         int
	topK         int
	vocab        int
	hiddenProj   linalg.WeightMat // [rank, hidden]
	predCodebook linalg.WeightMat // [vocab, rank]
	succCodebook linalg.WeightMat // [vocab, rank]
}

func loadDFlash2Weights(st *safetensors.SafetensorsFile, c dflashConfig) (*dflash2State, error) {
	cfg := c.toDFlash2Config()
	h := c.HiddenSize
	k := cfg.ConvKernelSize
	g := cfg.ConvGroupSize
	nGroups := h / g
	projRows := 2 * k * nGroups

	loadConv := func(prefix string) (groupedDynamicConv, error) {
		base, err := st.TensorF32(prefix+".base_kernel", 2, k, h)
		if err != nil {
			return groupedDynamicConv{}, fmt.Errorf("dflash2: %w", err)
		}
		proj, err := giwcodec.STIsland(st, prefix+".kernel_projection.weight", projRows, h)
		if err != nil {
			return groupedDynamicConv{}, fmt.Errorf("dflash2: %w", err)
		}
		return groupedDynamicConv{
			kernelSize: k,
			groupSize:  g,
			numGroups:  nGroups,
			hidden:     h,
			baseKernel: base,
			kernelProj: proj,
		}, nil
	}

	loadCodebook := func(name string) (linalg.WeightMat, error) {
		m, err := giwcodec.STIsland(st, name, cfg.VocabSize, cfg.SelectorRank)
		if err == nil {
			return m, nil
		}
		if m2, err2 := giwcodec.STIsland(st, name+".weight", cfg.VocabSize, cfg.SelectorRank); err2 == nil {
			return m2, nil
		}
		return linalg.WeightMat{}, fmt.Errorf("dflash2: %w", err)
	}

	layers := make([]dflash2LayerConvs, c.NumHiddenLayers)
	for i := range layers {
		p := fmt.Sprintf("layers.%d.", i)
		attn, err := loadConv(p + "attention_conv")
		if err != nil {
			return nil, err
		}
		mlp, err := loadConv(p + "mlp_conv")
		if err != nil {
			return nil, err
		}
		layers[i] = dflash2LayerConvs{attn: attn, mlp: mlp}
	}

	hiddenProj, err := giwcodec.STIsland(st, "candidate_selector.hidden_projection.weight", cfg.SelectorRank, h)
	if err != nil {
		return nil, fmt.Errorf("dflash2: %w", err)
	}
	predCB, err := loadCodebook("candidate_selector.predecessor_codebook")
	if err != nil {
		return nil, err
	}
	succCB, err := loadCodebook("candidate_selector.successor_codebook")
	if err != nil {
		return nil, err
	}

	return &dflash2State{
		cfg:    cfg,
		layers: layers,
		selector: dflash2Selector{
			rank:         cfg.SelectorRank,
			topK:         cfg.SelectorTopK,
			vocab:        cfg.VocabSize,
			hiddenProj:   hiddenProj,
			predCodebook: predCB,
			succCodebook: succCB,
		},
	}, nil
}

func (s *dflash2State) layerSlidingWindow(li int) int {
	if s.cfg.SlidingWindow <= 0 {
		return 0
	}
	if len(s.cfg.LayerTypes) > 0 {
		if s.cfg.LayerTypes[li] == "sliding_attention" {
			return s.cfg.SlidingWindow
		}
		return 0
	}
	if s.cfg.UseSlidingWindow {
		return s.cfg.SlidingWindow
	}
	return 0
}

func (s *dflash2State) layerIsCausal(li int) bool {
	if s.cfg.IsCausalExplicit {
		return s.cfg.IsCausal
	}
	return s.layerSlidingWindow(li) > 0
}

// prepare projects the pre- and post-sublayer dynamic filter deltas from x and
// applies the side-0 block-local causal convolution to x.
func (c *groupedDynamicConv) prepare(be cpuengine.Backend, x [][]float32) (preOut [][]float32, postDyn [][]float32) {
	nBlk := len(x)
	sideLen := c.kernelSize * c.numGroups
	preDyn := make([][]float32, nBlk)
	postDyn = make([][]float32, nBlk)
	for t, row := range x {
		proj := make([]float32, 2*sideLen)
		cpuengine.Matmul(be, &c.kernelProj, row, proj, 1)
		preDyn[t] = proj[:sideLen]
		postDyn[t] = proj[sideLen:]
	}
	return c.convolve(x, preDyn, 0), postDyn
}

// finish applies the side-1 block-local causal convolution to sublayer output y
// using the post-sublayer deltas produced by prepare.
func (c *groupedDynamicConv) finish(y [][]float32, postDyn [][]float32) [][]float32 {
	return c.convolve(y, postDyn, 1)
}

// convolve computes the block-local grouped dynamic causal convolution for side
// (0 = pre-sublayer, 1 = post-sublayer). Taps before index 0 are zero-padded so
// convolutions never cross draft-block boundaries.
func (c *groupedDynamicConv) convolve(x [][]float32, dyn [][]float32, side int) [][]float32 {
	nBlk := len(x)
	out := make([][]float32, nBlk)
	baseSide := c.baseKernel[side*c.kernelSize*c.hidden:]
	for t := range nBlk {
		dst := make([]float32, c.hidden)
		maxTap := min(c.kernelSize, t+1)
		for tap := range maxTap {
			src := x[t-tap]
			baseTap := baseSide[tap*c.hidden:]
			dynTap := dyn[t][tap*c.numGroups:]
			for g := range c.numGroups {
				dv := dynTap[g]
				off := g * c.groupSize
				for j := range c.groupSize {
					ch := off + j
					dst[ch] += (baseTap[ch] + dv) * src[ch]
				}
			}
		}
		out[t] = dst
	}
	return out
}

// layerDFlash2 runs one DFlash 2 trunk layer in place over the block rows:
// pre-attn conv -> cross-attention over [ctx || block] (with optional sliding
// window and causality) -> post-attn conv -> residual -> pre-MLP conv -> SwiGLU
// -> post-MLP conv -> residual.
func (d *BlockTrunk) layerDFlash2(be cpuengine.Backend, li int, ctxK, ctxV [][]float32, h [][]float32) {
	l := &d.layers[li]
	v2 := d.dflash2
	convs := &v2.layers[li]
	hid, hd := d.hidden, d.headDim
	qDim, kvDim := d.nHeads*hd, d.nKV*hd
	nBlk, nCtx := len(h), len(ctxK)
	nKeys := nCtx + nBlk

	xb := make([][]float32, nBlk)
	for i, row := range h {
		x := slices.Clone(row)
		normact.RMS(x, l.inputNorm, 1, hid, d.normEps, false)
		xb[i] = x
	}
	xb, attnPostDyn := convs.attn.prepare(be, xb)

	keys := make([][]float32, nKeys)
	vals := make([][]float32, nKeys)
	copy(keys, ctxK)
	copy(vals, ctxV)
	for j := nCtx; j < nKeys; j++ {
		k := make([]float32, kvDim)
		v := make([]float32, kvDim)
		cpuengine.Matmul(be, &l.k, xb[j-nCtx], k, 1)
		cpuengine.Matmul(be, &l.v, xb[j-nCtx], v, 1)
		normact.RMS(k, l.kNorm, d.nKV, hd, d.normEps, false)
		rope.Apply(k, d.nKV, hd, j, d.invFreq, 1)
		keys[j], vals[j] = k, v
	}

	isCausal := v2.layerIsCausal(li)
	slidingWin := v2.layerSlidingWindow(li)
	scale := 1 / math.Sqrt(float64(hd))
	scores := make([]float64, nKeys)
	ctxRow := make([]float32, qDim)
	attnOuts := make([][]float32, nBlk)
	for i := range nBlk {
		q := make([]float32, qDim)
		cpuengine.Matmul(be, &l.q, xb[i], q, 1)
		normact.RMS(q, l.qNorm, d.nHeads, hd, d.normEps, false)
		qPos := nCtx + i
		rope.Apply(q, d.nHeads, hd, qPos, d.invFreq, 1)

		lo, hi := attentionVisibleRange(qPos, nKeys, isCausal, slidingWin)
		for hI := range d.nHeads {
			kvH := hI / (d.nHeads / d.nKV)
			qo, ko := hI*hd, kvH*hd
			if lo > hi {
				clear(ctxRow[qo : qo+hd])
				continue
			}
			maxS := math.Inf(-1)
			for j := lo; j <= hi; j++ {
				var dot float64
				kr := keys[j][ko : ko+hd]
				for t, qv := range q[qo : qo+hd] {
					dot += float64(qv) * float64(kr[t])
				}
				s := dot * scale
				scores[j] = s
				if s > maxS {
					maxS = s
				}
			}
			var sum float64
			for j := lo; j <= hi; j++ {
				e := math.Exp(scores[j] - maxS)
				scores[j] = e
				sum += e
			}
			for t := range hd {
				var acc float64
				for j := lo; j <= hi; j++ {
					acc += scores[j] * float64(vals[j][ko+t])
				}
				ctxRow[qo+t] = float32(acc / sum)
			}
		}
		out := make([]float32, hid)
		cpuengine.Matmul(be, &l.o, ctxRow, out, 1)
		attnOuts[i] = out
	}
	attnOuts = convs.attn.finish(attnOuts, attnPostDyn)
	for i := range nBlk {
		for t := range hid {
			h[i][t] += attnOuts[i][t]
		}
	}

	xm := make([][]float32, nBlk)
	for i, row := range h {
		x := slices.Clone(row)
		normact.RMS(x, l.postAttnNorm, 1, hid, d.normEps, false)
		xm[i] = x
	}
	xm, mlpPostDyn := convs.mlp.prepare(be, xm)

	gate := make([]float32, d.inter)
	up := make([]float32, d.inter)
	mlpOuts := make([][]float32, nBlk)
	for i := range nBlk {
		cpuengine.Matmul(be, &l.gate, xm[i], gate, 1)
		cpuengine.Matmul(be, &l.up, xm[i], up, 1)
		for t := range gate {
			gate[t] = normact.SiLU(gate[t]) * up[t]
		}
		out := make([]float32, hid)
		cpuengine.Matmul(be, &l.down, gate, out, 1)
		mlpOuts[i] = out
	}
	mlpOuts = convs.mlp.finish(mlpOuts, mlpPostDyn)
	for i := range nBlk {
		for t := range hid {
			h[i][t] += mlpOuts[i][t]
		}
	}
}

// attentionVisibleRange returns the inclusive key-index range [lo, hi] visible
// to a query at absolute position qPos over nKeys total keys.
func attentionVisibleRange(qPos, nKeys int, isCausal bool, slidingWindow int) (lo, hi int) {
	lo, hi = 0, nKeys-1
	if isCausal {
		hi = min(hi, qPos)
	}
	if slidingWindow > 0 {
		lo = max(lo, qPos-slidingWindow+1)
		if !isCausal {
			hi = min(hi, qPos+slidingWindow-1)
		}
	}
	return lo, hi
}

// SelectDraftIDs turns final-normed draft hidden rows (slots 1..blockSize-1)
// into target token IDs. On a DFlash 2 drafter it applies optional logit
// scaling/softcapping, retains top selector_top_k candidates per position, and
// walks a coherent greedy path with the bilinear candidate selector seeded by
// anchorID. On a v1 drafter it falls back to per-position argmax.
func (d *DFlash) SelectDraftIDs(be cpuengine.Backend, draftHidden [][]float32, anchorID int, logitsFn func([]float32) []float32) ([]int, error) {
	if err := d.weightsErr(); err != nil {
		return nil, err
	}
	if len(draftHidden) == 0 {
		return nil, nil
	}
	if d.dflash2 == nil {
		out := make([]int, len(draftHidden))
		for i, h := range draftHidden {
			if d.HasOwnHead() {
				out[i] = d.DraftTokenID(be, h)
			} else {
				out[i] = sampling.Argmax(logitsFn(h))
			}
		}
		return out, nil
	}
	sel := &d.dflash2.selector
	if anchorID < 0 || anchorID >= sel.vocab {
		return nil, fmt.Errorf("dflash2: anchor token id %d outside vocab %d", anchorID, sel.vocab)
	}
	mult := d.dflash2.cfg.OutputMultiplier
	softcap := d.dflash2.cfg.FinalLogitSoftcapping
	unary := make([][]float32, len(draftHidden))
	for i, h := range draftHidden {
		if len(h) != d.hidden {
			return nil, fmt.Errorf("dflash2: draft hidden row %d is %d wide, want %d", i, len(h), d.hidden)
		}
		lg := slices.Clone(logitsFn(h))
		if len(lg) < sel.vocab {
			return nil, fmt.Errorf("dflash2: logits len %d < selector vocab %d", len(lg), sel.vocab)
		}
		applyDFlash2LogitPost(lg[:sel.vocab], mult, softcap)
		unary[i] = lg[:sel.vocab]
	}
	return sel.selectGreedy(be, draftHidden, unary, anchorID), nil
}

// ProposeDraftIDs executes one full drafting round against cached context ctx:
// embeds [anchorID, maskTokenID, ...], runs the trunk, and selects blockSize-1
// draft token IDs.
func (d *DFlash) ProposeDraftIDs(be cpuengine.Backend, ctx *Context, anchorID int, embedFn func([]int) [][]float32, logitsFn func([]float32) []float32) ([]int, error) {
	if err := d.weightsErr(); err != nil {
		return nil, err
	}
	ids := make([]int, d.blockSize)
	ids[0] = anchorID
	for i := 1; i < len(ids); i++ {
		ids[i] = d.maskTokenID
	}
	blockIn := d.EmbedBlockWith(ids, embedFn)
	trunk, err := d.DraftBlockCtx(be, ctx, blockIn)
	if err != nil {
		return nil, err
	}
	return d.SelectDraftIDs(be, trunk[1:], anchorID, logitsFn)
}

func applyDFlash2LogitPost(logits []float32, mult, softcap float64) {
	if mult != 0 && mult != 1 {
		m := float32(mult)
		for i, v := range logits {
			logits[i] = v * m
		}
	}
	if softcap > 0 {
		for i, v := range logits {
			logits[i] = float32(softcap * math.Tanh(float64(v)/softcap))
		}
	}
}

func (s *dflash2Selector) selectGreedy(be cpuengine.Backend, draftHidden, unaryLogits [][]float32, anchorID int) []int {
	path := make([]int, len(draftHidden))
	predVec := make([]float32, s.rank)
	succVec := make([]float32, s.rank)
	projH := make([]float32, s.rank)
	pred := anchorID
	for pos, h := range draftHidden {
		candIDs, candUnary := topKCandidates(unaryLogits[pos], s.topK)
		s.predCodebook.Row(pred, predVec)
		cpuengine.Matmul(be, &s.hiddenProj, h, projH, 1)
		for r := range s.rank {
			predVec[r] *= projH[r]
		}
		bestIdx := 0
		bestScore := math.Inf(-1)
		for c, id := range candIDs {
			s.succCodebook.Row(id, succVec)
			var dot float64
			for r := range s.rank {
				dot += float64(predVec[r]) * float64(succVec[r])
			}
			score := float64(candUnary[c]) + dot
			if score > bestScore {
				bestScore = score
				bestIdx = c
			}
		}
		pred = candIDs[bestIdx]
		path[pos] = pred
	}
	return path
}

// topKCandidates returns the k highest-scoring token IDs and their logits,
// sorted descending by logit with ties broken by lower token ID.
func topKCandidates(logits []float32, k int) (ids []int, vals []float32) {
	k = min(k, len(logits))
	ids = make([]int, 0, k)
	vals = make([]float32, 0, k)
	for id, v := range logits {
		if len(ids) == k && v <= vals[k-1] {
			continue
		}
		pos := len(ids)
		if pos < k {
			ids = append(ids, id)
			vals = append(vals, v)
		} else {
			pos = k - 1
			ids[pos] = id
			vals[pos] = v
		}
		for pos > 0 && (vals[pos] > vals[pos-1] || (vals[pos] == vals[pos-1] && ids[pos] < ids[pos-1])) {
			vals[pos], vals[pos-1] = vals[pos-1], vals[pos]
			ids[pos], ids[pos-1] = ids[pos-1], ids[pos]
			pos--
		}
	}
	return ids, vals
}
