//go:build darwin

package metal

import (
	"fmt"
	"runtime"
	"slices"
	"sync"

	dresident "github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/batchplan"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// specState holds the resident's speculative-verify scratch, batched hidden-state capture buffers,
// and deferred-fold Gated-DeltaNet verify arena. All buffers are lazily allocated on first use.
type specState struct {
	dnSpec  *dnSpecArena
	specFwd *specFwdScratch

	capTaps []int
	capOut  [][]float32

	// Test-only defect seams: zero in production.
	dnSpecPlantFoldSkipsConv     bool
	dnSpecPlantVerifyWritesState bool
}

// dnSpecArena holds the 2-bank per-layer deferred-fold arena for speculative verify over
// Gated-DeltaNet layers. Verify writes candidate inputs into banks[bank^1] while folding
// any pending committed rows from banks[bank] into live win/state in the same kernel dispatch,
// leaving live win/state clean at the exact post-committed boundary.
type dnSpecArena struct {
	rows     int
	bank     int
	avail    int
	pend     int
	layerIdx []int // layer -> index in layers, or -1 for non-DeltaNet layers
	layers   []dnSpecLayer

	// Shared per-verify row scratch across DeltaNet layers.
	bt, at     Buffer
	z, core    Buffer
	uPM, uM    Buffer
	uFlagsConv Buffer
	uFlagsRule Buffer

	bytes int64
}

type dnSpecLayer struct {
	banks [2]dnSpecBank
}

type dnSpecBank struct {
	mixed Buffer // [rows * convDim] f32 pre-conv [q|k|v]
	conv  Buffer // [rows * convDim] f32 post-conv [q|k|v]
	qn    Buffer // [rows * keyDim] f32 normalized Q
	kn    Buffer // [rows * keyDim] f32 normalized K
	headP Buffer // [rows * 2 * nv] f32 packed (beta, decay)
}

func (a *dnSpecArena) release(d *Device) {
	if a == nil || d == nil {
		return
	}
	rel := func(b Buffer) {
		if b != (Buffer{}) {
			d.ReleaseBuf(b)
		}
	}
	for i := range a.layers {
		for b := range 2 {
			bk := &a.layers[i].banks[b]
			rel(bk.mixed)
			rel(bk.conv)
			rel(bk.qn)
			rel(bk.kn)
			rel(bk.headP)
		}
	}
	rel(a.bt)
	rel(a.at)
	rel(a.z)
	rel(a.core)
	rel(a.uPM)
	rel(a.uM)
	rel(a.uFlagsConv)
	rel(a.uFlagsRule)
}

// specFwdScratch holds per-row residuals, argmax ids, uniforms, and capture staging buffers for
// single-command-buffer layer-major seed and verify passes without allocating full-vocab logits.
type specFwdScratch struct {
	cap        int
	x          Buffer // [cap * H] f32
	tok        Buffer // [cap] uint32
	uPos       []Buffer
	uNKeys     []Buffer
	uQTemp     []Buffer
	uNH        Buffer
	uV         Buffer
	uArgP      Buffer
	argP       int
	capBufs    []Buffer
	capBufRows int
}

func (r *resident) ensureSpecFwdScratch(n, nTaps int) (sf *specFwdScratch, err error) {
	sf = r.specFwd
	if sf == nil {
		sf = &specFwdScratch{}
		r.specFwd = sf
	}
	var added []Buffer
	defer func() {
		if p := recover(); p != nil {
			for _, b := range added {
				r.d.ReleaseBuf(b)
			}
			mem.RepanicBug(p)
			err = fmt.Errorf("metal: spec forward scratch allocation failed: %v", p)
		}
	}()
	track := func(b Buffer) Buffer {
		added = append(added, b)
		return b
	}

	if sf.uNH == (Buffer{}) {
		argP := min(max((r.V+255)/256, 1), max((r.V+7)/8, 1))
		uNH := track(NewBufferU32On(mem.LineScratch, r.d, 0))
		uV := track(NewBufferU32On(mem.LineScratch, r.d, uint32(r.V)))
		uArgP := track(NewBufferU32On(mem.LineScratch, r.d, uint32(argP)))
		sf.uNH, sf.uV, sf.uArgP, sf.argP = uNH, uV, uArgP, argP
		added = nil
	}

	if n > sf.cap {
		c := max(sf.cap, 16)
		for c < n {
			c *= 2
		}
		newX := track(r.d.NewBufferLenOn(mem.LineScratch, c*r.H))
		newTok := track(NewBufferUint32sOn(mem.LineScratch, r.d, make([]uint32, c)))
		held := len(sf.uPos)
		newUPos := make([]Buffer, c-held)
		newUNKeys := make([]Buffer, c-held)
		newUQTemp := make([]Buffer, c-held)
		for i := range c - held {
			newUPos[i] = track(NewBufferU32On(mem.LineScratch, r.d, 0))
			newUNKeys[i] = track(NewBufferU32On(mem.LineScratch, r.d, 0))
			newUQTemp[i] = track(NewBufferFloatsOn(mem.LineScratch, r.d, []float32{1}))
		}
		if sf.x != (Buffer{}) {
			r.d.ReleaseBuf(sf.x)
		}
		if sf.tok != (Buffer{}) {
			r.d.ReleaseBuf(sf.tok)
		}
		sf.x, sf.tok = newX, newTok
		sf.uPos = append(sf.uPos, newUPos...)
		sf.uNKeys = append(sf.uNKeys, newUNKeys...)
		sf.uQTemp = append(sf.uQTemp, newUQTemp...)
		sf.cap = c
		added = nil
	}

	if nTaps > 0 && (len(sf.capBufs) < nTaps || sf.capBufRows < sf.cap) {
		newCaps := make([]Buffer, nTaps)
		for i := range nTaps {
			newCaps[i] = track(r.d.NewBufferLenOn(mem.LineScratch, sf.cap*r.H))
		}
		for _, old := range sf.capBufs {
			if old != (Buffer{}) {
				r.d.ReleaseBuf(old)
			}
		}
		sf.capBufs = newCaps
		sf.capBufRows = sf.cap
		added = nil
	}
	return sf, nil
}

// EnterExactAttention suppresses split-KV flash decode attention (attention_fa) while the scope is active so
// plain decode and speculative verification share identical attention numerics. attention_shallow stays on: verify runs it too.
func (a *metalResident) EnterExactAttention() func() {
	if a.r == nil {
		return func() {}
	}
	if a.r.exactAttnDepth.Add(1) == 1 {
		a.r.stopExec()
	}
	var once sync.Once
	return func() {
		once.Do(func() {
			if a.r.exactAttnDepth.Add(-1) == 0 {
				a.r.stopExec()
			}
		})
	}
}

// DrafterHostAvailable reports whether this resident supports batched residual capture and
// seed/verify argmax passes for speculative decoding.
func (a *metalResident) DrafterHostAvailable() bool {
	if a.r == nil {
		return false
	}
	r := a.r
	if r.pleP > 0 || r.ink != nil || r.q4 != nil || r.logitTransform() {
		return false
	}
	if (r.moe != nil && r.moe.paged) || (r.g4moe != nil && r.g4moe.paged) {
		return false
	}
	return true
}

// SeedArgmaxAvailable reports whether this resident can run single-command-buffer prompt seeding
// with last-row argmax and optional residual capture.
func (a *metalResident) SeedArgmaxAvailable() bool {
	return a.DrafterHostAvailable()
}

// AttachBlockDrafter declines DFlash2 block drafters on Metal; Metal implements MTP (-spec mtp).
func (a *metalResident) AttachBlockDrafter(dresident.BlockDrafterWeights) (dresident.BlockDrafter, error) {
	return nil, fmt.Errorf("metal: DFlash2 block drafter is not implemented on Metal")
}

// SetBatchedCapture arms post-layer f32 residual capture for the listed 0-based layer indices on
// subsequent PrefillSeedArgmax, PrefillLastNArgmax, and VerifyLastNArgmax calls. Passing an empty
// slice disarms capture.
func (a *metalResident) SetBatchedCapture(taps []int) error {
	if a.r == nil {
		return fmt.Errorf("metal: resident is nil")
	}
	if len(taps) == 0 {
		a.r.capTaps = nil
		a.r.capOut = nil
		return nil
	}
	if !a.DrafterHostAvailable() {
		return fmt.Errorf("metal: batched capture is not available on this resident")
	}
	for _, l := range taps {
		if l < 0 || l >= a.r.nL {
			return fmt.Errorf("metal: capture tap layer %d out of range [0, %d)", l, a.r.nL)
		}
	}
	a.r.capTaps = slices.Clone(taps)
	a.r.capOut = nil
	return nil
}

// BatchedCapture returns the residual hidden states captured by the most recent batched pass, one
// flat [n*H] float32 slice per tapped layer.
func (a *metalResident) BatchedCapture() [][]float32 {
	if a.r == nil {
		return nil
	}
	return a.r.capOut
}

// PrefillSeedArgmax runs embeddings at consecutive positions starting at startPos in one command
// buffer, advancing live KV and recurrent state, populating any armed batched captures, and
// returning the argmax token of the final row only.
func (a *metalResident) PrefillSeedArgmax(embeddings [][]float32, startPos int) (int, error) {
	if len(embeddings) == 0 {
		return 0, fmt.Errorf("metal: PrefillSeedArgmax called with empty embeddings")
	}
	if !a.SeedArgmaxAvailable() {
		return 0, fmt.Errorf("metal: PrefillSeedArgmax is not available on this resident")
	}
	if e := a.checkPass(startPos, len(embeddings)); e != nil {
		return 0, e
	}
	ids, err := a.r.forwardVerifyArgmax(embeddings, startPos, false, true)
	if err != nil {
		return 0, err
	}
	return ids[0], nil
}

// RecurrentSpecAvailable reports whether this resident supports deferred-fold speculative verify
// over its Gated-DeltaNet recurrent layers.
func (a *metalResident) RecurrentSpecAvailable() bool {
	if !a.DrafterHostAvailable() {
		return false
	}
	r := a.r
	if r.dnet == nil || r.sconv != nil || r.mamba != nil || r.kda != nil {
		return false
	}
	if r.dnet.convK < 2 || r.dnet.convK > 5 || r.dnet.hk > 128 {
		return false
	}
	return r.pDnConvF32Spec != (Pipeline{}) && r.pDnRuleSeqTGSpec != (Pipeline{})
}

// PrepareRecurrentSpec allocates or grows the 2-bank deferred-fold Gated-DeltaNet verify arena
// to hold at least rows candidate tokens. Any allocation failure rolls back cleanly without
// disturbing an already-prepared smaller arena.
func (a *metalResident) PrepareRecurrentSpec(rows int) (err error) {
	if !a.RecurrentSpecAvailable() {
		return fmt.Errorf("metal: recurrent speculative verify is not available on this resident")
	}
	if rows <= 0 {
		return fmt.Errorf("metal: PrepareRecurrentSpec rows=%d must be positive", rows)
	}
	r := a.r
	if r.dnSpec != nil && r.dnSpec.rows >= rows {
		return nil
	}
	if err := r.flushFold(); err != nil {
		return err
	}
	r.stopExec()

	dp := r.dnet
	layerIdx := make([]int, r.nL)
	nDN := 0
	for l := range r.layers {
		if r.layers[l].delta != nil {
			layerIdx[l] = nDN
			nDN++
		} else {
			layerIdx[l] = -1
		}
	}
	if nDN == 0 {
		return fmt.Errorf("metal: no Gated-DeltaNet layers found")
	}

	arena := &dnSpecArena{
		rows:     rows,
		layerIdx: layerIdx,
		layers:   make([]dnSpecLayer, nDN),
	}
	var bytes int64
	allocF32 := func(n int) Buffer {
		b := r.d.NewBufferLenOn(mem.LineState, n)
		bytes += int64(n) * 4
		return b
	}
	allocU32 := func(v uint32) Buffer {
		b := NewBufferU32On(mem.LineState, r.d, v)
		bytes += 4
		return b
	}
	defer func() {
		if p := recover(); p != nil {
			arena.release(r.d)
			mem.RepanicBug(p)
			err = fmt.Errorf("metal: PrepareRecurrentSpec(%d) allocation failed: %v", rows, p)
		}
	}()

	for i := range nDN {
		for bk := range 2 {
			arena.layers[i].banks[bk] = dnSpecBank{
				mixed: allocF32(rows * dp.convDim),
				conv:  allocF32(rows * dp.convDim),
				qn:    allocF32(rows * dp.keyDim),
				kn:    allocF32(rows * dp.keyDim),
				headP: allocF32(rows * 2 * dp.nv),
			}
		}
	}
	arena.bt = allocF32(rows * dp.nv)
	arena.at = allocF32(rows * dp.nv)
	arena.z = allocF32(rows * dp.valueDim)
	arena.core = allocF32(rows * dp.valueDim)
	arena.uPM = allocU32(0)
	arena.uM = allocU32(0)
	arena.uFlagsConv = allocU32(0)
	arena.uFlagsRule = allocU32(0)
	arena.bytes = bytes

	if r.dnSpec != nil {
		r.dnSpec.release(r.d)
	}
	r.dnSpec = arena
	return nil
}

// RecurrentSpecRows returns the prepared verify width, or 0 if not prepared.
func (a *metalResident) RecurrentSpecRows() int {
	if a.r == nil || a.r.dnSpec == nil {
		return 0
	}
	return a.r.dnSpec.rows
}

// RecurrentSpecBytes returns the device bytes held by the prepared deferred-fold verify arena.
func (a *metalResident) RecurrentSpecBytes() int64 {
	if a.r == nil || a.r.dnSpec == nil {
		return 0
	}
	return a.r.dnSpec.bytes
}

// VerifyLastNArgmax evaluates len(embeddings) candidate tokens in one command buffer, folding any
// pending committed rows from the previous round into live DeltaNet state first, then scanning
// the candidates without mutating live DeltaNet state.
func (a *metalResident) VerifyLastNArgmax(embeddings [][]float32, startPos int) ([]int, error) {
	if !a.RecurrentSpecAvailable() {
		return nil, fmt.Errorf("metal: recurrent speculative verify is not available on this resident")
	}
	if len(embeddings) == 0 {
		return nil, nil
	}
	if a.r.dnSpec == nil {
		return nil, fmt.Errorf("metal: VerifyLastNArgmax called before PrepareRecurrentSpec")
	}
	if len(embeddings) > a.r.dnSpec.rows {
		return nil, fmt.Errorf("metal: verify batch %d exceeds prepared arena width %d", len(embeddings), a.r.dnSpec.rows)
	}
	if e := a.checkPass(startPos, len(embeddings)); e != nil {
		return nil, e
	}
	return a.r.forwardVerifyArgmax(embeddings, startPos, true, false)
}

// FoldVerified marks the first n candidate rows from the most recent VerifyLastNArgmax as
// committed; they will be folded into live DeltaNet state at the start of the next verify round
// or on FlushFold.
func (a *metalResident) FoldVerified(n int) error {
	if a.r == nil || a.r.dnSpec == nil {
		return fmt.Errorf("metal: FoldVerified called before PrepareRecurrentSpec")
	}
	ar := a.r.dnSpec
	if ar.pend != 0 {
		return fmt.Errorf("metal: FoldVerified(%d) while %d committed rows are still pending flush", n, ar.pend)
	}
	if n < 0 || n > ar.avail {
		return fmt.Errorf("metal: FoldVerified(%d) out of range [0, %d]", n, ar.avail)
	}
	ar.pend = n
	ar.avail = 0
	return nil
}

// FlushFold commits any pending rows marked by FoldVerified into live DeltaNet state immediately.
func (a *metalResident) FlushFold() error {
	if a.r == nil {
		return nil
	}
	return a.r.flushFold()
}

// DropFold discards any unverified bank rows and any pending un-flushed fold.
func (a *metalResident) DropFold() {
	if a.r == nil {
		return
	}
	a.r.dropFold()
}

func (r *resident) dropFold() {
	if r != nil && r.dnSpec != nil {
		r.dnSpec.avail = 0
		r.dnSpec.pend = 0
	}
}

func (r *resident) flushFold() error {
	if r == nil || r.dnSpec == nil {
		return nil
	}
	ar := r.dnSpec
	if ar.pend == 0 {
		ar.avail = 0
		return nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	r.stopExec()
	dp := r.dnet
	pM := ar.pend
	pBank := ar.bank

	ar.uPM.SetU32(uint32(pM))
	ar.uM.SetU32(0)
	var convFlags uint32
	if r.dnSpecPlantFoldSkipsConv {
		convFlags |= 2
	}
	ar.uFlagsConv.SetU32(convFlags)
	ar.uFlagsRule.SetU32(0)

	ruleGrid := ((dp.valueDim + 31) / 32) * 32
	e := r.q.Begin()
	for l := range r.layers {
		D := r.layers[l].delta
		if D == nil {
			continue
		}
		pb := &ar.layers[ar.layerIdx[l]].banks[pBank]
		e.Dispatch(r.pDnConvF32Spec, dp.convDim, 256,
			pb.mixed, pb.mixed, D.convW, D.win, pb.conv,
			r.uDnConvDim, r.uDnK, ar.uPM, ar.uM, ar.uFlagsConv)
		e.Dispatch(r.pDnRuleSeqTGSpec, ruleGrid, 32,
			pb.kn, pb.conv, pb.headP,
			pb.qn, pb.kn, pb.conv, pb.headP,
			D.state, ar.core,
			r.uDnNv, r.uDnHk, r.uDnHv, r.uDnRep, r.uDnVBase, r.uDnKeyDim, r.uDnConvDim,
			ar.uPM, ar.uM, ar.uFlagsRule)
	}
	e.End()
	r.recordExecErr(e.Err())
	if err := r.takeExecErr(); err != nil {
		return err
	}
	ar.pend = 0
	ar.avail = 0
	return nil
}

// forwardVerifyArgmax executes n rows at [startPos, startPos+n) in a single Metal command buffer
// in layer-major order using decode kernels. When specVerify is true, Gated-DeltaNet layers fold
// pending committed rows from the previous round and scan the n candidate rows without mutating
// live recurrent state. When onlyLast is true, only row n-1 runs the final norm and LM head.
func (r *resident) forwardVerifyArgmax(embeddings [][]float32, startPos int, specVerify, onlyLast bool) ([]int, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	n := len(embeddings)
	if n == 0 {
		return nil, nil
	}
	for m, emb := range embeddings {
		if len(emb) != r.H {
			return nil, fmt.Errorf("metal: embedding[%d] len %d != hidden %d", m, len(emb), r.H)
		}
	}

	r.stopExec()
	if err := r.kvWrite(r.kvSlot, startPos, startPos+n); err != nil {
		return nil, err
	}
	if !specVerify {
		if startPos == 0 {
			if r.ckptSlot == r.kvSlot {
				r.ckptSlot = -1
			}
			r.resetRecurrent()
		} else if err := r.flushFold(); err != nil {
			return nil, err
		}
	}

	taps := r.capTaps
	tapAt := make(map[int]int, len(taps))
	for i, l := range taps {
		if l < 0 || l >= r.nL {
			return nil, fmt.Errorf("metal: capture tap layer %d out of range [0, %d)", l, r.nL)
		}
		tapAt[l] = i
	}

	sf, err := r.ensureSpecFwdScratch(n, len(taps))
	if err != nil {
		return nil, err
	}

	xFloats := sf.x.Floats()
	for m, emb := range embeddings {
		dst := xFloats[m*r.H : (m+1)*r.H]
		copy(dst, emb)
		pos := startPos + m
		if r.learnedPos {
			r.addLearnedPosTo(dst, pos)
		}
		sf.uPos[m].SetU32(uint32(pos))
		sf.uNKeys[m].SetU32(uint32(pos + 1))
		sf.uQTemp[m].Floats()[0] = batchplan.AttnTempScale(pos+r.attnTempPosOffset, r.attnTempBeta, r.attnTempOrigMaxPos)
	}
	if len(taps) > 0 {
		sf.uNH.SetU32(uint32(n * r.H))
	}

	var pM, pBank, wBank int
	if specVerify && r.dnet != nil {
		ar := r.dnSpec
		pM = ar.pend
		pBank = ar.bank
		wBank = pBank ^ 1
		ar.uPM.SetU32(uint32(pM))
		ar.uM.SetU32(uint32(n))
		var convFlags, ruleFlags uint32
		if r.dnSpecPlantVerifyWritesState {
			convFlags |= 1
			ruleFlags |= 1
		}
		if r.dnSpecPlantFoldSkipsConv {
			convFlags |= 2
		}
		ar.uFlagsConv.SetU32(convFlags)
		ar.uFlagsRule.SetU32(ruleFlags)
	}

	// Keep attention_fa off in batched verify, matching ForwardBatch and the exact-attention scope's decode; below its floor each
	// row runs decode's kernel for its own key count (encRowNKeys).
	r.curNKeys = 0

	e := r.q.Begin()
	for l := 0; l < r.nL; l++ {
		if specVerify && r.layers[l].delta != nil {
			r.encodeDeltaNetSpecLayer(e, l, n, pBank, wBank, sf)
		} else {
			for m := range n {
				r.encRowNKeys = startPos + m + 1
				r.encodeLayerResidualWith(e, l, sf.x.At(m*r.H*4), sf.uPos[m], sf.uNKeys[m], sf.uQTemp[m])
			}
			r.encRowNKeys = 0
		}
		if ti, ok := tapAt[l]; ok {
			e.Dispatch(r.pCopyVec, n*r.H, 256, sf.x, sf.capBufs[ti], sf.uNH)
		}
	}

	startRow := 0
	if onlyLast {
		startRow = n - 1
	}
	for m := startRow; m < n; m++ {
		xRow := sf.x.At(m * r.H * 4)
		if r.q4kLane {
			e.Dispatch(r.pRmsF32Out, tgReduceNorm, tgReduceNorm, xRow, r.finalNorm, r.aq, r.uH, r.uEps, r.uAddOne)
		} else {
			r.encodeNorm(e, xRow, r.finalNorm, r.finalNormBias, r.aq, r.aSc)
		}
		if r.V%8 == 0 {
			e.Dispatch(r.pGemvW8Amax, r.V*32, 256, r.aq, r.aSc, r.lmW, r.lmS, r.part, r.uH)
			e.Dispatch(r.pArgFinish, 256, 256, r.part, sf.tok.At(m*4), r.uP)
		} else {
			e.Dispatch(r.pGemvW8, r.V*32, 32, r.aq, r.aSc, r.lmW, r.lmS, r.logits, r.uH)
			e.Dispatch(r.pArgRowsPart, sf.argP*256, 256, r.logits, r.part, sf.uV, sf.uArgP)
			e.Dispatch(r.pArgFinish, 256, 256, r.part, sf.tok.At(m*4), sf.uArgP)
		}
	}
	e.End()

	r.recordExecErr(e.Err())
	if err := r.takeExecErr(); err != nil {
		return nil, err
	}
	r.gpuStart, r.gpuEnd, r.kernStart, r.kernEnd = e.GPUStart(), e.GPUEnd(), e.KernStart(), e.KernEnd()

	if specVerify && r.dnet != nil {
		r.dnSpec.bank = wBank
		r.dnSpec.avail = n
		r.dnSpec.pend = 0
	}

	if len(taps) > 0 {
		if len(r.capOut) != len(taps) {
			r.capOut = make([][]float32, len(taps))
		}
		want := n * r.H
		for ti := range taps {
			if cap(r.capOut[ti]) < want {
				r.capOut[ti] = make([]float32, want)
			} else {
				r.capOut[ti] = r.capOut[ti][:want]
			}
			copy(r.capOut[ti], sf.capBufs[ti].Floats()[:want])
		}
	}

	toks := sf.tok.U32s()
	out := make([]int, n-startRow)
	for i := range out {
		out[i] = headID(toks[startRow+i], r.V)
	}
	return out, nil
}

// encodeDeltaNetSpecLayer encodes one Gated-DeltaNet layer across n verify rows in layer-major
// order: per-row input projections into wBank, batched deferred-fold conv/gates/norm/rule, then
// per-row gated output norm, out_proj, and remaining layer steps (FFN).
func (r *resident) encodeDeltaNetSpecLayer(e *Encoder, l, n, pBank, wBank int, sf *specFwdScratch) {
	L := &r.layers[l]
	D := L.delta
	dp := r.dnet
	ar := r.dnSpec
	la := &ar.layers[ar.layerIdx[l]]
	pb := &la.banks[pBank]
	wb := &la.banks[wBank]

	// Input norm + in_proj_qkv/b/a/z for each candidate row into wBank and shared row scratch.
	for m := range n {
		xRow := sf.x.At(m * r.H * 4)
		r.encodeNorm(e, xRow, L.preNorm, L.preNormBias, r.aq, r.aSc)
		r.gemvExt(e, gemvExtKCoal, dp.convDim, r.H, D.qkvW, D.qkvS, r.aq, r.aSc, wb.mixed.At(m*dp.convDim*4), r.uH)
		e.Dispatch(r.pGemvW8, dp.nv*32, 32, r.aq, r.aSc, D.bW, D.bS, ar.bt.At(m*dp.nv*4), r.uH)
		e.Dispatch(r.pGemvW8, dp.nv*32, 32, r.aq, r.aSc, D.aW, D.aS, ar.at.At(m*dp.nv*4), r.uH)
		r.gemvExt(e, gemvExtKCoal, dp.valueDim, r.H, D.zW, D.zS, r.aq, r.aSc, ar.z.At(m*dp.valueDim*4), r.uH)
	}

	// Deferred-fold causal conv, gate computation, Q/K L2 norm, and deferred-fold delta recurrence.
	e.Dispatch(r.pDnConvF32Spec, dp.convDim, 256,
		pb.mixed, wb.mixed, D.convW, D.win, wb.conv,
		r.uDnConvDim, r.uDnK, ar.uPM, ar.uM, ar.uFlagsConv)
	e.Dispatch(r.pDnGatesRows, n*dp.nv, 64,
		ar.bt, ar.at, D.dtBias, D.negExpA, wb.headP,
		r.uDnNv, ar.uM, r.uDnBetaScale)
	e.Dispatch(r.pDnNormRows, n*dp.nk*tgReduceAttn, tgReduceAttn,
		wb.conv, wb.qn, wb.kn,
		r.uDnNk, r.uDnHk, r.uDnKeyDim, r.uDnQScale, r.uDnConvDim, ar.uM)
	ruleGrid := ((dp.valueDim + 31) / 32) * 32
	e.Dispatch(r.pDnRuleSeqTGSpec, ruleGrid, 32,
		pb.kn, pb.conv, pb.headP,
		wb.qn, wb.kn, wb.conv, wb.headP,
		D.state, ar.core,
		r.uDnNv, r.uDnHk, r.uDnHv, r.uDnRep, r.uDnVBase, r.uDnKeyDim, r.uDnConvDim,
		ar.uPM, ar.uM, ar.uFlagsRule)

	// Gated output norm + out_proj + FFN steps for each candidate row.
	r.encLayer = l
	for m := range n {
		xRow := sf.x.At(m * r.H * 4)
		e.Dispatch(r.pDnGNorm, dp.nv*tgReduceAttn, tgReduceAttn,
			ar.core.At(m*dp.valueDim*4), ar.z.At(m*dp.valueDim*4), D.normW, r.dnGated,
			r.uDnNv, r.uDnHv, r.uDnONormEps)
		e.Dispatch(r.pQv, 256, 256, r.dnGated, r.dnGq, r.dnGSc, r.uDnValueDim)
		if r.sandwich {
			e.DispatchTG(r.pSA, r.H*32, 256, dp.valueDim*2, D.outW, D.outS, r.dnGq, r.dnGSc, r.oO, r.uDnValueDim)
			e.Dispatch(r.pRmsF32, tgReduceNorm, tgReduceNorm, r.oO, L.postAttnNorm, r.uH, r.uPostEps, r.uAddOne)
			e.Dispatch(r.pRes, r.H, 256, xRow, r.oO)
		} else {
			e.DispatchTG(r.pSAResid, r.H*32, 256, dp.valueDim*2, D.outW, D.outS, r.dnGq, r.dnGSc, xRow, r.uDnValueDim)
		}
		for i := 1; i < len(L.steps); i++ {
			r.encodeLayerStep(e, L.steps[i], i, l, L, xRow, sf.uPos[m], sf.uNKeys[m], sf.uQTemp[m], sf.uPos[m], stepState{})
		}
	}
}
