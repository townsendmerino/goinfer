//go:build darwin

package metal

import (
	"fmt"
	"math"
	"runtime"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	dresident "github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

// mtpChunkRows caps the per-command-buffer batch width of residentMTP.StepArgmax during prompt
// prefill so MTP scratch stays bounded regardless of prompt length. Decode rounds pass 1 or 2 rows.
const mtpChunkRows = 64

// residentMTP is a single-layer built-in Multi-Token Prediction (MTP) draft head living on the
// target's Metal device. It reuses the target's archive-cached pipelines, command queue, and
// shared LM head (r.lmW/r.lmS/r.part/r.tok) with zero duplicate vocabulary weights.
type residentMTP struct {
	r   *resident
	geo dresident.MTPGeometry

	rhalf int
	qDim  int
	kvDim int

	// Host copies of the tiny [H] pre-FC norm weights for fused host-side pre-FC norm + concat.
	preFCNormEmb    []float32
	preFCNormHidden []float32

	// Device weights (per-row int8 W8A8 projections + f32 norms and RoPE invFreq).
	fcW, fcS         Buffer
	inputNorm        Buffer
	qW, qS           Buffer
	kW, kS           Buffer
	vW, vS           Buffer
	oW, oS           Buffer
	qNorm, kNorm     Buffer
	postAttnNorm     Buffer
	gateW, gateS     Buffer
	upW, upS         Buffer
	downW, downS     Buffer
	finalNorm        Buffer
	invF             Buffer
	zeroSink         Buffer
	uH, u2H          Buffer
	uNH, uNKV, uHD   Buffer
	uQDim, uKVDim    Buffer
	uQTotal, uKTotal Buffer
	uRHalf, uInter   Buffer
	uEps, uAddOne    Buffer
	uScale, uOneF32  Buffer
	uZeroU32         Buffer
	uActSiLU         Buffer
	uV, uArgP        Buffer
	argP             int

	// Single-layer causal KV cache (f32 when target is kvF32, else f16).
	kc, vc Buffer
	kvt    Buffer // identity block table
	kvCap  int
	pos    int

	// Reusable chunk scratch (grown up to mtpChunkRows with grow-before-release).
	scrCap   int
	fcIn     Buffer // [scrCap * 2*H] f32
	fcQ, fcC Buffer // [2*H] i8 + [1] f32
	x        Buffer // [H] f32
	aq, aSc  Buffer // [H] i8 + [1] f32
	qg, gate Buffer // [2*qDim] f32, [qDim] f32 (only when geo.GatedAttn)
	qkv      Buffer // [qDim + 2*kvDim] f32
	ctx      Buffer // [qDim] f32
	cq, cSc  Buffer // [qDim] i8 + [1] f32
	mq, mSc  Buffer // [H] i8 + [1] f32
	gBuf     Buffer // [inter] f32
	uBuf     Buffer // [inter] f32
	dq, dSc  Buffer // [inter] i8 + [1] f32
	uPos     []Buffer
	uNKeys   []Buffer

	weightBytes  int64
	kvBytes      int64
	scratchBytes int64
}

var _ dresident.MTPDrafter = (*residentMTP)(nil)

// MTPHostAvailable reports whether this Metal resident can host a built-in GPU-resident MTP head.
func (a *metalResident) MTPHostAvailable() bool {
	if a.r == nil {
		return false
	}
	r := a.r
	if r.q4kLane || r.q4 != nil || r.ink != nil || r.layerNorm || r.pairwiseRoPE || r.attnSoftcap != 0 || r.logitTransform() {
		return false
	}
	if r.lmW == (Buffer{}) || r.pW8Body == (Pipeline{}) || r.pW8BodyResid == (Pipeline{}) {
		return false
	}
	return true
}

// AttachMTPDrafter uploads a single-layer MTP draft head onto this resident's Metal device,
// quantizing its projection matrices to per-row int8 (W8A8) and sharing the target's LM head.
// Any error or allocation panic releases every buffer uploaded by this call before returning.
func (a *metalResident) AttachMTPDrafter(w dresident.MTPWeights) (drafter dresident.MTPDrafter, err error) {
	if w == nil {
		return nil, fmt.Errorf("metal mtp: nil weights")
	}
	if !a.MTPHostAvailable() {
		return nil, fmt.Errorf("metal mtp: resident configuration does not support GPU-resident MTP")
	}
	r := a.r
	geo := w.MTPGeometry()
	if geo.Hidden != r.H {
		return nil, fmt.Errorf("metal mtp: hidden %d != target hidden %d", geo.Hidden, r.H)
	}
	if geo.HeadDim <= 0 || geo.HeadDim > 512 || geo.NumHeads <= 0 || geo.NumKVHeads <= 0 || geo.NumHeads%geo.NumKVHeads != 0 {
		return nil, fmt.Errorf("metal mtp: invalid attention geometry (nH=%d nKV=%d hd=%d)", geo.NumHeads, geo.NumKVHeads, geo.HeadDim)
	}
	if geo.Intermediate <= 0 || len(geo.InvFreq) == 0 || 2*len(geo.InvFreq) > geo.HeadDim {
		return nil, fmt.Errorf("metal mtp: invalid MLP or RoPE geometry (inter=%d invFreq=%d hd=%d)", geo.Intermediate, len(geo.InvFreq), geo.HeadDim)
	}
	qDim := geo.NumHeads * geo.HeadDim
	kvDim := geo.NumKVHeads * geo.HeadDim
	if geo.Hidden%4 != 0 || qDim%4 != 0 || geo.Intermediate%4 != 0 {
		return nil, fmt.Errorf("metal mtp: W8A8 GEMV requires K%%4==0 (H=%d qDim=%d inter=%d)", geo.Hidden, qDim, geo.Intermediate)
	}
	if geo.GatedAttn && (r.pDnQSplit == (Pipeline{}) || r.pDnAttnGate == (Pipeline{})) {
		return nil, fmt.Errorf("metal mtp: gated attention pipelines are not bound on this resident")
	}

	preEmb, preHid := w.MTPPreFCNorms()
	if len(preEmb) != geo.Hidden || len(preHid) != geo.Hidden {
		return nil, fmt.Errorf("metal mtp: pre-FC norm lengths (%d, %d) != hidden %d", len(preEmb), len(preHid), geo.Hidden)
	}
	lw := w.MTPLayer()
	finalNorm := w.MTPFinalNorm()
	if len(lw.InputNorm) != geo.Hidden || len(lw.PostAttnNorm) != geo.Hidden || len(finalNorm) != geo.Hidden {
		return nil, fmt.Errorf("metal mtp: norm weight length mismatch (hidden=%d)", geo.Hidden)
	}
	if (len(lw.QNorm) > 0) != (len(lw.KNorm) > 0) {
		return nil, fmt.Errorf("metal mtp: partial QK-norm weights (q=%d k=%d)", len(lw.QNorm), len(lw.KNorm))
	}
	if len(lw.QNorm) > 0 && (len(lw.QNorm) != geo.HeadDim || len(lw.KNorm) != geo.HeadDim) {
		return nil, fmt.Errorf("metal mtp: QK-norm length (%d, %d) != headDim %d", len(lw.QNorm), len(lw.KNorm), geo.HeadDim)
	}

	qRows := qDim
	if geo.GatedAttn {
		qRows = 2 * qDim
	}

	var owned []Buffer
	var totalBytes int64
	rollback := func() {
		for _, b := range owned {
			if b != (Buffer{}) {
				r.d.ReleaseBuf(b)
			}
		}
		owned = nil
	}
	defer func() {
		if p := recover(); p != nil {
			rollback()
			mem.RepanicBug(p)
			drafter, err = nil, fmt.Errorf("metal mtp: buffer allocation failed: %v", p)
			return
		}
		if err != nil {
			rollback()
		}
	}()

	track := func(b Buffer, nBytes int64) Buffer {
		owned = append(owned, b)
		totalBytes += nBytes
		return b
	}
	upF32 := func(vals []float32) Buffer {
		return track(NewBufferFloatsOn(mem.LineCompanion, r.d, vals), int64(len(vals))*4)
	}
	upU32 := func(v uint32) Buffer {
		return track(NewBufferU32On(mem.LineCompanion, r.d, v), 4)
	}
	upW8 := func(name string, wm *linalg.WeightMat, rows, cols int) (Buffer, Buffer, error) {
		if wm == nil {
			return Buffer{}, Buffer{}, fmt.Errorf("metal mtp: missing %s weight", name)
		}
		if wm.Rows() != rows || wm.Cols() != cols {
			return Buffer{}, Buffer{}, fmt.Errorf("metal mtp: %s shape [%d,%d] != [%d,%d]", name, wm.Rows(), wm.Cols(), rows, cols)
		}
		if q8, sc, _, ok := wm.Int8(); ok {
			wb := track(NewBufferInt8On(mem.LineCompanion, r.d, q8), int64(len(q8)))
			sb := track(NewBufferFloatsOn(mem.LineCompanion, r.d, sc), int64(len(sc))*4)
			return wb, sb, nil
		}
		f32, ok := wm.F32()
		if !ok || len(f32) != rows*cols {
			f32 = make([]float32, rows*cols)
			for i := range rows {
				wm.Row(i, f32[i*cols:(i+1)*cols])
			}
		}
		qwm := linalg.QuantizeInt8(f32, rows, cols, false)
		q8, sc, _, ok := qwm.Int8()
		if !ok {
			return Buffer{}, Buffer{}, fmt.Errorf("metal mtp: failed to quantize %s to int8", name)
		}
		wb := track(NewBufferInt8On(mem.LineCompanion, r.d, q8), int64(len(q8)))
		sb := track(NewBufferFloatsOn(mem.LineCompanion, r.d, sc), int64(len(sc))*4)
		return wb, sb, nil
	}

	d := &residentMTP{
		r:               r,
		geo:             geo,
		rhalf:           len(geo.InvFreq),
		qDim:            qDim,
		kvDim:           kvDim,
		preFCNormEmb:    slices.Clone(preEmb),
		preFCNormHidden: slices.Clone(preHid),
	}

	if d.fcW, d.fcS, err = upW8("fc", w.MTPFC(), geo.Hidden, 2*geo.Hidden); err != nil {
		return nil, err
	}
	if d.qW, d.qS, err = upW8("q", lw.Q, qRows, geo.Hidden); err != nil {
		return nil, err
	}
	if d.kW, d.kS, err = upW8("k", lw.K, kvDim, geo.Hidden); err != nil {
		return nil, err
	}
	if d.vW, d.vS, err = upW8("v", lw.V, kvDim, geo.Hidden); err != nil {
		return nil, err
	}
	if d.oW, d.oS, err = upW8("o", lw.O, geo.Hidden, qDim); err != nil {
		return nil, err
	}
	if d.gateW, d.gateS, err = upW8("gate", lw.Gate, geo.Intermediate, geo.Hidden); err != nil {
		return nil, err
	}
	if d.upW, d.upS, err = upW8("up", lw.Up, geo.Intermediate, geo.Hidden); err != nil {
		return nil, err
	}
	if d.downW, d.downS, err = upW8("down", lw.Down, geo.Hidden, geo.Intermediate); err != nil {
		return nil, err
	}

	d.inputNorm = upF32(lw.InputNorm)
	if len(lw.QNorm) > 0 {
		d.qNorm = upF32(lw.QNorm)
		d.kNorm = upF32(lw.KNorm)
	}
	d.postAttnNorm = upF32(lw.PostAttnNorm)
	d.finalNorm = upF32(finalNorm)

	invF32 := make([]float32, len(geo.InvFreq))
	for i, v := range geo.InvFreq {
		invF32[i] = float32(v)
	}
	d.invF = upF32(invF32)
	d.zeroSink = upF32(make([]float32, geo.NumHeads))

	var addOne uint32
	if geo.RMSAddOne {
		addOne = 1
	}
	argP := min(max((r.V+255)/256, 1), max((r.V+7)/8, 1))
	d.argP = argP
	d.uH = upU32(uint32(geo.Hidden))
	d.u2H = upU32(uint32(2 * geo.Hidden))
	d.uNH = upU32(uint32(geo.NumHeads))
	d.uNKV = upU32(uint32(geo.NumKVHeads))
	d.uHD = upU32(uint32(geo.HeadDim))
	d.uQDim = upU32(uint32(qDim))
	d.uKVDim = upU32(uint32(kvDim))
	d.uQTotal = upU32(uint32(geo.NumHeads * d.rhalf))
	d.uKTotal = upU32(uint32(geo.NumKVHeads * d.rhalf))
	d.uRHalf = upU32(uint32(d.rhalf))
	d.uInter = upU32(uint32(geo.Intermediate))
	d.uEps = upF32([]float32{float32(geo.NormEps)})
	d.uAddOne = upU32(addOne)
	d.uScale = upF32([]float32{float32(1.0 / math.Sqrt(float64(geo.HeadDim)))})
	d.uOneF32 = upF32([]float32{1.0})
	d.uZeroU32 = upU32(0)
	d.uActSiLU = upU32(1) // ACT_SILU in decode_mlp.metal
	d.uV = upU32(uint32(r.V))
	d.uArgP = upU32(uint32(argP))

	d.weightBytes = totalBytes
	return d, nil
}

func (d *residentMTP) Reset() {
	d.pos = 0
}

func (d *residentMTP) Truncate(pos int) {
	if pos < 0 {
		pos = 0
	}
	if pos < d.pos {
		d.pos = pos
	}
}

func (d *residentMTP) Pos() int {
	return d.pos
}

func (d *residentMTP) DeviceBytes() int64 {
	return d.weightBytes + d.kvBytes + d.scratchBytes
}

func (d *residentMTP) ensureKV(need int) (err error) {
	if need <= d.kvCap {
		return nil
	}
	if need > metalCtxCapMax {
		return dresident.ErrMTPSpanLimit
	}
	c := max(d.kvCap, kvmgr.BlockRows)
	for c < need {
		c *= 2
	}
	if c > metalCtxCapMax {
		c = metalCtxCapMax
	}
	// Align up to kvmgr.BlockRows (64) so identity block table covers every slot cleanly.
	if rem := c % kvmgr.BlockRows; rem != 0 {
		c += kvmgr.BlockRows - rem
	}

	r := d.r
	var added []Buffer
	defer func() {
		if p := recover(); p != nil {
			for _, b := range added {
				r.d.ReleaseBuf(b)
			}
			mem.RepanicBug(p)
			err = fmt.Errorf("metal mtp: KV cache grow(%d) failed: %v", c, p)
		}
	}()
	track := func(b Buffer) Buffer {
		added = append(added, b)
		return b
	}

	nBlocks := c / kvmgr.BlockRows
	tab := make([]uint32, nBlocks)
	for i := range tab {
		tab[i] = uint32(i)
	}
	newKVT := track(NewBufferUint32sOn(mem.LineCompanion, r.d, tab))
	var newKC, newVC Buffer
	var kvBytes int64
	kvBytes += int64(nBlocks) * 4

	if r.kvF32 {
		nElems := c * d.kvDim
		newKC = track(r.d.NewBufferLenOn(mem.LineCompanion, nElems))
		newVC = track(r.d.NewBufferLenOn(mem.LineCompanion, nElems))
		kvBytes += 2 * int64(nElems) * 4
		if d.pos > 0 && d.kc != (Buffer{}) {
			copy(newKC.Floats()[:d.pos*d.kvDim], d.kc.Floats()[:d.pos*d.kvDim])
			copy(newVC.Floats()[:d.pos*d.kvDim], d.vc.Floats()[:d.pos*d.kvDim])
		}
	} else {
		nElems := c * d.kvDim
		newKC = track(NewBufferU16sOn(mem.LineCompanion, r.d, make([]uint16, nElems)))
		newVC = track(NewBufferU16sOn(mem.LineCompanion, r.d, make([]uint16, nElems)))
		kvBytes += 2 * int64(nElems) * 2
		if d.pos > 0 && d.kc != (Buffer{}) {
			copy(newKC.U16s()[:d.pos*d.kvDim], d.kc.U16s()[:d.pos*d.kvDim])
			copy(newVC.U16s()[:d.pos*d.kvDim], d.vc.U16s()[:d.pos*d.kvDim])
		}
	}

	for _, old := range []Buffer{d.kc, d.vc, d.kvt} {
		if old != (Buffer{}) {
			r.d.ReleaseBuf(old)
		}
	}
	d.kc, d.vc, d.kvt = newKC, newVC, newKVT
	d.kvCap = c
	d.kvBytes = kvBytes
	return nil
}

func (d *residentMTP) ensureScratch(rows int) (err error) {
	if rows > mtpChunkRows {
		rows = mtpChunkRows
	}
	if rows <= d.scrCap {
		return nil
	}
	c := max(d.scrCap, 4)
	for c < rows {
		c *= 2
	}
	if c > mtpChunkRows {
		c = mtpChunkRows
	}

	r := d.r
	H := d.geo.Hidden
	inter := d.geo.Intermediate
	var added []Buffer
	defer func() {
		if p := recover(); p != nil {
			for _, b := range added {
				r.d.ReleaseBuf(b)
			}
			mem.RepanicBug(p)
			err = fmt.Errorf("metal mtp: scratch grow(%d) failed: %v", c, p)
		}
	}()
	track := func(b Buffer) Buffer {
		added = append(added, b)
		return b
	}

	if d.x == (Buffer{}) {
		var baseBytes int64
		allocF32 := func(n int) Buffer {
			baseBytes += int64(n) * 4
			return track(r.d.NewBufferLenOn(mem.LineCompanion, n))
		}
		allocBytes := func(n int) Buffer {
			baseBytes += int64(n)
			return track(r.d.NewBufferBytesOn(mem.LineCompanion, n))
		}
		fcQ := allocBytes(2 * H)
		fcC := allocF32(1)
		x := allocF32(H)
		aq := allocBytes(H)
		aSc := allocF32(1)
		var qg, gate Buffer
		if d.geo.GatedAttn {
			qg = allocF32(2 * d.qDim)
			gate = allocF32(d.qDim)
		}
		qkv := allocF32(d.qDim + 2*d.kvDim)
		ctx := allocF32(d.qDim)
		cq := allocBytes(d.qDim)
		cSc := allocF32(1)
		mq := allocBytes(H)
		mSc := allocF32(1)
		gBuf := allocF32(inter)
		uBuf := allocF32(inter)
		dq := allocBytes(inter)
		dSc := allocF32(1)

		d.fcQ, d.fcC, d.x, d.aq, d.aSc = fcQ, fcC, x, aq, aSc
		d.qg, d.gate, d.qkv, d.ctx = qg, gate, qkv, ctx
		d.cq, d.cSc, d.mq, d.mSc = cq, cSc, mq, mSc
		d.gBuf, d.uBuf, d.dq, d.dSc = gBuf, uBuf, dq, dSc
		d.scratchBytes += baseBytes
		added = nil
	}

	newFCIn := track(r.d.NewBufferLenOn(mem.LineCompanion, c*2*H))
	held := len(d.uPos)
	newUPos := make([]Buffer, c-held)
	newUNKeys := make([]Buffer, c-held)
	for i := range c - held {
		newUPos[i] = track(NewBufferU32On(mem.LineCompanion, r.d, 0))
		newUNKeys[i] = track(NewBufferU32On(mem.LineCompanion, r.d, 0))
	}
	if d.fcIn != (Buffer{}) {
		r.d.ReleaseBuf(d.fcIn)
		d.scratchBytes -= int64(d.scrCap) * int64(2*H) * 4
	}
	d.fcIn = newFCIn
	d.uPos = append(d.uPos, newUPos...)
	d.uNKeys = append(d.uNKeys, newUNKeys...)
	d.scratchBytes += int64(c)*int64(2*H)*4 + int64(c-held)*8
	d.scrCap = c
	return nil
}

// StepArgmax advances the MTP head over len(embs) consecutive rows starting at startPos,
// fusing each row's (emb, hidden) pair through the single transformer block, updating the MTP
// KV cache, and running the target's shared LM head and argmax on the final row only.
func (d *residentMTP) StepArgmax(embs, hiddens [][]float32, startPos int) (int, error) {
	id, _, err := d.step(embs, hiddens, startPos, false)
	return id, err
}

// stepLogits is StepArgmax returning the final row's full logits vector alongside its argmax.
// Used by parity tests to measure GPU-vs-CPU cosine similarity without changing the production path.
func (d *residentMTP) stepLogits(embs, hiddens [][]float32, startPos int) (int, []float32, error) {
	return d.step(embs, hiddens, startPos, true)
}

func (d *residentMTP) step(embs, hiddens [][]float32, startPos int, wantLogits bool) (int, []float32, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	n := len(embs)
	if n == 0 || n != len(hiddens) {
		return 0, nil, fmt.Errorf("metal mtp: invalid batch sizes embs=%d hiddens=%d", len(embs), len(hiddens))
	}
	if startPos < 0 {
		return 0, nil, fmt.Errorf("metal mtp: negative startPos %d", startPos)
	}
	H := d.geo.Hidden
	for i := range n {
		if len(embs[i]) != H || len(hiddens[i]) != H {
			return 0, nil, fmt.Errorf("metal mtp: row %d lengths (%d, %d) != hidden %d", i, len(embs[i]), len(hiddens[i]), H)
		}
	}
	if startPos+n > metalCtxCapMax {
		return 0, nil, dresident.ErrMTPSpanLimit
	}

	d.r.stopExec()
	if err := d.ensureKV(startPos + n); err != nil {
		return 0, nil, err
	}
	if err := d.ensureScratch(min(n, mtpChunkRows)); err != nil {
		return 0, nil, err
	}

	var id int
	var logits []float32
	for off := 0; off < n; off += mtpChunkRows {
		end := min(off+mtpChunkRows, n)
		runHead := end == n
		var err error
		id, logits, err = d.stepChunk(embs[off:end], hiddens[off:end], startPos+off, runHead, wantLogits)
		if err != nil {
			return 0, nil, err
		}
		d.pos = startPos + end
	}
	return id, logits, nil
}

func (d *residentMTP) stepChunk(embs, hiddens [][]float32, startPos int, runHead, wantLogits bool) (int, []float32, error) {
	r := d.r
	H := d.geo.Hidden
	nH := d.geo.NumHeads
	nKV := d.geo.NumKVHeads
	inter := d.geo.Intermediate
	n := len(embs)

	fcInFloats := d.fcIn.Floats()
	for m := range n {
		embDst := fcInFloats[m*2*H : m*2*H+H]
		hidDst := fcInFloats[m*2*H+H : (m+1)*2*H]
		copy(embDst, embs[m])
		copy(hidDst, hiddens[m])
		normact.RMS(embDst, d.preFCNormEmb, 1, H, d.geo.NormEps, d.geo.RMSAddOne)
		normact.RMS(hidDst, d.preFCNormHidden, 1, H, d.geo.NormEps, d.geo.RMSAddOne)
		d.uPos[m].SetU32(uint32(startPos + m))
		d.uNKeys[m].SetU32(uint32(startPos + m + 1))
	}

	qRows := d.qDim
	if d.geo.GatedAttn {
		qRows = 2 * d.qDim
	}
	ropeTotal := (nH + nKV) * d.rhalf

	e := r.q.Begin()
	for m := range n {
		// Fuse pre-normed [emb || hidden] through fc [H, 2*H] into d.x.
		e.Dispatch(r.pQv, 256, 256, d.fcIn.At(m*2*H*4), d.fcQ, d.fcC, d.u2H)
		e.Dispatch(r.pW8Body, H*32, 32, d.fcW, d.fcS, d.fcQ, d.fcC, d.x, d.u2H)

		// Pre-attention RMSNorm -> Q, K, V projections.
		e.Dispatch(r.pRms, tgReduceNorm, tgReduceNorm, d.x, d.inputNorm, d.aq, d.aSc, d.uH, d.uEps, d.uAddOne)
		if d.geo.GatedAttn {
			e.Dispatch(r.pW8Body, qRows*32, 32, d.qW, d.qS, d.aq, d.aSc, d.qg, d.uH)
			e.Dispatch(r.pDnQSplit, d.qDim, 256, d.qg, d.qkv, d.gate, d.uQDim, d.uHD)
		} else {
			e.Dispatch(r.pW8Body, qRows*32, 32, d.qW, d.qS, d.aq, d.aSc, d.qkv, d.uH)
		}
		e.Dispatch(r.pW8Body, d.kvDim*32, 32, d.kW, d.kS, d.aq, d.aSc, d.qkv.At(d.qDim*4), d.uH)
		e.Dispatch(r.pW8Body, d.kvDim*32, 32, d.vW, d.vS, d.aq, d.aSc, d.qkv.At((d.qDim+d.kvDim)*4), d.uH)

		// Optional QK-RMSNorm, RoPE, KV store, and causal attention.
		if d.qNorm != (Buffer{}) {
			e.Dispatch(r.pQKNorm, (nH+nKV)*tgReduceAttn, tgReduceAttn,
				d.qkv, d.qNorm, d.kNorm, d.uNH, d.uNKV, d.uHD, d.uQDim, d.uEps, d.uAddOne)
		}
		e.Dispatch(r.pRope2, ropeTotal, 256,
			d.qkv, d.invF, d.uHD, d.uPos[m], d.uQTotal, d.uKTotal, d.uRHalf, d.uOneF32, d.uQDim, d.uOneF32)
		e.Dispatch(r.pKv, d.kvDim, 256,
			d.qkv.At(d.qDim*4), d.qkv.At((d.qDim+d.kvDim)*4),
			d.kc, d.vc, d.uKVDim, d.uPos[m], d.kvt)
		e.Dispatch(r.pAttn, nH*tgReduceAttn, tgReduceAttn,
			d.qkv, d.kc, d.vc, d.ctx,
			d.uNH, d.uNKV, d.uHD, d.uNKeys[m], d.uScale, d.uZeroU32, d.zeroSink, d.uZeroU32, d.kvt)
		if d.geo.GatedAttn {
			e.Dispatch(r.pDnAttnGate, d.qDim, 256, d.ctx, d.gate, d.uQDim)
		}

		// O projection + residual add.
		e.Dispatch(r.pQv, 256, 256, d.ctx, d.cq, d.cSc, d.uQDim)
		e.Dispatch(r.pW8BodyResid, H*32, 32, d.oW, d.oS, d.cq, d.cSc, d.x, d.uQDim)

		// Post-attention RMSNorm + SwiGLU MLP + residual add.
		e.Dispatch(r.pRms, tgReduceNorm, tgReduceNorm, d.x, d.postAttnNorm, d.mq, d.mSc, d.uH, d.uEps, d.uAddOne)
		e.Dispatch(r.pW8Body, inter*32, 32, d.gateW, d.gateS, d.mq, d.mSc, d.gBuf, d.uH)
		e.Dispatch(r.pW8Body, inter*32, 32, d.upW, d.upS, d.mq, d.mSc, d.uBuf, d.uH)
		e.Dispatch(r.pSw, 256, 256, d.gBuf, d.uBuf, d.dq, d.dSc, d.uInter, d.uActSiLU)
		e.Dispatch(r.pW8BodyResid, H*32, 32, d.downW, d.downS, d.dq, d.dSc, d.x, d.uInter)
	}

	if runHead {
		e.Dispatch(r.pRms, tgReduceNorm, tgReduceNorm, d.x, d.finalNorm, d.aq, d.aSc, d.uH, d.uEps, d.uAddOne)
		if wantLogits || r.V%8 != 0 {
			e.Dispatch(r.pGemvW8, r.V*32, 32, d.aq, d.aSc, r.lmW, r.lmS, r.logits, r.uH)
			e.Dispatch(r.pArgRowsPart, d.argP*256, 256, r.logits, r.part, d.uV, d.uArgP)
			e.Dispatch(r.pArgFinish, 256, 256, r.part, r.tok, d.uArgP)
		} else {
			e.Dispatch(r.pGemvW8Amax, r.V*32, 256, d.aq, d.aSc, r.lmW, r.lmS, r.part, r.uH)
			e.Dispatch(r.pArgFinish, 256, 256, r.part, r.tok, r.uP)
		}
	}
	e.End()

	r.recordExecErr(e.Err())
	if err := r.takeExecErr(); err != nil {
		return 0, nil, err
	}
	if !runHead {
		return 0, nil, nil
	}
	id := headID(r.tok.U32(), r.V)
	if wantLogits {
		lg := slices.Clone(r.logits.Floats()[:r.V])
		r.transformLogits(lg)
		return argmaxF32(lg), lg, nil
	}
	return id, nil, nil
}
