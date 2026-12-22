//go:build cuda

package cuda

import (
	"fmt"
	"math"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

// mtpChunkRows caps the row batch size of StepArgmax during prompt prefill so MTP scratch
// stays bounded to a few megabytes regardless of prompt length. Decode rounds pass 1 or 2 rows.
const mtpChunkRows = 64

// residentMTP is a single-layer built-in MTP draft head living on the target's CUDA device.
// It shares the target's stream, kernels, and LM head weights (r.lmW) so each k=1 draft step
// runs one layer plus a single-row head GEMV and 4-byte argmax readback with zero extra vocab
// buffer allocation.
type residentMTP struct {
	r   *cudaResident
	geo resident.MTPGeometry

	eps    float32
	addOne int32
	rhalf  int
	scale  float32

	// Host copies of the tiny [H] pre-FC norm weights for fused host-side pre-FC norm + concat.
	preFCNormEmb    []float32
	preFCNormHidden []float32
	concatHost      []float32

	// Device weights (int8 W8A8 via planWeight + f32 norms / RoPE invFreq).
	fc           cudaWQ
	inputNorm    Buffer
	q, k, v, o   cudaWQ
	qNorm, kNorm Buffer
	postAttnNorm Buffer
	gateP, upP   cudaWQ
	downP        cudaWQ
	finalNorm    Buffer
	invF         Buffer

	// Single-layer causal KV cache matching the target resident's KV precision (f32, f16, or i8).
	kc, vc   Buffer
	ksc, vsc Buffer // int8 KV scales when r.kvI8
	kvt      Buffer // identity block table
	kvCap    int
	pos      int

	// Reusable chunk scratch (grown with release-before-grow up to mtpChunkRows).
	scrCap     int
	fcIn       Buffer
	fcQ, fcSc  Buffer
	x          Buffer
	aq, aSc    Buffer
	qg, gate   Buffer
	qB, kB, vB Buffer
	cctx       Buffer
	cq, cSc    Buffer
	mq, mSc    Buffer
	gBuf, uBuf Buffer
	dq, dSc    Buffer

	weightBytes  int64
	kvBytes      int64
	scratchBytes int64
}

var _ resident.MTPDrafter = (*residentMTP)(nil)

// MTPHostAvailable reports whether this CUDA resident can host a built-in GPU-resident MTP head.
func (r *cudaResident) MTPHostAvailable() bool {
	if !r.prefillReady || r.eModel || r.pairwiseRoPE || r.layerNorm {
		return false
	}
	if r.actG32 {
		return r.prefillG32Ready && r.bW8G32Rows != (Pipeline{})
	}
	return r.bW8 != (Pipeline{})
}

// AttachMTPDrafter uploads a built-in single-layer MTP draft head onto this resident's CUDA
// device, quantizing its projection matrices to int8 (W8A8) via planWeight so it works on both
// standard and per-32 activation builds across f32, f16, and int8 KV precisions.
func (r *cudaResident) AttachMTPDrafter(w resident.MTPWeights) (resident.MTPDrafter, error) {
	if w == nil {
		return nil, fmt.Errorf("cuda mtp: nil weights")
	}
	if !r.MTPHostAvailable() {
		return nil, fmt.Errorf("cuda mtp: resident configuration does not support GPU-resident MTP")
	}
	geo := w.MTPGeometry()
	if geo.Hidden != r.hidden {
		return nil, fmt.Errorf("cuda mtp: hidden %d != target hidden %d", geo.Hidden, r.hidden)
	}
	if geo.HeadDim <= 0 || geo.NumHeads <= 0 || geo.NumKVHeads <= 0 || geo.NumHeads%geo.NumKVHeads != 0 {
		return nil, fmt.Errorf("cuda mtp: invalid attention geometry (nH=%d nKV=%d hd=%d)", geo.NumHeads, geo.NumKVHeads, geo.HeadDim)
	}
	if geo.Intermediate <= 0 || len(geo.InvFreq) == 0 {
		return nil, fmt.Errorf("cuda mtp: invalid MLP or RoPE geometry (inter=%d invFreq=%d)", geo.Intermediate, len(geo.InvFreq))
	}
	if geo.GatedAttn && (r.dnQSplit == (Pipeline{}) || r.dnAttnGate == (Pipeline{})) {
		return nil, fmt.Errorf("cuda mtp: gated attention kernels are not loaded on this resident")
	}
	qDim := geo.NumHeads * geo.HeadDim
	kvDim := geo.NumKVHeads * geo.HeadDim
	if r.actG32 && (geo.Hidden%32 != 0 || qDim%32 != 0 || geo.Intermediate%32 != 0) {
		return nil, fmt.Errorf("cuda mtp: per-32 activations require dims divisible by 32 (H=%d qDim=%d inter=%d)", geo.Hidden, qDim, geo.Intermediate)
	}
	if r.kvI8 && (kvDim%4 != 0 || r.kv8Store == (Pipeline{})) {
		return nil, fmt.Errorf("cuda mtp: int8 KV store unavailable or kvDim %d not divisible by 4", kvDim)
	}
	if r.kvF16 && kvDim%2 != 0 {
		return nil, fmt.Errorf("cuda mtp: f16 KV requires even kvDim, got %d", kvDim)
	}

	preEmb, preHid := w.MTPPreFCNorms()
	if len(preEmb) != geo.Hidden || len(preHid) != geo.Hidden {
		return nil, fmt.Errorf("cuda mtp: pre-FC norm lengths (%d, %d) != hidden %d", len(preEmb), len(preHid), geo.Hidden)
	}

	var addOne int32
	if geo.RMSAddOne {
		addOne = 1
	}
	d := &residentMTP{
		r:               r,
		geo:             geo,
		eps:             float32(geo.NormEps),
		addOne:          addOne,
		rhalf:           len(geo.InvFreq),
		scale:           float32(1.0 / math.Sqrt(float64(geo.HeadDim))),
		preFCNormEmb:    slices.Clone(preEmb),
		preFCNormHidden: slices.Clone(preHid),
	}

	setupBefore := r.setupErr
	err := r.doOn(mem.LineCompanion, func() error {
		upMat := func(name string, m *linalg.WeightMat) (cudaWQ, error) {
			if m == nil {
				return cudaWQ{}, fmt.Errorf("cuda mtp: missing weight %s", name)
			}
			hw, e := planWeight(m)
			if e != nil {
				return cudaWQ{}, fmt.Errorf("cuda mtp: pack %s: %w", name, e)
			}
			wq := r.upW(hw)
			d.weightBytes += int64(wq.W.Len()+wq.ws.Len()+wq.ws16.Len()) * 4
			return wq, nil
		}
		upVec := func(v []float32) Buffer {
			if len(v) == 0 {
				return Buffer{}
			}
			b := r.up32(v)
			d.weightBytes += int64(b.Len()) * 4
			return b
		}

		var e error
		if d.fc, e = upMat("fc", w.MTPFC()); e != nil {
			return e
		}
		lw := w.MTPLayer()
		d.inputNorm = upVec(lw.InputNorm)
		if d.q, e = upMat("q_proj", lw.Q); e != nil {
			return e
		}
		if d.k, e = upMat("k_proj", lw.K); e != nil {
			return e
		}
		if d.v, e = upMat("v_proj", lw.V); e != nil {
			return e
		}
		if d.o, e = upMat("o_proj", lw.O); e != nil {
			return e
		}
		d.qNorm = upVec(lw.QNorm)
		d.kNorm = upVec(lw.KNorm)
		d.postAttnNorm = upVec(lw.PostAttnNorm)
		if d.gateP, e = upMat("gate_proj", lw.Gate); e != nil {
			return e
		}
		if d.upP, e = upMat("up_proj", lw.Up); e != nil {
			return e
		}
		if d.downP, e = upMat("down_proj", lw.Down); e != nil {
			return e
		}
		d.finalNorm = upVec(w.MTPFinalNorm())

		inv := make([]float32, len(geo.InvFreq))
		for i, v := range geo.InvFreq {
			inv[i] = float32(v)
		}
		d.invF = upVec(inv)
		r.pk = nil
		return r.stream.Sync()
	})
	if err != nil {
		return nil, err
	}
	if r.setupErr != nil && r.setupErr != setupBefore {
		return nil, fmt.Errorf("cuda mtp: weight upload failed: %w", r.setupErr)
	}
	return d, nil
}

func (d *residentMTP) Reset() { d.pos = 0 }

func (d *residentMTP) Truncate(pos int) {
	if pos < 0 {
		pos = 0
	}
	if pos < d.pos {
		d.pos = pos
	}
}

func (d *residentMTP) Pos() int           { return d.pos }
func (d *residentMTP) DeviceBytes() int64 { return d.weightBytes + d.kvBytes + d.scratchBytes }

func (d *residentMTP) ensureKV(need int) error {
	if need <= d.kvCap {
		return nil
	}
	if d.pos > 0 {
		return fmt.Errorf("cuda mtp: KV cache grew past capacity mid-sequence (%d > %d)", need, d.kvCap)
	}
	r := d.r
	kvDim := d.geo.NumKVHeads * d.geo.HeadDim
	capRows := max(r.ctxCap, need+512)
	blocks := kvmgr.BlocksFor(capRows)
	capRows = blocks * kvmgr.BlockRows
	switch {
	case r.kvI8:
		d.kc = r.ai(capRows * kvDim / 4)
		d.vc = r.ai(capRows * kvDim / 4)
		d.ksc = r.af(capRows * d.geo.NumKVHeads)
		d.vsc = r.af(capRows * d.geo.NumKVHeads)
		d.kvBytes = int64(d.kc.Len()+d.vc.Len()+d.ksc.Len()+d.vsc.Len()) * 4
	case r.kvF16:
		d.kc = r.ai(capRows * kvDim / 2)
		d.vc = r.ai(capRows * kvDim / 2)
		d.kvBytes = int64(d.kc.Len()+d.vc.Len()) * 4
	default:
		d.kc = r.af(capRows * kvDim)
		d.vc = r.af(capRows * kvDim)
		d.kvBytes = int64(d.kc.Len()+d.vc.Len()) * 4
	}
	ids := make([]int32, blocks)
	for i := range ids {
		ids[i] = int32(i)
	}
	d.kvt = r.ai(len(ids))
	d.kvBytes += int64(d.kvt.Len()) * 4
	if err := gpu.Upload(d.kvt, ids); err != nil {
		return err
	}
	d.kvCap = capRows
	return nil
}

func (d *residentMTP) ensureScratch(rows int) {
	if rows <= d.scrCap {
		return
	}
	r := d.r
	if d.scrCap > 0 {
		for _, b := range []Buffer{
			d.fcIn, d.fcQ, d.fcSc, d.x, d.aq, d.aSc, d.qB, d.kB, d.vB,
			d.cctx, d.cq, d.cSc, d.mq, d.mSc, d.gBuf, d.uBuf, d.dq, d.dSc,
		} {
			r.dev.ReleaseBuf(b)
		}
		if d.geo.GatedAttn {
			r.dev.ReleaseBuf(d.qg)
			r.dev.ReleaseBuf(d.gate)
		}
	}
	h := d.geo.Hidden
	qDim := d.geo.NumHeads * d.geo.HeadDim
	kvDim := d.geo.NumKVHeads * d.geo.HeadDim
	inter := d.geo.Intermediate

	d.fcIn = r.af(rows * 2 * h)
	d.fcQ = r.ai(rows * (2 * h / 4))
	d.fcSc = r.af(rows * r.actScaleLen(2*h))
	d.x = r.af(rows * h)
	d.aq = r.ai(rows * (h / 4))
	d.aSc = r.af(rows * r.actScaleLen(h))
	d.qB = r.af(rows * qDim)
	d.kB = r.af(rows * kvDim)
	d.vB = r.af(rows * kvDim)
	if d.geo.GatedAttn {
		d.qg = r.af(rows * 2 * qDim)
		d.gate = r.af(rows * qDim)
	}
	d.cctx = r.af(rows * qDim)
	d.cq = r.ai(rows * (qDim / 4))
	d.cSc = r.af(rows * r.actScaleLen(qDim))
	d.mq = r.ai(rows * (h / 4))
	d.mSc = r.af(rows * r.actScaleLen(h))
	d.gBuf = r.af(rows * inter)
	d.uBuf = r.af(rows * inter)
	d.dq = r.ai(rows * (inter / 4))
	d.dSc = r.af(rows * r.actScaleLen(inter))
	d.scrCap = rows

	var elems int64
	for _, b := range []Buffer{
		d.fcIn, d.fcQ, d.fcSc, d.x, d.aq, d.aSc, d.qB, d.kB, d.vB,
		d.qg, d.gate, d.cctx, d.cq, d.cSc, d.mq, d.mSc, d.gBuf, d.uBuf, d.dq, d.dSc,
	} {
		elems += int64(b.Len())
	}
	d.scratchBytes = elems * 4
}

// StepArgmax advances the MTP head over len(embs) consecutive rows starting at startPos and
// returns the argmax token id from the last row via the target's shared LM head.
func (d *residentMTP) StepArgmax(embs, hiddens [][]float32, startPos int) (int, error) {
	total := len(embs)
	if total == 0 || len(hiddens) != total {
		return 0, fmt.Errorf("cuda mtp: invalid batch (embs=%d hiddens=%d)", len(embs), len(hiddens))
	}
	if startPos < 0 {
		return 0, fmt.Errorf("cuda mtp: negative startPos %d", startPos)
	}
	h := d.geo.Hidden
	for i := range total {
		if len(embs[i]) != h || len(hiddens[i]) != h {
			return 0, fmt.Errorf("cuda mtp: row %d width (%d, %d) != hidden %d", i, len(embs[i]), len(hiddens[i]), h)
		}
	}
	if splitKVRequired(startPos + total) {
		return 0, fmt.Errorf("cuda mtp: attended span %d exceeds single-block attention shared memory (%d B)",
			startPos+total, singleBlockAttnShmemLimit)
	}

	var id int
	err := d.r.doOn(mem.LineCompanion, func() error {
		if e := d.ensureKV(startPos + total); e != nil {
			return e
		}
		chunk := min(total, mtpChunkRows)
		d.ensureScratch(chunk)
		for lo := 0; lo < total; lo += mtpChunkRows {
			n := min(mtpChunkRows, total-lo)
			last := lo+n == total
			tok, e := d.runChunk(embs[lo:lo+n], hiddens[lo:lo+n], startPos+lo, last)
			if e != nil {
				return e
			}
			if last {
				id = tok
			}
		}
		d.pos = startPos + total
		return d.r.launchErr
	})
	if err != nil {
		return 0, err
	}
	return id, nil
}

func (d *residentMTP) runChunk(embs, hiddens [][]float32, startPos int, needArgmax bool) (int, error) {
	r := d.r
	geo := d.geo
	h, nH, nKV, hd, inter := geo.Hidden, geo.NumHeads, geo.NumKVHeads, geo.HeadDim, geo.Intermediate
	qDim := nH * hd
	n := len(embs)

	// 1. Pre-FC RMSNorm on [emb || hidden] per row on host, uploaded in one contiguous DMA.
	need := n * 2 * h
	if cap(d.concatHost) < need {
		d.concatHost = make([]float32, need)
	}
	concat := d.concatHost[:need]
	for m := range n {
		embDst := concat[m*2*h : m*2*h+h]
		hidDst := concat[m*2*h+h : (m+1)*2*h]
		copy(embDst, embs[m])
		copy(hidDst, hiddens[m])
		normact.RMS(embDst, d.preFCNormEmb, 1, h, geo.NormEps, geo.RMSAddOne)
		normact.RMS(hidDst, d.preFCNormHidden, 1, h, geo.NormEps, geo.RMSAddOne)
	}
	if e := gpu.Upload(d.fcIn, concat); e != nil {
		return 0, e
	}

	// 2. FC projection: [n, 2*H] -> [n, H].
	if e := r.launch(r.bQuant, LaunchConfig{GridX: uint32(n), GridY: 1, GridZ: 1,
		BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(d.fcIn), gpu.ArgValue(int32(2*h)), Arg(d.fcQ), Arg(d.fcSc), gpu.ArgValue(int32(n))); e != nil {
		return 0, e
	}
	if e := r.bGemvB(d.fc, d.fcQ, d.fcSc, ArgNull(), d.x, n, 0); e != nil {
		return 0, e
	}

	// 3. Attention sublayer: input norm -> Q/K/V -> optional Q/K norm -> RoPE + KV store -> causal GQA -> gate -> O proj.
	if e := r.launch(r.bRms, LaunchConfig{GridX: uint32(n), GridY: 1, GridZ: 1,
		BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32((256 + h) * 4)},
		Arg(d.x), Arg(d.inputNorm), gpu.ArgValue(int32(h)), gpu.ArgValue(d.eps), gpu.ArgValue(d.addOne),
		Arg(d.aq), Arg(d.aSc)); e != nil {
		return 0, e
	}
	if geo.GatedAttn {
		if e := r.bGemvB(d.q, d.aq, d.aSc, ArgNull(), d.qg, n, 0); e != nil {
			return 0, e
		}
		if e := r.launch(r.dnQSplit, g1cfg(n*qDim, 256),
			Arg(d.qg), Arg(d.qB), Arg(d.gate), gpu.ArgValue(int32(n*qDim)), gpu.ArgValue(int32(hd))); e != nil {
			return 0, e
		}
	} else if e := r.bGemvB(d.q, d.aq, d.aSc, ArgNull(), d.qB, n, 0); e != nil {
		return 0, e
	}
	if e := r.bGemvB(d.k, d.aq, d.aSc, ArgNull(), d.kB, n, 0); e != nil {
		return 0, e
	}
	if e := r.bGemvB(d.v, d.aq, d.aSc, ArgNull(), d.vB, n, 0); e != nil {
		return 0, e
	}
	if d.qNorm.Len() > 0 && d.kNorm.Len() > 0 {
		if e := r.launch(r.bQKN, LaunchConfig{GridX: uint32(nH + nKV), GridY: uint32(n), GridZ: 1,
			BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 8},
			Arg(d.qB), Arg(d.kB), Arg(d.qNorm), Arg(d.kNorm),
			gpu.ArgValue(int32(nH)), gpu.ArgValue(int32(nKV)), gpu.ArgValue(int32(hd)),
			gpu.ArgValue(d.eps), gpu.ArgValue(d.addOne), gpu.ArgValue(int32(n))); e != nil {
			return 0, e
		}
	}

	ropeN := nH*d.rhalf + nKV*d.rhalf + nKV*(hd-2*d.rhalf)
	if e := r.launch(r.bRopeKV, LaunchConfig{GridX: uint32((ropeN + 255) / 256), GridY: uint32(n), GridZ: 1,
		BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(d.qB), Arg(d.kB), Arg(d.vB), Arg(d.invF), Arg(d.kc), Arg(d.vc), Arg(d.kvt),
		gpu.ArgValue(int32(nH)), gpu.ArgValue(int32(nKV)), gpu.ArgValue(int32(hd)),
		gpu.ArgValue(int32(startPos)), gpu.ArgValue(int32(d.rhalf)), gpu.ArgValue(int32(n)),
		gpu.ArgValue(float32(1)), ArgNull()); e != nil {
		return 0, e
	}
	if r.kvI8 {
		if e := r.launch(r.kv8Store, LaunchConfig{GridX: uint32(nKV), GridY: uint32(n), GridZ: 1,
			BlockX: 32, BlockY: 1, BlockZ: 1},
			Arg(d.kB), Arg(d.vB), Arg(d.kc), Arg(d.vc), Arg(d.ksc), Arg(d.vsc), Arg(d.kvt),
			gpu.ArgValue(int32(nKV)), gpu.ArgValue(int32(hd)), gpu.ArgValue(int32(startPos)), gpu.ArgValue(int32(n))); e != nil {
			return 0, e
		}
	}

	maxNWin := startPos + n
	attnArgs := []gpu.KernelArg{
		Arg(d.qB), Arg(d.kc), Arg(d.vc), Arg(d.kvt),
		gpu.ArgValue(int32(nH)), gpu.ArgValue(int32(nKV)), gpu.ArgValue(int32(hd)),
		gpu.ArgValue(int32(startPos)), gpu.ArgValue(d.scale), gpu.ArgValue(int32(0)),
		gpu.ArgValue(int32(n)), Arg(d.cctx), ArgNull(),
	}
	if r.attnCap != 0 {
		attnArgs = append(attnArgs, gpu.ArgValue(float32(0)))
	}
	if r.kvI8 {
		attnArgs = append(attnArgs, Arg(d.ksc), Arg(d.vsc))
	}
	if e := r.launch(r.bAttn, LaunchConfig{GridX: uint32(nH), GridY: uint32(n), GridZ: 1,
		BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32((maxNWin + 128) * 4)}, attnArgs...); e != nil {
		return 0, e
	}
	if geo.GatedAttn {
		if e := r.launch(r.dnAttnGate, g1cfg(n*qDim, 256),
			Arg(d.cctx), Arg(d.gate), gpu.ArgValue(int32(n*qDim))); e != nil {
			return 0, e
		}
	}
	if e := r.launch(r.bQuant, LaunchConfig{GridX: uint32(n), GridY: 1, GridZ: 1,
		BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(d.cctx), gpu.ArgValue(int32(qDim)), Arg(d.cq), Arg(d.cSc), gpu.ArgValue(int32(n))); e != nil {
		return 0, e
	}
	if e := r.bGemvB(d.o, d.cq, d.cSc, ArgNull(), d.x, n, 1); e != nil {
		return 0, e
	}

	// 4. SwiGLU MLP + residual.
	if e := r.launch(r.bRms, LaunchConfig{GridX: uint32(n), GridY: 1, GridZ: 1,
		BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32((256 + h) * 4)},
		Arg(d.x), Arg(d.postAttnNorm), gpu.ArgValue(int32(h)), gpu.ArgValue(d.eps), gpu.ArgValue(d.addOne),
		Arg(d.mq), Arg(d.mSc)); e != nil {
		return 0, e
	}
	if e := r.bGemvB(d.gateP, d.mq, d.mSc, ArgNull(), d.gBuf, n, 0); e != nil {
		return 0, e
	}
	if e := r.bGemvB(d.upP, d.mq, d.mSc, ArgNull(), d.uBuf, n, 0); e != nil {
		return 0, e
	}
	if e := r.launch(r.bSw, LaunchConfig{GridX: uint32(n), GridY: 1, GridZ: 1,
		BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(d.gBuf), Arg(d.uBuf), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(inter)),
		gpu.ArgValue(int32(1)), Arg(d.dq), Arg(d.dSc), gpu.ArgValue(int32(n))); e != nil {
		return 0, e
	}
	if e := r.bGemvB(d.downP, d.dq, d.dSc, ArgNull(), d.x, n, 1); e != nil {
		return 0, e
	}

	if !needArgmax {
		return 0, nil
	}

	// 5. Final MTP RMSNorm + target's shared LM head + on-device argmax on the last row only.
	if e := r.copyF32(d.x.At((n-1)*h*4), r.x, h); e != nil {
		return 0, e
	}
	if e := r.launch(r.fRms, r.actCfg(256, (h+256)*4, h),
		Arg(r.x), Arg(d.finalNorm), gpu.ArgValue(int32(h)), gpu.ArgValue(d.eps), gpu.ArgValue(d.addOne),
		Arg(r.aq), Arg(r.aSc)); e != nil {
		return 0, e
	}
	if e := r.doG(r.lmW, r.aq, r.aSc, ArgNull(), r.logits, 0); e != nil {
		return 0, e
	}
	return r.argmaxPick(r.vocab)
}
