//go:build cuda

package cuda

import (
	"encoding/binary"
	"math"
	"sync"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// cpuMisses has the host CPU compute a routed layer's experts that miss the expert cache, while their copies into the
// cache run on dmaQ and nothing in this visit waits for them. The card computes only the hits, naming each slot through
// ident instead of the per-token slot table (a table copy would queue behind the expert copies), and adds the CPU's
// weighted sum, which it reads from page-locked memory. A hit on a slot whose copy may still be running waits for it.
//
// The CPU reads the page-locked expert bytes as they are: the packed words permute weights only within each block of
// eight columns, so the activation is permuted the same way (wpack.NibblePos).
type cpuMisses struct {
	on      bool
	experts uint64 // computed on the CPU

	in, scale, wgt *HostBuffer[uint8]    // the layer's int8 MoE input, its scale and the routing weights, read back with the route
	sum            *gpu.MappedHostBuffer // [hidden] float32, added into the residual
	ident          Buffer                // ident[s] = s

	slotEv [][]gpu.Event // [layer][slot], recorded on dmaQ after the slot's copies
	busy   [][]bool      // [layer][slot]: a copy into the slot may still be running
	nBusy  int

	q       linalg.ActQ // the layer's input, permuted into the packed words' column order
	mask    []bool      // [rank]: computed on the CPU this visit
	workers []cpuExpert // [rank]
	wg      sync.WaitGroup
	started int // experts started this visit

	minMisses int          // fewer misses than this in a visit take the card's path
	nat       nativeMisses // Inkling 2's low-bit experts (moe_cpumiss_native.go)
}

// cpuExpert is one rank's CPU scratch.
type cpuExpert struct {
	ws     linalg.Workspace
	gateUp []float32   // [2·moeInter]
	act    linalg.ActQ // silu(gate)·up, quantized as glu_quant does and permuted
	out    []float32   // [hidden]
}

// SetCPUMissesForTest switches the CPU path on or off between forwards. It returns false, changing nothing, for a load
// it cannot serve (cpuMissesEligible).
func (r *cudaResident) SetCPUMissesForTest(on bool) bool {
	ok := true
	if err := r.do(func() error {
		if !on {
			r.cpu.on = false
			return r.drainCPUCopies()
		}
		if !r.cpuMissesEligible() {
			ok = false
			return nil
		}
		if err := r.initCPUMisses(); err != nil {
			return err
		}
		r.cpu.on = true
		return nil
	}); err != nil {
		return false
	}
	return ok
}

// enableCPUMisses turns the CPU path on for a load that asked for it (Options.MoECPUMisses), or says that it cannot serve
// the load. It runs on the executor.
func (r *cudaResident) enableCPUMisses() error {
	if !r.cpuMissesEligible() {
		logs.Warnf("cuda: --moe-cpu-misses is not used: it needs --moe-cache-experts' overlap path, without CUDA graphs, over int4 SiLU experts or Inkling 2 experts kept as the GGUF's low-bit blocks (--native-experts)")
		return nil
	}
	if err := r.initCPUMisses(); err != nil {
		return err
	}
	r.cpu.on = true
	if r.cpu.nat.on {
		logs.Infof("cuda: the CPU computes a layer's experts that miss the expert cache when %d or more of them do (--moe-cpu-misses)", r.cpu.minMisses)
	} else {
		logs.Infof("cuda: the CPU computes the experts that miss the expert cache (--moe-cpu-misses)")
	}
	return nil
}

// cpuMissesEligible is whether the CPU path computes what the card would: the overlap path over a plain int4 SiLU MoE in
// goinfer's own packing, its experts in page-locked host memory, or over Inkling 2's native experts (nativeMissesEligible).
func (r *cudaResident) cpuMissesEligible() bool {
	if r.ink != nil {
		return r.nativeMissesEligible()
	}
	if !r.overlap || r.evMiss == nil || r.graphs || !r.moe || r.gemma4Moe || r.floatAct ||
		r.gptOssSw != (Pipeline{}) || r.act != int32(program.ActSiLU) || r.moeInter%8 != 0 || r.hidden%8 != 0 {
		return false
	}
	routed := false
	for i := range r.layers {
		L := &r.layers[i]
		if !L.isMoE {
			continue
		}
		for _, w := range []*cudaWQ{&L.expGU, &L.expDown} {
			if w.kind != "int4" || w.srcW == nil || w.srcS == nil || w.giw != nil || w.native || w.perExpertS == 0 {
				return false
			}
		}
		routed = true
	}
	return routed
}

// initCPUMisses builds the path's buffers and events once. It runs on the executor.
func (r *cudaResident) initCPUMisses() error {
	c := &r.cpu
	if c.sum != nil || c.nat.on {
		return nil
	}
	defer r.onLine(mem.LineScratch)()
	if r.ink != nil {
		return r.initNativeMisses()
	}
	c.minMisses = 1
	var err error
	if c.in, err = gpu.NewHostBufferOn[uint8](r.dev, mem.LineScratch, r.hidden); err != nil {
		return err
	}
	if c.scale, err = gpu.NewHostBufferOn[uint8](r.dev, mem.LineScratch, 4); err != nil {
		return err
	}
	if c.wgt, err = gpu.NewHostBufferOn[uint8](r.dev, mem.LineScratch, 4*r.topK); err != nil {
		return err
	}
	if err = r.initCPUSlots(); err != nil {
		return err
	}
	c.q = linalg.ActQ{Q: make([]int8, r.hidden), S: make([]float32, 1), M: 1, K: r.hidden}
	c.mask = make([]bool, r.topK)
	c.workers = make([]cpuExpert, r.topK)
	for j := range c.workers {
		w := &c.workers[j]
		w.ws.SetThreshold(cpuengine.Int4ParThreshold)
		w.gateUp = make([]float32, 2*r.moeInter)
		w.act = linalg.ActQ{Q: make([]int8, r.moeInter), S: make([]float32, 1), M: 1, K: r.moeInter}
		w.out = make([]float32, r.hidden)
	}
	c.sum, err = r.dev.NewMappedHostBufferOn(mem.LineScratch, 4*r.hidden)
	return err
}

// initCPUSlots sizes the slot identity table (the int4 path's) and the per-slot copy events to r.cacheSlots; a resize calls it
// again, after drainCPUCopies.
func (r *cudaResident) initCPUSlots() error {
	defer r.onLine(mem.LineScratch)()
	c := &r.cpu
	if c.ident != (Buffer{}) {
		r.dev.ReleaseBuf(c.ident)
	}
	var err error
	if r.ink == nil {
		if c.ident, err = r.uploadSlotTable(r.au32); err != nil {
			return err
		}
	}
	if c.slotEv == nil {
		c.slotEv, c.busy = make([][]gpu.Event, len(r.layers)), make([][]bool, len(r.layers))
	}
	for i := range r.layers {
		if !r.layers[i].isMoE {
			continue
		}
		for len(c.slotEv[i]) < r.cacheSlots {
			ev, e := r.dev.NewEvent()
			if e != nil {
				return e
			}
			c.slotEv[i] = append(c.slotEv[i], ev)
		}
		c.busy[i] = make([]bool, r.cacheSlots)
	}
	return nil
}

// recordCPUInputs reads back, with the route, what a CPU expert needs. recordRouted calls it before its event.
func (r *cudaResident) recordCPUInputs() error {
	c := &r.cpu
	if c.nat.on {
		if e := r.stream.DownloadAsync(c.in, r.ink.ffIn, 4*r.hidden); e != nil {
			return e
		}
		return r.stream.DownloadAsync(c.wgt, r.rWgt, 4*r.topK)
	}
	if e := r.stream.DownloadAsync(c.in, r.mq, r.hidden); e != nil {
		return e
	}
	if e := r.stream.DownloadAsync(c.scale, r.mSc, 4); e != nil {
		return e
	}
	return r.stream.DownloadAsync(c.wgt, r.rWgt, 4*r.topK)
}

// startCPUExpert computes expert e of layer L for rank j on its own goroutine. The first call of a visit permutes the
// layer's input into the packed words' column order.
func (r *cudaResident) startCPUExpert(L *cudaLayer, j, e int) {
	c := &r.cpu
	if c.started == 0 {
		in := c.in.Slice()
		for i := range r.hidden {
			c.q.Q[i&^7+wpack.NibblePos(i&7)] = int8(in[i])
		}
		c.q.S[0] = math.Float32frombits(binary.LittleEndian.Uint32(c.scale.Slice()))
	}
	c.started++
	c.experts++
	c.mask[j] = true
	w := &c.workers[j]
	gu, down := packedExpert(&L.expGU, e, 2*r.moeInter, r.hidden), packedExpert(&L.expDown, e, r.hidden, r.moeInter)
	inter := r.moeInter
	c.wg.Go(func() {
		gu.MatmulBTW4A8PreInto(&w.ws, &c.q, w.gateUp, 1)
		act := w.gateUp[:inter]
		cpuengine.Swiglu(act, w.gateUp[inter:])
		quantizePermuted(act, &w.act)
		down.MatmulBTW4A8PreInto(&w.ws, &w.act, w.out, 1)
	})
}

// packedExpert views expert e of a page-locked int4 stack as a rows × cols weight over the packed words and f16 scales.
func packedExpert(w *cudaWQ, e, rows, cols int) linalg.WeightMat {
	nW, nS := 4*w.perExpertW, w.perExpertS
	b := w.srcW.Bytes()[e*nW : (e+1)*nW]
	s := w.srcS.Bytes()[e*2*nS : (e+1)*2*nS]
	group := cols / (nS / rows)
	m, _ := linalg.WrapInt4(b, unsafe.Slice((*uint16)(unsafe.Pointer(&s[0])), nS), rows, cols, group, linalg.LayoutCanonical)
	return m
}

// quantizePermuted quantizes act to int8 with one scale, max|act|/127, rounding to even as glu_quant does, and stores
// it in the packed words' column order.
func quantizePermuted(act []float32, q *linalg.ActQ) {
	var ma float32
	for _, v := range act {
		ma = max(ma, float32(math.Abs(float64(v))))
	}
	sc := ma / 127
	var inv float32
	if sc > 0 {
		inv = 1 / sc
	}
	q.S[0] = sc
	for i, v := range act {
		x := math.RoundToEven(float64(float32(v * inv)))
		q.Q[i&^7+wpack.NibblePos(i&7)] = int8(max(-127, min(127, x)))
	}
}

// addCPUExperts waits for the visit's CPU experts, sums them by their routing weights and adds the sum into x.
func (r *cudaResident) addCPUExperts(x Buffer) error {
	c := &r.cpu
	c.wg.Wait()
	wgt := c.wgt.Slice()
	out := unsafe.Slice((*float32)(unsafe.Pointer(&c.sum.Bytes()[0])), r.hidden)
	clear(out)
	for j := range r.topK {
		if !c.mask[j] {
			continue
		}
		wj := math.Float32frombits(binary.LittleEndian.Uint32(wgt[4*j:]))
		for i, v := range c.workers[j].out {
			out[i] += wj * v
		}
	}
	return r.launch(r.fRes, g1cfg(r.hidden, 256), Arg(x), Arg(c.sum.Buffer()), gpu.ArgValue(int32(r.hidden)))
}

// queueCPUCopies copies expert e into slot of layer L on dmaQ and marks the slot busy; nothing waits for it here.
func (r *cudaResident) queueCPUCopies(L *cudaLayer, e, slot int) error {
	if err := r.dmaExpertSlot(&L.expGU, e, slot); err != nil {
		return err
	}
	if err := r.dmaExpertSlot(&L.expDown, e, slot); err != nil {
		return err
	}
	c := &r.cpu
	if err := r.dmaQ.Record(c.slotEv[L.idx][slot]); err != nil {
		return err
	}
	if !c.busy[L.idx][slot] {
		c.busy[L.idx][slot], c.nBusy = true, c.nBusy+1
	}
	return nil
}

// waitSlot orders r.stream after any copy still running into slot of layer l.
func (r *cudaResident) waitSlot(l, slot int) error {
	c := &r.cpu
	if c.nBusy == 0 || !c.busy[l][slot] {
		return nil
	}
	c.busy[l][slot], c.nBusy = false, c.nBusy-1
	return r.stream.Wait(c.slotEv[l][slot])
}

// drainCPUCopies waits for every copy the CPU path left running. Anything else that writes or frees the expert slots, or
// unpins their sources, calls it first.
func (r *cudaResident) drainCPUCopies() error {
	c := &r.cpu
	if c.nBusy == 0 {
		return nil
	}
	if err := r.dmaQ.Sync(); err != nil {
		return err
	}
	for _, b := range c.busy {
		clear(b)
	}
	c.nBusy = 0
	return nil
}
