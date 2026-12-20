//go:build cuda

package cuda

import (
	"encoding/binary"
	"math"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/inkling2"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// nativeMisses is the CPU path over Inkling 2's native low-bit experts (native_experts.go). The CPU reads the same mapped GGUF
// blocks the slots fill from, with the layer's float32 input, and writes each rank's weighted output into that rank's row of
// moeDown, where the card's own kernel would have written it: the sum over ranks runs on the card in its usual order.
//
// The copies of the CPU's experts are issued after the card's hits are launched and while the CPU computes, because a copy
// from pageable memory holds the launching thread.
type nativeMisses struct {
	on     bool
	h      []float32             // [hidden]: the layer's input
	rows   *gpu.MappedHostBuffer // [topK][hidden] float32
	slots  *gpu.MappedHostBuffer // [topK] uint32: the visit's slot table, read by the card without a copy
	queued []queuedExpert        // admitted this visit, not copied yet
}

type queuedExpert struct{ expert, slot int }

// nativeMissMin is how many of a visit's experts must miss before the CPU computes them. Below it the card waits for the
// copies, as it does without the CPU path: one expert alone takes the CPU longer than its copy takes.
const nativeMissMin = 2

// nativeMissesEligible is whether every routed stack is Inkling 2's native one, filled from the mapping, on the overlap path.
func (r *cudaResident) nativeMissesEligible() bool {
	if !r.overlap || r.evMiss == nil || r.graphs || r.ink == nil || r.topK > 8 {
		return false
	}
	routed := false
	for i := range r.layers {
		L := &r.layers[i]
		if !L.isMoE {
			continue
		}
		for _, s := range []struct {
			w   *cudaWQ
			per int
		}{{&L.expGU, 2}, {&L.expDown, 1}} {
			if L.expCache == nil || !s.w.native || s.w.giw == nil || s.w.giw.per != s.per || len(s.w.giw.scale) != r.nE {
				return false
			}
		}
		routed = true
	}
	return routed
}

// initNativeMisses builds the native path's host buffers. It runs on the executor, once (initCPUMisses).
func (r *cudaResident) initNativeMisses() error {
	c := &r.cpu
	var err error
	if c.in, err = gpu.NewHostBufferOn[uint8](r.dev, mem.LineScratch, 4*r.hidden); err != nil {
		return err
	}
	if c.wgt, err = gpu.NewHostBufferOn[uint8](r.dev, mem.LineScratch, 4*r.topK); err != nil {
		return err
	}
	if err = r.initCPUSlots(); err != nil {
		return err
	}
	inter := r.ink.params.moeInter
	c.mask = make([]bool, r.topK)
	c.workers = make([]cpuExpert, r.topK)
	for j := range c.workers {
		c.workers[j].gateUp = make([]float32, 2*inter)
	}
	c.nat.h = make([]float32, r.hidden)
	if c.nat.rows, err = r.dev.NewMappedHostBufferOn(mem.LineScratch, 4*r.topK*r.hidden); err != nil {
		return err
	}
	if c.nat.slots, err = r.dev.NewMappedHostBufferOn(mem.LineScratch, 4*r.topK); err != nil {
		return err
	}
	c.minMisses, c.nat.on = nativeMissMin, true
	return nil
}

// nativeExpert views member i of expert e in a native stack: the mapped blocks with the expert's output scale.
func nativeExpert(w *cudaWQ, nE, e, i int) (linalg.WeightMat, error) {
	return linalg.WrapGGML(linalg.Kind(w.kind), w.giw.w[e*w.giw.per+i].Bytes(), w.N/nE/w.giw.per, w.K, w.giw.scale[e])
}

// startNativeExpert computes expert e of layer L for rank j on its own goroutine, and queues its copy into slot.
func (r *cudaResident) startNativeExpert(L *cudaLayer, j, e, slot int) error {
	c := &r.cpu
	gate, err := nativeExpert(&L.expGU, r.nE, e, 0)
	if err != nil {
		return err
	}
	up, err := nativeExpert(&L.expGU, r.nE, e, 1)
	if err != nil {
		return err
	}
	down, err := nativeExpert(&L.expDown, r.nE, e, 0)
	if err != nil {
		return err
	}
	if c.started == 0 {
		in := c.in.Slice()
		for i := range c.nat.h {
			c.nat.h[i] = math.Float32frombits(binary.LittleEndian.Uint32(in[4*i:]))
		}
	}
	c.started++
	c.experts++
	c.mask[j] = true
	c.nat.queued = append(c.nat.queued, queuedExpert{e, slot})
	p, h := r.ink.params, c.nat.h
	w, inter := &c.workers[j], p.moeInter
	wgt := math.Float32frombits(binary.LittleEndian.Uint32(c.wgt.Slice()[4*j:]))
	out := unsafe.Slice((*float32)(unsafe.Pointer(&c.nat.rows.Bytes()[4*j*r.hidden])), r.hidden)
	c.wg.Go(func() {
		g, u := w.gateUp[:inter], w.gateUp[inter:]
		gate.MatmulBTInto(&w.ws, h, g, 1)
		up.MatmulBTInto(&w.ws, h, u, 1)
		inkling2.Situ(g, u, float64(p.situBeta), float64(p.situUp))
		down.MatmulBTInto(&w.ws, g, out, 1)
		for i := range out {
			out[i] *= wgt
		}
	})
	return nil
}

// writeNativeSlots writes the visit's slot table where the card's launches read it. The last visit's launches have finished
// with it: this visit's route event follows them on r.stream.
func (r *cudaResident) writeNativeSlots() {
	b := r.cpu.nat.slots.Bytes()
	for j, s := range r.hostSlot[:r.topK] {
		binary.LittleEndian.PutUint32(b[4*j:], s)
	}
}

// copyNativeMisses issues the queued copies.
func (r *cudaResident) copyNativeMisses(L *cudaLayer) error {
	n := &r.cpu.nat
	for len(n.queued) > 0 {
		q := n.queued[0]
		if err := r.queueCPUCopies(L, q.expert, q.slot); err != nil {
			return err
		}
		n.queued = n.queued[1:]
	}
	n.queued = n.queued[:0]
	return nil
}

// dropNativeMisses takes back the slot claims of copies a failed visit never issued.
func (r *cudaResident) dropNativeMisses(L *cudaLayer) {
	n := &r.cpu.nat
	for _, q := range n.queued {
		L.expCache.Unadmit(q.slot, uint32(q.expert))
	}
	n.queued = n.queued[:0]
}

// addNativeMisses waits for the visit's CPU experts and puts each one's output into its rank's row of moeDown.
func (r *cudaResident) addNativeMisses() error {
	c, H := &r.cpu, r.hidden
	c.wg.Wait()
	for j := range r.topK {
		if !c.mask[j] {
			continue
		}
		if err := r.launch(r.ink.pCopy, g1cfg(H, 256), Arg(c.nat.rows.Buffer().At(4*j*H)), Arg(r.ink.moeDown.At(4*j*H)), gpu.ArgValue(int32(H))); err != nil {
			return err
		}
	}
	return nil
}
