//go:build darwin

package metal

import (
	"fmt"

	"github.com/townsendmerino/goinfer/backend/metal/kernels"
)

// attnShallowState holds decode's attention below the attention_fa floor (attention_shallow) and its batched-step form, by head
// dim: index 0 is 64, 1 is 128. A pipeline is zero where no layer of the model takes the kernel or the GPU cannot run its group shape.
type attnShallowState struct {
	pAttnShallow, pAttnShallowRows [2]Pipeline
	// encRowNKeys is the key count of the row a multi-row verify is encoding, 0 otherwise. A verify leaves curNKeys at 0 to stay off
	// attention_fa, whose split uniform it does not bind per row, and names its row here so that it runs decode's kernel below the floor.
	encRowNKeys int
}

// attnShallowIndex is head dim hd's index in attnShallowState's pipelines, or -1 where attention_shallow has no instantiation.
func attnShallowIndex(hd int) int {
	switch hd {
	case 64:
		return 0
	case 128:
		return 1
	}
	return -1
}

// bindAttnShallow binds attention_shallow for the head dims of the layers that can take it, whether or not decodeAttnFA is on (as
// attention_fa's pipelines are). It runs once the layers are built.
func (b *residentBuild) bindAttnShallow() {
	r := b.r
	for l := range r.layers {
		if !r.attnOnlineSoftmaxLayer(l) {
			continue
		}
		hd := r.layers[l].geom.hd
		i := attnShallowIndex(hd)
		if i < 0 || r.pAttnShallow[i] != (Pipeline{}) {
			continue
		}
		one, rows := b.pipe(fmt.Sprintf("attention_shallow_hd%d", hd)), b.pipe(fmt.Sprintf("mc3_attention_shallow_rows_hd%d", hd))
		if attnShallowFits(one) && attnShallowFits(rows) {
			r.pAttnShallow[i], r.pAttnShallowRows[i] = one, rows
		}
	}
}

// attnShallowFits reports whether the GPU runs p in attention_shallow's fixed group shape.
func attnShallowFits(p Pipeline) bool {
	return p.ThreadExecutionWidth() == kernels.ShallowAttnSIMD && p.MaxTotalThreads() >= kernels.ShallowAttnThreads
}

// attnOnlineSoftmaxLayer reports whether layer l is in the family decode's running-softmax kernels (attention_fa and
// attention_shallow) serve: dense attention over f16 K/V with no window, sink, score cap, gate, adapter or second norm.
func (r *resident) attnOnlineSoftmaxLayer(l int) bool {
	if r.sandwich || r.postOnly || r.parallelBlock || r.attnSink || r.kvI8 || r.kvF32 || r.attnSoftcap != 0 || r.loraLayers != nil {
		return false
	}
	L := &r.layers[l]
	return L.geom != nil && L.moe == nil && L.g4moe == nil && !L.recurrent() && !L.qGate && L.window == 0
}

// attnShallowDepth reports whether a command buffer running at nKeys keys is at attention_shallow's depths: below the floor
// where attention_fa takes over. 0 means the depth is unknown, which stays on the per-query-head kernel.
func (r *resident) attnShallowDepth(nKeys int) bool { return nKeys > 0 && nKeys < r.attnFAFloor() }

// canUseAttnShallowAt reports whether layer l attends with attention_shallow at nKeys keys. Unlike canUseAttnFAAt it does not read
// the exact-attention scope: every path a speculative generation runs a position through (decode, the batched step, ForwardBatch
// and forwardVerifyArgmax) takes this kernel at the same depths, so a verified position still scores exactly as a decoded one.
func (r *resident) canUseAttnShallowAt(l, nKeys int) bool {
	return r.attnShallowDepth(nKeys) && r.attnShallowLayer(l)
}

// attnShallowLayer is canUseAttnShallowAt's answer at every depth below the floor.
func (r *resident) attnShallowLayer(l int) bool {
	if !r.decodeAttnFA || !r.attnOnlineSoftmaxLayer(l) {
		return false
	}
	i := attnShallowIndex(r.layers[l].geom.hd)
	return i >= 0 && r.pAttnShallow[i] != (Pipeline{})
}

// attnShallowNKeys is the key count attnCore plans attention_shallow for: a multi-row verify's row, else planNKeys.
func (r *resident) attnShallowNKeys() int {
	if r.encRowNKeys > 0 {
		return r.encRowNKeys
	}
	return r.planNKeys()
}
