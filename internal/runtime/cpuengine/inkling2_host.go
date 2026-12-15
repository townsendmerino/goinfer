package cpuengine

import (
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// inkling2Host is the engine side of an Inkling 2 visit (inkling2.Host): the backend's matmul, the cache's KV rows, and
// the expert pager that keeps routed experts resident within budget.
type inkling2Host struct {
	be    Backend
	cache *Cache
	pager ExpertPager
}

func (h inkling2Host) MatVec(w *linalg.WeightMat, x, dst []float32) { Matmul(h.be, w, x, dst, 1) }

// AppendKV stores visit l's row and returns the visit's history as f32 rows. An f16 cache's rows are widened into the decode
// scratch (DequantGlobalLayer), so the visit attends exactly the values the cache holds; under Seams.KVRoundF16 the f32 path
// rounds the row first, the f16 exactness gate's reference.
func (h inkling2Host) AppendKV(l int, k, v []float32) (keys, vals []float32, stride, n int) {
	c, kvDim := h.cache, len(k)
	if c.Seams.KVRoundF16 {
		roundF16InPlace(k)
		roundF16InPlace(v)
	}
	c.Append(l, k, v)
	n = c.StoredRows(l, kvDim)
	if c.Quant == KVQF16 {
		if c.Scr != nil {
			keys, vals = c.Scr.LocalBufs(n * kvDim)
		} else {
			keys, vals = make([]float32, n*kvDim), make([]float32, n*kvDim)
		}
		return keys, vals, kvDim, c.DequantGlobalLayer(l, kvDim, keys, vals)
	}
	keys, vals, stride = c.LayerRows(l, kvDim)
	return keys, vals, stride, n
}

func (h inkling2Host) LockExperts(lw *darch.LayerWeights, idx []int) func() {
	if h.pager == nil {
		return nil
	}
	h.pager.Lock()
	for _, e := range idx {
		h.pager.Touch(unsafe.Pointer(&lw.Experts[e]))
	}
	return h.pager.Unlock
}
