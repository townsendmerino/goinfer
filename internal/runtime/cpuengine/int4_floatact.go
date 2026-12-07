package cpuengine

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// Int4FloatActMissed counts W4A8 batch calls made under a FloatActBackend: the float reference was not all float.
var Int4FloatActMissed atomic.Int64

// FloatActBackend wraps an engine's backend so every int4 projection run under it takes f32 activations (matmulInt4Float)
// instead of W4A8's int8 ones: the float-activation reference a device's float decode is held to. It carries the choice in the
// one per-model value every matmul already receives; the other quantized paths go to the wrapped backend unchanged, and a
// backend without one of them declines, as its absence would.
type FloatActBackend struct{ Backend }

// int4FloatAct reports whether be is a FloatActBackend.
func int4FloatAct(be Backend) bool {
	_, ok := be.(FloatActBackend)
	return ok
}

func (f FloatActBackend) MatmulW8A8(a []float32, bQ []int8, bScales []float32, dst []float32, M, K, N int) bool {
	qb, ok := f.Backend.(QuantBackend)
	return ok && qb.MatmulW8A8(a, bQ, bScales, dst, M, K, N)
}

func (f FloatActBackend) MatmulW8A8Batch(a []float32, M, K int, ops []linalg.BatchOp) bool {
	qb, ok := f.Backend.(QuantBatchBackend)
	return ok && qb.MatmulW8A8Batch(a, M, K, ops)
}

func (f FloatActBackend) MatmulW4A8(a []float32, bQ4 []byte, bScales16 []uint16, group int, dst []float32, M, K, N int) bool {
	qb, ok := f.Backend.(QuantBackend4)
	return ok && qb.MatmulW4A8(a, bQ4, bScales16, group, dst, M, K, N)
}

func (f FloatActBackend) MatmulW4A8Batch(a []float32, M, K, group int, ops []linalg.BatchOp) bool {
	qb, ok := f.Backend.(QuantBatchBackend4)
	return ok && qb.MatmulW4A8Batch(a, M, K, group, ops)
}

// matmulInt4Float is dst[M, rows] = a[M, cols] . w^T with w's int4 rows dequantized to f32 and a unrounded.
func matmulInt4Float(w *linalg.WeightMat, a, dst []float32, M int) {
	rows, cols := w.Rows(), w.Cols()
	workers := min(runtime.GOMAXPROCS(0), rows)
	var wg sync.WaitGroup
	for k := range workers {
		lo, hi := rows*k/workers, rows*(k+1)/workers
		wg.Go(func() {
			buf := make([]float32, cols)
			for r := lo; r < hi; r++ {
				w.Row(r, buf)
				for m := range M {
					dst[m*rows+r] = linalg.Dot(a[m*cols:(m+1)*cols], buf)
				}
			}
		})
	}
	wg.Wait()
}
