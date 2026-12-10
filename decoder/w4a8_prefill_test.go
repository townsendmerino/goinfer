package decoder

import (
	"github.com/townsendmerino/aikit/v2/linalg"
	"math/rand"
	"testing"
)

// TestMatmulInt4_MConsistent verifies the int4 weight matmul gives bit-identical per-row results at M=1 (decode) and at
// every M from 2 to 41 (prefill). That holds because both run the W4A8 integer kernel (weightmat.go), whose dot product for
// a given (row, output) is independent of M, so the match is exact: the self-contained gate for the prefill→W4A8 switch and
// the removal of the prefill↔decode numerics seam. M is swept because a batched tile takes rows in blocks and a block's
// kernel is not the M=1 kernel: 41 rows are two blocks of 16, one of 8 and a leftover row, with every smaller count on the
// way. The second shape is not square, so an activation stride taken for a weight stride shows.
func TestMatmulInt4_MConsistent(t *testing.T) {
	const maxM = 41
	for _, dim := range [][2]int{{64, 64}, {96, 160}} { // multiples of int4GroupSize (32)
		rows, cols := dim[0], dim[1]
		rng := rand.New(rand.NewSource(1))
		uni := func(n int) []float32 {
			s := make([]float32, n)
			for i := range s {
				s[i] = rng.Float32()*2 - 1
			}
			return s
		}
		w := linalg.WrapF32(uni(rows*cols), rows, cols)
		w = quantizeWM(w, quantInt4)
		if w.Kind() != "int4" {
			t.Fatal("weights did not quantize to int4")
		}

		a := uni(maxM * cols)
		decode := make([]float32, maxM*rows)
		for i := range maxM {
			matmul(nil, &w, a[i*cols:(i+1)*cols], decode[i*rows:(i+1)*rows], 1) // M=1
		}
		for M := 2; M <= maxM; M++ {
			prefill := make([]float32, M*rows)
			matmul(nil, &w, a[:M*cols], prefill, M) // the int4 path doesn't touch the backend
			for i := range M {
				for j := range rows {
					if prefill[i*rows+j] != decode[i*rows+j] {
						t.Fatalf("%dx%d row %d out %d: prefill(M=%d)=%v != decode(M=1)=%v — int4 matmul not M-consistent",
							rows, cols, i, j, M, prefill[i*rows+j], decode[i*rows+j])
					}
				}
			}
		}
	}
}
