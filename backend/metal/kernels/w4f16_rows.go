package kernels

// W4F16RowsMax is the most activation rows one read of the weights serves in gemv_w4f16_qmv_{bias,resid,swiglu}_rows<M>: M runs from 2
// to it.
const W4F16RowsMax = 4

// W4F16RowRun is how many of a batched step's remaining rows the next dispatch takes: W4F16RowsMax at most, and never so many that
// one row is left to read the weights alone.
func W4F16RowRun(left int) int {
	if left == W4F16RowsMax+1 {
		return W4F16RowsMax - 1
	}
	return min(left, W4F16RowsMax)
}
