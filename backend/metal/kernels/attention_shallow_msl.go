package kernels

// attention_shallow's fixed threadgroup shape: ShallowAttnThreads threads a query head, in simdgroups of ShallowAttnSIMD lanes. The
// kernel indexes its threadgroup memory by it, so a pipeline that offers neither must not be dispatched.
const (
	ShallowAttnSIMD    = 32
	ShallowAttnThreads = 1024
)
