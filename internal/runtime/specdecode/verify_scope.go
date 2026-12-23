package specdecode

// VerifyScoper is what EnterVerify asks of a resident.
type VerifyScoper interface {
	// ArgmaxVerifyIsDecode reports that the argmax-only verify runs each row with the kernels a single-token step runs at its depth.
	ArgmaxVerifyIsDecode() bool
	EnterExactAttention() (leave func())
}

// EnterVerify holds the exact-attention scope for one n-gram generation and returns its release. argmaxOnly says that every verify of the
// generation is the argmax-only one (greedy, untraced). When that verify already runs decode's kernels no scope is held: it would move
// the generation off plain decode's numerics, and hold every other sequence on the resident off them too.
func EnterVerify(rt VerifyScoper, argmaxOnly bool) (leave func()) {
	if argmaxOnly && rt.ArgmaxVerifyIsDecode() {
		return func() {}
	}
	return rt.EnterExactAttention()
}
