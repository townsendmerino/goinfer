package specdecode

// VerifyScoper is what EnterVerify asks of a resident.
type VerifyScoper interface {
	// ArgmaxVerifyIsDecode reports that the argmax-only verify runs each row with the kernels a single-token step runs at its depth.
	ArgmaxVerifyIsDecode() bool
	EnterExactAttention() (leave func())
}

// EnterVerify holds the exact-attention scope for one n-gram generation and returns its release. A greedy, untraced generation verifies
// only through the argmax-only verify; a sampled or traced one needs whole rows, which another verify computes. When the argmax-only
// verify already runs decode's kernels no scope is held for it: the scope would move the generation off plain decode's numerics, and
// hold every other sequence on the resident off them too.
func EnterVerify(rt VerifyScoper, sampled, traced bool) (leave func()) {
	if !sampled && !traced && rt.ArgmaxVerifyIsDecode() {
		return func() {}
	}
	return rt.EnterExactAttention()
}
