package arch

import "fmt"

// CUDAPer32Decline is why CUDA cannot run an architecture resident with per-32 activation scales, "" when it can. The scales
// (Options.ActQuantGroup, and every q4k load) are implemented for the plain dense RMSNorm path; every other path's kernels read one
// scale per vector. It reads the architecture alone, so CUDA's build and a default chosen from a file's header get one answer.
func (a *Architecture) CUDAPer32Decline() string {
	switch {
	case a.Inkling2 != nil:
		return "per-32 activations: the Inkling 2 path is not implemented"
	case a.Qwen4 != nil:
		return "per-32 activations: the Qwen4-MoE path is not implemented"
	case a.MoE != nil:
		return "per-32 activations: the MoE expert/router kernels read per-vector activation scales"
	case a.MLA != nil:
		return "per-32 activations: the MLA path is not implemented"
	case a.Gemma4 != nil:
		return "per-32 activations: the Gemma 4 path is not implemented"
	case a.Qwen35 != nil:
		return "per-32 activations: the Gated DeltaNet path is not implemented"
	case a.LFM2 != nil:
		return "per-32 activations: the short-conv path is not implemented"
	case a.Norm != NormRMS, a.NormPlacement == NormPostOnly, a.NormPlacement == NormParallel:
		return "per-32 activations: LayerNorm / post-norm-only / parallel-block families are not implemented"
	case a.HiddenDim%32 != 0 || a.IntermediateDim%32 != 0:
		return fmt.Sprintf("per-32 activations need hidden (%d) and FFN width (%d) to be multiples of 32", a.HiddenDim, a.IntermediateDim)
	}
	return ""
}
