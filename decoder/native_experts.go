package decoder

import "github.com/townsendmerino/goinfer/internal/runtime/wbuild"

// NativeExpertsFor resolves Options.NativeExperts for src (wbuild.NativeExpertsFor).
func NativeExpertsFor(src string, opts Options) bool {
	return wbuild.NativeExpertsFor(src, opts.Backend, opts.Quant, opts.NativeExperts, opts.NativeExpertsDefault, OpenGGUFMmap)
}

// resolveNativeExperts settles the options that keep a GGUF's low-bit blocks, and refuses them where they cannot run.
func resolveNativeExperts(src string, opts *Options) error {
	opts.NativeExperts, opts.NativeExpertsDefault = NativeExpertsFor(src, *opts), false
	return wbuild.CheckNativeLoad(src, opts.Backend, opts.Quant, opts.StreamWeights, opts.NativeExperts, opts.NativeDense)
}
