package decoder

import "github.com/townsendmerino/goinfer/internal/runtime/wbuild"

// NativeExpertsFor resolves Options.NativeExperts for src (wbuild.NativeExpertsFor).
func NativeExpertsFor(src string, opts Options) bool {
	return wbuild.NativeExpertsFor(src, opts.Backend, opts.Quant, opts.NativeExperts, opts.NativeExpertsDefault, OpenGGUFMmap)
}

func resolveNativeExperts(src string, opts *Options) error {
	opts.NativeExperts, opts.NativeExpertsDefault = NativeExpertsFor(src, *opts), false
	return wbuild.CheckNativeExpertsLoad(src, opts.Backend, opts.Quant, opts.NativeExperts)
}
