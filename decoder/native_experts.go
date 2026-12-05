package decoder

import "fmt"

// checkNativeExpertsLoad refuses Options.NativeExperts where its weights could not run: off the CPU backend (no resident
// or device kernel reads the native kinds) and with Quant q4k, whose mapping is released after the resident build while
// the native experts alias it.
func checkNativeExpertsLoad(opts Options, q quantMode) error {
	if !opts.NativeExperts {
		return nil
	}
	if opts.Backend != "" && opts.Backend != "cpu" {
		return fmt.Errorf("decoder: NativeExperts runs on the cpu backend only (got Backend %q)", opts.Backend)
	}
	if q == quantQ4K {
		return fmt.Errorf("decoder: NativeExperts does not combine with Quant q4k; use int8, int4 or f32 for the other tensors")
	}
	return nil
}
