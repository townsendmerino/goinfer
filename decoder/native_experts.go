package decoder

import (
	"fmt"
	"strings"
)

// checkNativeExpertsLoad refuses Options.NativeExperts where its weights could not run: on a source other than a .gguf
// (a .giw or safetensors holds no GGUF blocks), on a backend other than the CPU and CUDA (no other device kernel reads the
// native kinds), and with Quant q4k, whose mapping is released after the resident build while the native experts alias it.
func checkNativeExpertsLoad(src string, opts Options) error {
	switch {
	case !opts.NativeExperts:
		return nil
	case !strings.HasSuffix(src, ".gguf"):
		return fmt.Errorf("decoder: NativeExperts keeps a GGUF's low-bit expert blocks, so it needs a .gguf (got %s)", src)
	case opts.Backend != "" && opts.Backend != "cpu" && opts.Backend != "cuda":
		return fmt.Errorf("decoder: NativeExperts runs on the cpu and cuda backends only (got Backend %q)", opts.Backend)
	case opts.Quant == "q4k":
		return fmt.Errorf("decoder: NativeExperts does not combine with Quant q4k; use int8, int4 or f32 for the other tensors")
	}
	return nil
}
