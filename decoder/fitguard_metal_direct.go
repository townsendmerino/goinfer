package decoder

import (
	"github.com/townsendmerino/aikit/v2/gguf"

	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

// metalDirectQ4K is memprice.MetalDirectQ4K for a load of g, the .gguf at path, under opts: zero for any load but a q4k one that
// goes resident on Metal straight from the file.
func metalDirectQ4K(path string, g *gguf.GGUFFile, cfg *Config, quant quantMode, opts Options) memprice.MetalDirectBytes {
	if quant != quantQ4K || opts.Backend != "metal" || opts.StreamWeights || opts.SidecarFor != "" ||
		!buildDemandFor(cfg, opts, 0, 0, false).Resident {
		return memprice.MetalDirectBytes{}
	}
	arch, _, err := resolveArchitecture(new(*cfg))
	if err != nil {
		return memprice.MetalDirectBytes{}
	}
	kv, _ := ResolveKV("metal", arch, opts)
	// A split file has no shared mapping to bind (openGGUFForWeights), and the knob turns binding off.
	shards, err := GGUFShards(path)
	binds := err == nil && len(shards) == 1 && loadKnob(opts, "GOINFER_METAL_ALIAS") != "0"
	return memprice.MetalDirectQ4K(g, arch, wbuild.IsDenseProj, wbuild.GGUFQKPermuted(arch.Name), binds, kv == kvPrecF16)
}
