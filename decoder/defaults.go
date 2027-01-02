package decoder

// DefaultOptions is the Options goinfer-chat and goinfer-serve load with when no flag is given: int4 weights, the
// per-family KV cache precision, an int4 embedding below 1B parameters, the backend "auto" picks, and the GPU lanes the
// binaries enable. Start from it and change fields, rather than from a zero Options, to answer as the server does at
// temperature 0 (docs/use-from-go.md § "Answering as the server does" lists each field).
//
// Two values follow the backend in the binaries and not here, since "auto" is resolved only by Load. Knobs carries
// GOINFER_AMD64_ROW4=1, which the binaries set only on the CPU: on amd64 it also builds a row4 copy of the int4 weights
// for a GPU load's CPU fallback, so a caller naming a GPU backend deletes it. On Metal the binaries turn EmbedInt4 off.
// Each call returns a new Knobs map. loadflags.TestDefaultOptions_matchesLoadflagsResolve holds this to the flags.
func DefaultOptions() Options {
	return Options{
		Backend:                "auto",
		Quant:                  "int4",
		KVQuant:                "auto",
		KVPrecision:            "auto",
		EmbedInt4:              true,
		EmbedInt4Default:       true,
		NativeExperts:          true,
		NativeExpertsDefault:   true,
		MoECacheExpertsDefault: true,
		MoEWidePrefill:         true,
		FlashDecodeHD96:        true,
		FlashDecodeHD96Default: true,
		ResidentMoEStep:        true,
		ResidentWindowedKV:     true,
		Knobs:                  &Knobs{"GOINFER_AMD64_ROW4": "1", "GOINFER_CPU_FAST_ATTENTION": "1"},
	}
}
