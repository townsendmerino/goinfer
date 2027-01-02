package config

// The shared loading flags' usage text. In a Setting's Help, {per-model} marks where serve names the
// flag's per-model override key and {serve-only} where serve adds its ServeHelp; chat drops both.

const ctxHelp = "GPU-resident KV capacity in positions{per-model}. 0 (default) keeps the backend default — on CUDA, " +
	"4096 with -fit=off, or up to 16384 (cuda/resident.go's fitDefaultCtx, shrunk to what the card's free VRAM actually admits " +
	"beside the requested KV slots) with -fit at its default of ON; on Metal the same rule against the Mac's memory budget (up to 16384, never " +
	"under 4096; 4096 with -fit=off or when MoE experts are paged; an explicit -ctx reaches 32768); on webgpu, the ceiling -kv's precision sets. " +
	"The real per-card ceiling is typically far higher and worth measuring for your model/quant " +
	"(an RTX 2070 SUPER 8GB ran a dense 7B at int4 fine at -ctx 20000, " +
	"refused at 24576). When set, the effective cap is min(model context window, this) and the KV it implies is " +
	"VRAM-checked AT LOAD: on CUDA a cap whose KV does not fit stops the load with an error naming the shortfall; if the whole " +
	"model can't build resident for any other reason, it loads on the CPU path instead — measured ~15x slower decode, same model/quant{serve-only}" +
	". On webgpu this LOWERS the backend cap when smaller; a value LARGER than the backend cap is ignored " +
	"rather than honoured, since those caps are proven-fit ceilings"

// ctxServeHelp is --ctx's serve-only clause.
const ctxServeHelp = " — unless -require-backend is set, which refuses to start the server instead. " +
	"That is a WHOLE-MODEL decision made once at load; a single request whose PROMPT exceeds the active cap is " +
	"rejected with a clean 400 context_length_exceeded, never silently moved to a slower path"

const backendHelp = "compute backend: auto | cpu | webgpu | cuda | metal (cgo-free native). " +
	"auto (the default) uses the first GPU backend in this binary that finds its device, cuda then metal, else the CPU, " +
	"and prints one line saying which; it never picks webgpu. metal is picked on Apple silicon only, for int4, q4k and eligible int8int8 models: " +
	"it re-quantizes other precisions to int4, so auto keeps those on the CPU (-backend metal runs them re-quantized). " +
	"cuda/metal support both dense and MoE architectures resident. cuda needs `-tags cuda`; metal's own submodule " +
	"entrypoints (goinfer/backend/metal/cmd/chat, goinfer/backend/metal/cmd/serve) are darwin-gated and need no build tag of their own. " +
	"On cuda/metal, GPU means fully resident, full stop — a model/arch that does not build the resident runner declines straight to CPU; neither backend has a partial \"staged\" GPU path. " +
	"The only bigger-than-the-card story on cuda is MoE expert streaming (-moe-cache-experts); webgpu is the one backend with a real staged (non-resident) path, for f32/int8/int8int8, plus int4 decode only (M=1; prefill still declines to CPU)."

const quantHelp = "  int4      W4A8 (int4 weights, int8 activations): fastest on every backend including\n" +
	"            Apple Silicon CPU (measured on an M1 Pro, 2026-08-24, docs/benchmarks.md: at or\n" +
	"            above int8int8's decode rate -- an earlier reading had int8int8 ~60%\n" +
	"            faster on Apple Silicon CPU, which was correct at the time but diagnosed a since-fixed LM\n" +
	"            head, not the W4A8 kernel). Lossier than int8\n" +
	"            (4-bit weights). Smallest on Apple Silicon (~0.56 bytes/element, single repacked copy on arm64),\n" +
	"            and THE DEFAULT on every backend; on non-VNNI amd64 the loader keeps a repacked second\n" +
	"            copy beside the canonical nibbles (~1.25 bytes/element against int8int8's ~1.02).\n" +
	"  int4mix   attn int8 + FFN int4 (GGUF only): near-int8 quality at below-int8 RAM.\n" +
	"  q4k       GGUF only (CPU, CUDA and Metal): the file's Q4_K tensors kept exactly as stored, every other\n" +
	"            tensor int8; per-32 int8 activations on the CPU and CUDA, none quantized on Metal. int4's size with\n" +
	"            int8-class quality on Q4_K_M files. THE DEFAULT for a Phi-3 or Phi-4 .gguf on those backends,\n" +
	"            whose activations per-vector int8 scales break.\n" +
	"  int8int8  W8A8 (int8 weights + int8 activations, native SDOT): higher accuracy than int4 (~1.02\n" +
	"            bytes/element; smaller than int4 only on non-VNNI amd64, see int4's note above).\n" +
	"            Metal itself consumes int4 directly (no re-pack to int8int8 needed to run resident there).\n" +
	"  int8      int8 weights with wider activations: between int8int8 and native.\n" +
	"  bf16      CPU ONLY (safetensors directories only): weights held as 16-bit bfloat16 and widened a tile at a time, so\n" +
	"            the result is bit-identical to f32 over a bf16 checkpoint at half f32's memory (qwen2.5-0.5b: 1.6 GB\n" +
	"            resident against 4.3 GB). f16 is the same for an IEEE half checkpoint. Not for a GPU backend, a .gguf or a .giw.\n" +
	"  \"\"        native (no quantization, f32): most accurate, largest, slowest.\n" +
	"All quantized modes (int4/int4mix/int8/int8int8) get batched CUDA prefill (fast TTFT); only native f32\n" +
	"falls back to the ~9x slower sequential prefill. A prequantized .giw model carries its own baked-in quant."

const kvHelp = "KV cache precision: auto (the default: the backend picks; on CUDA f16 for each family group whose quality gate cleared it, f32 for the rest with the reason in the banner (docs/kv-precision-matrix.md names which); f16 on Metal; on the CPU f16 for the families that use the batched attention kernel and for Inkling 2, f32 for the rest; f32 on WebGPU) | f32 (bit-exact) | f16 (lossy, half the KV bytes) | i8 (lossy, about a quarter). An explicit f32, f16 or i8 is delivered or the load refuses and says why (docs/kv-precision-matrix.md): today CUDA has f16 for the families the matrix lists (the llama-, Qwen-, Gemma-, Cohere-, Mistral-, Phi-3-, gpt-oss- and DeepSeek-style ones, and Inkling 2, whose looped Inkling-2-Mini auto also puts on f16; Nemotron-H, LFM2, GLM-OCR, Granite and the other residents keep f32) and i8 for the dense llama, Mistral, Qwen2, Qwen3 and Phi-3 families without a sliding window (opt-in, never an auto pick; measured: about f16's quality on a 7B at 8K keys, a measurable loss on a 1.5B at 3.9K; decode up to 28% slower than f16 at short context, prefill near f16's; other families refuse it), an MLA model on Metal keeps an f32 latent, and the CPU cache has f16 and i8 for the families that use the batched attention kernel, MoE included, and f16 for Inkling 2"

const streamWeightsHelp = "page model weights on demand out of an mmap'd .giw, capping resident RAM to -weight-cache instead of holding all weights: MoE expert demand-paging (run a 35B-A3B on ~16-20 GB) or dense per-layer streaming (run a model bigger than RAM). Bit-exact; trades RAM for fault latency. A plain .gguf is transparently transcoded to a sidecar .giw cache on first use (one-time). Also triggered automatically, without this flag, for a dense .gguf that does not fit resident RAM (--fit, default on) -- MoE is deliberately excluded from the automatic path (see --fit's help)"

const moeCacheExpertsHelp = "run a MoE model whose experts EXCEED VRAM/RAM: routed experts stream host→device per token instead of being held resident, so every expert still executes on the GPU (no CPU offload). Costs a per-token transfer; bit-identical to fully-resident. On CUDA and Metal this turns on automatically for a routed MoE whose experts do not fit resident VRAM/RAM, with the slot count auto-sized from free memory (up to 64 a layer on Metal) when --moe-cache-slots is not given (a MoE that fits stays resident); --moe-cache-experts=false declines such a model to the CPU path instead"

const moeCacheSlotsHelp = "per-layer expert slots to keep resident for a paged MoE model (CUDA: --moe-cache-experts; Metal: the GOINFER_METAL_MOE_SLOTS env var's replacement). On CUDA this is an UPPER BOUND: the runtime measures free VRAM and lowers it if the request does not fit, logging what it chose (\"C′ cache: … capping to N\"). On Metal an EXPLICIT value here is NOT auto-lowered — the request is used as given, and a model that does not fit at that count declines to the CPU path instead (the load-time memory guard, metal/backend.go). 0 keeps the built-in default: CUDA asks for all and auto-caps; Metal auto-sizes from free RAM, up to 64 a layer, when it pages (--moe-cache-experts, or by default when the experts do not fit resident), else every expert stays resident, unpaged. More slots ⇒ higher LRU hit rate ⇒ fewer per-token transfers, at more memory cost"

const moePagerHelp = "CPU backing mode for a .giw-paged MoE model's expert pager: mmap (advice-based, zero-copy, but on darwin MADV_DONTNEED is a no-op so the budget is NOT enforced — measured 2026-09-23 on a 35B-A3B MoE: ~4 GB of expert pages resident against a 1.5 GB budget) | pool (owned-buffer pread — a firm cap on every platform, costs ~1.4 GB of owned anonymous buffers at that budget, measured 1.02x the mmap decode rate). Default: pool on darwin, mmap elsewhere (docs/measurements/moe-pager-mode-darwin-2026-09-23.md). CPU decode of a paged MoE model only — CUDA/Metal experts use --moe-cache-experts/--moe-cache-slots instead"

const acceptSlowHelp = "acknowledge a MoE .giw load decoded on the CPU, through its default mapped sidecar or -stream-weights, whose predicted working-set rate falls below decoder's own floor (2 tok/s) and load it anyway. Without this, such a load is refused with the predicted rate named, rather than run for hours with zero completions, as such a load of a 35B- or 26B-class MoE did before this flag existed. The prediction is a PRIOR borrowed from an unrelated CUDA cache curve, not a measurement of this pager — raising -weight-cache to shrink the predicted miss rate is usually the better fix"

const embedInt4Help = "with -quant int4, store the token-embedding/LM-head table at int4 too instead of the int8 pin — halves the largest resident tensor on a big-vocab small model, and on CPU measured a further 1.05-1.12x on total token time once the head became a bigger share of it (docs/measurements/cpu-decode-peer-gap-2026-09-27.md). Default ON for a model under 1B parameters only: from 1B up the default is the int8 head (the int4 head lost long-context agreement on the 1.5B, docs/quantization.md), and an explicit -embed-int4 or -embed-int4=false wins at any size. The default is off on metal (named, or chosen by -backend auto): the Metal resident runner does not take an int4 table yet, so the default would move the model to the CPU (an explicit -embed-int4 there is honoured, and runs on the CPU). Pass -embed-int4=false for the int8 pin instead. Lossy (~2.3 pts top-1, mostly rare tokens, last measured pre-2026-09-28 — not independently re-verified since). Works with the -stream-weights .giw cache (baked into its own \"e4h\" sidecar, distinct from the int8-pin one) as well as a direct load"

const directLoadHelp = "load a plain .gguf straight into the heap instead of through its sidecar .giw cache. On darwin and linux a .gguf resolves to its sidecar by default — this opts back out to the direct-heap-dequant load, which is still the default on other platforms. On CUDA a .gguf with Q4_K layers already loads directly at --quant q4k when no --quant is given (--quant int4 takes the int4 sidecar instead); on Metal only a Phi-3 or Phi-4 one does. Also via GOINFER_GGUF_DIRECT=1. Ignored with -stream-weights, which always needs the sidecar's mmap regardless of platform"

const fitHelp = "size an unpinned load to what this machine actually has, instead of a flat historical default. CUDA: an unpinned resident context gets more than the historical 4096 positions when the card has the free VRAM for it (cudaCtxCapDefault's own measurement found the real per-card ceiling is often 5-6x that). CPU: a plain .gguf that will not fit resident RAM gets one automatic retry with weight streaming (a dense model only — see --stream-weights) instead of just refusing. Never touches an EXPLICITLY set -ctx/-quant/--moe-cache-slots/--stream-weights — those are always honoured or refused as asked, with or without this flag. --fit=off restores every default from before --fit existed exactly; does not affect bug fixes shipped alongside this work (e.g. Metal now honouring an explicit -ctx at all)"

// ExactPrefillHelp is --exact-prefill's usage text, asserted on by loadflags' tests.
const ExactPrefillHelp = "force BIT-EXACT prompt ingestion on ALL backends — disables the CPU's default f32 prompt attention (above 512 prompt tokens), Metal's f16-MMA batched prefill (default-on since 2026-09-09, above 16 prompt tokens), AND CUDA's tensor-core batched prefill (GOINFER_CUDA_FAST_PREFILL, default-on above 512 prompt tokens, q4k models included). Use when diffing outputs across versions, reproducing a bug report, or whenever decode==prefill bit-identity matters more than time-to-first-token. CPU and Metal's fast paths each passed a fidelity gate before becoming the default — the exact path is a regression reference, not a correctness emergency"

// WindowedKVHelp is --windowed-kv's usage text.
const WindowedKVHelp = "On by default; --windowed-kv=false opts out. CUDA only: give each sliding-window attention layer a KV cache of window+512 positions instead of the whole context, so a model that mixes sliding-window and full layers fits a longer context in the same VRAM (Mellum2.1: 21 of 28 layers are windowed to 1024). Output is meant to be identical to the full cache; the cost is that reusing a conversation prefix whose window has been dropped re-prefills from the start, and CUDA graphs (GOINFER_CUDA_GRAPHS) are declined. Ignored by the other backends and by models without sliding-window layers"

// MoEStepHelp is --moe-step's usage text.
const MoEStepHelp = "On by default; --moe-step=false opts out. Metal only: let a MoE model (Mixtral, Qwen-MoE, GLM-4.5 and other routed-FFN models with or without a shared expert) run concurrent requests in one batched decode step, and prefill prompts shorter than 16 tokens on it. Output is bit-identical either way. Measured 1.49x decode throughput at 4 concurrent requests on a real MoE (Huihui-MoE-5B-A1.7B, M1 Pro). It costs the step's scratch, about 9 MB at a 2,048-wide model. Ignored by the other backends, by dense models, and by a paged MoE"

// RecurrentStepHelp is --recurrent-step's usage text.
const RecurrentStepHelp = "In serve, on when --kv-sessions is given at 2 or more; off in goinfer-chat and at one session. --recurrent-step or --recurrent-step=false overrides either way. Metal only: let a Qwen3.5-family model (Gated-DeltaNet and gated attention) or a Nemotron-H model (Mamba-2) run concurrent requests in one batched decode step, each on its own KV slot with its own recurrent state, and prefill prompts shorter than 16 tokens on it. A recurrent model keeps one slot unless --kv-sessions asks for more, so plain serve does not batch it, and serve runs a model with a vision tower attached one generation at a time; given in goinfer-chat, which runs one conversation, the flag prefills short prompts on the step. Output is bit-identical either way. Measured 1.58x decode throughput at 4 concurrent requests on Qwen3.5 0.8B (M1 Pro). It costs the step's scratch, a few MB, and each further slot's recurrent state, about 19 MB on Qwen3.5 0.8B and 91 MB on Nemotron-H 4B. Ignored by the other backends and by other models"

// FlashDecodeSoftcapHelp is --flash-decode-softcap's usage text.
const FlashDecodeSoftcapHelp = "Off by default. CUDA only: let a model with an attention softcap (Gemma 2) decode on the flash-decode lane, in its capped variant, instead of the exact split-KV lane. Its outputs differ from the exact lane's (docs/measurements/op1o2-fa-softcap-2026-11/README.md); no effect on a model without a softcap or off CUDA."

// FlashDecodeHD96Help is --flash-decode-hd96's usage text.
const FlashDecodeHD96Help = "A model with head dimension 96 (Phi-3 mini) decodes on the flash-decode lane, on its hd-96 kernels, instead of the exact attention path; its outputs differ from the exact path's, inside the lane's fidelity gate. On by default at a context of at most 4096, on CUDA past 2048 attended keys and on Metal past 1024 (docs/measurements/fa-hd96-phi3-2026-11-22/README.md, docs/measurements/metal-fa-hd96-phi3-2026-11-23/README.md); --flash-decode-hd96 turns it on at any context, =false off. It costs no memory on CUDA and on Metal about 3.6 MB of attention scratch. No effect at another head dim, on the CPU or on WebGPU."

// Gemma4StepHelp is --gemma4-step's usage text.
const Gemma4StepHelp = "In serve, on with 2 or more KV sessions, the default included; off in goinfer-chat and at one session. --gemma4-step or --gemma4-step=false overrides either way. Serve runs a model with a vision tower attached one generation at a time. Metal only: let a Gemma 4 dense model (E2B, E4B and the other dense Gemma 4s) run concurrent requests in one batched decode step, each layer on decode's own kernels with the front of its feed-forward block batched. Output is bit-identical either way. It costs the step's scratch, a few MB. At one KV slot (goinfer-chat) the scratch is allocated but not used: Gemma 4's softcapped logits keep its prompts off the step. Ignored by the other backends and by other models, Gemma 4's MoE (26B-A4B) included"

// FastPrefillQ4KHelp is --fast-prefill-q4k's usage text.
const FastPrefillQ4KHelp = "No effect; accepted so a setting written while it was opt-in still reads. On CUDA a q4k model (per-32 activations) now prefills a prompt of 512 tokens or more on the fast tensor-core kernels (fused attention and the K-quant MMA GEMM) by default, as other models do; its prompt logits differ from the exact path's, which is bit-identical to sequential decode. --exact-prefill or GOINFER_CUDA_FAST_PREFILL=0 turns that off"

// CPUExactPrefillHelp is --cpu-exact-prefill's usage text. The default it opts out of diverges from the exact
// kernel, so the text discloses that trade; TestCPUExactPrefillDisclosesTheDefaultsTrade asserts it.
const CPUExactPrefillHelp = "force BIT-EXACT prompt ingestion on the CPU backend: use the f64-accumulating attention kernel for prefill instead of the f32 one that is the DEFAULT (since 2026-08-31). The default is measured 2.28x faster prefill on an 8k prompt (dense 1.5B, M1 Pro: 602.9s to 264.6s — attention is ~70% of a long prefill and the f64 path is ~8x slower at those shapes) and NOT bit-identical: cosine 0.9976 against the exact kernel, stable across 256/1024/2048-token prompts, so a long-prompt response CAN differ from a build before the default changed, even at temperature 0. The default is FLOORED AT 512 PROMPT TOKENS (below that the exact kernel runs anyway: the win scales with prompt length, the divergence does not). Decode is unaffected, and speculative decoding's verify pass always uses the exact kernel. MoE models take the same f32 path as dense ones (they were once excluded; measurement dropped the exclusion), so this is the only way to get bit-exact prefill for them too. Use it when diffing outputs across versions, reproducing a bug report, or anything where 'same prompt, same tokens' matters more than time-to-first-token. CPU backend only — use --exact-prefill to disable fast prefill on all backends at once"

const moeExpertsUnpinnedHelp = "with -moe-cache-experts on CUDA: upload the expert slots from pageable pages of a packed-experts file written beside the model " +
	"(unlinked while mapped; not on tmpfs) instead of a pinned host copy. Saves that copy's host memory (about 12 GiB on Gemma 4 26B) and is slower " +
	"by design: measured 0.82x decode at short context and 0.75x at long on the 26B (docs/measurements/mem10-2026-11/). The fit guard names it " +
	"when the pinned copy is what does not fit. An Inkling 2 model loaded from its .giw sidecar uploads from the sidecar's own mapping instead and " +
	"writes no file: about 0.94x the packed file's decode, with half its file-backed memory and a load of seconds."

const moeCPUMissesHelp = "with -moe-cache-experts on CUDA: compute the experts that miss the expert cache on the host CPU while their copies into " +
	"the cache run behind, instead of waiting for the copies. Faster decode where that wait dominates, at the cost of CPU cores. Tokens can differ " +
	"from the card's own, and from one run to the next at temperature 0: the CPU rounds its sums differently, and which side computes an expert " +
	"depends on what the cache already holds (docs/measurements/moe-cpu-misses-2026-12/). int4 SiLU experts only; a load it cannot serve says so " +
	"and runs without it."

const moeWidePrefillHelp = "with the expert cache (-moe-cache-experts) on CUDA: read a long prompt in passes of up to 4096 tokens by lending them part " +
	"of the cache's memory until the prompt is read, instead of the narrower passes that fit beside the whole cache. Replies are the same and the " +
	"card's peak memory is no higher; the first tokens after a long prompt reload a few experts. =false keeps every slot and the narrower passes."

const nativeDenseHelp = "keep a GGUF's dense attention and MLP tensors stored as Q2_0, MXFP4, NVFP4, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, " +
	"IQ3_XXS, IQ3_S, IQ4_NL or IQ4_XS as the file's own blocks, mapped in place, instead of re-quantizing them to --quant: less memory and the file's exact weights. " +
	"CPU, Metal and CUDA run all twelve kinds natively (including NVFP4 scalar .scale companions). " +
	"Read from the .gguf itself; WebGPU and files with no such tensor are refused."

const nativeExpertsHelp = "keep a GGUF's low-bit MoE expert tensors (Q2_0, MXFP4, NVFP4, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, " +
	"IQ3_S, IQ4_NL, IQ4_XS) as the file's own blocks instead of re-quantizing them to --quant. Default: on, for an Inkling 2 GGUF that carries " +
	"them, on CPU, CUDA and Metal (all twelve kinds supported; skipped quietly for other " +
	"sources). Any other MoE family's GGUF needs an explicit --native-experts=true, and then runs on the CPU. Pass --native-experts=false to force " +
	"re-quantization to --quant."
