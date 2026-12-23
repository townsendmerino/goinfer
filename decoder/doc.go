// Package decoder loads and runs autoregressive open-weight transformer language models in pure Go. For a higher-level
// entry point bundling tokenization, chat templates and structured output, see package infer.
//
// Load opens a `.gguf` file, a safetensors checkpoint directory, or a `.giw` prequantized bundle; pass DefaultOptions()
// for the settings goinfer-serve and goinfer-chat run with (a zero Options loads f32 weights and an f32 KV cache). On
// macOS and Linux, Load caches and mmaps a sidecar `.giw` beside a `.gguf` or safetensors source unless Options.DirectLoad
// is set. Model.Generate streams token IDs and automatically reuses device prefix KV on GPU-resident models; Session holds
// a host-CPU KVCache for prefix reuse on the CPU path.
//
// Optional GPU backends register via blank imports: `_ "github.com/townsendmerino/goinfer/backend/metal"` (darwin; no-op
// elsewhere), `_ "github.com/townsendmerino/goinfer/backend/cuda"` (`-tags cuda`), and
// `_ "github.com/townsendmerino/goinfer/backend/webgpu"` (`CGO_ENABLED=1 -tags gpu`).
//
// # Architecture invariants
//
// Each family's Architecture descriptor captures the per-family parameters that corrupt output if hardcoded: embedding
// scale and tied vs. untied LM head, RMSNorm `(1 + weight)` vs. `weight`, dual local/global RoPE bases and frequency
// scaling, soft-capping vs. per-head QK-norm, and causal grouped-query / sliding-window / hybrid recurrent mixers over
// the KV cache.
//
// See docs/ARCHITECTURE.md for the descriptor design, per-family adapters, and Backend seam, and docs/use-from-go.md
// for end-to-end library walkthroughs.
package decoder
