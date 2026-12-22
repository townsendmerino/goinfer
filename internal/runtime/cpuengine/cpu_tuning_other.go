//go:build !arm64

package cpuengine

// Architecture-conditional CPU decode defaults (see cpu_tuning_arm64.go). Both measured on the
// Ryzen 7 3700X, docs/measurements/cpu-decode-attribution-2026-09-22-linux.md.

// AttnGroupedKernels aikit's grouped acc64 attention kernels have an AVX2 port on amd64 (linalg/attn/attn_acc64_group_amd64.s
// for 6 and 7 heads, attn_acc64_rows_amd64.s for the others). On an architecture without one a grouped call is the same work as
// separate heads.
var AttnGroupedKernels = true

// attnGroupedMaxHeads is the largest query-head group groupedAVDims takes here; the decode pool's grouped scratch is sized for it.
const attnGroupedMaxHeads = 8

// ActivationFanoutEnabled enables parallelElementwise above activationFanoutThreshold.
var ActivationFanoutEnabled = true

// activationFanoutThreshold keeps single-token MLP decode serial while fanning out batched
// prefill activations and large-vocab softcap across MaxAttnWorkers shards: Linux goroutine-wake
// stagger outweighs a few thousand scalar calls at M=1
// (docs/measurements/cpu-decode-attribution-2026-09-22-linux.md) and amortizes cleanly at prefill
// sizes (docs/measurements/ks9-amd64-act-fanout-2026-12-03/README.md).
const activationFanoutThreshold = 65536

// activationFanoutWorkersMax is the most goroutines the activation and row fan-out take (activationFanoutWorkers): the cap
// prefill's head fan-out has here (prefillAttnWorkersMax).
const activationFanoutWorkersMax = 16

// FusedGateUpDefault the fused gate+up+SwiGLU fork/join (cpu_gateup_fused.go): one barrier per layer instead of two,
// with the activation folded into it. Bit-identical, and a gain on every measured model
// (docs/measurements/cpu-decode-roofline-2026-09-23.md). On.
const FusedGateUpDefault = true

// DecodeAttnOneHeadPerWorker one decode attention worker per query head, up to GOMAXPROCS (decodeAttnWorkerCap), instead of
// MaxAttnWorkers: 1.13x to 1.44x at depth 3,900 on the Ryzen 9 5900XT (goinfer docs/measurements/ks0-2026-12-01/README.md).
var DecodeAttnOneHeadPerWorker = true

// prefillAttnWorkersMax is the most workers prefill's head fan-out takes (PrefillAttnWorkerCap). 32 read no faster than 16 on a
// 16-core CPU with 32 threads, and each worker holds its own scratch.
const prefillAttnWorkersMax = 16

// W4A8BatchDefault one fork/join for q/k/v (weightmat.go). Bit-identical, and a small gain on every measured
// model on top of the fused gate+up. On.
const W4A8BatchDefault = true
