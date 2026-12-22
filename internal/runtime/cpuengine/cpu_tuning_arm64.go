//go:build arm64

package cpuengine

// Architecture-conditional CPU decode defaults. Each is a var so a test can A/B it in-process;
// the value is the measured default for this architecture, not a heuristic.

// AttnGroupedKernels aikit's grouped acc64 attention kernels are NEON assembly
// (linalg/attn_acc64_group_arm64.s); on arm64 the grouped path runs them.
var AttnGroupedKernels = true

// attnGroupedMaxHeads is the largest query-head group groupedAVDims takes here; the decode pool's grouped scratch is sized for it.
const attnGroupedMaxHeads = 7

// DecodeAttnOneHeadPerWorker off: decode attention keeps MaxAttnWorkers, the M1 Pro's P-core count (decodeAttnWorkerCap).
var DecodeAttnOneHeadPerWorker = false

// prefillAttnWorkersMax keeps prefill's head fan-out at the M1 Pro's P-core count (PrefillAttnWorkerCap).
const prefillAttnWorkersMax = MaxAttnWorkers

// ActivationFanoutEnabled the SwiGLU/GeGLU fan-out (parallelElementwise) was tuned here with
// silubench (mlp.go); kept on. Not re-measured with the DECODE SPLIT lines yet — see the Linux
// record for what to look at.
var ActivationFanoutEnabled = true

// activationFanoutWorkersMax keeps the activation and row fan-out (activationFanoutWorkers) at the M1 Pro's P-core count.
const activationFanoutWorkersMax = MaxAttnWorkers

// activationFanoutThreshold gates parallelElementwise's fan-out: below 8192 elements the
// goroutine-wake stagger costs more than a short shard's work, so the range runs serially.
const activationFanoutThreshold = 8192

// FusedGateUpDefault the fused gate+up+SwiGLU fork/join (cpu_gateup_fused.go) was measured only on
// the amd64 Ryzen box. Off here until the Mac measures it — its weights are usually row4-repacked
// (which the fused path declines anyway), but an mmap'd .giw is canonical and would otherwise turn
// it on unmeasured. GOINFER_CPU_FUSED_GATEUP=1 forces it on for that measurement.
const FusedGateUpDefault = false

// W4A8BatchDefault fuses a layer's q/k/v and gate/up into one W4A8 fork/join per group (linalg.MatmulBTBatchInto).
// Bit-identical to per-projection MatmulBTW4A8Into with zero resident-memory overhead; see
// docs/code-notes/decoder.md#w4a8BatchEnabled.
const W4A8BatchDefault = true
