# CUDA direct GGUF (`q4k`) vs. `.giw` (`int4`) (2026-12-18)

Parent analysis: [`../../competitor-gap-analysis-2026-12-17.md`](../../competitor-gap-analysis-2026-12-17.md) (`P1.4`, the
zero-copy GGUF default question). The Apple Silicon side of the same question is
[`../gap-metal-gguf-vs-giw-2026-12-17/`](../gap-metal-gguf-vs-giw-2026-12-17/README.md).

## Protocol

- **Question.** On CUDA, what does loading a native-block `.gguf` directly (`-direct-load -quant q4k`, no sidecar) cost
  against the precompiled `.int4.cuda.v19.giw` sidecar, in disk, startup, memory and speed?
- **Machine.** NVIDIA GeForce RTX 2070 SUPER, 8 GB, driver 620.70.06; AMD Ryzen 9 5900XT (16 cores), 62 GiB RAM; Linux
  7.3.4 x86_64. Both model files on local NVMe.
- **Binary.** `backend/cuda/cmd/serve`, built `CGO_ENABLED=0 -tags cuda` at `ba517743b0fe`, sha256
  `5a95d4c732804788972dd294d742617b91b0a6e009abed2b012db0101c54938d`.
- **Model.** Qwen2.5-Coder-1.5B-Instruct `Q4_K_M` (`qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`, 1,117,320,768 bytes) and its
  sidecar (`qwen2.5-coder-1.5b-instruct-q4_k_m.int4.cuda.v19.giw`, 1,211,493,342 bytes = 1,155.4 MiB).
- **Arms.** A: `-backend cuda -ctx 4096 -direct-load -quant q4k <gguf>`. B: `-backend cuda -ctx 4096 <giw>`. Each cell is
  a fresh server process on its own port; `/v1/models` must report `quant` `q4k` (A) or `int4` (B) or the cell aborts.
- **Order.** A B B A A B B A A B B A: six pairs, run under the box's exclusive timing lock, after the 1-minute load average
  fell below 3.5.
- **Per cell.** Startup (process start to `/v1/models` answering); VRAM of the server process (`nvidia-smi`, the larger of
  after-load and after-requests); host RSS (`/proc/<pid>/status` `VmRSS`, the larger of the two); after an 8-token warmup,
  streamed greedy TTFT on a ~512-token and a ~2,048-token prompt, and decode tok/s over 128 tokens of the ~512 request.
- **Void rule.** A cell is void if the load average is 4.0 or more at its start or end, or less than 4 GiB is available.
- **Decision bands** (paired median A ÷ B, the same bands as the Metal record): `PASS_DEFAULT_CANDIDATE` decode ≥ 0.90×
  and startup ≤ 1.10×; `CONFIRMS_TWO_TIER_POSTURE` decode 0.72×–0.89× and startup ≤ 1.25× with 0 B sidecar; otherwise
  `PARKED_INVESTIGATE`.

Script: [`run.sh`](run.sh). Raw cells: [`abba.csv`](abba.csv).

## Results

All 12 cells valid (load average 1.97–3.28, 57.9–59.6 GiB available; 0 void).

| Metric | A (`direct q4k`) median | B (`giw int4`) median | Paired median A ÷ B (min–max) |
|---|---:|---:|---:|
| Extra sidecar disk | 0 MiB | 1,155.4 MiB | 0× |
| Startup | 1,364.5 ms | 4,132.0 ms | **0.330×** (0.324–0.413) |
| Server VRAM | 1,620 MiB | 1,610 MiB | 1.006× |
| Host RSS | 2,047.1 MiB | 1,432.0 MiB | 1.429× (1.422–1.440) |
| TTFT ~512 tokens | 104.9 ms | 111.3 ms | 0.942× (0.812–0.982) |
| TTFT ~2,048 tokens | 300.0 ms | 306.1 ms | 0.984× (0.976–0.990) |
| Decode, 128 tokens | 194.6 tok/s | 220.2 tok/s | **0.884×** (0.878–0.909) |

`/v1/models` `resident_bytes`: 1,292,332,032 (A) and 1,205,527,552 (B).

**Verdict: `CONFIRMS_TWO_TIER_POSTURE`** (decode 0.884× inside 0.72×–0.89×, startup 0.330×, 0 B sidecar). It sits
0.016× under the `PASS_DEFAULT_CANDIDATE` decode bar; one of six pairs (0.909×) cleared it.

## Reading

- Direct GGUF starts about 3× faster on CUDA and needs no sidecar; prefill is the same or slightly faster.
- The `.giw` `int4` sidecar decodes about 13% faster. On Metal the same comparison was 0.733× (36% for the sidecar), so the
  decode cost of skipping the sidecar is much smaller on this CUDA card than on the Apple M1 Pro.
- Host RSS is about 615 MiB higher on the direct arm. VRAM is the same within 10 MiB. Where the extra host memory sits (the
  GGUF mapping kept resident, or a host copy) was not measured here.
- Not measured: larger models, other quant types, other GPUs, and the first load after a cold page cache (every cell ran
  with the files already in the page cache).

## Decision

On 2026-12-18 the owner made direct loading the default for a `.gguf` with Q4_K layers on Metal and CUDA, on this
record and the Metal one: no sidecar on disk and a 2-3x faster start were judged worth 0.88x (CUDA) and 0.73x (Metal) of
the int4 sidecar's decode speed. `--quant int4` keeps the sidecar; the CPU, which neither record measured, safetensors
directories, `--stream-weights` and any explicit `--quant` are unchanged
(`internal/runtime/modelload/modelload.go:nativeGGUFDefault`).

On 2026-12-21 Metal went back to the int4 sidecar, because direct loading made decode and the first token slower there for
a start only slightly faster once the sidecar exists. CUDA keeps the direct load. On Metal a Phi-3 or Phi-4 `.gguf`, whose
default already is `q4k`, still loads directly.

On 2026-12-22 CUDA kept it too for a `.gguf` whose row widths are no multiple of 256 (Qwen2.5-Coder-0.5B, Gemma 3 1B), where
those rows load as int8 and decode at about 0.8x of int4: converting to int4 loses accuracy for good, while the slower prompt
could be fixed in the kernels (`docs/code-notes/cuda.md` § "gemmW8G32MinRows").
