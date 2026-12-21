# CUDA agent checks and the multi-model unload/reload soak, 2026-12-20

This record covers two things. First, `goinfer-serve check` and a two-turn KV-reuse probe on four model families
running resident on CUDA. Second, a soak of 20 and then 60 cycles. Each cycle loads two models, chats with both at
once, unloads them through `POST /admin/models/unload` while one model still has requests in flight, and loads them
again.

This is not a timed run. The figures here are verdicts, counts and memory readings. No throughput number from it
belongs in `docs/benchmarks.md`. The TTFT and tok/s figures that `check` prints are the tool's own diagnostics.

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 SUPER, 8 GB, driver 620.70.06 |
| Host | AMD Ryzen 9 5900XT (16 cores), 62 GiB RAM, Linux 7.3.4, x86_64 |
| Go | go1.27.2 linux/amd64 |
| Binary | `goinfer-serve`, built `CGO_ENABLED=0 go build -tags cuda ./backend/cuda/cmd/serve` at commit `dbe3db0b5e9eadec4b8864e22cd2a9e4bb819677`; sha256 `d620d4ae0f534f75aabf85f66bc380703572bc347f8f883fa141051fec085197` |
| Serve flags | `--backend cuda --require-backend --ctx 8192`, plus the per-model flags below |
| Model storage | local NVMe. Each load read the model's existing CUDA int4 sidecar (`.int4.cuda.v19.giw`) beside the `.gguf` |
| Lock | the whole run held the exclusive timing lock. The photo server's CPU-heavy containers were paused for its length |

Models, with the `.gguf` file name and its size in bytes:

| role | file | bytes |
|---|---|---|
| qwen2 family | `qwen2.5-7b-instruct-q4_k_m.gguf` | 4,683,074,240 |
| qwen3 family | `Qwen3-8B-Q4_K_M.gguf` | 5,027,783,488 |
| llama family; soak model `llama` | `llama-3.2-1b-instruct-q4_k_m.gguf` (sha256 `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`) | 807,694,464 |
| gpt_oss family | `gpt-oss-20b-MXFP4.gguf`, served with `--moe-cache-experts` | 12,109,566,624 |
| soak model `coder` | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (sha256 `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046`) | 1,117,320,768 |

## Method

`run.sh <binary> <out dir> [cycles] [phases]` drives both phases. `probe.py` (standard-library Python) does the
two-turn probe and the soak sampling.

**Phase 1: agent checks.** The script starts one server per family and checks that its decode path is resident.
It then runs `goinfer-serve check` against it, followed by `probe.py multiturn`. The multi-turn probe makes two
greedy chat turns. The second turn repeats the first turn's messages, adds the reply and asks a follow-up. It passes
when both turns return 200 and the second turn's `usage.prefill_reused_tokens` is above zero. The table gives the
count, which shows how much was reused.

**Phase 2: soak.** The script starts one server with `--allow-admin --api-key <key>` and two models, `coder` and
`llama`. The API key is random and used for this run only. Each cycle does the following:
1. It sends four concurrent chats, two to each model ("Count from 1 to N", greedy, `max_tokens` 384).
2. 0.5 s later, while `coder`'s requests are in flight, it calls `POST /admin/models/unload` on `coder`, then on `llama`.
3. It waits until `/health` lists nothing draining. It then takes the *unloaded* reading.
4. It calls `POST /admin/models/load` for both models and takes the *reloaded* reading.

Each reading has these parts:
- `VmRSS`, `RssAnon`, `RssFile`, `VmHWM` and `Threads` from `/proc/<pid>/status`;
- the open-fd count from `/proc/<pid>/fd`;
- `nvidia-smi`'s per-process MiB and its device-used MiB;
- `/health`'s status and its served and draining lists.

The server exposes no goroutine count, so the script reads goroutines once, from the SIGQUIT dump at exit.

## Phase 1: verdicts

Each row is `check`'s verdict, with its detail cut short. The full output is in `raw/check-<family>.txt`.

| family | decode path | tools, selection (11 tools) | tools, forced call | structured output (`{"type":"integer"}`) | shared preamble | agent request (opencode-built, 12 tools) | multi-turn reuse |
|---|---|---|---|---|---|---|---|
| qwen2 (Qwen2.5-7B) | cuda-resident, q4k | ok, 4/4 | ok, `forced_tool_call` grammar | ok, 366 | ok, 960 of 1766 tokens shared | FAIL: asked what to do instead of calling a tool | PASS, 247 of 267 reused |
| qwen3 (Qwen3-8B) | cuda-resident, q4k | ok, 4/4 | ok, grammar | FAIL: 6666666666666666 | skip: one KV slot | FAIL: no tool call | PASS, 246 of 267 |
| llama (Llama-3.2-1B) | cuda-resident, q4k | FAIL, 0/4: calls written as text | ok, grammar | ok, 366 | ok, 960 of 1787 | FAIL: no tool call | PASS, 271 of 291 |
| gpt_oss (gpt-oss-20b) | cuda-resident, int4, expert cache | FAIL, 3/4: `grep` path `./`, want `internal` | ok, grammar | FAIL: 1 | skip: one KV slot | skip: over the 1 min agent budget at 56 tok/s prefill | PASS, 308 of 329 |

Other rows:
- **All four families:** the models list, streamed chat, OpenAI tools, stop sequences, `count_tokens` and long-prompt rows were ok.
- **Llama:** its two harness-scale (12-tool) rows were skips, because the model wrote the call as text.
- **Every family:** vision was a skip, since no vision tower was loaded.

What this says:
- **Grammar-forced tool calls work on every family:** the forced call was ok on all four.
- **Multi-turn KV reuse works on every family:** the second turn reused at least as many tokens as the first turn's whole prompt.
- **Free tool selection and the long agent request depend on the model:** the 1B Llama writes calls as text, and gpt-oss misses one argument.

**Structured output and the CPU backend.** The two structured-output failures are on the thinking models, Qwen3 and
gpt-oss. The same `{"type":"integer"}` request was repeated against the CPU backend. Qwen3 replied
`"\t-10000000000000"` and gpt-oss replied `" 0"` (`raw/structured-cpu.tsv`). The failure therefore does not depend
on the backend, and is not a CUDA defect. The two non-thinking families give 366 on CUDA.

`raw/multiturn.tsv` has each family's prompt and reused token counts and both turns' wall times.

## Phase 2: soak

| run | chats ok | in flight at unload | unload / load status | unload call returns | drain left after the call |
|---|---|---|---|---|---|
| 20 cycles | 80 / 80 | 2 a cycle (40) | 200 / 200 every cycle | 4.57–4.60 s | 0 s every cycle |
| 60 cycles | 240 / 240 | 2 a cycle (120) | 200 / 200 every cycle | 4.58–4.60 s | 0 s every cycle |

The unload call returns once `coder`'s in-flight requests have finished. Those requests completed with 200, not an
error. By the time the call returns, `/health` lists nothing draining.

**Steady across cycles, in both runs:**

| reading | after unload | after reload |
|---|---|---|
| device memory (`nvidia-smi`, MiB) | process 0, device 538 (the baseline) | process 3990, device 4528 |
| fds | 21 | 46 |
| threads | 43–46 | 49 |
| `/health` | 200 ok, nothing served | 200 ok, `coder` and `llama` served |

Goroutines at exit were 53 in both runs (`raw/goroutines.tsv`).

Device memory is therefore reclaimed in full on every unload, including the CUDA context. File descriptors and
threads do not leak.

**Open finding: host anonymous memory grows with every unload/reload cycle.** The table gives MiB, read after the
unload of the cycle named:

| run | cycle | VmRSS | RssAnon | RssFile | VmHWM |
|---|---|---|---|---|---|
| 20 | start (both loaded) | 1497 | 1277 | 124 | 2526 |
| 20 | 1 | 1503 | 1446 | 40 | 2526 |
| 20 | 10 | 1808 | 1751 | 40 | 3999 |
| 20 | 20 | 2052 | 1995 | 40 | 4235 |
| 60 | 1 | 1504 | 1447 | 40 | 2505 |
| 60 | 20 | 2024 | 1967 | 40 | 4219 |
| 60 | 30 | 2231 | 2174 | 41 | 4405 |
| 60 | 40 | 2395 | 2338 | 41 | 4591 |
| 60 | 50 | 2507 | 2450 | 41 | 4693 |
| 60 | 60 | 2589 | 2532 | 41 | 4765 |

- **What grows:** `RssAnon` with both models unloaded. It grows by about 30 MiB a cycle over the first 10 cycles and
  by 8–11 MiB a cycle after cycle 40, and has not levelled off at cycle 60.
- **What does not:** file-backed RSS returns to about 40 MiB on every unload.
- **The peak:** `VmHWM` rises with it, from 2.5 GiB to 4.7 GiB.

This run does not establish the cause. Candidates are:
- heap the Go runtime has not returned to the OS;
- a per-load host allocation that unload does not release;
- the CUDA driver's own host-side state.

A heap profile across cycles would separate them. The server has no pprof endpoint, so that needs a test-hook build.
At the measured rate, a server that cycles models a few hundred times grows by gigabytes. Until this is resolved, the
soak supports "device memory, fds and threads are reclaimed", not "unload/reload is memory-neutral".

### Follow-up: heap and `/proc/<pid>/smaps` profile, and the unload trim (2026-12-21)

A 12-cycle heap and `/proc/<pid>/smaps` profile on the same hardware isolated two sources, neither a Go object leak
(`pprof` `inuse_space` delta between cycle 1 and cycle 12 after `debug.FreeOSMemory()` was 0 bytes, with `HeapAlloc`
at 2.9–3.9 MiB and goroutines flat):

1. **Unscavenged Go heap spans (~1.33 GiB):** `internal/app/serveapp/liveness.go:server.startDrain` closed the model
   without calling `decoder.ReturnFreedMemory()`, leaving freed heap spans counted in Linux `RssAnon` (`MADV_FREE`)
   until a subsequent reload's `releaseHostMemory()` scavenged against a higher heap watermark.
2. **Untrimmed glibc per-thread `malloc` arenas (~26–36 MiB a cycle):** `libcuda.so`'s PTX JIT allocates and frees tens
   of MiB on each CUDA context's pinned OS thread; across cycles Go schedules new context executors across its OS
   thread pool, leaving freed C heap pages resident in distinct 64 MiB-aligned glibc thread arenas unless trimmed.

Calling `decoder.ReturnFreedMemory()` when the last holder finishes draining (after clearing the unloaded entry's idle
timer and per-entry heap caches) and calling glibc `malloc_trim(0)` via `purego` when
`backend/cuda/internal/gpudev/cuda.go:Device.ReleaseObjects` closes a context that loaded modules or streams
(`backend/cuda/internal/gpudev/malloc_trim_linux.go:trimHostAllocator`) were re-measured over 20 cycles on the same
setup (base commit `3c15ac68035bbee67918abbe16205bacd7a9630d` plus the fix; binary sha256
`87269675089b0c597a745ce4bb927ba665831dada05efb85b0ad4d1e034e98dd`; `raw/soak-20-trimmed.tsv`):

| run | cycle | VmRSS | RssAnon | RssFile | VmHWM |
|---|---|---|---|---|---|
| 20 (trimmed) | start (both loaded) | 1457 | 1236 | 125 | 2504 |
| 20 (trimmed) | 1 (unloaded) | 116 | 58 | 41 | 2504 |
| 20 (trimmed) | 10 (unloaded) | 159 | 102 | 41 | 2598 |
| 20 (trimmed) | 20 (unloaded) | 204 | 146 | 41 | 2635 |

All 80 chats returned 200 (2 in flight at every unload), device VRAM returned to 0 process MiB (538 MiB device
baseline) on every unload, goroutines at exit stayed 53, unloaded `RssAnon` fell from 1,446–1,995 MiB to 58–146 MiB,
and peak `VmHWM` stayed at 2,635 MiB instead of 4,235 MiB.

## Files

- `run.sh` drives both phases. Run it under `go run ./cmd/repotool timing-lock run --wait 7200 --label <label> -- bash run.sh …`.
- `probe.py` has the `multiturn` and `soak` subcommands.
- `raw/check-<family>.txt` holds `goinfer-serve check`'s output for each family.
- `raw/multiturn.tsv` holds the two-turn reuse probe results.
- `raw/soak-20.tsv`, `raw/soak-60.tsv` and `raw/soak-20-trimmed.tsv` hold one row a phase per cycle, with the columns described under Method.
- `raw/goroutines.tsv` holds the goroutines in the SIGQUIT dump at exit.
- `raw/structured-cpu.tsv` holds the CPU-backend structured-output cross-check.

The serve logs are not committed, because they carry the local model paths.
