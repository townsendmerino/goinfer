# Apple Metal agent checks and the multi-model unload/reload soak, 2026-12-21

This record is the Apple Silicon Metal counterpart to
[`../cuda-agent-and-drain-2026-12-20/README.md`](../cuda-agent-and-drain-2026-12-20/README.md). First, it runs
`goinfer-serve check` and a two-turn KV-reuse probe across three model families running resident on Metal (`qwen2`,
`gemma3` and `phi3`). Second, it runs a 20-cycle dual-model soak (`coder` and `small` loaded together in one server)
that sends four concurrent chat completions, calls `POST /admin/models/unload` while `coder` still has two generations
in flight, waits for `/health` to report nothing draining, samples unified-memory footprint and OS handles, and reloads
both models via `POST /admin/models/load`.

This is a functional and memory-reclamation soak, not a published speed benchmark. No throughput figure from it enters
`docs/benchmarks.md`; the TTFT and tok/s strings inside `raw/check-*.txt` are `goinfer-serve check`'s own diagnostic
summaries.

## Setup

| | |
|---|---|
| Host & GPU | Apple M1 Pro (8 cores, integrated 14-core GPU), 16 GiB unified memory, AC power |
| OS | macOS 26.7.3 (build `25G342`), `darwin/arm64` |
| Go & dependencies | `go1.27.2 darwin/arm64`, `github.com/townsendmerino/aikit v2.3.0` |
| Binary | `serve-metal`, built `CGO_ENABLED=0 go build ./backend/metal/cmd/serve` at commit `2b14399f4d6e4958f2aa3a625018d1e990d21208`; sha256 `298b477bbd07b0bb0d369fa82bafebf211dee960f5bf0ee6235e807bb542c1cc` |
| Memory sampler | `cmd/hostmem` (`task_vm_info`: `phys_footprint`, `phys_footprint_peak`, `internal`, `compressed`, `resident`), built at commit `2b14399f4d6e4958f2aa3a625018d1e990d21208`; sha256 `9e94dbee7c1500405cb1748080ff939534a166f9a6ea149007cd5e19fd1ca4e2` |
| Serve flags | `--backend metal --require-backend --ctx 4096` (plus `--quant int4` on `gemma3_4b`, and `--allow-admin --api-key <ephemeral> --kv-host-bytes 0` on the dual-model soak) |
| Model storage | local internal NVMe SSD (`~/models/...`). `qwen2.5-coder-1.5b`, `qwen2.5-coder-0.5b` and `Phi-3-mini-4k` loaded directly as `--quant q4k` (`MAP_SHARED`); `gemma-3-4b` loaded from its Metal `int4` sidecar (`.int4.e4h.metal.v19.giw`) |
| Lock | both phases ran under the exclusive timing lock (`go run ./cmd/repotool timing-lock run`) |

Checkpoints, with byte size and SHA-256:

| role | file | bytes | sha256 |
|---|---|---|---|
| `qwen2` family; soak model `coder` | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | 1,117,320,768 | `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046` |
| `gemma3` family | `gemma-3-4b-it-Q4_K_M.gguf` | 2,489,757,856 | `882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863` |
| `phi3` family | `Phi-3-mini-4k-instruct-q4.gguf` | 2,393,231,072 | `8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef` |
| soak model `small` | `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` | 491,400,064 | `1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32` |

## Method

`run.sh <serve-metal> <hostmem> <out dir> [cycles] [phases]` drives both phases, calling `probe.py` (standard-library
Python) for the two-turn KV-reuse probe and the 20-cycle admin unload/reload soak.

**Context sizing on 16 GiB unified memory.** An initial Phase 1 attempt at `--ctx 8192` hit the host-memory fit guard on
`gemma-3-4b` (`5.19 GiB` needed with the default `1.60 GiB` `-kv-host-bytes` snapshot budget against `5.19 GiB`
available budget). Running at `--ctx 4096` fits all three families under the normal fit guard (`2 conversations x 4096
positions`). Between sequential servers `stop()` waits 3 s so macOS `IOGPU` finishes reclaiming wired Metal buffers
before the next server's startup memory probe, and the dual-model soak passes `--kv-host-bytes 0` so two models do not
reserve `2 x 1.60 GiB` of host prefix snapshots alongside unified-memory Metal weights and KV pools.

**Phase 1: agent checks and two-turn KV reuse.** One Metal-resident server is started per family (`--require-backend`),
checked with `goinfer-serve check`, and probed with `probe.py multiturn` (two greedy turns with `temperature: 0,
seed: 1`; turn 2 repeats turn 1, appends the assistant reply and asks a follow-up, passing when HTTP status is `200` on
both turns and `usage.prefill_reused_tokens > 0`).

**Phase 2: 20-cycle dual-model drain soak.** One server starts `coder` (1.5B, `metal-resident (q4k)`) and `small` (0.5B,
`metal-resident (q4k)`). Each cycle:
1. Launches four concurrent greedy chats (`max_tokens: 384`), two against `coder` and two against `small`.
2. After `0.5 s`, while `coder`'s two generations are mid-decode, calls `POST /admin/models/unload` on `coder` and then
   on `small`.
3. Joins all four chat threads, waits for `/health` to list an empty `draining` array, and records the *unloaded*
   reading (`cmd/hostmem -pid`, `ps -M` thread count, `lsof` fd count, and `/health`).
4. Reloads both models via `POST /admin/models/load` and records the *reloaded* reading.
5. At the end of cycle 20, sends `SIGQUIT` and counts active goroutines from the runtime dump (`raw/goroutines.tsv`).

## Phase 1: verdicts

Full `goinfer-serve check` transcripts are in `raw/check-<family>.txt`, and two-turn timings/token counts are in
`raw/multiturn.tsv`.

| family | decode path | tools, selection | tools, forced call | structured output (`{"type":"integer"}`) | shared preamble | agent request (12 tools) | multi-turn reuse |
|---|---|---|---|---|---|---|---|
| `qwen2` (`Qwen2.5-Coder-1.5B`) | `metal-resident (q4k)` | FAIL, 0/4: calls written in markdown fences | ok, `forced_tool_call` grammar | ok, `366` | ok, `960 / 1766` shared | skip: prompt exceeds `--ctx 4096` | PASS, `368 / 390` reused (`1.02 s` -> `0.41 s`) |
| `gemma3` (`gemma-3-4b-it`) | `metal-resident (int4)` | 400: template has no tools | skip: no `forced_tool_call` | ok, `366` | FAIL: `0 / 1800` (`kv_share "on"`) | 400: template has no tools | PASS, `323 / 345` reused (`0.95 s` -> `0.37 s`) |
| `phi3` (`Phi-3-mini-4k`) | `metal-resident (q4k)` | 400: template has no tools | skip: no `forced_tool_call` | ok, `366` | FAIL: `2 / 814` (`kv_share "on"`) | 400: template has no tools | PASS, `370 / 386` reused (`1.50 s` -> `0.57 s`) |

All three families passed `models list`, `chat, streamed`, `structured output` (`366`), `stop sequences`, `count_tokens`
and `long prompt (~2000 words)`. `vision` skipped on all three because no `--vision` tower was loaded.

Findings from Phase 1:
- **Grammar-forced tool calls, structured JSON schemas and same-conversation multi-turn KV reuse work on Metal:**
  `Qwen2.5-Coder-1.5B` passes `forced_tool_call` grammar among 11 tools, all three families emit valid constrained
  integers (`366`), and all three reuse the full prior turn (`368/390`, `323/345` and `370/386` tokens) on turn 2.
- **Unforced 1.5B tool selection matches prior cold-user records:** without `-lenient-tool-calls`, the 1.5B model wraps
  JSON tool calls inside markdown code fences (`0/4` on `tools, selection`) and repeats the tool call on turn 2 of
  `tools, OpenAI`.
- **Two distinct causes explain the `shared preamble reused` failures on `phi3` and `gemma3`:**
  1. `internal/guard/servecheck/check.go:Client.SharedPreamble` places the shared preamble in a `system` message.
     `Phi-3-mini-4k`'s checkpoint Jinja template renders only `user` and `assistant` turns and drops `system`, leaving
     an 814-token prompt containing only the per-conversation user tail (`2` shared tokens: `<|user|>\n`).
  2. `Gemma3` folds the `system` preamble into the opening `user` turn (`1,800` prompt tokens) and `/v1/models` reports
     `kv_share: "on"`, yet cross-conversation slot sharing copied `0` tokens on the interleaved sliding-window
     (`window=1024`) + global Metal-resident KV layout while same-slot multi-turn reuse (`323/345`) succeeded. Either
     cross-slot prefix sharing does not engage on windowed resident KV or `/v1/models` over-reports `kv_share: "on"` for
     that geometry.

## Phase 2: 20-cycle dual-model unload/reload soak

| run | chats ok | in flight at unload | unload status (`coder/small`) | unload call wall time | detached drain after `202` | reload status (`coder/small`) | reload wall time |
|---|---|---|---|---|---|---|---|
| 20 cycles | 80 / 80 | 2 a cycle (40) | `202 / 200` every cycle | `5.00–5.01 s` | `0.20–0.21 s` every cycle | `200 / 200` every cycle | `1.00–1.10 s` |

Every cycle exercised **both** branches of `internal/app/serveapp/admin.go:server.handleAdminUnload`:
- `coder`'s two concurrent 384-token generations take ~`5.7 s` on Metal. Calling `POST /admin/models/unload` `0.5 s`
  into decode holds for the default `5.00 s` `-unload-drain-wait` budget and returns **`202 Accepted`** while `coder`
  finishes draining detached (`draining: ["coder"]` on `/health` for `0.20–0.21 s`). Both in-flight chat requests
  complete with HTTP `200` and non-empty completions before the model closes.
- By the time `coder`'s 5.00 s wait returns, `small` (0.5B) has finished its two 384-token generations, so
  `POST /admin/models/unload` on `small` drains synchronously and returns **`200 OK`**.

### Unified memory, file descriptors, threads and goroutines across cycles

Readings from `raw/soak-20.tsv` (`task_vm_info` in MiB; `phys_footprint` = `internal + compressed + IOKit/Metal wired`
charged to the process):

| cycle | phase | `phys_footprint` (MiB) | `internal` (MiB) | `compressed` (MiB) | `resident` (MiB) | `phys_footprint_peak` (MiB) | fds | threads | `/health` (`served`) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `start` (both loaded) | 2,099 | 2,095 | 0 | 3,443 | 2,511 | 25 | 17 | `200:ok` (`coder,small`) |
| 1 | `unloaded` | 176 | 174 | 0 | 1,387 | 2,582 | 23 | 17 | `200:ok` (none) |
| 1 | `reloaded` | 2,150 | 2,146 | 0 | 3,446 | 2,582 | 25 | 17 | `200:ok` (`coder,small`) |
| 5 | `unloaded` | 178 | 176 | 0 | 1,389 | 2,582 | 23 | 17 | `200:ok` (none) |
| 10 | `unloaded` | 195 | 173 | 4 | 1,418 | 2,597 | 23 | 17 | `200:ok` (none) |
| 15 | `unloaded` | 195 | 142 | 36 | 1,241 | 2,598 | 23 | 17 | `200:ok` (none) |
| 20 | `unloaded` | 195 | 175 | 4 | 1,409 | 2,598 | 23 | 17 | `200:ok` (none) |
| 20 | `reloaded` | 2,190 | 2,169 | 4 | 3,467 | 2,598 | 25 | 17 | `200:ok` (`coder,small`) |

Goroutines at exit after 20 unload/reload cycles: **21** (`raw/goroutines.tsv`).

What this establishes on Metal:
- **No unified-memory, anonymous-heap, fd, thread or goroutine leak across 20 unload/reload cycles:** with
  `decoder.ReturnFreedMemory()` running at the end of `internal/app/serveapp/liveness.go:server.startDrain`, unloaded
  `internal` memory is `174 MiB` after cycle 1 and `175 MiB` after cycle 20 (`+1 MiB` across 19 reloads). Unloaded
  `phys_footprint` settles at `195 MiB` by cycle 9 and remains **exactly `195 MiB`** from cycle 9 through cycle 20, while
  `phys_footprint_peak` plateaus at `2,598 MiB` from cycle 12 onward (versus `2,582 MiB` at cycle 1).
- **Clean handle reclamation:** open file descriptors return to `23` on every unload (`25` when both `.gguf` mappings are
  loaded), OS threads stay at `17–18`, and `SIGQUIT` at exit shows `21` goroutines.

## Files

- `run.sh` drives Phase 1 and Phase 2 under `repotool timing-lock run`.
- `probe.py` implements the `multiturn` KV-reuse probe and `soak` cycle runner.
- `raw/check-qwen2_coder_1_5b.txt`, `raw/check-gemma3_4b.txt` and `raw/check-phi3_mini.txt` hold `goinfer-serve check`
  output for each family.
- `raw/multiturn.tsv` holds the two-turn KV-reuse probe counts and wall times.
- `raw/soak-20.tsv` holds the `start`, `unloaded` and `reloaded` rows across all 20 cycles.
- `raw/goroutines.tsv` holds the exit goroutine count from `SIGQUIT`.

Per-server stderr logs and PID files are omitted because they carry local filesystem paths.
