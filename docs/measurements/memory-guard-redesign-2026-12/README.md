# Memory Guard Redesign: macOS (Apple Silicon) and Linux — Analysis, Experiment, and Design (2026-12-15)

<!-- citations-at: a608e41dc -->

## 1. Problem statement and root-cause evidence (2026-12-15)

During peer benchmarks on a 16 GB Apple M1 Pro (macOS 26.7.3, AC power) running Phi-3-mini (3.8B, Q4_K, ~2.62 GiB weights, full MHA with 32 KV heads so each 4,096-token f16 KV slot is 1.51 GiB), the memory guard failed in both directions:

1. **Load-time fit guard admitted an oversized default configuration.**
   - Right after a clean reboot (`reclaimable = 6,865 MiB`, `system swap = 0.00 MB`, only a desktop client and Spotlight running), `goinfer`'s fit check reported `budget = 8.62–9.29 GiB` and allocated **2 KV slots x 4,096 tokens = 3.02 GiB KV** beside **2.62 GiB weights** (5.64 GiB total, plus a 1.60 GiB prefix-snapshot budget and prefill scratch).
   - Why: on macOS, `internal/runtime/mem/probe/read_darwin.go:machHost.reading` computes `Available` as `kern.memorystatus_level * physical - PressureBuffer` (500 MiB). On macOS (non-Jetsam), XNU's `AVAILABLE_NON_COMPRESSED_MEMORY` equals `active + inactive + free + speculative` divided by `max_mem` (`docs/measurements/hostmem-available-2026-10/README.md`, Amendment A1), so it counts **100% of active app RAM as available**. On this 16 GB Mac with ~9.2 GiB of app RAM and ~1.6 GiB wired, `hostmem -v` reports `available 13.27 GiB (level 86%)` while `reclaimable` is only `4.11 GiB`.
   - `backend/metal/backend.go:metalMemoryCeiling` takes `min(0.70 * physical, Available)`, yielding `11.2 GiB` even when more than half of RAM is occupied, so `backend/metal/backend.go:metalKVSlots` never steps down from 2 slots to 1.

2. **Runtime swap guard tripped on harmless in-RAM compression and latched HTTP 503 permanently.**
   - On macOS, `internal/runtime/mem/probe/swap_darwin.go:SelfSwapReader` watches `task_info(TASK_VM_INFO).compressed` with a +512 MB trip threshold.
   - `task_vm_info.compressed` counts the **uncompressed logical size** (`pages * 16 KiB`) of pages in XNU's compressor — combining in-RAM compressed pages and swapped-to-disk pages without distinction.
   - Every Metal buffer in `backend/metal/internal/gpudev/metal.go:Device.NewBufferLenOn` and `Device.NewBufferBytesOn` uses `options = 0` (`MTLResourceStorageModeShared`). On Apple Silicon, shared buffers are wired by IOGPU while referenced by an in-flight command buffer, and are pageable/compressible anonymous pages when idle.
   - During the clean-reboot fit check alone (zero requests served), loading Phi-3-mini's 2.62 GiB anonymous weight copies + 3.02 GiB zero-filled KV pool pushed `server compressed` from `0.00 GB` to `0.88 GB` while **system swap remained `0.00 GB`**. Zero-filled untouched KV pages compress to near-zero physical RAM in XNU's single-value-page compressor (`vm.compressor.svp.zval_compressions`), yet `task_vm_info.compressed` charges their full uncompressed virtual size.
   - During the benchmark session, `server compressed` grew by `1.91 GB` (clean reboot) and `2.29 GB` (apps open) after 2–4 prefill passes, tripping the +512 MB guard and returning HTTP 503 for all subsequent requests.
   - **Permanent latch-up:** Once pages are compressed, they stay in `task_vm_info.compressed` until touched again. While `internal/app/serveapp/swapguard.go:server.armSwapGuardSources` refuses new requests with HTTP 503, nothing touches those pages, so the 30-second recovery hysteresis (`internal/guard/swapguard/sources.go:ResumeAfter`) can never fire.

3. **Peer comparison context (verified from the 2026-12-15 run logs):**
   - **Ollama and llama.cpp did not run cleanly.** Both allocated 4 slots x 4,096 tokens (~9.8–10.4 GiB `phys_footprint`) and swapped heavily to disk even after reboot: Ollama `+2,816.6 MB` swap (`swapout 3,882.7 MB, swapin 1,782.3 MB`); llama.cpp `+1,750.6 MB` swap (`swapout 2,429.6 MB, swapin 1,172.1 MB`). Both were voided by the benchmark harness and only returned HTTP 200 because they have no swap guard.
   - **mlx-lm hit Metal OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) on its 5th 3,930-token prompt**, after the first four succeeded with `0 MB` swap growth. Its prompt cache retained 10 sequences totaling `8.26 GB` of KV cache with no byte cap (`phys_footprint` peaked at `12,779 MiB`), pushing GPU wired allocations past the 16 GB Apple M1 Pro's `MTLDevice.recommendedMaxWorkingSetSize` (~11.84 GiB; `vm.global_user_wire_limit` ~12.16 GiB, `iogpu.wired_limit_mb = 0`).

4. **Parallel flaws on Linux (Ryzen 7 3700X + RTX 2070 SUPER, 8 GB, Fedora/Nobara):**
   - **zram false positive and permanent 503 latch-up:** Fedora/Nobara enables `zram` compressed RAM swap by default. Linux reports `zram`-compressed pages in `/proc/<pid>/status` `VmSwap` at uncompressed size — the exact same failure mode as macOS `task_vm_info.compressed`, including permanent HTTP 503 latch-up once tripped.
   - **`systemd-oomd` and swapless-host blindness:** Fedora/Nobara runs `systemd-oomd`, which kills leaf cgroups on **PSI (`memory.pressure`)** and swap saturation (>90%) before a +4,096 MB backstop fires. On hosts with `SwapTotal = 0` or small `zram`, `VmSwap` may never reach +512 MB before an OOM kill.
   - **Cgroup v2 memory limits ignored at load time:** `internal/runtime/mem/probe/read_linux.go:read` reads only `/proc/meminfo` `MemAvailable`, ignoring cgroup v2 `memory.high` / `memory.max` (such as systemd `user-*.slice` caps).
   - **Full `/proc` directory walk every 2 s:** `internal/runtime/mem/probe/swap_linux.go:selfSwapBytes` enumerates every PID in `/proc` every poll interval to find descendants, even when `goinfer-serve` has no children.

---

## 2. Copy-vs-mmap audit (deferred follow-up after guard work)

Inspecting `backend/metal/` during this investigation turned up concrete places where `goinfer` copies `.giw`-mapped weights into anonymous `MTLResourceStorageModeShared` buffers instead of binding them in place via `NewBufferNoCopyOn` (`backend/metal/alias.go:weightAlias`). Because anonymous weight copies add dirty RAM (eligible for compression/swap) beside the clean file-backed `.giw` mapping, fixing these directly reduces pressure on 16 GB unified-memory Macs:

1. **Q4_K / Q5_K / Q6_K lane (`backend/metal/weights.go:q4kLaneProjOn`, `q4kLaneBufOn`):**
   - Currently allocates anonymous `MTLResourceStorageModeShared` buffers (`gpu.NewBufferLenOfOn`) for 100% of Q4_K, Q5_K, Q6_K, and mixed-int8 weights — **~2.53 GiB of anonymous copies on Phi-3-mini** — and never invokes `weightAlias` (nor `alias.addCopy`, so the startup banner misreports `0 MB copied (anonymous)`).
   - `Q4_K` (`w.Q4K()`) and `Q5_K` super-blocks are uploaded verbatim from the `MAP_SHARED` `.giw` mapping, and `q4kSeg` already supports a slice of per-tensor segments. Aliasing verbatim Q4_K/Q5_K and mixed-int8 tensors via `NewBufferNoCopyOn` turns ~2.5 GiB of dirty anonymous RAM into clean file-backed page cache.
2. **Residual-scaled projections (`backend/metal/resident_build.go`):**
   - Calls `int4BufAOn(..., nil, wm)` and `int8BufAOn(..., nil, wm)` (passing a `nil` aliaser) solely because it multiplies the small scales buffer by `residMul`. That needlessly copies the large weight matrix instead of aliasing the weights and copying only the scales.
3. **Unaliased int8 projections in recurrent/MLA families:**
   - `backend/metal/mamba.go`, `backend/metal/deltanet.go`, `backend/metal/shortconv.go`, and `backend/metal/mla.go` call `int8BufOn` instead of `int8BufAOn` with the model's `weightAlias`, copying int8 tensors that could be bound in place when backed by a `.giw` mapping.
4. **Resident MoE expert stacking (`backend/metal/moe.go`, `backend/metal/gemma4_moe.go`, `backend/metal/inkling2.go`):**
   - Copies routed experts into anonymous stacked buffers; only aliasable if experts are laid out contiguously in `-target metal` `.giw` files (larger format change, lower priority than items 1–3).

These copy-vs-mmap fixes will be tracked and implemented as a separate follow-up after the memory guard redesign lands.

---

## 3. Redesigned three-layer guard architecture

Separate **load-time capacity**, **runtime active distress**, and **benchmark cleanliness**:

### Layer 1: Load-time fit budget (`internal/runtime/mem/probe`, `backend/metal`)

- **macOS `Available` (`internal/runtime/mem/probe/vmstats64.go:fromVMStats64`, `read_darwin.go`):**
  - Replace `kern.memorystatus_level * physical - PressureBuffer` with:
    `Available = Reclaimable + InactiveAnon / 2` (clamped `<= Physical - Wired - Compressed - PressureBuffer`), where:
    - `Reclaimable = Free + FileBacked + Purgeable` (free = `vm_statistics64.free - speculative`, so speculative is counted once inside `FileBacked`, per `docs/measurements/hostmem-available-2026-10/README.md` Amendment A5).
    - `InactiveAnon = max(0, Inactive - FileBacked)` (or conservatively bounded by `min(max(0, Inactive - FileBacked), App)`): pages macOS can compress in RAM at ~2x without touching *active* app working sets.
  - **Properties:** Never counts `Active` app RAM as free (eliminating the 13.3 GiB mirage), yet still admits 4–6 GB models on a 16 GB Mac with idle desktop apps open.
  - **Metal working-set reserve (`backend/metal/backend.go`):** Cap Metal allocations against `recommendedMaxWorkingSetSize - metalWorkingSetReserve` (e.g. 1 GiB reserved for WindowServer / compositor GPU wiring and transient prefill scratch) in addition to `metalMemoryCeiling(ram)`.
- **Linux `Available` (`internal/runtime/mem/probe/read_linux.go`):**
  - Compute `EffectiveAvailable = min(MemAvailable, CgroupAvailable)` by walking `/proc/self/cgroup` (`0::<path>`) and every ancestor up to `/sys/fs/cgroup`, reading `memory.high`, `memory.max`, `memory.current`, and `memory.stat` (`inactive_file` + `active_file` reclaimable cache). Unknown or `max` limits leave `MemAvailable` unchanged.

### Layer 2: Runtime load & serving memory guard (`internal/runtime/mem/probe`, `internal/guard/swapguard`, `internal/app/serveapp`)

Replace the broken cumulative-stock tripwire with **kernel pressure + active swap I/O rate** signals that drop back to zero once pressure subsides (fixing permanent HTTP 503 latch-up):

- **macOS (verified available via `sysctl` on macOS 26.7.3, zero fork, un-rate-limited):**
  - `kern.memorystatus_vm_pressure_level` (`1` = normal, `2` = warn, `4` = critical).
  - `vm.compressor.swapper.swapouts_pressure` and `vm.compressor.swapper.swapins_pressure` (cumulative page counts of actual pressure-driven disk swap I/O, multiplied by `hw.pagesize`; fallback to `host_statistics64` `swapins`/`swapouts` if absent on older macOS).
  - `vm.swapusage` (`xsu_used`, actual disk swap in use) as hard backstop.
  - **Serving rules:**
    - Trip immediately on `pressure_level >= 4` (CRITICAL).
    - Trip on sustained `pressure_level >= 2` (WARN for >= 2 consecutive polls) **combined with** active disk swap I/O (`delta(swapouts + swapins) > 64 MiB` over a 10 s window).
    - Trip on active disk swap thrashing alone (`delta(swapins) > 32 MiB/10s` or `delta(swapouts) > 128 MiB/10s`).
    - Backstop: system disk swap growth (`vm.swapusage`) > `BackstopMB` (4,096 MB, or raised with `GOINFER_SWAP_GUARD`).
    - **Recovery:** `pressure_level <= 1` AND `delta(swap_io) == 0` AND backstop within threshold for `ResumeAfter` (30 s).
    - `task_vm_info.compressed` is removed as a tripwire and kept for diagnostics.
  - **Load-time rules:** Poll every 500 ms (not 2 s, so sub-second loads are actually observed). Abort if `pressure_level >= 4` OR disk `vm.swapusage` grows more than `ThresholdBytes` (+512 MB default) during the load.
- **Linux / Nobara (zero fork, O(1)):**
  - Kernel PSI: `/proc/pressure/memory` and, when constrained, the process's cgroup v2 `memory.pressure` (`some avg10`, `full avg10`, `total` us).
  - Swap saturation & device type: `/proc/meminfo` (`SwapTotal`, `SwapFree`), `/proc/swaps` (distinguish `zram`-only vs disk-backed swap), `/proc/vmstat` (`pswpin`, `pswpout`).
  - Per-process `VmSwap`: fast O(1) read of `/proc/self/status` + `/proc/<pid>/task/*/children` (fallback to full scan only if `children` is unavailable).
  - **Serving rules:**
    - Trip on PSI stall: `full avg10 >= 10%` OR `some avg10 >= 25%` (system or cgroup, taking the max — fires well before `systemd-oomd`'s 80% kill line and works even when `SwapTotal == 0`).
    - Trip on swap saturation: `SwapTotal > 0` and `(SwapTotal - SwapFree) / SwapTotal >= 0.85` (fires before `systemd-oomd`'s 90% swap-exhaustion kill on zram boxes).
    - Trip on active disk swap thrash (when non-zram disk swap is configured): `delta(pswpin) > 32 MiB/10s` or `delta(pswpout) > 128 MiB/10s`.
    - Backstop: system swap growth > `BackstopMB` (4,096 MB) when non-zram disk swap exists.
    - **Recovery:** PSI `some avg10 < 5%` AND `full avg10 < 1%` AND swap saturation `< 80%` AND active disk swap rate `== 0` for `ResumeAfter` (30 s).
  - **Load-time rules:** Poll every 500 ms. Abort on PSI (`full avg10 >= 10%` or `some avg10 >= 30%`), swap saturation `>= 85%`, or (when non-zram disk swap is present) per-process `VmSwap` growth `> ThresholdBytes`.

### Layer 3: Benchmark harness void rules (`cmd/repotool/void_rule.go`)

- **macOS:** Replace `exec.Command("vm_stat")` in `vrSwapIOMB` with direct `sysctl` reads of `vm.compressor.swapper.swapins_pressure` and `vm.compressor.swapper.swapouts_pressure` (zero fork, un-rate-limited, with `vm_stat` fallback if absent). Record `pressure_level` in start/end snapshots and void if `pressure_level >= 4`. Start gate automatically benefits from the fixed `probe.Read().Available`.
- **Linux:** Record PSI `some total` / `full total` (microseconds) in `vrSnapshot` and allow voiding on sustained memory stall during timed cells (catching reclaim stalls on zram-only and swapless hosts).

---

## 4. Diagnostic experiment on 16 GB Apple M1 Pro (2026-12-15)

**Question:** On a 16 GB Apple M1 Pro serving Phi-3-mini (3.8B Q4_K, 4,096-token context), do `kern.memorystatus_vm_pressure_level` + `vm.compressor.swapper.swap{in,out}s_pressure` cleanly separate harmless in-RAM compression (`--kv-sessions 1` and idle-slot compression) from real thrashing (`--kv-sessions 2` with both slots hot), whereas `task_vm_info.compressed` false-positives?

**Setup (Tier 1, by day, exclusive timing lock):**
- Model: Phi-3-mini-4k-instruct Q4_K Metal `.giw` (local SSD).
- Server started with `GOINFER_SWAP_GUARD=off` (diagnostic observation only) and sampled every 500 ms for:
  - `task_vm_info` (`phys_footprint`, `compressed`, `resident`),
  - `kern.memorystatus_vm_pressure_level`, `vm.swapusage` (`used`),
  - `vm.compressor.swapper.swapins_pressure`, `vm.compressor.swapper.swapouts_pressure`, `vm.compressor_swapouts_under_30s`,
  - `vm.compressor.pages_compressed_incore`, `vm.compressor.pages_swapped`,
  - per-request TTFT and decode tok/s.
- **Arm A (`--kv-sessions 1`, 1.51 GiB KV):** load → warmup (128 tok) → 3 requests at ~3,500-token prompts (32 decoded tokens each).
- **Arm B (`--kv-sessions 2`, 3.02 GiB KV, current default):** load → warmup (128 tok) → alternating 2 distinct ~3,500-token conversations (4 requests total, forcing both KV slots hot).
- **Expected wall time:** ~2–3 minutes total.

### Experiment results (2026-12-15, Apple M1 Pro, 16 GB, macOS 26.7.3)

Ran under exclusive timing lock (`memguard-exp`, duration 2m26s, Phi-3-mini-4k Q4_K `.giw` on local SSD, `GOINFER_SWAP_GUARD=off`):

| Metric | Arm A (`--kv-sessions 1`, 1.51 GiB KV) | Arm B (`--kv-sessions 2`, 3.02 GiB KV) |
|---|---|---|
| Pre-run `reclaimable` / `available` (`kern.memorystatus_level`) | 8.88 GiB / 12.79 GiB (83%) | 10.80 GiB / 11.83 GiB (77%) |
| Samples (500 ms interval) | 162 | 114 |
| `task_vm_info.compressed` peak | **4.336 GiB** (+4,440 MiB — 8.5x the 512 MiB guard!) | **2.627 GiB** (+2,690 MiB — 5.2x the 512 MiB guard!) |
| `task_vm_info.phys_footprint` peak | 7.421 GiB | 9.100 GiB |
| `kern.memorystatus_vm_pressure_level` max | **1 (NORMAL)** across all 162 samples | **2 (WARN)** briefly for ~1 s during slot-0 reuse, then back to 1 |
| `vm.swapusage` growth | **0.0 MB** (335.75 MB flat) | **0.0 MB** (335.75 MB flat) |
| `vm.compressor.swapper.swapouts_pressure` delta | **0.0 MB** | **0.0 MB** |
| `vm.compressor.swapper.swapins_pressure` delta | **0.06 MB** (4 pages) | **0.0 MB** |
| `vm.compressor_swapouts_under_30s` delta | **0** | **0** |
| Cold 3,670-tok prefill + 32-tok decode wall time | `req1`: 22.736 s, `req2`: 22.649 s (`req3` 3,900 tok: 25.018 s) | `req1`: 22.638 s, `req2`: 22.812 s |
| Warm reused 3,670-tok turn wall time | — | `req3`: 1.917 s, `req4`: 1.727 s |

**Conclusions verified by data:**
1. `task_vm_info.compressed` is decisively invalidated as a macOS swap-guard signal: even on a healthy 1-slot run with 8.88 GiB reclaimable, `0.0 MB` disk swap I/O, `NORMAL` pressure throughout, and rock-solid 22.6–22.7 s request latency, `task_vm_info.compressed` reached **4.34 GiB** (driven by XNU compressing idle anonymous weights, untouched KV pages, and cold host prefix-snapshot pages in RAM).
2. `kern.memorystatus_vm_pressure_level` + `vm.compressor.swapper.swap{in,out}s_pressure` + `vm.swapusage` cleanly passed both healthy arms with zero false trips, including the 1-second transient WARN in Arm B that carried `0.0 MB` disk swap I/O and self-cleared.
