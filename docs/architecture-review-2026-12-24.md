# goinfer architectural review — 2026-12-24

<!-- citations-at: 45d87bc2120f -->

> **Status: open.** An independent review of the whole repository at commit `45d87bc2120f` (2026-12-24). Findings carry
> IDs (D defect, S structural, M minor) so each can be dispositioned in place. No earlier audit or review was opened
> while writing it. Section 1 says what was measured, what was executed and what was only read; section 9 says what
> was not looked at. D1 and D2 are fixed; each carries its disposition.

## Summary

goinfer at this commit is 360,229 lines of production Go and 549,800 lines of tests in seven modules. The repository
is under seven months old, and over the last twelve weeks it took 8,175 non-merge commits, about 96 a day. For code
grown at that rate the foundations are disciplined: import direction is a tested artifact, every family's CPU forward
runs through one program walker, memory decisions are pure functions with a census, goldens are pinned to a separate
reference implementation, and CI refuses a green that ran nothing. Section 3 lists what should stay exactly as it is.

The structural risk follows one pattern: **the same fact is written down in two or more places and kept in agreement
by a test.** A layer's meaning lives in the `Architecture` descriptor, in the program derived from it, in the CPU
walkers, in each GPU backend's step functions and in the per-format weight builders. A backend's abilities live in the
backend and again in core-side tables. A KV allocation is priced by a formula in one module and made by an allocator
in another. Two functions choose how a model file is opened. The binary and the library handler each finalise the
server's configuration. Leaf packages hold the code while `decoder` holds their state and their tests.

Where the reconciling test runs in hosted CI, the pattern is a cost: fan-out, churn and merge collisions. Where the
test needs a GPU it is a risk. Hosted CI runs five of Metal's 1,041 tests, and its own record puts a deviceless run at
about an eighth of the CUDA module's statements. Product pull requests merge themselves on green, and the post-merge
Metal device suite has had a red open for nine days.

Checking the serving slice turned up two defects, both reproduced by throwaway tests (Appendix A): the library handler
`server.NewHandler` silently ignores `-kv-share off`, `-kv-host-bytes` and `-kv-disk-bytes` (D1), and an unload that
completes during an idle-demote sweep crashes the process (D2). Two more were found by reading (D3, D4).

The decision of 2026-12-17 to freeze family breadth at 71 makes this the cheapest moment to change the seams the
families multiply through, because no bring-up is in flight. Section 8 gives a recommended order of work.

| ID | Finding | Kind | Evidence |
|---|---|---|---|
| D1 | The library handler drops three KV flags and never runs idle demotion | defect | executed |
| D2 | An unload that completes during an idle-demote sweep crashes the process | defect | executed |
| D3 | The automatic weight-streaming retry loads outside the load-time swap guard | defect | read |
| D4 | A guard against per-family layer loops can no longer fail | defect | read |
| S1 | `decoder.Model` is still the hub: the leaf split moved code, not state or tests | structural | measured |
| S2 | The family × backend matrix is described several times | structural | measured |
| S3 | The resident contract is the union of two backends' fast paths | structural | measured |
| S4 | GPU correctness is established after merge, on two machines | structural | measured |
| S5 | Memory has a sound decision core and no single owner of the budget; two load routers | structural | read |
| S6 | Serving composition lives in the binary; the turn pipeline is copied per wire surface | structural | measured |
| S7 | Process-global mutable state and test seams ship in production code | structural | measured |
| S8 | Process mass and proxy ratchets | structural | measured |
| S9 | The public surface and the module boundary are workspace seams | structural | measured, executed |

## 1. Scope and method

**Scope.** All seven modules at `45d87bc2120f`: the root, `backend/webgpu`, `backend/cuda`, `backend/metal`,
`demo/agent`, `apps/sdktest` and `apps/site`. The review is architectural: structure, seams, coupling, where state
lives, how correctness is established, and what the shape costs. Performance and numerical accuracy were out of scope.

**Independence.** No audit or review under `docs/` or `docs/completed/` was opened. `docs/ARCHITECTURE.md`,
`docs/layout.md`, `docs/api-tiers.md`, `RELEASING.md`, the agent instruction files and the product decisions recorded
on 2026-12-17 were read as statements of intent, and the review judges the code against them and against the project's
own goals: pure Go, cgo-free, one binary, parity-gated, never swap.

**Evidence.** Each finding is labelled with how it was established.

- **Executed:** two throwaway tests injected with `go test -overlay`, so no file entered the tree (Appendix A), and
  planted lines fed to the API gate's classifier (S9).
- **Measured:** the import graph from `go list -json` under each backend's build tags; an AST census over all 4,459 Go
  files; the changed-file list of every non-merge commit from 2026-10-01 to 2026-12-24; type-checked member-usage and
  reachability censuses; read-only GitHub API reads of branch protection, issues and workflow runs.
- **Read:** established by reading the named declarations.
- **Inferred:** a consequence argued from the above and not observed.

Six slice reviews ran in parallel (core forward, backends, memory and load, serving, tests and tooling, public API and
modules). Their headline claims were re-checked against the tree before use; Appendix B lists the checks that were
re-run. Numbers marked *slice* were produced in a slice and spot-checked, not recomputed.

**Not executed.** No test suite, gate, benchmark, real-checkpoint test or GPU device test. The review ran in a 4-vCPU
Linux container with no GPU.

## 2. The system as found

A load goes through `internal/runtime/modelload`, which chooses a route (the source directly, or a `.giw` sidecar
built from it); `internal/runtime/wbuild` builds weights from safetensors or GGUF; `decoder/config` and
`internal/runtime/families` resolve an `Architecture`; `decoder/arch` derives a `program` from it. On the CPU,
`internal/runtime/cpuengine` walks the program. On a GPU, a backend module registers itself at `init`, builds a
resident from the `*decoder.Model`, and serves the resident contract in `decoder/resident/subsystems.go`; host-side
policy sits in `residency`, `kvmgr`, `kvsnap` and `specdecode`. Fit, swap and prefill-admission decisions are made in
`internal/runtime/mem` from readings taken in `mem/probe` and prices from `memprice`. The server is
`server.NewHandler` over `internal/app/serveapp`, which owns the model registry, liveness and admission and drives
`engine.Engine`. A Go program can also use `infer` or `decoder` directly.

| Area | Non-test lines | Test lines |
|---|---:|---:|
| `decoder` (the package) | 20,969 | 126,183 |
| `decoder/*` subpackages | 8,669 | 2,612 |
| `internal/runtime/*` | 71,912 | 36,403 |
| `chat`, `constrain`, `tokenizer`, `multimodal`, `pull`, `embeddinggemma2`, `infer`, `engine`, `server` | 27,220 | 32,505 |
| `internal/app/serveapp` and its leaves | 27,019 | 45,288 |
| other `internal/*` (vision, audio, decision heads, codecs) and other apps | 43,304 | 24,740 |
| `backend/cuda` module | 35,586 | 107,632 |
| `backend/metal` module | 36,190 | 101,832 |
| `backend/webgpu` module | 27,964 | 41,591 |
| development tooling under `cmd/` | 37,050 | 15,166 |
| guards, layout tests and test support under `internal/` | 16,360 | 12,184 |
| everything else (apps, demos, product binaries, Go under `docs` and `scripts`) | 7,986 | 3,664 |
| **Total** | **360,229** | **549,800** |

The largest method sets: `backend/cuda/resident.go:cudaResident` 535, `decoder/model.go:Model` 349,
`backend/metal/model.go:resident` 323, the WebGPU kernel `Context` 190, the serve `server` 159.

## 3. What holds up

These are properties the review found to be real, and most are enforced by a test.

- **Import direction is a tested artifact.** `internal/layout/imports.json` holds 69 rules and the recorded arrow set;
  `internal/layout/arrows_test.go:TestLayout_arrows` fails on any import that is not recorded. The root module has six
  direct requirements and no GPU or cgo dependency. `constrain`, `tokenizer`, `internal/runtime/program` and
  `internal/runtime/mem` import no other goinfer package.
- **One CPU forward for every family.** `decoder/model_forward.go:Model.runLayers` reaches
  `internal/runtime/cpuengine/program_cpu.go:Engine.WalkToken`, which implements all 22 operation kinds for every
  entry of the family registry. No per-family token loop remains.
  `decoder/program_test.go:TestProgram_L_everyParameterIsLive` holds every program parameter live, with mutation
  plants beside it.
- **Memory decisions are pure and censused.** `internal/runtime/mem` has no repository imports and no package
  variables; operating-system memory reads are confined to `mem/probe` by a scan test; the decision census runs in
  hosted CI; the CUDA fit decision (`backend/cuda/internal/fitdecide`) is device-free and runs there too.
- **Numerical provenance is engineered.** Each of the 72 parity records names the code it depends on and carries a
  content hash; goldens come from pinned tags of a separate reference implementation; the refresh script refuses when a
  golden fails and when none ran.
- **CI refuses vacuous greens.** Typed skip tokens, zero-match guards before named runs, and a gate tool that grades a
  run as vacuous or empty. `main` has 18 required checks. Of the last 100 push runs of the CI workflow on it
  (2026-12-21 to 2026-12-24), 86 succeeded, 12 were cancelled and 2 failed.
- **Capability discovery is uniform.** A backend states what it can do through availability predicates with no-op
  defaults, and a scan test bans ad-hoc interface assertions. A device ledger makes partial-build cleanup simple, and a
  runtime self-test against the CPU path protects users where hosted CI cannot run a device.
- **Lifecycle and failure are deliberate.** Close-while-generating is implemented (`decoder/lifecycle.go:modelLife`),
  and the core's 18 `panic` sites guard invariants and are not used for control flow (*slice*).
- **Serving trust boundaries are centralised** in one guard package: constant-time key comparison, body limits, admin
  routes only with a key or on an owner-only socket, no outbound HTTP client and no process execution in the server
  (*slice*, read).
- **Function-level hygiene is real.** Of 12,952 non-test functions, 11,750 are under 50 lines and five exceed 200.
  Build time is not the constraint: on the review container a cold `go build ./...` of the root module took about half
  a minute and the `decoder` test binary under twenty seconds.
- **Decisions are written down.** For nearly every structure that looked odd there was a dated decision and a reason
  (section 7). Much of what follows is therefore the cost side of trade-offs the project made knowingly.

## 4. Defects found in passing

### D1. The library handler drops three KV flags and never runs idle demotion (executed)

`server/server.go:NewHandler` documents its flags as the serve binary's own, with the same meanings and defaults. They
are parsed by the same flag set, but four derived settings are computed only in the binary's
`internal/app/serveapp/main.go:parseServeFlags` (`kvShareOff`, `kvHostBytes`, `kvDiskBytes`, `kvDemote`), and the
idle-demote goroutine is started only by `internal/app/serveapp/main.go:watchShutdown`.
`internal/app/serveapp/handler.go:NewHandler` does neither. With `-kv-share off -kv-host-bytes 1G -kv-disk-bytes 2G`
the probe logs:

```
handler's config:     kvShareOff=false kvHostBytes=0 kvDemote=false kvDiskBytes=0
binary would derive:  kvShareOff=true kvHostBytes=1073741824 kvDemote=true kvDiskBytes=2147483648
model spec 0 -> decoder.Options: KVShareOff=false KVHostBytes=0 KVDemote=false KVDiskBytes=0
```

Consequences:

- A program that embeds the handler and passes `-kv-share off`, so that conversations on a GPU-resident model do not
  copy each other's KV rows, gets sharing anyway, with no error.
- The binary's rule that turns sharing off for a network listener without an API key
  (`internal/app/serveapp/flags.go:kvShareOffFor`) has no counterpart: the handler does not know its listener.
- `-kv-host-bytes` and `-kv-disk-bytes` are accepted and ignored, and `-kv-idle-demote` never demotes.

The cause is architectural. Configuration is finalised inside the binary's `main`, between `os.Exit` calls, so the
second entry point re-implements a subset by hand. The four settings above are the whole of what `parseServeFlags`
derives after validation; the earlier steps are already repeated in the handler.

**Recommendation.** One finalisation step on the serve configuration that both entry points call and that returns
errors. Add a test that sends every registered flag through both paths and compares the resulting server configuration
and `decoder.Options` field by field, so a new flag cannot drift. Decide what an in-process handler assumes about its
listener, since it cannot observe one.

**Disposition (2026-12-24).** Fixed in `bf798326b2b0`. One step on the serve configuration derives the four settings
for both entry points and returns its errors, and both start the idle demoter through one function, which the handler
stops when it closes. The handler is read as a loopback bind, because the program that embeds it decides who reaches
it: sharing stays on unless `-kv-share off` is passed, and the public doc comment says so. An embedding program's
GPU-resident models now get the default `-kv-host-bytes auto` budget, which the fit check at load counts;
`-kv-host-bytes 0` keeps the earlier behaviour. Not done: the test over every registered flag. The added test
compares the two paths for the KV flags only, and the binary's other steps still run between its exits.

### D2. An unload that completes during an idle-demote sweep crashes the process (executed)

`internal/app/serveapp/main.go:demoteLoop` takes a snapshot of the loaded models and, for each, calls
`DemoteIdle` on the model's session LRU under the model's session lock. The unload drain,
`internal/app/serveapp/liveness.go:server.startDrain`, saves sessions under that lock, releases it, then closes the
model's native resources and sets the model's session LRU to nil with no lock held.
`internal/app/serveapp/sessions/sessions.go:LRU.DemoteIdle` dereferences its receiver. The sweep's goroutine has no
`recover`, so the panic ends the process. The drain is reached from
`internal/app/serveapp/admin.go:server.unloadByName` (the admin route and the web UI) and from
`internal/app/serveapp/keepalive.go:server.unloadIdle`, which needs no operator action.

The probe replays the interleaving in a fixed order (snapshot, complete unload, sweep body) and logs:

```
before unload: lm.sessions non-nil = true
unloadByName: ok=true status=200 body=map[freed:true id:tiny status:unloaded]
after unload:  lm.sessions non-nil = false
sweep body on the pre-unload snapshot: PANIC: runtime error: invalid memory address or nil pointer dereference
```

It needs `-kv-idle-demote` and an unload that completes between the sweep's snapshot and its visit to that model. The
window is widest with two or more models: while the sweep demotes one model's sessions to disk, another model's unload
completes, and the sweep then reaches it. Between the native close and the nil assignment there is a second window, in
which the sweep would run against sessions whose native KV is already closed; that one was not probed.

The existing guard is `internal/app/serveapp/limits_test.go:TestStartDrain_savesSessionsUnderTheLRULock`, which scans
the drain's source for a lock within six lines above the save call and says a behavioural test would be flaky. It pins
the shape of an earlier fix and cannot see the adjacent unlocked write. The probe shows the interleaving can be
replayed with no race.

**Recommendation.** Make the sweep a participant in the liveness protocol: resolve each model the way a request does,
so the drain waits for it, or do the native close and the nil assignment under the session lock and check for nil in
the sweep. Give the server's background goroutines (the demote loop, the halt-file poller, the shutdown watcher) the
recovery the drain already has. Replace the source scan with the replay.

**Disposition (2026-12-24).** Fixed in `876346949ba3`. The drain saves and releases the sessions in one critical
section under the session lock, before it closes anything, and the sweep skips a model whose sessions are gone, which
closes both windows. The sweep was not made a liveness participant: the idle unload tests for idleness by trying the
liveness lock, so a sweep holding it would make a model look busy. The shutdown checkpoint and the session restore
that follows a load reach a model the same way and got the same check; a checkpoint that visited an unloaded model
removed the snapshots the unload had just saved before failing on the nil store. The replay is now a test for all
three, beside one that runs sweeps across a real unload and fails under the race detector if the release leaves the
lock. The source scan stays. Not done: recovery for the background goroutines, which is a choice between ending the
process on an unexpected panic and serving on.

### D3. The automatic weight-streaming retry loads outside the load-time swap guard (read)

In `internal/runtime/modelload/modelload.go:Load`, the first attempt goes through
`internal/runtime/modelload/modelload.go:loadGuarded`, which arms the load-time swap tripwire for a `.giw` load,
"streamed or not", and for a direct `.gguf` build. When that attempt is declined for fit and the source is a plain
`.gguf`, `Load` builds the sidecar and then calls `decoder.Load` directly. The sidecar build is watched; the load after
it is not. The one path taken because the model did not fit resident memory is the one that loads without the tripwire.
No reason is recorded at the call site.

**Recommendation.** Route the retry through the guarded loader, or record why it is exempt.

### D4. A guard against per-family layer loops can no longer fail (read)

The first half of `decoder/ownforward_test.go:TestProgram_noFamilyLoopAndEveryFamilyWalks` searches the `decoder`
package's files for methods on `*Model` named `runLayersXxx` with the token-step signature. The family-named batch
loops now live in `cpuengine` on `*Engine` with other signatures
(`internal/runtime/cpuengine/forward_qwen35_n.go:Engine.RunLayersQwen35N`,
`internal/runtime/cpuengine/forward_gemma4_batched.go:Engine.RunLayersGemma4FromEmbedN`), and
`decoder/forwardn.go:Model.runLayersQwen35N` has a signature the pattern does not match. That half of the test passes
whatever is added. The second half, that every family walks, still bites.

**Recommendation.** Point the scan at the package and receiver that now hold the loops, or delete the half that cannot
fail.

## 5. Structural findings

### S1. `decoder.Model` is still the hub: the leaf split moved code, not state or tests (measured)

The decomposition of `decoder` into leaf packages under `internal/runtime` is real in import direction. It is
mechanical in state ownership and in testing.

- **The type.** `decoder/model.go:Model` has 349 methods (215 exported) and 42 fields. A type-checked usage census
  puts them in nine clusters (*slice*): residency and the backend seam 75, fit and byte pricing 47, generation 45, test
  hooks 45, CPU forward 44, option accessors 42, sessions and KV 28, lifecycle and adapters 18, interpretation 5. Of
  the 170 exported methods that are not test hooks, 68 exist for a backend's consumer interface: 9 are common to all
  three backends and 38 serve exactly one. Six have no caller at all: `CPUBatchDecodeMode`, `KVF16DeclineReason`,
  `CPUKVF16DeclineReason`, `ResidentGemma4Step`, `ResidentRecurrentStep` and `SidecarFor`.
- **Churn.** In the twelve-week window `decoder/model.go` changed in 219 commits, more than any other production file;
  `decoder/residency.go` in 134, `decoder/testhooks.go` in 98, `decoder/fitguard.go` in 87.
- **State never left.** `decoder/residency_host.go:Model.resHost` builds a `residency.Host` on every call. It sets 22
  of the struct's 23 fields, five of them pointers into `Model`'s own fields and four copied from package globals, and
  it has 104 non-test call sites. `decoder/model_forward.go:Model.cpuEngine` returns a CPU engine by value at 36.
- **Tests never left.** `decoder` has 20,969 non-test lines and 126,183 test lines in 721 files. `cpuengine` has
  12,826 and 3,221; `wbuild` 9,527 and 1,470; `decoder/arch` 2,435 and 52. Forty-eight `decoder` test files import
  `cpuengine`; fifteen forwarder files re-create old unexported names for them, and 76 of `cpuengine`'s 184 exported
  identifiers are referenced only from other packages' tests (*slice*). In the four weeks to 2026-12-24 `wbuild`'s
  production files changed in 63 commits and its tests in 22; `decoder/arch` in 41 and 1.
- **A test seam shapes the production type.** `Model` must stay copyable by value for a seam that copies it (19 test
  sites), so its lifecycle state is an `unsafe.Pointer` and a raw `int32` instead of typed atomics, and its adapter
  state sits behind a pointer. The field comments say so.

**Why it matters.** Every feature in residency, fit, generation or interpretation lands on one type and two or three
files. At this commit rate that is where merges collide, and the exact-count ratchet on the package (S8) makes each
addition edit the same line. A leaf whose state and tests live in another package is hard to test, parallelise or
reason about on its own, which was the purpose of extracting it. Build time is not the problem (section 3); collisions
and blast radius are.

**Recommendation.** In this order:

1. Give each leaf its state. A residency state object built once at load and held by `Model` replaces the per-call
   host; the same for the CPU engine.
2. Retire the value-copy seam so lifecycle fields can be typed.
3. Move tests with the code, leaf by leaf, and delete the forwarders and the test-only exports as each leaf's tests
   arrive.
4. Route the 38 single-backend accessors through the view types or the program, so `Model` stops growing per backend.

### S2. The family × backend matrix is described several times (measured)

The model family is the unit of growth, and four execution targets multiply it.

- **The descriptor is still the source of truth.** `Architecture` has 77 fields. The program is derived from it by
  one chain of 19 family-pointer branches (`decoder/arch/program.go:Architecture.LayerOps`), and family-pointer nil
  checks appear 104 times in `decoder/arch` alone (*slice*).
- **The program is half intermediate representation, half dispatch tag.** Twelve of the 22 operation kinds are family
  opcodes (`internal/runtime/program/program.go:OpKind`); `OpQwen4` and `OpInkling2` are a whole layer each.
- **The walkers read past the program in four places**, against the package's own contract that every implementation
  reads its parameters from the operation and never from the `Architecture`: native sparse attention (three branches
  on the descriptor in `cpuengine`; the `program` package does not mention it), SenseNova's pre-loop visit, qwen3.5's
  batched gated attention, which derives its attention parameters a second time, and the embedding stage (*slice*; the
  first was re-checked).
- **GPU backends consume it unevenly.** CUDA reads mostly the program, Metal a mix, WebGPU the older accessors
  (*slice*). Admission is split the same way: operation tables for Metal and CUDA
  (`decoder/features.go:residentBackendTables`) and a feature set for WebGPU
  (`decoder/features.go:residentBackendFeatures`). Resident shape and mixer are derived twice and held together by one
  test, and the two mixer enumerations list the same mixers in different orders (*slice*).
- **Loading repeats the pattern per source format.** `wbuild` has 14 per-family safetensors builders and 9 per-family
  GGUF loaders; 5,426 of its 9,527 lines sit in 18 single-family files, and eight families have code on both sides.
  There are 28 per-family config files and 23 per-family GGUF config files (*slice*).

The measured cost of a family, from merge diffs (*slice*; the first and fourth rows were re-derived):

| Bring-up | Production files / packages | Test files | Parity records rewritten |
|---|---|---|---|
| Inkling 2, CPU ([#1401](https://github.com/townsendmerino/goinfer/pull/1401)) | 48 / 16 | 13 | 45 |
| Qwen4-MoE, CPU ([#1640](https://github.com/townsendmerino/goinfer/pull/1640)) | 36 / 12 | 14 | 50 |
| Muse Glimmer variant ([#1775](https://github.com/townsendmerino/goinfer/pull/1775)) | 19 / 9 | 9 | 69 |
| SenseNova-Loop ([#2016](https://github.com/townsendmerino/goinfer/pull/2016)) | 22 / 10 | 6 | all 72 |
| Inkling 2, Metal ([#1550](https://github.com/townsendmerino/goinfer/pull/1550)) | 42 / 11 | 10 | 45 |
| Inkling 2, CUDA ([#1553](https://github.com/townsendmerino/goinfer/pull/1553)) | 13 / 2 | 7 | 1 |

Nine shared files were edited by at least three of the four CPU bring-ups (*slice*).

**Why it matters.** The breadth freeze stops the fan-out from growing. The 18 families still waiting on
real-checkpoint validation will each be touched again, so the seam they go through decides the cost of that work.

**Recommendation.** Make the program the only description that walkers and backends read. Lift the four bypasses into
operation parameters. Use one admission mechanism, the operation tables, for all three GPU backends. Delete the
resident shape accessors once WebGPU reads the program's shape, and keep one mixer enumeration. A whole-layer opcode
is fine when one family uses it: the aim is a single source of truth, not maximal factoring.

### S3. The resident contract is the union of two backends' fast paths (measured)

- **Coverage.** The contract in `decoder/resident/subsystems.go` has 114 methods over four subsystem interfaces. CUDA
  overrides 102, Metal 93, WebGPU 23. Twenty are implemented by all three backends, 64 by exactly two and 30 by exactly
  one (19 by CUDA alone, 11 by Metal alone).
- **Parallel concepts.** Prefill by blocks on Metal and by chunks on CUDA and WebGPU; chained greedy and sampled decode
  on Metal and argmax, top-k and ragged stepping on CUDA. The core chooses between them per backend.
- **Host-side policy is written twice** (*slice*). CUDA's KV pool uses `kvmgr.BlockPool`, which has no other user,
  while Metal carries its own claim, release and free. Drafter attach, adapter attach and the expert caches each exist
  twice, and a third cache policy lives in `internal/runtime/paging`. Metal's drafter attach validates inputs that
  CUDA's does not.
- **Resident objects.** `backend/cuda/resident.go:cudaResident` has 535 methods and reaches 557 fields through 27
  embedded state structs; 246 of the 472 methods that touch state touch two or more of those groups (*slice*).
  `backend/metal/model.go:resident` has 323 methods and 450 reachable fields (*slice*).
- **The core knows the backends by name.** 88 lines of code in 21 non-test `decoder` files carry a backend's name as a
  string literal, and 39 exported `decoder` identifiers have a backend's name in their own. The program package,
  which is the forward as data shared by every backend, holds `internal/runtime/program/support.go:Metal` and
  `internal/runtime/program/support.go:CUDA`, and `internal/runtime/program/sublayers.go:SublayersOf` branches on
  backend names capitalised differently from the names those tables carry.
- **The module split buys dependency isolation, not independence.** Of 1,975 commits that touched a backend module in
  the window, 531 (27%) also changed `decoder` or `internal/runtime`: 31% of CUDA's, 31% of Metal's, 36% of WebGPU's.
  CUDA imports 21 of the root module's `internal` packages, Metal 22 and WebGPU 12.
- **Verification is copied.** Fifty-one test file names are common to CUDA and Metal and 19 to all three, and
  `backend/cuda/gemma1_resident_parity_test.go` still reports a failure to "load metal".

**Why it matters.** A contract shaped as a union grows by a method and a core branch for each new fast path, and a
fourth backend means editing `decoder`. Two host-side state machines for one policy diverge without notice.

**Recommendation.**

1. A backend-neutral conformance suite in the root module, table-driven over the contract, run by each backend on its
   device and by a CPU-backed reference resident in hosted CI. It replaces the copied test files and brings core-side
   policy under a test that runs before merge.
2. Move fast-path selection behind the backend. The core asks for an outcome (decode this many greedy tokens, prefill
   these spans) and the backend chooses blocks or chunks, chain or argmax. The single-implementer methods and the
   paired concepts then leave the contract. Blocks and chunks can stay distinct implementations; only the place where
   the choice is made moves.
3. Lift the host-side state machines into shared leaves over a small device-allocator interface, starting with the
   block pool that already exists.

### S4. GPU correctness is established after merge, on two machines (measured)

- **Hosted CI.** The macOS GPU job builds and vets the Metal module and runs five named tests of its 1,041. The CUDA
  and WebGPU jobs run their suites with no device, so device tests skip: the header of
  `.github/workflows/coverage.yml` records, for a deviceless run on 2026-10-08, 87 top-level tests passed and 329
  skipped for CUDA (12.2% of statements) and 34 and 168 for WebGPU (3.2%). The one job that executes WebGPU kernels,
  on a software rasteriser, is not a required check, and neither is the amd64 forced-fallback lane. The three backend
  modules hold 2,536 of the repository's 7,542 tests, a third.
- **A reproducibility check that does not block.** The CI step that rebuilds the shipped PTX byte for byte from source
  has been `continue-on-error` since 2026-10-13, with a note to remove that with the fix.
- **Merge policy.** Product pull requests merge themselves on green (decided October 2026). Branch protection has 18
  required checks, no required review, no up-to-date requirement, and exempts administrators.
- **Post-merge signal.** Device suites report through issues. The Metal suite's
  [red issue](https://github.com/townsendmerino/goinfer/issues/1780) has been open since 2026-12-15 with nine
  follow-ups, and a [CUDA red](https://github.com/townsendmerino/goinfer/issues/2097) opened on 2026-12-24. The newest
  committed GPU-gate record is dated 2026-12-11 (*slice*).

**Why it matters.** This is where the two-descriptions pattern turns from cost into risk. Core-side admission tables,
pricing formulas and KV policy are reconciled with backend behaviour only by tests that hosted CI skips, while a
quarter of backend changes also change the core. The runtime self-test protects a user; it does not protect `main`.
A census or golden pin that only a device can update cannot be kept green by a pull request's author without the
hardware, so a post-merge red is structural, not an accident.

**Options** (the gates are the maintainer's; these are shapes, in rising cost):

1. Hold pull requests that touch a backend module or the resident contract while a device-suite issue is open. It is a
   few lines of workflow and needs no hardware.
2. The conformance suite of S3 with a CPU-backed reference resident, which moves core-side policy tests into hosted
   CI.
3. Self-hosted runner lanes on the two device machines, running a bounded bit-identity subset as a required check for
   those pull requests.
4. Decide the PTX rebuild step one way or the other: block on it, or replace it with a check that can be made to pass.

### S5. Memory: a sound decision core, no single owner of the budget, two load routers (read)

- **No arbiter.** `internal/runtime/mem/doc.go` describes one budget owner for KV blocks, expert slots and the prefix
  cache as planned and not built. At least nine budgets are each derived from the same available-memory reading
  without subtracting the others (*slice*): the sidecar build guard, the weight cache, the per-request prefill
  fraction, the per-model KV snapshot store, CPU sessions (bounded by count, not bytes), the transcode window, cold
  read-through, fixed caches and companion-model loads. Each is defensible alone. Nothing bounds their sum, which is
  the quantity the never-swap goal is about.
- **Decisions outside the decision package.** Memory comparisons live in at least ten places outside `mem` (*slice*).
  One margin of the same size appears at six sites under five names: `backend/webgpu/kv_slots.go:webgpuSlotHeadroom`,
  `backend/cuda/margin.go:grantReserveBytes`, `backend/cuda/internal/fitdecide/fitdecide.go:SlotMarginBytes`,
  `internal/runtime/mem/policy.go:MetalFitMargin`, and two local constants in the serve tower-fit code. The finding is
  the duplication; the value is the maintainer's.
- **Formulas beside allocators.** The pricing leaf holds Metal's policy by name (seven Metal files import it), while
  CUDA's equivalent arithmetic lives inside the CUDA module, so a backend's memory model is in a different place for
  each backend. Formula and allocator agree by device tests that hosted CI skips (*slice*; S4).
- **Two load routers.** `internal/runtime/modelload/modelload.go:routeFor` and `decoder/sidecar.go:sidecarRoute` each
  decide whether a source opens directly or through a sidecar. The first calls itself the one place the choice is
  made, and the second says it routes by the same rules. They differ:
  - a q4k GGUF under weight streaming is refused by the first and loaded directly by the second;
  - a directory under weight streaming can take a sidecar in the first and never does in the second;
  - the CUDA default for Q4_K GGUF files (`internal/runtime/modelload/modelload.go:nativeGGUFDefault`) exists only on
    the application side.

  A program that calls `decoder.Load` and one that goes through the binaries or `infer` can therefore open the same
  file differently.
- **Test detection in production.** `sidecarRoute` returns the source unchanged when it detects a test binary, so the
  default production route of `decoder.Load` is not the one most `decoder` tests take. The same detection switches off
  swap guards at three other production sites.

The decision of 2026-12-17 to default native-block GGUF loads to zero-copy memory mapping adds a third route on top of
these two.

**Recommendation.**

1. Build the arbiter accounting-first. Every budget registers its reservation with the ledger, and a census test
   asserts the composed sum in named scenarios. Enforcement comes later, and no threshold moves.
2. One named margin in `mem`, referenced by the six sites, at its present value.
3. One router, used by `decoder.Load` and by `modelload`, with the test bypass replaced by an explicit option. Do this
   before the zero-copy route lands.

### S6. Serving: composition lives in the binary, and the turn pipeline is copied per surface (measured)

The concurrency core is sound: one route to a model with a drain protocol, one generation core, and a scheduler of
318 lines on the standard library, replayed against recorded traces. The weight is above and around it.

- **Size and locking.** The serve `server` has 159 methods. The package declares 12 mutex fields across its types,
  and their order is stated only in comments (*slice*). It has 187 package-level variables, most of them aliases to
  its own leaves kept for tests (*slice*), and its 694 tests include no `t.Parallel()` call.
- **The pipeline above the generation core is written out per wire surface.** In the main package's non-test files,
  the prompt-size check appears 14 times, thinking resolution 13, the deferred model exit 18, the KV-decline test 20,
  the streaming-unsupported guard 13, and the lazily-started event stream 9.
- **Four turn loops.** `infer`, the chat application, the server through `engine`, and `demo/agent` each assemble a
  chat turn; the reply splitter is built at six sites and the reasoning budget at four. `infer`, the documented short
  path for Go programs, uses neither `engine` nor the serving codec and is imported by no binary (*slice*).
- **Two consequences already observed:** D1 (configuration finalised in `main`) and D2 (a background loop outside the
  liveness protocol).

**Recommendation.** One turn pipeline parameterised by a wire codec, used by every surface and by `infer`. Split
`server` along the seams its methods already show: registry, load, liveness and admin (40 methods); wire handlers
(49); embeddings, rerank, speech and decisions (25); jobs and batches (16); the web UI (11) (*slice*). Take
configuration finalisation out of `main` (D1).

### S7. Process-global mutable state and test seams ship in production code (measured)

- **Globals on the forward path.** `decoder` has 178 package-level variables; 65 are unsynchronised mutable state
  (46 seams and tunables, 11 diagnostic accumulators, 8 environment reads at package init) (*slice*). `cpuengine` has
  64, including exported seams read while a token is computed. Two models in one process share all of them. That
  matters more since 2026-12-17, when the in-process Go library became one of the two product wedges.
- **Seams in shipped backends.** 160 package-level variables named for tests live in production-tagged files (Metal
  69, CUDA 55, WebGPU 32, four elsewhere; `internal/layout/fortest_globals_test.go:forTestGlobalsRatchet`), read at
  about 250 branch sites (*slice*). The ratchet goes by name: at least 13 seams with other names escape it, and its
  zero for `decoder` is true only by name (*slice*).
- **Parallelism.** `t.Parallel()` appears in 42 of 2,839 test files.
- **Registries.** CUDA's and Metal's `init` each make 15 registration calls into five packages; WebGPU's makes three
  into two. Two slots are unkeyed and last-writer-wins (`internal/vision/resident.go:RegisterResident` and
  `internal/vision/qwen_resident.go:RegisterQwenResident`), and `decoder/kvpolicy.go:RegisterKVF16Policy` writes its
  map without the lock the other registries take.

**Recommendation.** Per-model configuration for anything read on the forward path; the per-model knob snapshot in
`decoder/knobs.go` is the pattern to extend. A shrinking-only ratchet on every package-level mutable variable, not on
a name. One registration per backend, carrying a struct of capabilities.

### S8. Process mass and proxy ratchets (measured)

- **Tooling ships with the product.** About 50,000 non-test lines of process tooling (the development commands under
  `cmd` and the gate packages under `internal/guard`), 14% of production Go, sit in the root module. `cmd/repotool`
  alone is 30,045 lines, the largest package in that module.
- **Records dominate the repository.** `docs/measurements` holds 11,204 of 18,265 tracked files (61%). In the window
  40.5% of commits touched `docs` and 35.9% touched `docs/measurements`. Tracked content is about 500 MiB.
- **Exact-count ratchets act as a write lock.** In the last 30 days the `decoder` size file
  (`internal/guard/qualityscan/testdata/decoder.ceilings`) changed in 172 commits, the import snapshot in 218 and the
  parity records in 361 (*slice*). The size file holds the package at exactly 20,969 lines and `Model` at exactly 349
  methods, and its history records reductions made by trimming doc comments. Twenty functions sit at 191 to 200 lines
  under the 200-line ceiling. Test code is exempt, and 90 test functions exceed 200 lines.
- **Parity freshness.** Of 417 commits that touched the parity records, 321 only refreshed hashes, 41 records at a
  time on average, and 22 moved a validation date (*slice*). The key is conservative on purpose, and a finer one
  already runs in shadow on every push to `main` (`internal/guard/paritykey`).
- **Two test selectors.** The day loop picks `decoder` tests by file name and identifier matching with a cap of 150
  names (`cmd/repotool/touched.go`), while a sound selector exists in `internal/guard/gatequick`. A pass from the
  first, followed by a self-merging pull request, makes CI the first full run.
- **An unregistered test surface.** Tests read 679 distinct `GOINFER_` environment names at 1,351 sites; 636 appear in
  neither `docs/env-vars.md` nor `testdata/assets.json`. Production reads are held to a registered list of 46.

**Why it matters.** Enforcement is strongest on proxies (line counts, comment style, import snapshots) and weakest on
device behaviour (S4). A counter that every `decoder` change must edit serialises pull requests, and counting lines
rewards trimming comments and moving mass into unratcheted test files.

**Recommendation** (these are the maintainer's gates; the recommendation is about their shape):

1. Structural ratchets in place of counts: no new method on `Model` outside named clusters, no new backend-name literal
   in `decoder`, no new package-level mutable variable.
2. Tooling in its own module, as `apps/site` already is, so consumers do not download it and product ratchets do not
   count it.
3. Measurement archives out of the main repository's history, into a sibling repository or release assets with
   digests.
4. Promote the shadow parity key once its disagreement log is quiet.

### S9. The public surface and the module boundary are workspace seams (measured, executed)

- **`decoder`'s public API is mostly a seam between this repository's own modules** (*slice*). It exports 713
  identifiers. Of its 405 package-level names, 235 (58%) re-export or forward to another package. 184 identifiers are
  used in production only by the backends, 217 by nothing outside the package, and 52 of the 99 type aliases by no
  code in any module. The Hard tier promises 25 of them.
- **Public packages expose types a consumer cannot name.** Fourteen `multimodal` functions take `internal` vision or
  audio types; `engine/local.go:Local` has a field of an `internal` type; methods of the runtime subsystem take
  `internal` types, so the contract cannot be implemented outside the repository; aikit types appear in 85 exported
  elements (*slice*).
- **The API gate has three holes that matter at 1.0** (executed). `scripts/apidiff_check.sh --classify`, given planted
  removals, reports these as Experimental and exits 0: `SamplingParams.Temperature`, `Generation.PrefillReused`,
  `chat.Turn.Content`, `decoder.ErrClosed` and `(*Tokenizer).NewStream`. All five are on types or names that
  `docs/api-tiers.md` lists as Hard. The causes: fields of Hard structs are checked only when listed one by one; three
  names in the document's Hard section are missing from `testdata/apidiff/hard_tier.txt`; and the comparison baseline
  is frozen at an old tag, so a Hard name added since cannot be seen as removed.
- **Root and backend versions can skew unguarded.** The backends compile against the root module's `internal`
  packages and against 184 identifiers that exist for them, yet require only a minimum root version, and
  `decoder/backend.go:RegisterBackend` takes a name and a factory and compares no version.
  `apps/sdktest/go.mod` requires a root version five minor releases old while importing `server`, which that version
  does not contain; the requirement holds only inside the workspace.
- **The aikit boundary is historical.** The quantised kernels and the checkpoint readers live in the sibling
  repository (365 import statements of its `linalg` package across goinfer), goinfer tests read its source tree, and a
  kernel change is a two-repository change with a release between (*slice*).
- **Compatibility surfaces are not listed in one place.** Besides Go names, routes, flags and environment variables,
  there are seven versioned on-disk or wire formats: the weight bundle, its frame, the session snapshot, the KV disk
  snapshot, two backend snapshot formats and the tokenizer pack (*slice*).

**Recommendation.** Before 1.0:

1. Decide whether backends import the `internal/runtime` leaves directly. They may, and most of the 235 forwarding
   names could then go.
2. Close the gate's holes: check fields of Hard structs, hold the list and the document equal in both directions, and
   compare against a baseline that contains the names it protects.
3. An equal-version handshake between the root and a backend, compared when the backend registers.
4. One table of every versioned format with the promise attached to it.

## 6. Smaller items

- **M1. Unreachable code.** A reachability analysis rooted at all 26 binaries and every exported function of the
  public packages finds 163 functions (2,047 lines) in production files that nothing reaches (*slice*). The largest
  group is an orphaned Qwen4 draft-head path of 19 functions beside the live loop in `internal/runtime/mtp`;
  `internal/runtime/wbuild/qwen4_mtp.go:LoadQwen4MTPGGUF` has no caller, tests included.
- **M2. Vestigial surface.** `decoder/seam_refusals.go` holds only a package clause. `IsResidentDecline` and the
  self-test registration have no production user. `internal/runtime/program/mixer.go:Mixer.Resident` has only test
  callers, and its comment contradicts the CUDA backend's mixer mapping (*slice*, except the first).
- **M3. Three decline idioms.** Sentinel errors, typed errors and bare reason strings coexist, and
  `families.ErrUnsupportedModel` duplicates `decoder.ErrUnsupportedModel`. About 115 message literals in leaf packages
  still begin with the name of the package they left (*slice*).
- **M4. Persistence ordering.** `internal/app/serveapp/sessions/sessions.go:LRU.Save` deletes the previous snapshots
  before writing the new ones and writes in place, so a crash during a save loses both generations. The job journal is
  append-only full snapshots with no compaction and no version field (*slice*).
- **M5. Documentation drift.** `docs/ARCHITECTURE.md` still describes an `ownForwards` table and a test named
  `TestOwnForward_tableNamesEveryFamilyForward`; neither exists. The comment in `apps/sdktest/go.mod` says the root
  lists two requirements; it lists six. A comment in the CI workflow dated 2026-09-22 says `main` has no protection.
  The `chat` package comment opens "with no Jinja engine" while `chat/resolve.go:ResolveTemplate` falls back
  automatically to the interpreter in `internal/chat/jinja` (3,759 lines).
- **M6. `constrain` is taking on other work.** Confidence readout and prompt-template generation are 1,575 of its
  8,638 lines, and because the package may import nothing it re-implements a readout that `internal/confidence`
  provides (*slice*).
- **M7. Non-decoder model kinds grew by accretion.** Vision towers, audio encoders, speech recognition, embedding
  encoders, cross-encoders and decision heads each have their own loader, registry shape and detection, and
  `embeddinggemma2` is a public top-level package while its siblings are internal (*slice*).

## 7. Decisions that look odd and are sound

These were checked against their recorded reasons and should not be "fixed".

- **Backend feature tables live in the core** so there is one source of truth that can be tested without a GPU.
- **Aliases stay as the published names** (decided 2026-11-06), with their cost tracked in `docs/api-tiers.md`.
- **The resident contract lives in a small leaf that `decoder` aliases** (decided 2026-11-15), with behaviour
  unchanged.
- **No `replace` directives, a mandatory workspace file, two-step tags:** a committed `replace` broke installing a
  tagged version.
- **WebGPU is left out of automatic backend selection:** it needs cgo and is slower than CUDA or Metal where those
  exist.
- **No CUDA or Metal device tests in hosted CI:** hosted runners have no usable device.
- **The parity key is coarse** because it must never miss a numeric change.
- **Pull requests merge themselves and nobody watches CI** (decided October 2026): waiting on tests, gates and CI had
  taken 38% of active time.
- **The Hard tier is small and Experimental ships in 1.0** (decided 2026-08-18).
- **The weight bundle has one version and rebuilds on mismatch.**
- **Family breadth is frozen at 71** (decided 2026-12-17) until the experimental backlog is validated on released
  weights.

## 8. Recommended order of work

Nothing here proposes a new value for any threshold, default or gate. Where a recommendation touches a gate it is
about the gate's shape, and the decision is the maintainer's.

1. **Now.** D1 and D2: both are small and user-visible, and each comes with a deterministic test. D3 and D4 are a
   decision and a retarget.
2. **Next, cheap and protective.** A merge hold on backend pull requests while a device-suite issue is open (S4). The
   root and backend version handshake and the API gate's three holes (S9), before 1.0.
3. **During the family freeze.** Make the program the single description of a layer (S2). The conformance suite and
   the contract cut (S3). One load router, before the zero-copy GGUF route lands (S5).
4. **Then.** Leaf-owned state and tests, so `Model` can shrink (S1). Arbiter accounting (S5). One turn pipeline (S6).
5. **Ongoing.** Structural ratchets, tooling and records out of the product module (S8). Per-model state in place of
   package globals (S7).

The first two steps remove known failure modes at low cost. The third is ordered by the freeze: it is the work that
gets more expensive with every family added after the freeze lifts.

## 9. Limits

- No GPU was available. Nothing about device behaviour was executed; the device-side findings rest on reading and on
  the repository's own records.
- No test suite, gate, real-checkpoint test or benchmark was run. Performance was out of scope.
- History before 2026-10-01 was not analysed.
- Numbers marked *slice* were spot-checked, not recomputed. Appendix B lists what was re-run.
- The reachability analysis over-approximates what is live, so M1's count is a lower bound.
- The second window in D2, a sweep against sessions whose native KV is closed, was not probed.
- The difference between the two load routers (S5) was established by reading both functions, not by loading a file
  through each.

## Appendix A. The two probes

Both were added to the `serveapp` package through `go test -overlay`, so the tree was not modified, and both use the
package's committed tiny checkpoint helper. Each passes and logs the lines quoted in D1 and D2.

**A.1 — what the library handler derives from the KV flags (D1).**

```go
func TestReviewProbe_handlerKVFlags(t *testing.T) {
	_, closer, err := NewHandler([]string{"-model", "tiny=" + tinyChatCheckpoint(t), "-backend", "cpu", "-quant", "int8int8",
		"-kv-share", "off", "-kv-host-bytes", "1G", "-kv-disk-bytes", "2G"})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	defer closer.Close()
	c := closer.(*handlerCloser)
	wantHost, _, _ := resolveKVHostBytes(c.cfg.kvHostBytesFlag, decoder.HostRAMBytes())
	wantDisk, _ := parseKVDiskBytes(c.cfg.kvDiskBytesFlag)
	t.Logf("handler's config:     kvShareOff=%v kvHostBytes=%d kvDemote=%v kvDiskBytes=%d",
		c.cfg.kvShareOff, c.cfg.kvHostBytes, c.cfg.kvDemote, c.cfg.kvDiskBytes)
	t.Logf("binary would derive:  kvShareOff=%v kvHostBytes=%d kvDemote=%v kvDiskBytes=%d",
		kvShareOffFor(c.cfg.kvShare, "", "127.0.0.1:8080", ""), wantHost, kvDemoteAsked(c.cfg.kvHostBytesFlag), wantDisk)
	for i := range c.cfg.models {
		o := c.cfg.models[i].options(&c.cfg)
		t.Logf("model spec %d -> decoder.Options: KVShareOff=%v KVHostBytes=%d KVDemote=%v KVDiskBytes=%d",
			i, o.KVShareOff, o.KVHostBytes, o.KVDemote, o.KVDiskBytes)
	}
}
```

**A.2 — the demote sweep's loop body on a snapshot taken before an unload (D2).**

```go
func TestReviewProbe_demoteSweepAfterUnload(t *testing.T) {
	_, closer, err := NewHandler([]string{"-model", "tiny=" + tinyChatCheckpoint(t), "-backend", "cpu", "-quant", "int8int8"})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	defer closer.Close()
	s := closer.(*handlerCloser).srv

	snapshot := s.modelList() // demoteLoop: for _, lm := range srv.modelList()
	t.Logf("before unload: lm.sessions non-nil = %v", snapshot[0].sessions != nil)
	status, body, ok := s.unloadByName("tiny", 10*time.Second) // the admin and web unload path; waits for the drain
	t.Logf("unloadByName: ok=%v status=%d body=%v", ok, status, body)
	t.Logf("after unload:  lm.sessions non-nil = %v", snapshot[0].sessions != nil)

	outcome := func() (out string) {
		defer func() {
			if r := recover(); r != nil {
				out = fmt.Sprintf("PANIC: %v", r)
			}
		}()
		for _, lm := range snapshot { // demoteLoop's loop body
			lm.sessMu.Lock()
			n := lm.sessions.DemoteIdle()
			lm.sessMu.Unlock()
			out = fmt.Sprintf("returned %d", n)
		}
		return out
	}()
	t.Logf("sweep body on the pre-unload snapshot: %s", outcome)
}
```

## Appendix B. Measurements

**B.1 — the resident contract, by backend** (methods overridden out of 114).

| | CUDA | Metal | WebGPU |
|---|---:|---:|---:|
| Overridden | 102 | 93 | 23 |

| Implemented by | Methods |
|---|---:|
| all three backends | 20 |
| exactly two | 64 |
| exactly one (CUDA 19, Metal 11) | 30 |

**B.2 — change history, 2026-10-01 to 2026-12-24** (8,175 non-merge commits; 98.4% carry one author identity).

| Production file | Commits |
|---|---:|
| `decoder/model.go` | 219 |
| `backend/cuda/resident.go` | 185 |
| `internal/app/serveapp/main.go` | 155 |
| `decoder/residency.go` | 134 |
| `decoder/testhooks.go` | 98 |
| `decoder/fitguard.go` | 87 |

| Commits touching | Count | Also touching `decoder` or `internal/runtime` |
|---|---:|---:|
| any backend module | 1,975 | 531 (27%) |
| `backend/cuda` | 977 | 305 (31%) |
| `backend/metal` | 864 | 265 (31%) |
| `backend/webgpu` | 349 | 125 (36%) |

**B.3 — function length** (AST census).

| | Functions | Under 50 lines | 191–200 | Over 200 | Longest |
|---|---:|---:|---:|---:|---:|
| In non-test files | 12,952 | 11,750 | 20 | 5 | 297 |
| In test files | 13,514 | 10,621 | 16 | 90 | 685 |

**B.4 — slice claims that were re-run before use.**

- The contract override counts in B.1, recomputed by an independent script.
- The six `Model` methods with no caller (no call site in any module), and the absence of any caller of
  `LoadQwen4MTPGGUF`.
- The three descriptor branches for native sparse attention in `cpuengine`, and no mention of it in `program`.
- The 22 operation kinds, 12 of them family opcodes.
- The bring-up diffs for [#1401](https://github.com/townsendmerino/goinfer/pull/1401) and
  [#2016](https://github.com/townsendmerino/goinfer/pull/2016).
- Branch protection (18 required checks, no required review, administrators exempt) and the two device-suite issues.
- The coverage workflow's recorded pass and skip counts, and the non-blocking PTX step.
- The ratchet values: the `decoder` size file, the function and file ceilings, the 160 test-named globals.
- The six sites of the shared margin, the four production uses of test detection, and the unguarded retry in D3.
- The 679 test environment names and the 636 that are undocumented.
- The Hard-tier list (83 entries, 25 in `decoder`) and the five planted removals in S9.
- That `constrain` and `tokenizer` import no goinfer package, and the pattern counts in S6.
- The method, field and package-variable counts in sections 2, S1, S6 and S7, the per-module test counts in S4, the
  shared test file names and backend-name counts in S3, the registration counts in S7, the tooling line counts in S8,
  and the outcomes of the last 100 CI runs on `main`.
- That the `server` package is absent at the root version `apps/sdktest` requires and present at the newest tag.
- Every `file.go:Name` citation in this document, against the declarations in the tree.
