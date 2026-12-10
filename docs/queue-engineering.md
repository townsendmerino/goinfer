# Engineering-discipline queue

Gates, lints, censuses, tooling, process rules, and the audit sweeps. Anything whose success criterion is that **a check can be trusted** — that it runs, that it can fail, that its green means what it says. If the question is *would we find out*, it belongs here.

> **One of four queues.** The work list is split by *success criterion*, not by component:
> performance · correctness · engineering (this one) · release; the other three are kept privately.
> [`QUEUE.md`](QUEUE.md) is the index over all four and holds the cross-cutting sweeps.
>
> **Task docs are NOT queues.** `docs/task-*.md` are *design records* — why a thing is built as it
> is — and they are cited from 88 code comments. A queue entry cannot carry that, so the task docs
> stay put and the queues hold only the open work.
>
> Entries keep the section they were filed under (`In flight`, `Queued`, …) and their original IDs,
> so a citation to an ID still finds it.


> **Thirteen closed entries were archived 2026-08-31** to
> [`docs/completed/queue-engineering.md`](completed/queue-engineering.md) — G21, G19, G18, G14,
> A12, B0, B5, B3, E9, F1, G13, R1 and R2. What is below is the open work.
>
> **Four entries that READ as closed were deliberately left here**: `B8` (audited, "the gates are
> clean, the PROSE is not"), `B7` (swept, actions not all discharged), `F2` ("two lack an anchor")
> and `F3` ("status unconfirmed"). Classifying by header keyword would have archived all four and
> buried the residual work — the stale-header defect, caused by the cleanup instead of found by it.

## In flight

**A13 · A device-draining predecessor poisons the `attention` kernel — zeros at hd≥64, with the
card empty and every call succeeding** — `linux`, **open, BISECTED 2026-08-13**

**The predecessor is found, and it is a category rather than a single test.** Bisected over the ten
tests that precede the victim in run order, each paired with it, two repeats each:

| predecessor | reproduces | what it does |
|---|---|---|
| `TestAllocFloor` | **yes, 4/4** | allocates until the device refuses |
| `TestA10ReportingGap` | **yes, 4/4** | allocates until the device refuses |
| `TestA10FloorIsPerProcessOrPerDevice` | **yes, 4/4** | balloons VRAM to measure the floor |
| the other seven | **0/2 each** | none of them drain |

**Every poisoner drains the device to exhaustion; nothing that does not drain, poisons.** Two of the
three were fixed earlier to release everything (`5ece205`), and they still poison — so it is **not
residual allocation**.

**Four things ruled out by measurement, not by argument:**

- **Memory pressure.** Free VRAM at the moment attention runs is **7,661,092,864 B (7306 MiB)** — the
  card is essentially empty.
- **A failed allocation.** `mustAlloc` fatals on an error *and* on a nil buffer with no error.
- **A dropped error.** Every call is checked now (`e682eb2`): `CopyHtoD`, `LaunchOn`, `Synchronize`,
  `CopyDtoH` all succeed.
- **Parallelism.** `-p 1`, one package, no `t.Parallel`.

**A correction to the first filing: the "hd=64/128 only" bracket was an artefact of the full-tier
ordering.** In the minimal pair, **hd=64, 128, 256 and 512 all fail and only hd=16 passes**. So the
rule is *everything above the smallest width*, not a middle band — which removes the "a resource
ceiling would fail the large dims" puzzle, because the large dims *do* fail.

**So: a drain-to-exhaustion leaves the context in a state where a later `attention` launch writes
zeros, on a card with 7.3 GB free, reporting success at every step.** That is the finding, and no
mechanism is proposed for it here.

**MECHANISM FOUND (2026-08-13): the DRAIN EVICTS THE MODULE'S DEVICE CODE, and the cached handle
survives it.** Two tests, and they only look like they disagree:

| probe | result | reading |
|---|---|---|
| **1. interrogate the cached handle** (`cuFuncGetAttribute` ×6, poisoned vs clean) | **byte-identical, all valid, no errors** — `maxThreadsPerBlock=1024 sharedSizeBytes=0 localSizeBytes=0 numRegs=62 ptxVersion=75 binaryVersion=75` | the handle *answers*; it looks live |
| **2. force a module reload before the launch** | **all five widths PASS, 3/3 runs.** Control without reload in the same session: 4 failures, 2/2 runs | the module *was* the problem |

**They reconcile, and the reconciliation is the finding: `cuFuncGetAttribute` is NOT A LIVENESS
PROBE.** It answers out of metadata that outlives the device code — max threads, register count, PTX
version are all still there after the underlying module has been evicted. So the handle stays
*queryable* while what it names is gone, the launch reports success, and nothing executes. That is
exactly the "returns success and does nothing" shape, and it explains every observation at once:
identical launch arguments, all calls succeeding, full card, zeros out.

## `gate gpu` is RED on nobara for an environmental reason, and its message misdirects

**Measured 2026-09-01.** `go run ./cmd/gate gpu` exits rc=1 with 170 PASS / 4 FAIL:
`TestAllocFloor` and `TestMoERouteDemandThreshold` (plus their child/marker pair), in the drain
group.

**It is not a regression.** The identical failure, with the identical measured byte value,
reproduces at `82dda2a` — before any of the 2026-09-01 changes. Verified by checkout, not assumed.

**The cause is a foreign CUDA context, and the arithmetic names it exactly:**

```
measured demand   156,958,720 B
expected          140,181,504 B   (residual 138,412,032 + cold floor 1,769,472)
difference         16,777,216 B   = exactly 16 MiB
```

`nvidia-smi --query-compute-apps` reports **pid 1777, `/usr/bin/kwin_wayland`, 16 MiB** — the KDE
Plasma compositor. The test's COLD regime means *"this launch is the first context on the device
and pays the reserve itself"*, and that premise is false while the compositor holds a context.

**Why this is worth a note rather than a shrug.** The failure message is otherwise excellent — it
tells you to check components first — but it ends with *"ONLY if the identity does not close has
the KERNEL's launch requirement moved … and then docs/QUEUE.md A1/A5/A7/A9 need re-deriving"*.
Someone reading a red gate on a desktop session would be pointed at re-deriving four pinned
allocation figures, when the whole discrepancy is one compositor's 16 MiB. **Do not edit those
pins on the strength of this failure.**

Options, none taken here: run the gate from a TTY with the compositor stopped; teach the COLD
regime to subtract foreign contexts' reported usage; or have the gate refuse to start (as
`bench_peer.py` does for load) rather than fail deep inside. The third is probably right — §B8's
own provenance says "GPU exclusive at start (the supervisor refuses to launch if anything beyond
the compositor holds the card)", so the *benchmark* supervisor already treats exclusivity as a
precondition while this gate does not.

## A13 — THE TAG ARGUMENT, AS ONE ENUMERABLE CLAIM

> **No shipped path drives the device to refusal and then continues using the context.**

The trigger is **exhaustion** — `TestAllocFloor` allocates until even a 1 MiB request is refused
(~144 MiB free) and poisons every time, 5/5. Partial holds are a weaker, intermittent stimulus. So
the claim is checkable path by path rather than argued from sizes:

| path | reaches refusal? | continues on the context? | evidence |
|---|---|---|---|
| **prefill scratch** | **no** — min free **1820.2 MiB** with a **7B** resident (the largest this box runs) at M=2048: **12.6× the refusal floor**, 1676 MiB of margin | yes | `docs/measurements/prefill-peak-vram.md` — VRAM tracer, 1347 samples. **CORRECTED from 39.9×**, which was measured against a 1.5B and overstated the headroom ~3×; scratch competes with resident weights, so the small model was not the worst case |
| **admin unload** | **no** — frees, never allocates toward refusal | yes (shared primary context) | `Model.Close` → `ReleaseObjects`; refcount reading |
| **multi-model unload** | **no** | yes | measured clean 3/3 — 7B (≈4.9 GB) unloaded under a co-resident B, B's logits byte-identical |
| **A5 cap search** | **no** — allocates nothing | n/a | `fits(n)` is arithmetic against `free` |
| **resident build OOM** | **YES** | **no** — declines and the fallback issues no CUDA | `(nil,false,nil)`; `cudaBackend.MatmulBT` → `linalg.MatmulBT`; refusals harmless at 1000× |

**One property, five checks.** The only path that reaches the trigger is the one that stops using the
context, and the only paths that keep using the context stay orders of magnitude away from it. That
is a stronger and more falsifiable statement than the four shifting properties it replaces — any new
path need only be tested against the one claim.

### A13 — CLOSING STATE (2026-08-13). Understood, uncharacterised in one part, NON-BLOCKING.

| | |
|---|---|
| **status** | **UNDERSTOOD, not solved.** Open deliberately, not parked by neglect |
| **trigger** | **named and reproducible: drain the device until a 1 MiB request is refused (~144 MiB free). 5/5.** Deterministic |
| **mechanism** | **established.** The module's device code becomes unusable while the cached handle stays *queryable* — `cuFuncGetAttribute` returns byte-identical valid values across poisoned and clean runs, because that metadata outlives the device code. Launches then return SUCCESS and write nothing. No CUDA call reports an error, and free VRAM is back to ~7.3 GB by the time it shows |
| **remedy, measured** | re-load the module and re-resolve the function **immediately before** the launch — 3/3. Re-loading earlier does not work: allocations between load and launch re-invalidate it |
| **NOT characterised** | the **thread factor** — why a pinned test goroutine poisons where the resident's `LockOSThread` executor does not. Pinning alone was tested and is *not* the variable. This is the honest gap |
| **why it does not block** | the enumeration above: no shipped path drives the device to refusal and then continues using the context. Five paths, each with its own evidence, four of them measurements |

**THE FALSIFIER — the one sentence a future implementer needs:**

> **Any future change that drives the device to refusal and then continues using the same context
> breaks this.**

That is what makes A13 non-blocking rather than merely unobserved, and it is what a reader must check
a change against. It is deliberately a *property*, not a list of forbidden functions: a retry loop, an
evict-and-rebuild, a "try a smaller cache and continue", a second model sized against free VRAM — none
of those is named anywhere, and all of them break it. The failure will be **silent zeros, not an
error**, so it will not announce itself.

**It is recorded in two places on purpose**, because the entry is not where the change gets written:
here, and at the module/pipeline cache site in `backend/cuda/backend.go` — the code someone adding residency
recovery is actually reading. Neither location is decorative; a rule filed only in a queue entry is a
rule nobody encounters at the moment they break it.

Chasing the thread factor past this point is research, not release work.

**THE SWEEP'S STIMULUS IS INTERMITTENT; THE REAL ONE IS NOT. The percentage figures are weaker than
recorded (2026-08-13).**

| stimulus | reproducibility, measured today |
|---|---|
| `TestAllocFloor` drain → `attention` (the original) | **4 subtest failures in 5 of 5 runs — fully deterministic** |
| synthetic hold+release 50% (`GOINFER_A13_HOLDPCT`) | **intermittent** — one 6-run block came back `C C C C P C` |

Earlier the synthetic probe returned POISON three times running, and the sweep's "reliably poisoned
at ≥25%, unstable at 15%" was built on it. **That characterisation is withdrawn**: the percentages
were measuring an unreliable proxy, not the phenomenon. What is stable is the *real* stimulus —
`TestAllocFloor` drains until even a 1 MiB request is refused, i.e. to **actual exhaustion** (~144
MiB free), and that reproduces every time.

**So the trigger is exhaustion, not held bytes.** A partial hold — even 90% — is a different and much
weaker stimulus than driving the device to refusal. That reconciles the non-monotonic sweep: it was
noise around a threshold effect the probe only sometimes reached.

**Consequence for the persistent-allocation test.** It was run against the *flaky* probe and returned
`P P C C C C` at 1024 MiB against a control of `C C C C P C` — **no separation, and neither arm
reliable**. It says nothing either way about the live-set-collapse hypothesis. **The test needs
re-running against `TestAllocFloor`'s drain**, which is the only stimulus with a stable positive:
hold ~1 GB that the drain cannot take, let the drain exhaust and release, then launch. That is a real
experiment; the one just run was not.

**PINNING IS NOT THE VARIABLE (2026-08-13) — the eviction story SURVIVES.** The cheapest possible
alternative explanation was that CUDA usage from a goroutine Go is free to migrate across OS threads
is the real mechanism, and the resident's `LockOSThread`-pinned executor is immune merely by being
pinned. One line tested it:

    UNPINNED  hold+release 50%   POISON POISON POISON
    PINNED    hold+release 50%   POISON POISON POISON   (runtime.LockOSThread + defer Unlock)

**Three of three either way.** So `cuFuncGetAttribute` staying valid while a reload fixes the result
still stands as the finding, `backend/cuda/backend.go`'s cache-site comment stands as written, and nothing
downstream of eviction needs revisiting.

**What it does leave open: the thread factor is real but NOT pinning.** A pinned test goroutine
poisons; the resident's executor does not. Both are pinned, both use the same primary context, both
go through gocudrv. Whatever distinguishes them is something other than OS-thread affinity —
candidates not yet separated include how context currency is established on each thread, and the
fact that the resident's context permanently holds a model's worth of live allocations while the
test's does not. **Not characterised, and not guessed at here.**

**THE 1×2 IS FILLED, AND BOTH SHIPPED-PATH RESULTS ARE NULLS THAT DO NOT YET COUNT (2026-08-13).**

| cell | stimulus | result |
|---|---|---|
| **(LoadModule prebuilt PTX, test goroutine)** | **drain to refusal** (deterministic, 5/5); the synthetic hold+release percentages once cited here are withdrawn | **POISONS** — the only combination ever observed to |
| **(CompileLibrary, resident executor)** | hold+release 3648 MiB via `rf.do` | clean |
| **(LoadModule prebuilt PTX, resident executor)** | hold+release 3648 MiB via `rf.do`, module loaded and launched on the same executor | **clean** — `before=768 after=768` non-zero |
| **multi-model unload** (`A` = 7B int4 ≈ 4.9 GB ≈ 67% of the card, `B` co-resident, `A` closed through the shipped path) | the real feature | **clean, 3/3** — B's logits byte-identical to its pre-unload baseline |

**The context factor is eliminated by reading, not by testing:** `CreateSystemDefaultDevice` calls
`dev.Primary()` and gocudrv never binds `cuCtxCreate`, so every cell above uses the *same* primary
context. What is left is the **thread**, and the missing cell says resident-executor launches are
**not** poisonable by this stimulus — which is exactly why the multi-model null is not yet evidence.
**Nothing has ever poisoned a launch made on the resident's executor.**

So the honest position: **the shipped paths look clean and the harness cannot yet demonstrate that it
could show otherwise.** Two nulls from a route with no positive control are not a clearance.

**CORRECTION (2026-08-13): "each resident model builds its own context" IS FALSE, and it was doing
load-bearing work in the tag argument.** Read rather than assumed, after the prefill control failed
to fire:

- `CreateSystemDefaultDevice()` (aikit `backend/webgpu/cuda.go`) calls **`dev.Primary()`** — the device's
  **primary context**, retained by refcount. gocudrv **does not bind `cuCtxCreate` at all**.
- `Context.Close()` calls **`PrimaryCtxRelease`** — a refcount **decrement**, not a destroy.

So every resident model in a process shares **one primary context per device**, and that context is
destroyed only when the **last** holder releases it.

**What that breaks, and what it does not:**

- **`TestResidentCloseFreesVRAM` is still valid** — its three load→forward→close cycles are
  sequential with no other holder, so each `Close` drops the refcount to zero and the context really
  is torn down between cycles. Its green is honest for the single-model case.
- **The multi-model case is NOT covered, and I argued it was.** With model B loaded, unloading model
  A releases gigabytes **inside a context that stays live for B** — which is precisely the sweep's
  stimulus, in a shipped feature (`POST /admin/models/unload`), reached by ordinary operation.
- **"Resident immunity" was a misnomer** before it was ever tested: the resident's context and the
  test's context are the same object, so the context cannot be the variable in the 2×2. The
  remaining factors are the **module route** (`ctx.LoadModule` of prebuilt PTX vs `CompileLibrary`
  via NVRTC) and the **thread** (test goroutine vs the resident's pinned executor).

**Consequence for the tag: the admin-unload path returns to the open list.** Its earlier "CLEAN —
destroys the context" verdict rested on the same false premise and is withdrawn. What it actually
does is release a model's device memory into a context that other models may still be using.

**PREFILL MEASUREMENT: INCONCLUSIVE, because the POSITIVE CONTROL DOES NOT FIRE. Reported as
inconclusive rather than clean.** (`backend/cuda/a13_prefillchurn_test.go`, 2026-08-13)

`ReleaseBuf` was read first and the stimulus is real: `ReleaseBuf` → `Buffer.Close` →
`cudaresult.MemFree`. **No pool, no reuse** — prefill scratch genuinely returns hundreds of MB to
the driver inside a live context, on every long prompt.

The measurement ran, and both symptoms came back clean: 8 repeated prefills produced **identical
logits, 128/128 non-zero, zero drift**, and a decode forward on the same context afterwards was
also clean. **That result is not evidence, because the control that should have poisoned the same
context did not.**

| control attempt | stimulus | poisoned? |
|---|---|---|
| v1 — allocate/free 3648 MiB via `dev.Primary()` | wrong context entirely: `BuildResident` creates its **own** context, so this never touched the subject | no |
| v2 — allocate/free 3648 MiB via `rf.dev` on the resident's own executor thread (`rf.do`) | **the right context** | **still no** |

**So one of two things is true, and the measurement cannot distinguish them:** either a resident
context is genuinely immune to this stimulus — which would be the real reason production is safe, and
a far better answer than any of the four enumerated properties — or the harness still cannot express
the effect and the prefill question remains open.

**What separates them:** demonstrate the poisoning on a *resident-context* launch at all. Every
observed instance so far used a module loaded by a test via `ctx.LoadModule(gluePTX)` in the primary
context; the resident compiles its own via `CompileLibrary` on a pinned thread. If the effect cannot
be produced there by any stimulus, resident immunity is the finding and it is worth more than the
enumeration. **Until that is shown, prefill is not cleared, and the tag question stays open.**

*(v1's failure is itself the recorded lesson: a control on the wrong context looked like a clean
result. It was caught by running the control before believing the null — the fifth time in this
campaign that a null needed its forcing mechanism verified first.)*

**THE INVARIANT, STATED AS WHAT IT ACTUALLY IS:** *no large hold-and-release inside a live CUDA
context.* "Per-model contexts" understates it — that is one mechanism that happens to satisfy the
invariant, not the invariant itself.

**ENUMERATION OF PATHS THAT COULD VIOLATE IT (2026-08-13):**

| path | allocates & frees in a live context? | verdict |
|---|---|---|
| **admin unload** (`POST /admin/models/unload`, `--unload-drain-wait`) | **WITHDRAWN — see the correction above.** `cx.Close()` is `PrimaryCtxRelease`, a refcount decrement. With another model loaded the context stays live and this is a large free inside it | **OPEN — the strongest candidate** |
| **A5 cap search** (`capSlots`) | **no — pure arithmetic.** `fits(n)` compares `slotRequirement(...)+slotMarginBytes` against `free`; nothing is allocated to probe | **CLEAN** |
| **`allocSlots` failure** | **no.** OOM arrives as a panic from `MustBuf` and *the resident is discarded on decline* — context torn down | **CLEAN** |
| **expert cache / KV growth** | no mid-life grow/resize path exists in `cuda/` | **CLEAN** |
| **prefill scratch** (`backend/cuda/prefill.go:cudaResident.prefillCore`) | **YES.** `scratch` is allocated per call and released by a deferred loop of `r.dev.ReleaseBuf(b)`, inside the live resident context. Its own comment: *"at M=3000 this is hundreds of MB"* | **NEEDS MEASUREMENT — see below** |

**PREFILL SCRATCH IS THE ONE PATH THAT MATCHES THE POISONING CONDITION, and it ships.** Every long
prompt allocates hundreds of MB of scratch and frees it without leaving the context. That is
structurally the sweep's stimulus, on the hot path, in a shipped feature.

**SUPERSEDED — the band it referenced was a proxy's noise.** This paragraph originally sized
prefill's risk against the sweep's "reliably clean ≤~12%" figure. **Those percentages are withdrawn**
(see below): they came from a synthetic hold+release probe that later proved intermittent, while the
real stimulus — drain to refusal — is deterministic. Prefill is now closed on a *measurement of its
own peak*: min free 5752.2 MiB, 39.9× the refusal floor. That is a better argument than the one this
paragraph made, and it does not depend on any band.

**TAG: this is the open question, and it is a shipping path rather than a test one.** If repeated
prefill scratch churn poisons the context, that is a correctness bug on the same constraint as
before — silently wrong output with no error — and the tag waits. If it does not, the tag stands on
four named properties rather than two. The measurement is one test: build a resident, run several
long prefills, then validate a launch on the same context.

**THE PRODUCTION QUESTION, ANSWERED FIRST (2026-08-13): a failed allocation does NOT poison. A
large SUCCESSFUL one, freed, can.**

| stimulus | result |
|---|---|
| **1 refused allocation** (15.1 GiB request) | **CLEAN, 3/3** |
| **2, 10, 100, 1000 refused allocations** | **CLEAN** at every count |
| hold+release 1%, 3%, 6%, 12% of free VRAM (≤ ~876 MiB) | CLEAN |
| hold+release 18%, 21% (~1.3–1.5 GiB) | CLEAN, and 18% is 3/3 |
| hold+release **15%** (~1.1 GiB) | **POISON once, CLEAN twice** |
| hold+release **25%, 50%, 75%, 90%, 95%** | **POISON** |

**So the refusal is not the trigger — the successful allocation is.** A thousand refused requests
leave the context perfectly usable; holding and releasing roughly a gigabyte or more can break it.
That inverts the intuition the draining tests suggested, and it matters because *the decline path
only ever experiences refusals*.

**NO THRESHOLD IS CLAIMED, AND THE RANGE IS WITHDRAWN (2026-08-13).** This paragraph used to close
with "reliably clean at or below ~12%, reliably poisoned at or above ~25%, unstable between." That
range is **retracted as a correction, not softened**: a re-run of the *same* stimulus at a fixed
percentage returned `C C C C P C`, so the probe is **intermittent at a fixed setting** and the
non-monotonicity was its own noise being read as structure. A single run per percentage never
supported a band, and the second run showed it.

What survives is the stimulus that is *deterministic*: **drain until a 1 MiB request is refused**
(~144 MiB free) poisons **5 of 5**. The trigger is exhaustion, not held bytes — which is why the
percentages never resolved. Everywhere the withdrawn band was used to size risk (prefill's "hundreds
of MB", the multi-model unload's 67%, the A13 cell) it has been replaced by a direct measurement or
by the enumeration above.

**What this does to the tag.** The exposure requires a **large successful allocation, freed, followed
by a launch on the same context**. Two things stand between production and that, and they should be
named separately because they are different guarantees:

1. **The decline path never gets there.** On exhaustion `BuildResident` refuses and returns
   `(nil,false,nil)` — refusals only, which the sweep shows are harmless at any count — and the
   fallback runs `linalg.MatmulBT` with no CUDA at all.
2. ~~**Each resident model builds its own context**~~ — **WITHDRAWN, THIS WAS FALSE.**
   `CreateSystemDefaultDevice` calls `dev.Primary()` and `Context.Close` calls `PrimaryCtxRelease`,
   a refcount decrement; gocudrv never binds `cuCtxCreate`. **All models share ONE primary context
   per device per process**, destroyed only when the last holder releases. What survives is
   narrower: `TestResidentCloseFreesVRAM`'s three 7B load→forward→close cycles are green *because
   they are sequential with no other holder*, so each `Close` does drop the refcount to zero. That
   is the **single-model** case only; it says nothing about a co-resident model, and I used it to
   argue the multi-model case was safe. See the correction below.

**The multi-model server case is therefore covered by (2), not by luck** — but it is covered by a
property nobody wrote down as a safety property until now, which is exactly how it gets refactored
away. **A shared long-lived context across models would expose this directly.**

**REFINED, because the obvious remedy failed and the failure is informative.** Reloading the module
*inside the draining test* — repairing what it disturbed — **does NOT fix the victim**:

| sequence | result |
|---|---|
| drain → victim loads module → allocates → launch | **fails** |
| drain → **drain reloads** → victim loads → allocates → launch | **fails** |
| drain → victim loads → allocates → **reload** → launch | **passes, 3/3** |

All three load the module after the drain. The one that works is the one with **no allocation between
the load and the launch**. So this is not a single eviction the drain can undo: **allocation activity
after a load, in a post-drain context, re-invalidates the module.** The victim's own `mustAlloc`
calls are enough to do it.

That also rules out the tidy fix — a draining test cannot restore the invariant for whatever runs
next, because the next test's own allocations break it again.

**OPEN OBSERVATION, deliberately not folded into the story: hd=16 survives.** Every other width
fails in the minimal pair. The reload result says the module is unusable, and that does not
distinguish *"module gone"* from *"module gone except one path"* — a partial survival wants its own
measurement. Reading it as a size threshold would be a guess, and it is recorded here as an
observation precisely so it does not get absorbed into the eviction narrative as though explained.

**THE LAUNCH IS IDENTICAL — the state is in the driver or the context, not in the call.** Every field
the launch depends on was logged in both a clean and a poisoned run (`GOINFER_A13_LAUNCH=1`):

    grid=(12,1,1) block=(128,1,1) shared=1028 nH=12 nKV=2 nKeys=129 scale=0.05
    lens=(768,16512,16512,768)          <- identical for a given hd, both runs

**No argument differs. No extent differs. No stride differs.** And the pointer question is answered
too: **hd=64 FAILS at the very same base address where hd=16 PASSES** (`0x…200000` in both), so a
differing device pointer is not the discriminator either. That is the third pre-registered branch —
everything identical, result different — which **rules out anything goinfer computes** and scopes the
remaining search to context- or driver-level state.

*(A secondary observation, not the cause: after a drain the allocator stops reusing the freed slot
and hands out advancing addresses, where a clean run returns the same address for every subtest.
Consistent with allocator state having changed; it does not explain a zero result, since the failing
launch happens at a reused address.)*

**SCOPE, SHARPENED — "only three measurement tests drain" was too comfortable.** The trigger is
**exhaustion followed by continued use of the same context**, and **production does reach
exhaustion** — the 26B at 34 slots is the origin of this entire campaign. So the question is not
whether production drains the card; it is whether anything keeps using the context afterwards.

**It does not, and that is the reason A13 is unreachable in production — stated rather than left
implicit.** On exhaustion `BuildResident` declines and returns `(nil, false, nil)`, and the fallback
is `cudaBackend.MatmulBT`, which dispatches to **`linalg.MatmulBT` — the shared SIMD kernels, the
same ones the CPU backend uses**. The staged path touches no CUDA. So after a real OOM the process
stops issuing CUDA work entirely, and the poisoned context is never launched into again.

**The decline is load-bearing, and that is the finding.** If the fallback had kept using the context —
a staged path that still issued kernels, say — A13's mechanism would be reachable from a real 26B OOM
and this would be a correctness bug rather than a test-interaction one. It is worth knowing that the
safety comes from the decline rather than from the kernel being robust.

> **DO NOT "SIMPLIFY" THE FALLBACK INTO SOMETHING THAT KEEPS ISSUING KERNELS.** `BuildResident`
> returning `(nil, false, nil)` on exhaustion, and `cudaBackend.MatmulBT` dispatching to
> `linalg.MatmulBT` with no CUDA at all, is the *only* thing standing between a real OOM and
> silently wrong output. It reads like an incidental fallback and it is a safety property.

**AND THE CONSEQUENCE, now that eviction is confirmed:** the shape where this would bite is a
**long-running process that hits memory pressure and recovers** — a server that OOMs once, sheds
load, and carries on. Its cached module handles would survive the pressure event while the device
code behind them did not, and every subsequent launch would succeed and produce zeros. goinfer does
not reach that today only because it stops issuing CUDA work entirely after a decline. A future
change that recovers residency after pressure, instead of declining permanently, must re-load modules
rather than reuse cached handles — and must not rely on `cuFuncGetAttribute` to tell it whether it
needs to.

**TAG IMPACT — a test-interaction defect, not a production one**, for the reason above rather than
because the trigger is rare. The production forward path is unaffected and the resident parity gates
pass. A13 joins the other three A12 items as a test defect.

**A2 (partial) · 26B documentation correction** — `linux`, 2026-08-12

The half that does NOT depend on A1 is done: the README instructed
`GOINFER_MOE_CACHE_SLOTS=48` and claimed it auto-caps to 38, when at the free VRAM the gates
observe it caps to **34 — which fails**. So the published instruction could produce an OOM on the
card it was measured on. Corrected to the highest measured-safe value (30), with the hit-rate curve
and an explicit reproducibility note on 16.98.

**Unblocked — A1 is closed.** The corrected cap is **33**, and the leftover-VRAM column follows from
the closed form (table under A1). Both were previously withheld because the model that would supply
them had been refuted; that is no longer the case. The remaining half is publishing them, and A7
confirms 33 by run before anything is published as safe rather than as computed.


## Queued

**B45 · CI runs no adapter-gated WebGPU test, so a WebGPU ratchet is checked only on the boxes** — filed 2026-11-09 (mbp2-fit,
from the `TestMemGate_webgpu` finding). **DONE 2026-11-20 (mbp2-wgci, Francis's yes of 2026-11-20).** `ci.yml`'s `gpu-vulkan` job
installs Mesa's software Vulkan adapter (`libegl1-mesa-dev mesa-vulkan-drivers`; the runner's adapter reads `llvmpipe (LLVM 20.1.2,
256 bits)`) and runs `TestMemGate_webgpu`, `TestMemGate_webgpuPlantsThroughTheTable`, `TestBackendSlotCensus_webgpu` and the kernels
package, each step checking its gate PASSed (a lost adapter would otherwise skip to green); job timeout 40 minutes, the existing
`gpu` job unchanged. **Wall time on the PR run** (run 44801759771, job 136515554772, `ubuntu-24.04`): the job 3 min 11 s from start to
finish; the root package 47 s (`TestMemGate_webgpu` 45 s, 244 rows built, 39 declined), the kernels package 93 s (64 top-level tests
passed, 83 skipped as hardware-dependent). **Red-first:** a planted gap that never fires (run 44802595354, job 136518762490) failed
`TestMemGate_webgpu` with "known gap on line "state" (B45 plant …) no longer fires on any row"; the plant was removed in the next commit.
As filed:
- **The hole.** The webgpu job runs `go test -short -tags 'gpu goinfer_testhooks' ./backend/webgpu/...` on a headless runner with
  no Vulkan adapter, so every test that opens a device skips there: `TestMemGate_webgpu` (the memory gate and its known-gap table),
  the slot census, and the kernel parity tests. A known-gap entry that stops firing, or a lease that grows past its plan, goes red
  only when someone runs the package on nobara, the Mac or mbp2. On 2026-11-09 the "MM8, Gemma 4 MoE dense" entry had stopped
  firing on mbp2's Vulkan run with nobody having seen it; its fate waits on nobara's run.
- **What is in reach.** A software Vulkan adapter. mbp2's (Mesa's llvmpipe) ran the kernels package with 52 tests passing
  and 67 skipping as hardware-dependent, and ran `TestMemGate_webgpu` to its verdict. The binding documents the packages:
  `apt install -y libegl1-mesa-dev mesa-vulkan-drivers` (`github.com/oliverbestmann/webgpu`'s README). Tests that need real hardware
  already skip on a software adapter by name ("software adapter …; hardware-dependent test").
- **Cost, to measure before deciding.** On mbp2: the kernels package about 2 to 7 minutes, `TestMemGate_webgpu` about 3 to 4, the
  root webgpu package past go test's 10-minute default. A CI job would run a chosen subset (the memory gate, the census, the
  kernels package) with its own timeout, not the whole module.
- **Done when:** a CI job opens a software adapter and runs `TestMemGate_webgpu` and the kernels package to a PASS, and its wall
  time is recorded here. A known-gap entry that stops firing then goes red in CI on the PR that caused it.

**B44 · `serve check`'s long-prompt row fails on reasoning models** — filed 2026-11-09 (mbp2-fit, from Francis's doc-review
decisions); **FIXED 2026-11-09.** `internal/guard/servecheck/check.go:Client.Chat` counted content deltas only, so a model that
thinks first spent the row's 8 tokens on reasoning and read "stream produced no tokens". It now counts `reasoning_content` and
`reasoning` deltas as tokens and says how many were reasoning (`TestChat_reasoningOnlyStreamPasses`, red before the fix).

**B43 · On Windows, every `.giw` is on the Go heap, at every quant, and the fit guard prices it as file-backed** — filed 2026-11-02
(mbp2-sb7, from #597's Windows CI). **Francis chose to map, 2026-11-02 09:00 PST (via the coordinator); no guard change. Built: `decoder/giwmap_windows.go`, with the heap bounds holding on `windows-latest` and `windows-11-arm` in CI. A sidecar's replacement goes through `publishGIW`: the plain rename worked over a mapped file in CI on both, and where a platform refuses it the old file moves aside.** As filed: `aikit`'s `mmap.MapReadOnly` is
`os.ReadFile` under `//go:build !unix`, and `mapGIW` calls it off darwin, so a Windows `.giw` is a whole-file heap slice, and an aliased
weight aliases that slice. `guardGIWFit` prices KV and scratch only, so all of those bytes are unpriced. This is not f32's problem and not new: it
holds at int8, int4 and q4k, and B42 fixes nothing here (CI: 100.7% heap growth on `windows-latest`). `assertBundleCost` records it. The default
sidecar route is off on Windows, so this takes a `.giw` named directly, or an embedded one. Options: map on Windows
(`CreateFileMapping`, in `aikit` or a `giwmap_windows.go` beside darwin's, with an unmap beside it; note a mapped file there cannot be renamed
over, which `giw` sidecar writes do); or price the whole bundle in `SolveGIW` where the mapping is a heap read.

**B42 · An f32 `.giw`'s weights are on the Go heap, and the fit guard prices them as file-backed, so they are unpriced** — filed
2026-11-01 (mbp2-sb7, from Gemini's review of #595). **Built 2026-11-01 under the registration below (option B, Francis): heap growth 0.70% of the
bundle, from 100.55%; `TestGIW_f32WeightsAreMapped`. A sidecar whose f32 weights are in the old copied encoding is rebuilt on its next load; one the user
named explicitly is refused at load, before any copy, naming the rebuild (Francis, 2026-11-02 06:29 PST: regenerate, do not price; no new guard term). Left: the real-checkpoint read on a GPU box, named at the
end of this entry.** As filed:
- **What happens:** `guardGIWFit` prices KV and scratch only, because "a .giw's weights are file-backed". That holds at int8, int4
  and q4k, which alias the mapping. At f32 the bundle reader copies: on a tiny 8-layer bundle of 19.0 MB the heap grew 19.1 MB, and
  the projection's pointer is outside the mapping (int8: 4.8 MB file, 0.13 MB of heap).
- **Reach:** it does not depend on `-stream-weights`. A `.gguf` or a safetensors directory at `--quant f32` takes its sidecar by default
  on Linux and Darwin, so a default-route f32 load can hold its whole weights in anonymous memory that no check priced, which is the
  never-swap failure. The CLI's default quant is int8, so this needs `--quant f32`, or a library caller's zero `Options`. Not measured
  on a real checkpoint.
- **Options:** price f32 weights in `SolveGIW` (a `.giw`'s header would have to say what is f32 before the read, since the read is the
  allocation); or alias f32 from the mapping, which makes the guard's premise true and may let the pager cover it; or skip the sidecar
  at f32 and take `fitCheckFor`'s pricing on the direct load.
- **Already closed beside it:** `-stream-weights` at f32 is refused in `routeFor`, and the automatic retry no longer reaches it (B32).
- **Francis chose B, 2026-11-01 21:48 PST (via the coordinator): load f32 from the mapping, as the other quants do; guard and census
  unchanged.** The read before it (mbp2-sb7):
  - **Read-only:** `aikit`'s `linalg` writes `WeightMat.f32` nowhere after `WrapF32`, and all 19 production `F32()` callers (decoder, `cuda`, `gpu`,
    `metal`, the towers) read, copy, quantize or upload; none writes through it. The mapping is `PROT_READ`, so a write would fault
    rather than corrupt, and the gate below runs the forward on it.
  - **Alignment:** `giwReader.f32Alias` already aliases when aligned and copies otherwise. Kind 1 is written unaligned, so this takes
    a new encoding, kind 10, an aligned f32 matrix, which `docs/giw-bundles.md` "From v17" says needs no new version. q4k's kind 8 is the precedent.
  - **Limit (at registration; Gemini's review of #597 closed the sidecar half):** a kind-1 bundle already on disk keeps loading, copied. Standalone f32 arrays
    (norms, biases) stay copied. `MappedSpan` has no f32 span, so `mem.QuantPages` does not change and no pager gains f32.
- **Registered 2026-11-01, before the code (ordinary engineering plus one number; tier 0; each gate once):**
  - **Question:** can f32 weight matrices alias the mapping with no change in output?
  - **Metric:** heap growth across `Load` of the 8-layer `q4kGGUF` fixture's f32 bundle, as a share of the bundle's size (today 19.1 MB of 19.0 MB).
  - **Threshold:** at most 5%, and every projection's pointer inside the mapping. Logits and greedy tokens bit-identical to the direct
    load and to a kind-1 bundle (`d8bCompare`). A kind-1 bundle still loads, copied.
  - **Unchanged:** `TestDecisionCensus` with no golden in the diff; no guard threshold touched.
  - **Stop:** a write fault, or any logit difference, stops the build with DECISION NEEDED. Under 5% and bit-identical ships; over 5% goes back
    with the number.
  - **Owed, on a GPU box, after merge:** one real f32 checkpoint's anonymous and file-backed resident memory, against its bundle size.

**B28 · the peer harness cannot yet run Gemma 2: G2-P (OP1) waits for it, on both backends** — filed 2026-10-16 (owner, from OP1 on
CUDA). **UNBLOCKED 2026-12-09 for the arms G2-P decides on** (owner): the harness has a `gemma2-2b` key and calibrated prompts, so
goinfer GPU against goinfer CPU runs today; only the read against Ollama still needs the import below. Not started; not blocking the
CUDA or Metal softcap declarations, which rest on G2-K, G2-D and G2-L (docs/completed/task-forward-architecture-2026-10.md §4.6a).

G2-P is OP1's peer cell: Gemma 2 decoded by goinfer on the GPU, by goinfer on the CPU (the do-nothing arm) and by Ollama, depth 128
and 2048, `go run ./cmd/repotool bench-peer`, same-session interleaved. The harness cannot run it today, on either backend:
- **Model key: DONE 2026-11-15.** `MODELS` in the peer harness had no `gemma2-2b`, with the GGUF Ollama ships as `gemma2:2b` loaded by both
  engines and `go run ./cmd/repotool gguf-same-weights` reporting every tensor identical. (A `gemma2-2b` key on a Q8_0 GGUF was
  added 2026-11-15 for OP1-o2: `cmd/repotool/bench_peer_config.go:bpDefaultModels`.)
- **Calibrated prompts: DONE 2026-11-15.** `go run ./cmd/repotool bench-prompts-calibrate` had not produced Gemma 2's prompts, so a depth cell's token count
  is not what it says. (`scripts/prompts.json` has `gemma2-2b` depth-128 and depth-2048 prompts since 2026-11-15.)
- **Open: no Ollama import** of that GGUF under a name the harness can ask for (the key's Ollama tag is `g22b-none`, no
  counterpart), and the key's Q8_0 file is not the GGUF Ollama ships as `gemma2:2b`, so the same-weights check is owed with it. Only
  the read against Ollama needs this.
- **Needs, when it starts:** the model file and prompts on nobara and on the Mac (the Ollama import too, for the read), then one timed run per box under the timing lock, to the
  registration in §4.6 (G2-P: ship at 1.02x or more against our CPU at both depths, a read against Ollama). The depth-2048 cell
  on CUDA runs the exact split-KV lane, because flash-decode is kept off a capped layer.
**B41 · One available-memory reading that counts reclaimable memory as free, in the fit guard and every start check** — filed 2026-10-21
(owner: "seems like reclaimable should count as free or we'll never be able to run anything that isn't tiny.  people use their machines in
real live", 11:35 PT). **DONE, merged 2026-10-21** on Francis's yes after gate 1a under amendment A5. macOS: free + file-backed +
purgeable pages, read through `host_statistics64` without cgo, each speculative page counted once (A5: `host_statistics64`'s free and
external counts both hold them); Linux keeps `MemAvailable`. The fit guard, `go run ./cmd/repotool night` and the job scripts (with
the peer harness's heavy-load void) read one number, through `cmd/hostmem`; the Metal guard also caps at
`recommendedMaxWorkingSetSize`. (The void rule later dropped the 2 GB margin and the reclaimable term, 2026-11-08, Francis: `cmd/repotool/void_rule.go`, `docs/measurements/noise-registry.md` §8.) The swap guards are unchanged. Gates, amendments
A1 to A5 and the readings: `docs/measurements/hostmem-available-2026-10/README.md`. **Candidate, not built:** serve could watch the kernel's pressure level
(`kern.memorystatus_vm_pressure_level`) while serving, and decline new work or say so at warning and critical.

**B40 · CANDIDATE: drop the model file's page cache once a GPU-resident load no longer needs it** — filed 2026-10-21 (owner, from the Metal
KV8a night plan: after a 9B load exits, macOS keeps the model's `.giw` pages as active file cache, the fit guard's reading counts them as
used, and the next 9B job's start check read 8.13 GB against an 8.7 GB need until a `purge`, `docs/measurements/kv8a-metal-2026-10/README.md`,
"The day checks"). **Not started; not for tonight** (the night's jobs purge first, on Francis's sudoers rule).
- **How each backend reads the file today** (traced at `9a22d909`):
  - **serve loads a `.giw` by default:** on darwin and linux a `.gguf` goes through the sidecar (`internal/runtime/modelload/modelload.go:routeFor`,
    `internal/runtime/prequant/prequant.go:EnsureCachedGIW`), so the cases below are the `.giw` ones; the direct GGUF path (`-direct-load`,
    `--quant q4k`) copies every tensor to the heap and unmaps the file when loading returns.
  - **The `.giw` stays mapped until `decoder/model.go:Model.Close`** (`decoder/giwmap_darwin.go:mapGIW`: `MAP_SHARED` on darwin, aikit's
    `MAP_PRIVATE` elsewhere), and the host weights alias it: int8 and int4 codes and their scales are views into the mapping, not copies.
    The first load reads every page for the CRC pass unless `decoder/giwverify.go:giwVerified` finds the file's marker.
  - **CUDA and WebGPU copy the weights to the device** (`backend/cuda/pack_stream.go:cudaResident.streamW`, in row blocks through a staging
    buffer; `backend/webgpu/residency.go:webgpuBackend.BuildResident`), and keep the host weights afterwards: `decoder/resident_prefill_seed.go:Model.tryClaimResident`
    falls back to the CPU path when the resident is busy, and CUDA gathers token embeddings on the host. Nothing drops or advises the pages
    after the upload.
  - **Metal aliases most of a `.giw` model:** `backend/metal/alias.go:weightAlias.windowOn` builds no-copy buffers over `Model.MmapAliasWindow`
    (default on; `GOINFER_METAL_ALIAS=0` turns it off) for the int4 and int8 codes and contiguous scales; norms, routers, non-contiguous
    scales and unpaged routed experts are copied. While a Metal resident serves, those file pages **are** its weights.
  - **The sidecar write** goes through the page cache: buffered writes, a read-back of the cached copy, then a self-check load of the new
    file. A first `.gguf` load on the Mac left the 5.9 GB `.giw` and the source both cached.
  - **Existing hints:** `decoder/coldload.go:prepareColdLoad` (WILLNEED read-through of a cold `.giw`, CPU on darwin, small-matrix MoE on
    linux) and the stream-weights pagers' DONTNEED (a no-op on darwin). `F_NOCACHE` appears once, opt-in, on Metal's Gemma 4 MoE pread fd.
- **The change:** after a GPU-resident upload, release the file's cached pages that the resident has copied; never on the CPU path, and never
  for a Metal-aliased tensor or any page a no-copy buffer covers, where those pages are the weights. Two places, either or both:
  - **(a) after the upload,** for CUDA and WebGPU: drop the copied ranges. To lower the load's **peak** as well as the leftover, drop each
    block as `streamW` uploads it; a drop after the whole upload lowers only the leftover. A host page the CPU fallback or the embedding
    gather touches later re-faults from the file, so correctness is unchanged and those reads cost SSD time.
  - **(b) at `Model.Close`,** for every backend including Metal: once the resident and the mapping are gone, drop the file's cache. This is
    the one that covers the Mac case above, where Metal aliases nearly all of the 9B.
  - **Mechanics, to settle first:** on linux, `posix_fadvise(DONTNEED)` evicts only clean pages no process maps, so a mapped range needs
    `madvise(MADV_DONTNEED)` first or the drop after `munmap`, and fadvise writes dirty pages back before dropping them. On darwin,
    `MADV_DONTNEED` is a no-op and `F_NOCACHE` governs future reads through an fd, not pages already cached through a mapping; what evicts
    a mapped file's cached pages without root (for example `msync(MS_INVALIDATE)` on the `MAP_SHARED` mapping, or reading the file through
    an `F_NOCACHE` fd) is the first thing to measure, with `mincore` as the instrument.
- **Expected effect:** for CUDA and WebGPU, the leftover cache after a load drops by about the copied bytes (about the model file's size for
  a `.giw`), and the load's peak by the same when (a) drops per block. For any backend, (b) frees the file's cache when the model closes. The
  cost: a reload of the same model reads from the SSD instead of the cache (the 9B: 5.96 GB).
- **The fit guard reads active file cache as used** (`decoder.HostRAMAvailableBytes`: free + inactive + speculative +
  purgeable pages), so on macOS it can refuse a load right after another large model ran, and even a reload of the same model, whose pages
  are already cached and would be reused. Dropping the cache after a GPU load, or at close, addresses the first case. Whether the guard
  should count reclaimable file cache, the second case, was decided by Francis the same day: it should (B41).
- **Gates to propose:**
  - Tier 0: `mincore` residency of the file's pages before and after the drop, on a tiny `.giw`; the drop never touches a page a Metal no-copy
    buffer covers (a plant that drops one must break a logits comparison); logits bit-identical with and without the drop, including a CPU
    fallback step that re-faults dropped pages.
  - Tier 1, the 9B, before and after, by night: the load's peak memory, the free-memory reading (the guard's own) right after the model
    exits, and the reload time of the same model.
- **Size:** S to M; the darwin mechanics decide it.

**B39 · CANDIDATE: 8-bit KV cache on CUDA (`--kv i8`), for a longer context on the 8 GB card** — *State 2026-11-08: delivered for the five dense families (S1 #735 to S3 #759, #764); S4, the fidelity gate and speed check, is #768 and read 2026-11-08 (the state line below); see a private task doc P2. A line below that says Metal declines the MMA prefill is from before then.* Filed 2026-10-20 (owner, from tack's question: tack runs Qwen3-8B Q4_K_M at 16k because of KV memory). **Folded 2026-10-20 into a private task doc as its phase 2 (the owner asked for f16 and int8 KV on every backend, family and path); the state line below is corrected there (§2).** **Candidate, not funded, not scoped past this estimate.** *Update 2026-10-20 (tack): its 4.8 screen removed about 10k tokens of instructions from a 16k window and passes on the hard tasks did not move (0/30 in both arms), so the window is no longer tack's binding limit; B39 stays a candidate with no pull from tack for now.* Tack decides after its next change (dropping or sectioning CLAUDE.md in the prompt) shows whether the window is still its main failure; no work until then.
- **State today (2026-11-08):** CUDA's resident KV is f32, f16 or int8. `--kv auto` is f16 for the dense llama, mistral, qwen2, qwen3 and phi3 families (`decoder/residency.go:Model.ResidentKVPrecision`; Qwen3-8B's banner reads `KV f16`). `--kv i8` is delivered on request for those five families without a sliding window, and never as an `auto` pick (phase 2's S1 to S4, #768). Its G4 reading: about f16's quality on qwen2.5-7b at 8,000 keys (PARKED on KL 1.080x; f16 itself 1.057x), a measurable loss on the 1.5B at 3,900 keys. Its speed: decode 0.72x to 0.95x f16's at 128 and 512 keys and 0.99x at depth, and a cold prefill near f16's at 4K and 16K keys on the tensor-core tiles (S6, `docs/measurements/cuda-kv-i8-2026-11/s6-registration.md`; `docs/measurements/cuda-kv-i8-2026-11/s4-registration.md`). Every other family refuses it by name, and widening is parked (the task doc's P2-S3c and P2-S5 rows). On Metal it is delivered on the per-token path where the MMA prefill, batched decode and the Gemma 4, MoE and emodel layer-major paths decline it; on the CPU it covers the families without MoE on the batched attention kernel and refuses elsewhere; WebGPU's coverage is phase 5's survey (`docs/kv-precision-matrix.md`). 4-bit KV exists nowhere (int4 KV is deferred behind int8; a 3-bit variant was killed, `docs/quantization.md`).
- **Sizing arithmetic (Qwen3-8B Q4_K_M, RTX 2070 SUPER; arithmetic, not a measurement; the server's own plan is the fit check):**
  - KV per position at f16: 36 layers x 8 KV heads x 128 x 2 (K and V) x 2 B = 147,456 B = 144 KiB. At 16,384 positions: 2.36 GB (the banner's "needs 2.2 GB KV", in GiB). Weights 4.3 GB (the banner).
  - Free VRAM on a quiet card 7,386 MiB (7.74 GB); less the weights 4.3 GB and the 384 MB driver and decode reserve: about 3.0 GB for KV. 3.0 GB / 147,456 B is about **20,000 positions at f16**.
  - int8 KV: K and V at 1 B per element (73,728 B) plus one f32 scale per position, head and tensor (2 x 8 x 36 x 4 = 2,304 B): about 76 KB per position, 51.5% of f16. The same 3.0 GB holds about **39,000 positions**, essentially the model's 40,960 maximum. int4 would add nothing for this model: it is already capped by the rope range.
- **Cost, what is known:** nothing measured on CUDA int8. f16 on CUDA, the nearest evidence (`docs/completed/task-cuda-f16-kv-2026-10.md`): agreement -0.94 pt on the 7B at K=8000 (PARKED; the confirmation cell passed), mean KL ratio 1.013; speed read 0.84 to 1.02x before the V-sum fix and 1.02 to 1.10x on phi3 after it. Expectation, to be tested not assumed: decode attention is byte-bound at depth, so int8 is neutral to faster at long context; its quality loss is larger than f16's.
- **The build, if funded:** (1) a store path that quantizes per position and head with a scale, and a `_kv8` twin of every kernel that reads KV (`attn_fused`, `decode_fa`, `decode_splitkv`, the batched and row-batched prefill attention, the rope and KV-store kernels, the image paths), on the `KV_T` and `kvtype.cuh` machinery the f16 build added; (2) the Go side: buffers and scales, `cudaKVBytes` and the fit plan and banner, windowed KV and its rollback, KV7 snapshots and prefix reuse, declines for speculative decode and a drafter; (3) tests: bit-exact kernel identity on int8-representable inputs, the attention-digest census entries, the f16 gate's two cells (7B at K=8000, 1.5B at K=3900) plus a long-context cell, at night; a paired served speed check at night.
- **Size:** L: about a week of focused work plus two gate nights. The f16 build took two to three days to a flipped default; int8 is larger for the scales, the windowed layout and the snapshots. Scope v1 to the families f16 covers, as f16 did.
- **Do first, no build:** at f16 the card admits about 20k, so `-ctx 20480` (or the plan's stated maximum) is an option, but **not yet**: tack keeps 16,384 until its C6 series and bundle night finish, because its baseline and every comparison are at 16k; a context change mid-series would break them. After that it is an option; the server's own plan, read on a quiet card, gives the exact ceiling.
**B38 · An always-on queue runner on both boxes: `repotool night serve`, a launchd agent on the Mac and a systemd user service on nobara** — filed
2026-10-20 (owner's yes, as scoped). **Built** (Mac session; tooling, pushed on green): `repotool night serve`, `pause`, `resume`, `update-runner`,
`status --json`, `add --not-before / --retry-until / --fit-need-gb`, and `scripts/install-night-agent.sh`. **Installed on both boxes
2026-10-20:** nobara's systemd user service and, on Francis's word, the Mac's launchd agent, each running from its `~/goinfer-runner`
checkout. The M1 cell is re-queued night-only with its exit 75 on a fit refusal.
- **As built, where it differs from the scope below:** under serve, `stop` is a pause (the service manager would restart an exited runner);
  `stop --now` also kills the running job, which is re-queued. The machine is held awake from when a night-only job is queued (up to 12 h
  ahead, on AC), not from its `--not-before`: a Mac that idles to sleep before the hour never reaches it. The before_queue step runs before
  every job, under the job's lock: a day server started between jobs holds the memory a job's fit check counts. A failed step is retried
  after the backoff.
- **Added 2026-10-20 (owner's yes):** a night-only job whose night ends without a start moves to the next night, its `--retry-until`
  shifted with it and its retry count cleared, and the morning SUMMARY.md lists it with its last reason to wait. `status --json` gains
  `phase` (idle, settling, running); while the runner holds the lock before a job it reads busy: `idle` false, `running` the job.
- **Why:** both boxes run the queue only when someone types `repotool night start`. On 2026-10-19 three queued jobs (B35's CUDA test twice, the M1
  cell) sat unrun because nobody started a runner, and day jobs waited on a session to relay them.
- **The mode:** `repotool night serve` is a long-lived loop over the same queue. Each job runs as `_run` runs one today: same log, timing lock,
  failure markers and summary. Between jobs it holds no lock, so the day tools run as usual.
- **When a job starts,** all of these hold:
  - the timing lock has been free for a settle period, and the runner takes the lock **before** settling (closing the 2026-10-19 gap where
    tack started a run between a job and its settle);
  - its `--not-before HH:MM` hour has passed (night-only jobs), and its estimate still ends before the morning deadline (06:30);
  - the box is not under heavy load by the void rule (`cmd/repotool/void_rule.go`; changed 2026-11-08), for every job: load at most half the cores and
    available memory at least the job's declared fit need, with no margin (`--fit-need-gb`; 0 skips the memory clause). The four readings at the job's start and
    end are in its record, with the swap growth between them as information only: the cell is the unit of the swap void, so a job that voided a
    cell and re-ran it in place is not failed here; the runner's own per-cell void is the verdict.
- **Retry:** a job whose own fit check refuses exits 75 (EX_TEMPFAIL). The runner re-queues it after a backoff (about 15 minutes) and records
  it VOID-refused only once `--retry-until HH:MM` passes. Any other non-zero exit is FAILED, as today.
- **Status:** `repotool night status` says idle or busy: "idle, N queued, next eligible at T" or "running <job>". tack's launcher waits for "no
  job running and the lock free", not for "no runner going", which an always-on runner always is.
- **Install:**
  - `scripts/install-night-agent.sh` writes `~/Library/LaunchAgents/com.goinfer.night.plist` (RunAtLoad, KeepAlive) or
    `~/.config/systemd/user/goinfer-night.service`, checked with `plutil -lint` / `systemd-analyze verify`;
  - the runner runs from its own worktree pinned to `origin/main`, which `repotool night update-runner` moves between jobs, never from a shared
    checkout another session switches;
  - `repotool night pause` / `resume` stop and restart new starts; `stop` / `stop --now` keep their meanings.
- **Sleep:** caffeinate (systemd-inhibit on nobara) is held while a job runs and, for night-only jobs, from the earliest `--not-before`
  until they finish, on AC only; a lid-closed sleep is reported in the summary.
- **Rule changes with it:** CLAUDE.md "Run budget" (the agent runs jobs as their gates allow; the owner pauses it), the night-start skill,
  noise-registry §8's queue line, and the M1 cell's script (exit 75 on a fit refusal).
- **Gate:** tier 0 in `cmd/repotool/night_test.go` with a fake clock and lock: each start condition, the exit-75 re-queue and its limit, an idle
  runner holding no lock, settle under the lock, idle-versus-busy status; a plant per rule; the plist and unit linted.

**B37 · The in-process real-model harnesses load with `decoder.Options` that are not serve's, so their expert cache and KV plan differ from the server's at the same flags** — filed 2026-10-19 (owner, from the Mellum2.1 16k reading). **DONE: merged 2026-10-19 as #109 (`504da5ab`; the build is `4e8610ee`).** `serveOptions` and `loadLikeServe` (`backend/cuda/serve_options_test.go`) build serve's options for the same flags and VOID a load whose memory-moving fields differ; the Mellum2.1 moe-rows harness, `prefill_decomp`, `prefill_longprompt`, `p20_expert_locality` and the 26B in `prefill_moe` load through them. Gate (a) passed: the harness planned 53 expert slots, the server's figure (26 before); (b) and (c) are `TestServeOptions_carryServesDefaults` and `TestServeOptions_guardVoidsTheB37HarnessOptions` (the plant). Not moved: `gptoss_real20b_test.go` (a parity gate, not timed) and the KV-policy readings still write their own options. The scoping below is the record.
- **Measured:** `TestMoERows_realMellumIdentityAndAB` at `-ctx 32768 --moe-cache-experts` planned 26 expert slots per layer (3.1 GB free after the build) on a quiet card (only `kwin_wayland`) in two sessions; the server planned 53 (5.8 GB free) with the same flags minutes apart (`docs/measurements/mellum21-served-16k-2026-10-19/README.md`).
- **Cause:** `Options.ResidentWindowedKV`. Serve sets it from `--windowed-kv` (default true, `internal/app/loadflags/loadflags.go`); the library default is false and the harness does not set it, so Mellum2.1's 21 sliding-window layers kept the whole context instead of window + 512 positions: 21 x (32,768 - 1,536) x 4,096 B = 2.686 GB, against the observed 2.7 GB gap. Arithmetic match to three figures; the first gate below turns it into a run.
- **Affected:** every `cuda/*_test.go` harness that loads a real checkpoint through `decoder.Load` with hand-written options (`moe_rows_real_test.go`, `prefill_decomp_test.go`, `prefill_longprompt_test.go`, the P20 and KV-policy readings, `gptoss_real20b_test.go`), for any model with sliding-window layers; other options that move memory (KV slots, the KV element type, act-quant group, embed-int4) are the same class and unchecked.
- **The fix, scoped:** (1) a helper `serveOptions(base)` for the cuda tests that starts from `internal/app/loadflags`'s defaults (the code serve runs) and overlays the harness's own fields (`MoECacheExperts`, `ResidentContext`), so a flag added to serve reaches the harness; (2) the real-model harnesses use it; (3) a guard in each timed harness: print the build's plan line (`r.cacheSlots`, the C' line) and VOID when the model has sliding-window layers and `ResidentWindowedKV()` is false, instead of timing it.
- **Gates (tier 0/1, pre-registered when built):** (a) on Mellum2.1 at `-ctx 32768`, the harness's load plans the same slot count as the server's banner on a quiet card (53 on 2026-10-19), a load of a few seconds; (b) a unit test that diffs the helper's options against `loadflags` defaults on the memory-moving fields, and goes red when the helper drops `ResidentWindowedKV` (the plant); (c) the guard VOIDs a harness that leaves windowed KV off on a windowed model.
- **Size:** S.
**B36 · A `--moe-cache-experts` load of a `.giw` packs each expert twice on the Go heap, so its anonymous memory runs a third to a half above the pinned copy the guard prices** — filed 2026-10-19 (owner, from the sampled 35B load). **DONE: merged 2026-10-19 as #103 (`2f375a10`; the build is `ca0c37cf`).** Not built: option (4) below, skipping the whole-file pre-read (`coldReadThrough` still runs). Tier-0 gates green (pinned bytes identical; 6 KB of heap against 4.7 MB pinned; the staged plant allocates 15 MB and goes red; a decline allocates nothing; the abort poll reaches the packer). The 35B load on the guard-on build completes in 29.5 s with peak `RssAnon` 0.40 GB, no swap and no slice reclaim (`docs/measurements/c3-35b-sampled-load-2026-10-19/README.md`, run 3).
- **Measured** (`docs/measurements/c3-35b-sampled-load-2026-10-19/README.md`, run 2): `RssAnon` 19.9 GB at layer 23 of 40 with about 12 GB of live heap; the non-live part grew 2.2, 3.5, 5.3 GB over the first 34 s. #100 prices the 18.1 GB pinned copy; this staging garbage and the collector's headroom are not in any figure. Where it bites: the user slice's `MemoryHigh=52G` (`/etc/systemd/system/user-1000.slice.d/50-oom-protect.conf`) charges anonymous memory and page cache together, and the load's swap abort (B33) fired at 0.61 GB.
- **Mechanism:** `packWeightStack` calls `packWeight` per expert (each allocating its own `wpk` and `ws16`, and on the int4 path an f32 copy of the scales that `decoder.Int4F32` makes before they are narrowed back to f16, larger than the f16 result) and copies those into the merged stack (the stack itself is reserved up front, `docs/code-notes/cuda.md#packWeightStack.reserve`, so the regrowth garbage of an earlier version is gone; these per-expert intermediates remain), in `BuildResident`'s planning loop, for every layer, all of it live in `hls` until the setup job; `cacheWQ` then registers the merged slice in place (`mapBytes`, `RegisterMappedHostBuffer`).
- **The fix, scoped:** (1) `planWeightStack`, the validation of #95's `planWeight` over the stack (same error, no allocation), keeping the experts' `WeightMat`s and the stack's sizes; (2) in the setup job, `cacheWQ` allocates the pinned buffers once (`NewMappedHostBuffer`, outside the Go heap) at the planned size and packs each expert straight into its offset (`packWeight`'s per-row packers, as `streamBlocks` does, several experts in parallel), so nothing is staged on the heap and
  the pinned bytes are the same bytes; (3) the per-layer abort poll (B33) moves with the packing, per layer in the setup job, and the pre-registered plan's planning-loop poll still covers validation. Expert stacks of other families that take the eager path (shared experts, Mamba, the drafter) stay as they are. Optionally (4): skip `coldReadThrough` (the whole-file pre-read) when the C′ build reads the file once anyway; it is a separate decision, since it changes load behaviour on a cold disk.
- **Gates, pre-registered when built (tier 0):** on a tiny MoE fixture with `MoECacheExperts`, (a) the pinned bytes equal what `packWeightStack` produces today, byte for byte, for int4 stacks; (b) the Go heap allocated during the expert build (`runtime.MemStats.TotalAlloc`) is at most 10% of the pinned bytes; plant: restore the per-expert staging, which allocates at least the pinned bytes, and (b) goes red; (c) a decline allocates nothing, as for `planWeight`. Tier 1: the sampled 35B load again: peak `RssAnon` at most the pinned copy plus 1 GB, and no more than 1 GB of non-live heap.
- **Interim, if wanted before the fix:** #100's pricing could take the staging into account (the collector's goal is twice the live heap, so up to 2 x 18.1 GB on this path). A pricing change, so it needs the owner's word; not proposed as a replacement for the fix.
- **Size:** M (the stack planning and packer, the executor-side buffer allocation, the abort polls, the gates).

**B35 · A recurrent model (Qwen3.5 and its kin) cannot reuse a chat conversation's prefix, because the template's history render drops the generation prompt's tail** — filed 2026-10-18 (owner, from tack's C3 run; measured in
`docs/measurements/qwen35-reuse-probe-2026-10-18/README.md`). **Built and gated on branch `b35-recurrent-checkpoint-2026-10`; merge on Francis's yes** (PR, 2026-10-20).
- **State (2026-10-20):** the end-to-end gate PASSED on nobara (`docs/measurements/b35-e2e-2026-10-20/README.md`): Qwen3.5-9B chat turns 2 and 3
  restored from the kept state match a cold prefill digit for digit, B35's cold output matches the base build's, and time to first token
  falls to 0.15 of cold at 4k and 0.08 at 8k. As built (the owner's choice of a mid-pass save over a cut at `b`), the state is kept at Keep
  rounded down to the 512-row pass grid, so a warm turn re-prefills up to about one pass; a cut at Keep is the follow-up that removes it.
  Step 3's grid cell as built is the recurrent `share` cell, which names the B35 restore. CUDA only; Metal and the CPU keep no recurrent
  snapshot (`KeepsRecurrentSnapshots` false), and their cold output is unchanged.
- **What happens:** the engine reuses an appended request (`scoreRecurrentTokens`: 0.04 s against 15.2 s cold on `/v1/completions`), but through `/v1/chat/completions` the next prompt shares only the first 22 of the previous 26 ids, because the history render drops the empty `<think>\n\n</think>\n\n`
  the generation prompt ends with. A recurrent state can only continue from where it stopped, so every chat turn is a cold prefill: 15 s at 4k, 39 s at 8k, 7 minutes at 31k for the 9B.
- **The fix, exact (the owner's choice over changing the history render):** save the DeltaNet state before the generation tail.
  1. **The tail.** Derive it from the template, not per family: render the conversation with and without a following assistant turn; the generation prompt's text after the common prefix is the tail (`<think>\n\n</think>\n\n` here), and its token count is `k`. `chat.Template` grows `GenerationTail(system, turns)`. A template whose history render keeps the whole generation prompt has an empty tail and nothing changes.
  2. **The checkpoint.** A prompt of `n` ids is prefilled with a pass cut at `b = n - k`; a resident that can (`ResidentPrefillMarked` today fires only at an existing pass boundary, so the chunker has to put a cut at `b`) copies its state at `b` to pinned host memory: for each DeltaNet layer the conv ring and the recurrent matrix state (`dnWin`, `dnState`), tens of MB for 24 layers, a few milliseconds each way. The 8 full-attention layers' rows `[0, b)` are positional and ride the existing KV snapshot.
  3. **The hold.** `kvSnapStore` already holds a prompt's ids and a resident snapshot under a host byte budget (6.3 GiB on this box); the snapshot carries the state with its rows, and `Serves(end)` is true only at `b`. The cache-state grid's recurrent snapshot cell changes from refused to persisted-at-a-boundary, with its test.
  4. **The use.** A request whose ids share `b` or more with a held snapshot restores it into the slot (rows and state), then prefills the rest: the previous reply and the new turn, a few hundred tokens. The match may extend past `b` into the reply; only `b` is restorable, the reply tokens are re-prefilled.
  5. **Bit-identity.** A restore equals a cold prefill only when `b` is a pass boundary of the cold prefill (the KV7 rule), so a cold prefill of the same prompt must cut at `b` too, which the chunker does for any prompt with a tail. Whether DeltaNet's batched prefill is pass-boundary independent is the open numerics question the first gate answers.
- **Gates (pre-registered when built):** tier 0 on `testdata/qwen35-tiny`: a restore at `b` then the rest equals the cold prefill's logits and every state and KV row, bit for bit; plants: a checkpoint one position off, and one taken after the tail, both must differ; the cache-state grid test. Tier 1: the 9B, three-turn chat at 4k and 8k, turn 2 and turn 3 first-token time against a cold request (today equal; target a small fraction), and a changed-tail request (tack's probe) still cold and correct.
- **Size:** L (a resident save/restore of DeltaNet state on CUDA, the chunker cut, the snapshot payload, the template tail, the gates). It touches Metal's and the CPU's recurrent models only through the grid and the interface; CUDA first.
- **Not the fix:** rendering the history turn with the empty think block (a fidelity change to the prompt the model sees; the owner chose against it).

**B34 · The serving swap watch takes its baseline before a `.giw` load finishes, so a swap-growing load halts serving for good** — filed 2026-10-18 (owner, from tack's C3 run on Qwen3.6-35B-A3B). **Steps 1 and 2 DONE: merged to main in #101 (333407c3), 2026-10-19:** step 1 re-baselines the serving watch when a runtime load finishes, and step 2 is B33 below. Step 3 is PR #100; step 4 is not started. Reading and proposals:
`docs/measurements/c3-logs-reading-2026-10-18.md` §1; background in `docs/completed/task-never-swap-2026-09.md`, "Addendum, 2026-10-18: the C3 trip on the 35B-A3B".
- **What happened:** with `--moe-cache-experts` the server's own `VmSwap` grew 0.83 and 0.90 GB over its 0.00 GB baseline during the load (512 MB threshold), the watch tripped, and every later request was `503 halted`. The baseline was taken at server start; the load runs after it; swapped pages
  do not return to baseline, so the halt cannot recover. The whole C3 arm was void.
- **Proposed, in order (steps 1 and 2 merged in #101):** re-baseline the serving watch when the load completes; B33 for the load itself; price the 18.1 GB pinned expert copy in `decideGIWFit` (done 2026-10-18, `9641b42d9`: `mem.SolveGIW` through `GIWLoad.PinnedExperts`; a build's anonymous transients stay unpriced); do not hold the `.giw` in page cache beside the pinned copy.
- **Gate once approved:** tier 0, a scripted reader that grows `VmSwap` during a fake load: today the watch trips and stays tripped, after the change it re-baselines at "loaded" and serves; plant: remove the re-baseline and the test must go red.

**B33 · The load-time swap watch is not armed on a `.giw` load, and a `.giw` load has nowhere to abort** — filed 2026-10-18 (owner, from the
cuda-stream-pack scoping). **DONE: merged to main in #101 (333407c3), 2026-10-19**, with B34 step 1, as one change (branch `swap-giw-load-watch`). Brief: `docs/completed/task-never-swap-2026-09.md`, "Addendum, 2026-10-18: arm the load-time swap watch on the `.giw` path (B33)".
- **What happens:** `internal/runtime/modelload/modelload.go:loadGuarded` arms the load-time watch only for a direct `.gguf` build and prints
  "swap guard (load): not armed for <path>" for a `.giw` (or streamed, or HF-directory) load. `Options.LoadAbort` has one consumer, `parallelLayers` in the direct GGUF weight
  build, so arming it elsewhere would log a trip and keep loading.
- **Scope, once approved:** (1) arm the watch on the `.giw` path (the sources, per-process `VmSwap` with the system backstop, are path-agnostic);
  (2) poll `LoadAbort` in the `.giw` loader's per-layer loop and in the CUDA resident build's per-layer loop and per-block loop (`streamBlocks`), returning `decoder.ErrLoadAborted`
  as a real error, not a decline (a decline falls back to the CPU and keeps loading); (3) give the CUDA build the channel: `cuda.BuildResident` receives only a `*decoder.Model`, and the
  Model keeps no `LoadAbort`, so it needs a per-model accessor (the policy in `docs/env-vars.md`: an `Options` field with an accessor, not an env read); (4) tier 0 with a scripted swap
  reader (`decoder.SwapReader`) driving `armLoad` against a fake load that polls the channel, and a planted trip: a load whose reader crosses the threshold at layer 3 must return
  `ErrLoadAborted` having built no more than layer 3, and with the poll removed the same fake load runs to the end.
- **Why not urgent:** the 7B sidecar load measured 0 swap and about 120 MiB of heap here (`docs/measurements/cuda-stream-pack-2026-10-18/README.md`), and a mapped `.giw` is reclaimable page cache; this protects
  heavier models and smaller machines. Size: S to M.

**B33 (number clash) · Qwen3.6-35B-A3B with `--moe-cache-experts` at 32k grew into swap and was halted by the swap guard** —
filed 2026-10-18. **CLOSED 2026-10-19 as a duplicate of B34**, which records the same C3 incident with its cause (the serving
watch's baseline was taken before the load). It was filed under B33 at the same time as the `.giw` load-time watch above.

**B32 · After a fit refusal, the automatic weight-streaming retry starts a sidecar transcode even for a load that has no
`.giw` form (`--quant q4k`), so it cannot help** — filed 2026-10-18 (owner, from the phi3 `q4k` fit check on Metal). **Fixed
2026-11-01 (mbp2-sb7): a q4k refusal is not `DenseStreamable`, so the retry does not fire, and its remedy no longer recommends
`-stream-weights`. Premise moved since filing: q4k has a `.giw` form now (kind 8), so the transcode would succeed, and what the
retry then loaded was paged by neither pager (`TestStreamedGIW_pagesOnlyTheQuantsTheFitGuardOffers`; the same held at f32, fixed with it); `routeFor` already refused that combination
when asked directly. The text below is the entry as filed.**
- **What happens:** `internal/runtime/modelload/modelload.go:Load` retries a refused dense `.gguf` with weight streaming. It prints
  "automatically retrying with weight streaming" and starts a sidecar `.giw` transcode
  ("stream-weights: transcoding … → ….q4k.metal.v17.giw"). The transcode then fails, because `--quant q4k` has no `.giw` form
  (`decoder/serialize.go`: "--quant q4k has no .giw form yet; load the .gguf directly").
- **Cost:** a refusal reads as a retry, and the load spends the transcode's start before the real reason surfaces. Seen
  2026-10-17 21:54 (peer-vetted M1's fit check) and 2026-10-18 07:11 (the by-day fit check). Neither left a file behind.
- **The fix, once approved:** the retry checks first whether the load's quant has a `.giw` form, the same fact `routeFor` keys
  on. Where it has none, it skips the transcode and says why ("q4k has no .giw form, so weight streaming cannot load
  it"), and returns the refusal as it was. The gate is a tier 0 test that a refused `q4k` load starts no transcode, with a
  plant.

**B31 · Nemotron-H 4B Instruct has no chat template in the loader: replies run on past their sentence** — filed 2026-10-16 (owner, from OP2b's
declaration smoke). **Built 2026-11-01 (mbp2-sb7): `chat/templates.go:NemotronH`, golden against HF, stop on `<SPECIAL_11>`. Left: the real-model
read below (the 4B on nobara: `serve` banner and one greedy reply), for a GPU box. Nemotron-Nano-9B-v2 is a different template (thinking, tools,
stop `<SPECIAL_12>`, the same `<SPECIAL_10>System` opening): read 2026-11-01, kept declined by `TestDetect_declinesNemotronNano`, so it stays raw;
a renderer for it is unfiled work.** Not CUDA-specific (the loader and `chat.Detect` are backend-free; the CPU prints the same banner).
The real `serve` on `nemotron-h-4b-instruct-128k` prints `[chat: raw (no template)]` and a greedy reply to "What is the capital of France?" opens
correctly and then continues with `<|im_start|>assistant ... What is the currency of Japan?`: no turn markers, and no stop at the end of the answer.
- **The checkpoint does ship a template.** Its `tokenizer_config.json` holds a `chat_template` (397 characters; eos `<SPECIAL_11>`, bos `<s>`), which the
  tokenizer loader reads (`tokenizer/bytelevel.go`, `chatTemplate`). What is missing is a renderer for it: `chat.Detect` picks a native Go renderer by a
  fingerprint in the template string and has none for this family, so it returns nil and the prompt is rendered raw.
- **The template, as shipped:** `<SPECIAL_10>System`, then each system message's stripped content on its own line, a newline, then each user turn as
  `\n<SPECIAL_11>User\n{content}\n<SPECIAL_11>Assistant\n` and each assistant turn as its stripped content. No tools, no reasoning block.
- **What to build:** a renderer for that family (fingerprint `<SPECIAL_10>System`), the stop on `<SPECIAL_11>`, and a golden against HuggingFace's
  `apply_chat_template` on the checkpoint's own tokenizer for a system+user prompt, a multi-turn one and no system message, as every other native
  renderer has (`chat/templates.go`). Whether the Nemotron-Nano-9B-v2 checkpoint's template is the same family is **not read here**: check it with the same golden.
- **Gate (tier 0, seconds):** the golden, and a test that a request through `serve`'s Chat Completions renders with the markers and stops at `<SPECIAL_11>`.
  The 4B is the by-day tier 1 model for it (it loads in 5 s on the card).

**B30 · an auto-picked resident context the fit guard then refuses: the picker must never choose it** — filed 2026-10-16 (owner, from OP2b's tier 1).
**Tier 0 shipped (the guard-pin trim, #879); tier 1 on nobara (2026-11-09) INCONCLUSIVE:** the 9B loaded cuda-resident int4 at 12096, so the trim path was not exercised, and the pre-#879 build behaves the same on this card; the tier-0 tests stand.
**Original filing, not started:** Loading the whole Nemotron-Nano-9B-v2 from its GGUF on the 8 GB card, with the token table at int4 and no `-ctx`, the load-time fit
guard pinned a context of **12,353** positions and the CUDA build then refused it: 0.40 GB of KV against 0.80 GB free, with 384 MiB reserved
(`checkKVFits`), short by about 8 MB, so the model ran on the CPU. With an explicit `ResidentContext: 4096` it ran resident (the same weights, 135 MiB of KV).
- **Why it is not trimmed (INFERRED from `backend/cuda/resident.go` and `decoder/model.go`; not stepped through):** the guard's pin sets
  `ResidentContextRequest() > 0` while `ResidentContextPinned()` stays false, and the build's `ctxExplicit` is `ResidentContextRequest() > 0`, so
  `checkKVFits`'s trim of an *unpinned* context (`trimUnpinnedCtx`, which would have given 12,124) is skipped for a guard pin and the build declines.
  The plan (`resolveCtxCapFitSlack`) treats a guard pin as a ceiling, but nothing makes the ceiling fit this card's free memory net of the reserve.
- **The rule:** a context the caller did not ask for is never one the build then refuses. Either the picker prices the build's own margin, or the build trims a
  guard pin as it trims an unpinned context (a guard pin is a ceiling, not a choice, per `resolveCtxCapFit`'s own doc). An explicit `-ctx` stays untouched.
- **Gate (tier 0, seconds, no model):** `checkKVFits` and the plan with free VRAM stubbed, as `kv_slots_test.go` stubs it: sweep the free memory across the
  margin edge for a guard-pinned and an unpinned context, and assert the build either fits the context it is given or trims to one that fits, and refuses
  only when even `cudaCtxCapDefault` does not fit; a planted defect (the trim skipped for a guard pin, as now) must go red. Then the 9B load itself as the by-day tier 1.

**B29 · the CUDA context plan does not price a Gated-DeltaNet model's recurrent state: measure what pricing it would change before deciding** — filed 2026-10-16
(owner, from OP2b step 2c). **Not started; not blocking.** Step 2c made the plan price the Mamba-2 state (`mambaStateBytes` in `backend/cuda/mamba_resident.go`,
added to the allocation slack `resolveCtxCapFitSlack` is given, `backend/cuda/backend.go`). The DeltaNet families' state is allocated at upload exactly the same way
(`dnWin` and `dnState` per linear layer) and is not priced, so the context the plan picks before the build is chosen against that much more free VRAM than the
build will find. The build's own fit check (`checkKVFits`) reads free VRAM after the upload, so it sees the state; only the pre-build plan does not. Pricing it
changes the plan of every shipped DeltaNet model that fits the card, so it is a measurement first.
- **Size, INFERRED from the models' `config.json` (not measured on a resident):** the state is `(convK-1)*convDim*4 + nv*hv*hk*4` bytes per linear layer.
  Qwen3.5-0.8B 19.3 MiB (18 linear layers of 24); Qwen3.5-9B 50.2 MiB (24 of 32); Olmo Hybrid 7B 53.8 MiB (24 of 32); Qwen3.6-35B-A3B 62.8 MiB (30 of 40).
  Each buffer is under the driver's 2 MiB allocation quantum, so the rounding slack is zero.
- **What it would change, to measure:** the context `resolveCtxCapFitSlack` returns for each of those models on this card, with and without the term, at the
  same free VRAM. At 32 KiB of KV a position (the 9B's 8 softmax layers at f16, INFERRED) 50 MiB is about 1,600 positions. The 35B-A3B runs on the expert cache
  (`MoECacheExperts`), which returns before the plan, so its context cannot move. Seconds, tier 0: the plan is a function, and no model needs loading beyond its
  config.
- **Decide after the reading:** price it for every recurrent family, only where the plan's context moves by more than the planner's own step, or leave it. If
  priced, a test that the plan's state bytes equal the resident's state buffers (as `TestNemotronResidentCUDA_pricing` does for Mamba-2), and a planted
  defect with the term dropped.

**B27 · Nemotron-H's Mamba projections at int8 in the .giw and on the host** — filed 2026-10-15 (from OP2b's tier 1).
**Built 2026-10-16; the whole-model run PASS** (branch `b26-mamba-int8-giw-v17-2026-10`; filed as B26 and renumbered,
main's B26 being another item; reading in docs/completed/task-forward-architecture-2026-10.md §4.7); owner's decisions and the registration below, 2026-10-15,
before any code.

NVIDIA-Nemotron-Nano-9B-v2's int4 .giw is 19.2 GB: the Mamba in/out projections stay f32 there and in the decoder's host
weights (about 0.59 GB a layer over 27 layers), and only attention and MLP take the requested quant. Metal already runs
those projections at int8 (`backend/metal/mamba.go`, quantized at build from the f32 host copy), so the f32 bytes serve only the
CPU path and the build. At int8 the bundle would be about 7 GB, which a 16 GB Mac could load at night, and the whole-model
half of OP2b's tier 1 could run (docs/completed/task-forward-architecture-2026-10.md §4.7, "Tier 1 on a layer slice").

**Owner's decisions:**
1. **The .giw goes to v17,** as v16 did: every sidecar rebuilds once. In v17 each tensor's encoding is explicit, and a
   reader refuses only an encoding it does not know, not the whole file by version, so B25's q4k form can be added
   without a v18. The record says whether that holds.
2. **Option A:** every quantized Nemotron-H load (from a .gguf or a .giw) holds the two Mamba projections as int8; an f32
   load stays f32. Granite-4.0-H is unchanged.

**Design:**
- **The host:** at a quantized load, `mamba2Weights` holds `in_proj` and `out_proj` as int8 per-row weight matrices
  (`linalg.QuantizeInt8`, the call Metal makes today), and the f32 copies are dropped. The CPU runs them as int8 weights
  against f32 activations, through the backend's matmul.
- **The GPU paths:** Metal and WebGPU upload those codes and scales as they are, where they quantized the f32 copy before.
- **v17:** every array record starts with an encoding byte, the same namespace as a weight matrix's kind. The Mamba
  projections are written as weight matrices (kind 1 f32, kind 2 int8). An unknown encoding is a `*SerializeError` naming
  it, so a sidecar is rebuilt.
- **The fit guard** prices a quantized Nemotron-H GGUF's `ssm_in`/`ssm_out` at int8.

**Gates, registered before any code:**
- **Tier 0, the bundle:** a quantized `nemotron-tiny` .giw holds its Mamba projections as int8 (kind 2), and the bundle's
  size equals the size computed with int8 projections. Planted defect: the f32 copies kept (a test switch), which must
  turn the size check red.
- **Tier 0, the upload:** the int8 codes and scales Metal and WebGPU upload from the new host weights, from a .gguf and
  from a .giw, equal byte for byte what they uploaded before (`linalg.QuantizeRowsInt8` of the f32 weights).
- **Tier 0, the format:** a bundle with an unknown encoding is refused with a `*SerializeError` that names it; a
  round-trip of every family's tiny fixture still loads (the existing serialize tests).
- **CPU fidelity bar,** the int8-Mamba CPU against the f32-Mamba CPU at the same quant, greedy lockstep for 32 steps off
  the f32 arm, graded from position 2:
  - `nemotron-tiny` at int4: min logit cosine ≥ 0.999 and argmax agreement ≥ 30/32.
  - The three-layer slice of the 9B (layers 0, 1, 14) at int4: min logit cosine ≥ 0.99 and argmax ≥ 28/32. The slice's
    Metal W8A8 arm read 0.994410 against the f32 CPU; weight-only int8 has no activation quantization, so it should sit
    closer.
- **Then:** the parity refresh, and the whole-model run at night after a by-day fit check, against §4.7's bars (min
  cosine ≥ 0.88, argmax ≥ 50%, the dense 1.5B control ≥ 0.95).
- **After the v17 bundle is built:** nobara's 19.2 GB v16 .giw is deleted.

**B26 · a real ACL check on Windows for `--ids-key-file` and the admin socket** — `windows`, filed 2026-10-15 (owner, from
PR #31's Windows CI). **Not started.**

Both checks read Unix mode bits, which Windows does not carry: every file reads as 0666. `readIDsKeyFile` therefore skips its
owner-only check there and serve prints `permissions not checked on Windows` at startup, and `adminSocketDirSafe` returns early.
On Windows the question is the file's or directory's DACL: an entry granting read (the key) or write (the socket's directory)
to anyone but the owner, SYSTEM and Administrators.
- **Tier 0 when it starts** (a Windows CI job): a key file with an inherited `Everyone:R` entry is refused and one restricted to
  the owner loads; a socket directory writable by `Users` is refused; a planted defect (the check reading the wrong ACE type)
  turns it red.

**B25 · a .giw form for `--quant q4k`** — filed 2026-10-15 (owner, from OP6's tier 1). **Not started; for later.**

A q4k load keeps each dense projection the GGUF stores as Q4_K in its own super-blocks, but `giwWriter.weightMatKind`
refuses that kind ("--quant q4k has no .giw form yet; load the .gguf directly"). So a q4k model always loads from its GGUF,
and the fit guard charges the whole file as mapped for the length of the load: 2.2 GB of Phi-3 mini's 4.9 GB on the Mac.
A .giw kind for Q4_K super-blocks, aliased from the mapping as the int8 and int4 kinds are, would drop that charge and let
`cmd/prequant -quant q4k` build a bundle.
- **Tier 0 when it starts:** a q4k .giw of the 0.5B q4_k_m loads bit-identical weights to the GGUF load (every Q4_K row's
  bytes equal), and its decode's logits match bit for bit; a planted defect (one super-block offset) turns it red.

**B24 · the 26B test's bf16 checkpoint should load through memory-mapped safetensors, so its pages can be dropped rather than
swapped** — `linux`, filed 2026-10-15 (owner, from B23). **Not started.**

`TestGemma4_26B_1bBound` loads the 49 GB bf16 `gemma-4-26b-a4b-it` safetensors and peaks at 51,077 MB VmHWM alone, at
`user-1000.slice`'s `memory.high`; with the desktop up its process swapped 24,064 MB (`docs/measurements/b23-cuda-heavy-split-2026-10-15.md`
§1). Load its bf16 reference through memory-mapped safetensors instead of an in-memory copy, so the kernel can drop clean file pages
under pressure instead of swapping anonymous ones. First find where the copy is made (the loader's bf16 read path, or the test).
- **Gate, tier 1 (by day, under the timing lock):** the test's assertions unchanged and passing; its process's VmHWM and peak VmSwap
  before and after, each read per process with `docs/measurements/kv2-cuda-2026-10-15/swap_sampler.py` on the prebuilt test binary.
  The pass bar is a peak VmSwap that falls to under 64 MB with the desktop up (the GV-C(c) bar applied to the process), registered
  with the before reading before the change is written.
- **Tier 0:** a counter that the load path holds the file mapped rather than copied (bytes copied into the heap for the bf16
  tensors), with a planted defect that restores the copy and turns it red.
- **Then, only if the 26B result shows it is worth it:** the same for `TestGptOssResidentParityCUDA` (gpt-oss-20b),
  `TestPagerDeterminism` (Qwen3.6-35B) and `TestGemma4EModel_realE4BAnchorDump` (E4B), each its own registration.

**B23 · main's CUDA resident suite peaks near 38 GB and can swap whenever the desktop or page cache grows** — `linux`,
filed 2026-10-15 (owner). **Option 1 built and merged; the four tests over 20 GB alone run under per-test budgets (option (a))**

The test process of 33 of `./cuda/`'s resident tests (`Reuse|Slot|MC3|MC4|Lead|Resident…`, run with `GOINFER_HEAVY_TESTS=1`)
has a peak resident set (`VmHWM`) of about 37–38 GB, on main and on KV2's tree alike. That is close to `user-1000.slice`'s
`memory.high` of 53,248 MiB, against which the test, the page cache and a logged-in desktop all count. When the slice reaches
it, reclaim swaps the test's own pages out. On 2026-10-15 it did so in 3 of 5 sampled runs, on both arms; in one run the
process's own `VmSwap` peaked at 5,345 MB. Nothing is wrong with the results; the swapping only moves timing and system-wide
swap readings. Read in `docs/measurements/kv2-cuda-2026-10-15.md` §7 (the bisection and the ABBA), with the instrument
`docs/measurements/kv2-cuda-2026-10-15/swap_sampler.py`.
- **For gates:** a night "never swap" gate judges on the test process's own `VmHWM` and peak `VmSwap`, and reports system
  swap in use as context only (CLAUDE.md, "Testing tiers"). A system-wide reading on this box moves by hundreds of MB that no
  test owns: KV2's CUDA heavy job read +511 MB that bisection put on main's suite near the slice's ceiling, not on KV2.
- **Owner decision 2026-10-15: option 1**, split the suite so each process holds one large model family, log each process's
  VmHWM, aim for no process above about 20 GB, and change no test's assertions.
- **Built 2026-10-15 (branch `b23-cuda-heavy-split`).** `cudaHeavy` runs the main group as
  one process per model family, derived from the source by `heavyPartition` (a test that fits no group turns the tier red), and logs
  each process's test-binary VmHWM and peak VmSwap to the output and the record. Basis: `docs/code-notes/cmd-gate.md`, "cudaHeavy:
  one model family per process".
- **Result: grouping cannot reach 20 GB, because single tests exceed it alone.** Measured by day, each group in its own process
  (`docs/measurements/b23-cuda-heavy-split-2026-10-15.md`): `TestGemma4_26B_1bBound` 51 GB as the first test in its process (it
  loads the 49 GB bf16 26B safetensors), `TestGptOssResidentParityCUDA` 45 GB alone, `TestPagerDeterminism` (Qwen3.6-35B) 42 GB
  nearly alone, and `TestGemma4EModel_realE4BAnchorDump` and `TestCohereRealResidentParityCUDA` at most 36 and 37 GB. The 26B process
  swapped 24 GB. The smaller families read 6 to 19 GB; qwen3-4b, qwen3-vl-2b, gemma3-4b and the small group (about 76 min together)
  were not run by day.
- **Owner decision 2026-10-15, option (a): accepted under per-test memory budgets, and merged.** Each budget is the measured reading
  plus about 5% (the suite's ABBA spread), in MB as the gate prints them; a reading over budget is a regression to explain:
  - `TestGemma4_26B_1bBound` (Gemma 4 26B): 54,000 MB, on 51,077 MB as the first test in its process. That reading is a floor: the
    process sits at `user-1000.slice`'s `memory.high` (53,248 MiB) and swapped 24,064 MB of its own pages with the desktop up. Expect
    it to swap whenever the desktop is logged in.
  - `TestGptOssResidentParityCUDA` (gpt-oss-20b): 47,000 MB, on 44,651 MB alone.
  - `TestPagerDeterminism` (Qwen3.6-35B-A3B): 44,000 MB, on 41,805 MB after a 3,931 MB test.
  - `TestGemma4EModel_realE4BAnchorDump` (Gemma 4 E4B): 38,000 MB, on an upper bound of 35,852 MB.
- **The four groups not run by day** (qwen3-4b, qwen3-vl-2b, gemma3-4b, small) get their readings from the next `gate gpu` run; no
  separate run.
- **Follow-up:** B24, loading the 26B test's bf16 checkpoint so its pages can be dropped rather than swapped.

**B21 · `gate gpu`'s heavy main tier no longer fits its 120 m timeout** — `linux`, filed 2026-10-14. **FIXED 2026-10-14 by
option (a), the split** (owner: on v0.23.0's path): `cudaHeavy` runs the main group as two processes by test name, reconciled both
ways; basis and expected duration in `docs/code-notes/cmd-gate.md`, "cudaHeavy: main-tier timeout".

`gate gpu`'s `cuda-heavy` main group runs `./cuda/` in one process under `Timeout: "120m"`. The KV3 CUDA suite, run as one
process on 2026-10-13, spent 6,507 s on the first 421 of the 469 main-tier tests, after removing the 684 s of fresh-process
tests the gate defers. The remaining 48 tests had not started, so the group's wall is now at or past its timeout. A timeout that
close to the wall reports a dead process and names whichever test was running (the comment above the cell says so). Two fixes are
open, and the owner picks one. (a) Split the main group by test name, the shape `docs/measurements/kv3-cuda-2026-10-13/` uses
for its `suite-a` and `suite-b` night jobs (`Test[A-L]` and `Test[M-Z]`, each with its own timeout). (b) Re-measure the
tier's wall and re-register the timeout with headroom, per `docs/code-notes/cmd-gate.md`, "cudaHeavy: main-tier timeout".
Evidence: `docs/measurements/kv3-cuda-2026-10-13.md` §5.

**B22 · a hand mutation check on the KV3 chunker looped to ~50 GB of RAM** — `linux`, filed 2026-10-14 (owner: file, not
fix today)

While proving the chunker test red against the old 16-row tail rule on `kv3-cuda-2026-10` (2026-10-14, 08:18–08:21 PDT), a
hand-run mutation check grew to about 50 GB of resident memory before it was stopped, and swap went from 8.5 to 27.7 GB. It
overlapped another session's real-checkpoint run, which is why that run's wall time is not citable. The growth mechanism was not
recorded. Find it first: whether the mutated chunker can emit an empty pass and a loop that never advances keeps appending, and
whether production code can reach that loop. Then give the check, and any loop it can drive, an iteration or memory cap that
fails loudly. If the loop is reachable from production, that part belongs in the correctness queue. Run hand mutation checks
under a memory limit (`systemd-run --user --scope -p MemoryMax=…` or `ulimit -v`) until then.

**H2 · Phi-3-mini's quantized output is junk past ~16 prompt tokens: per-row int8 ACTIVATION scales
cannot hold its activation outliers** — `linux` (found and reproduced on nobara-pc), **filed 2026-09-25,
diagnosed the same day. GUARD SHIPPED; per-group activation scales are the chosen fix (owner decision
2026-09-25), after an outlier sweep across families**

Found while validating the essay-v2 bench prompt, right after `ff196886` gave Phi-3 its chat template
and rstrip tokenization (before that every Phi-3 chat request was a raw completion, which hid this). On
`prompts.json` `phi3-mini:128` (129 tokens, essay-v2) llama.cpp and Ollama at Q4 write coherent essays;
goinfer int4 / int8int8 / int4mix write `…canRESSay:RESS isRESSayed…` on CPU and CUDA alike.

**It is NOT the forward pass.** goinfer f32 on the safetensors checkpoint matches HF f32 at every one of
the 129 positions (logit cosine 1.000000, argmax 129/129, identical 24-token greedy continuation). HF's
own f32 reply to that degenerate filler is odd too ("To print the string "Hello, World!""," …"), so
some weirdness is the model; the junk is not.

**It is the activation quantizer.** Every W4A8/W8A8 path (aikit `QuantizeActivationsInto`, and every
CUDA projection, since CUDA has no f32-activation GEMV) scales each activation ROW by one max/127.
Phi-3's projection inputs carry massive outliers: at a filler position the `down_proj` input has
max/rms ≈ 80–90 in most layers (layer 4: max 563), so one per-row scale rounds **99.9%** of that row to
zero, and the median qkv / gate_up input loses ~96%. Per-32-element scales (llama.cpp's Q8 activation
granularity, and goinfer's own int4 weight group size) round only 5–10% to zero. Simulated on HF
(fake-quant, 129 positions, vs f32):

| activations / weights | logit cosine median / min | greedy continuation |
|---|---|---|
| int8 per-row / f32 | 0.096 / −0.139 | junk |
| **int8 per-32 / f32** | **0.9998 / 0.980** | coherent |
| int8 per-row / int4 g32 | 0.048 / −0.443 | degraded |
| int8 per-32 / int4 g32 | 0.975 / 0.084 | coherent, rough (crude sim int4; a lower bound) |

goinfer measured directly on the safetensors checkpoint agrees: weight-only `int8` (f32 activations)
holds cosine ≥ 0.95 at every position; `int4` and `int8int8` fall to ≈ 0 by position 16.

**Guard (shipped 2026-09-25).** `decoder.ActivationQuantHazard("phi3")` drives two things:
- `residentGateReason` declines every GPU backend for the family, so the generated `hardware-matrix.md`
  and the runtime agree: Phi-3 / Phi-4 show CPU everywhere.
- `modelload` turns a *default* activation-quantizing `--quant` into weight-only `int8` before a
  sidecar is chosen. An explicit `--quant` is honoured with a warning.

Measured on the real GGUF with `--backend cuda` and no `--quant`: the reply to the essay-v2 prompt is
coherent ("The history of the printing press is a fascinating journey…"), running on CPU. Phi-4 is
covered by model type (also `phi3`) without having been measured. `bench_peer.py` defaults phi3-mini to
`-quant int8`, so it times what a user gets.

**Step 1 done (2026-09-25):** the sweep of goinfer's quants against its own f32 across 12 families
(a private task doc § Blast radius; raw data in
`docs/measurements/actquant-sweep-2026-09-25/`). Activation damage is general and mostly confined to the
first token; it is widespread for phi3-mini and **qwen2.5-7b** (int8int8 p10 0.83, int4 p10 0.15 on
filler). A separate int4 WEIGHT-quality problem shows on llama3.2-1b, which per-group activation scales
will not fix.

**Next, in order:** (1) done, above; (2) per-group activation scales in the W4A8/W8A8
kernels (below); (3) lift the guard once Phi-3's int4 output passes a long-prompt quality gate.

**Fix options considered** (the owner chose the first, preceded by the guard):
- **Per-group activation scales in the W4A8/W8A8 kernels**: CPU (aikit amd64/arm64), CUDA PTX, Metal,
  WebGPU. It is the principled fix and what llama.cpp does; the int4 kernel already sums per weight group,
  so it is one more scale multiply per group. But it changes every model's numerics: re-gate all families
  and re-benchmark. Cross-repo (aikit release).
- **Smoothing folded into the weights at load** (SmoothQuant: divide outlier channels into the preceding
  RMSNorm weight / `up` rows, multiply into the next weight's columns). Zero runtime cost and no kernel
  change, but it needs per-channel activation statistics (a calibration pass at load), and
  quality has to be validated per family.
- **Guard now**: flag the family, and make Phi-3 load at a precision with f32 activations (weight-only
  `int8` on CPU), declining CUDA residency with a message rather than producing junk.

**What it touches:** every phi3-mini peer row (§B5.1, and cells b and f of the 2026-09-25 sweep) timed a
reply of this kind; `benchmarks.md` marks them provisional. Any other family with comparable activation
outliers is exposed the same way. None measured yet, but a sweep of max/rms per projection input is a
cheap check to run before choosing among the options above.

**H1 · A release that attaches ZERO assets currently publishes anyway — the gate that should
catch this doesn't exist** — `linux` (the workflow runs on GitHub-hosted runners; the fix is
CI-only), **filed 2026-09-15**

Found via a private queue U12, itself found by checking a Go Weekly submission's
premise against the live release rather than believing it: `v0.18.0` (current latest) has **zero**
release assets (`gh api repos/townsendmerino/goinfer/releases/tags/v0.18.0 --jq '.assets | length'`
→ `0`), against 27 on each of the three releases before it. `release-assets.yml`'s `runtime
binaries` job failed at `cross-compile goinfer-serve per platform` (run `34807285691`) — a real
build failure, referencing `syscall.SIGUSR1`/`SIGUSR2` unconditionally, which do not exist on
`GOOS=windows`. **Fixed forward** (build-tagged `internal/app/serveapp/haltsignal_unix.go:startHaltSignalLoop`/
`haltsignal_windows.go`, same commit that filed this) — that half is done.

**This entry is about the OTHER half: nothing noticed.** The chat binaries and both
model-in-binary builds compiled successfully in that same run and were simply never attached,
because the attach step is gated on the whole job succeeding and nothing downstream checks "did
the release that resulted actually have anything in it." The release published, the tag exists,
the page looks exactly like every prior release page except for the asset count — which is the
worst shape this class of failure can take, because `RELEASING.md:66-68` already names the
precedent this repeats ("v0.16.0 shipped a README naming a binary that was not in the release ...
every internal gate was green"). A platform-specific call landing in `cmd/serve`'s import graph
is not a one-time event; the next one will fail the same way, silently, until a human happens to
count assets on the releases page.

**FIXED (verified 2026-10-06): `scripts/check_release_assets.sh`**, called from `release-assets.yml`'s last job and from RELEASING.md, fails on zero assets or fewer than the nearest earlier release. v0.21.0 passes it (27 assets against v0.20.0's 27).

**Fix (as filed):** a step in `release-assets.yml`, after the attach step, that queries the just-published
release's own asset count via `gh api` (the same call this finding used to find the problem) and
fails the workflow loudly if it is below the expected count for that tag — not a new build
target, a verification step over what the workflow itself just did. Whatever the right threshold
is (exactly the prior release's count? a fixed minimum given the "six platforms + two
model-embedded" shape is stable?) is a decision to make when this is picked up, not assumed here.

**G23 · `.repowise/`'s 87.6 MB stays in git history — the purge decision is still open** —
`mac`, **filed 2026-09-11 (audit-2026-09-02.md N-41: the decision existed only in a commit
message, invisible to anyone browsing the queues).**

`13bea28` untracked and gitignored `.repowise/` (repowise's generated codebase-intelligence
index — wiki.db 45.6 MB, duplication_cache.pkl 22.1 MB, parse_cache.pkl 6.7 MB,
knowledge-graph.json 5.7 MB, ~370 lancedb transaction files; all regenerable from source in
about three minutes via `repowise init`, none of it worth version control). That commit's own
message says explicitly: **"NOT FIXED HERE: the blobs remain in history, which is already
pushed... Purging them needs a history rewrite (`git filter-repo`) plus a force-push, which is
a separate, deliberate decision because it rewrites shared history."**

That "separate, deliberate decision" was never actually made one way or the other, and nothing
records that it is still pending — a reader would have to know to `git log --all --grep
repowise` to find it at all. Filed here so it stops being invisible. The blobs add ~87.6 MB to
every clone's `.git` (`.git` was 216 MB total at the time of `13bea28`) regardless of untracking,
since history still contains every blob.

**Gate for it:** a decision — purge (via `git filter-repo`, coordinated force-push, and every
clone/fork re-cloning) or explicitly accept the permanent clone-size cost — not a code change.

**INHERITED · `scripts/shard_checkpoint.py` moved here from aikit** — `unclaimed`, **filed 2026-08-14**.
aikit's zero-Python campaign found this script in `aikit/scripts/`, but it is goinfer's: it splits a
single-file safetensors checkpoint into N shards + `model.safetensors.index.json`, and
`decoder/sharded_test.go` (`const gemmaShardedDir = "../testdata/gemma-3-270m-sharded"`) consumes its
output. It references `decoder.LoadWeights`, which only exists here — a leftover from the aikit/goinfer
split; aikit deleted its copy. It now lives at `cmd/repotool/shard_checkpoint.go` (`go run ./cmd/repotool shard-checkpoint`) and runs from the
goinfer root (its defaults resolve to `testdata/gemma-3-270m{,-sharded}`). Action:
none required unless goinfer wants it gated or under a `scripts/` convention — recorded so it is not a
second thing that "exists and is composed into no decision". The Python original used `safetensors.torch`;
it was ported to Go on 2026-12-07.

**B10 · `aikit` and `aikit/gpu` carry SEPARATE TAG SERIES — the single home for that fact** —
`linux`, **filed 2026-08-13**

Three instances, one fact, and the third was inside the tool built to check the first two:

| instance | how it bit |
|---|---|
| **E6** | `git diff v1.16.0..v1.17.0 -- gpu/` reported a 72-line PTX change that goinfer had already been running — a nested module diffed across the *parent's* tags |
| **B7** | the manifest's single `aikit_version` field cannot represent two versions; it drifted to `v1.12.0` against a `go.mod` saying `v1.16.0` |
| **the citation lint** | `backend/webgpu/cuda.go` resolved nowhere, because `required_modules()` read only the root `go.mod` and `aikit/gpu` is not inside `aikit@v1.17.1`'s module-cache directory. Reddened CI on a correct reference |

**THE FACT LIVES IN `cmd/repotool/citation_lint.go:clCtx.requiredModules`**, which now reads *both*
`go.mod` files — the root for `aikit`, `cuda/go.mod` for `aikit/gpu` — and prints both resolutions
with every green:

    CROSS-REPO RESOLUTION: ... answered from the MODULE CACHE at the version go.mod requires
      github.com/townsendmerino/aikit      -> module cache @ v1.17.1
      github.com/townsendmerino/aikit/gpu  -> module cache @ v0.28.0

That is the right home because it is **derived rather than restated** — it reads the versions from
the files that own them, so it cannot drift the way B7's hand-maintained field did, and it is
**executed on every CI run** rather than being a paragraph someone has to remember. The printed lines
mean a fourth instance has somewhere to look and something to compare against.

*Still restated by hand, and therefore still able to drift:* the manifest's `aikit_version` (B7,
open) and `RELEASING.md`'s alignment step (now derived — it reads the versions rather than naming
them, `0898295`).

**B9 · Dropped errors on launch/copy/sync paths — 268 production sites, enumerated** — `linux`,
**filed 2026-08-13**

A12's fourth failure was `attention cosine 0.000000`, silently, with no CUDA error anywhere in the
run. The cause was every call in the block discarding its error (`_ = gc.CopyHtoD`, `_ = LaunchOn`,
`_ = Synchronize`, `_ = CopyDtoH`): the output buffer was never written, `got` stayed zero, and a
resource failure arrived wearing a numerics bug's clothes. **`errcheck -blank` census:**

| module | total | test | **production** |
|---|---|---|---|
| `cuda/` | 622 | 587 | **35** |
| `gpu/` | 573 | 409 | **164** |
| `metal/` | 21 | 18 | **3** |
| root (`decoder/` etc.) | 317 | 251 | **66** |
| | | | **268** |

**The production set is the one that matters, and `cuda/`'s 35 are concentrated on the DECODE FORWARD
PATH** — `r.launch(...)`, `r.doG(...)`, `r.stream.Sync()`, `gpu.Download(...)` in `backend/cuda/resident.go` and
`backend/cuda/prefill.go`. In a test a dropped error reaches an assertion; **in production it reaches a caller**,
as silently wrong output. That is a strictly worse version of the bug A12 just found in a test.

**It can be a gate, unlike the dispatch shape.** `_ =` on an error return is **syntactically
decidable**, so a lint can decide it without knowing intent — which is exactly what made B6's
dispatch census a report rather than a verdict. Deliberately-ignored sites get **declared with a
reason**, in the shape the citation lint already uses for allow-paths, so **the count is the check**
rather than anyone's judgement about a given line.

**Cost, stated so it is chosen rather than discovered:** 268 sites need triage before the gate can
go green, and most are tests where the ignore is defensible. The forward-path production sites are
the ones worth fixing first, and they are ~35 rather than 268.

**A false zero in the census itself, recorded because it nearly shipped:** the first `metal/` run
reported **0** — because exporting `GOOS=darwin` made `go run` build a *darwin* errcheck binary and
try to execute it on Linux (`exec format error`). The tool never ran. A native binary with `GOOS`
set for the analysis only, run from inside the module with `GOWORK=off`, gives the real 21/18/3.
"Zero findings" and "the tool did not run" are the same output, which is the same class the tracer's
zero samples belonged to.

~~**B8 · A sweep must distinguish "could not evaluate" from "failed"**~~ **DONE 2026-11-09 (mbp2-fit):** `cmd/gate/grade_parity.go:classifyChecks` names the
variable of an env-gated skip (`SKIP - not evaluated, GOINFER_HEAVY_TESTS unset (blocker)`), an asset skip keeps its label,
and the verdict line splits the count (`blockerSplit`: `N BLOCKER(S): F FAILED, E NOT EVALUATED (a asset absent, b env gate
unset, c did not run)`, plus any from the catch-alls); both still block a tag
(`cmd/gate/parity_test.go:TestParity_notEvaluatedIsCountedApartFromFailed`). The entry as filed:* — `linux`, **filed 2026-08-12**

`scripts/parity_sweep.sh` reported **27 blockers**, then **15**, then **0**. The tree was fine at all
three. Every one of the 42 was a **missing asset or an unset env var** — an *inability to evaluate*,
rendered in the output as a *result*, under one label: `⚠️ SKIP — asset missing (blocker)`.

**Two concrete costs, both paid.** The label says "asset missing" for gates that skipped on
`GOINFER_HEAVY_TESTS` being unset, which sent me looking for checkpoints that were sitting in
`~/models` the whole time. And a run whose blockers are all unevaluated gates reads identically to a
run with real failures — the operator cannot tell a red tree from an unequipped box without opening
the log.

**The fix is in the output, not in the gating.** Both still block a tag: an unevaluated required gate
is not a pass, and that rule is right. But they must be *counted and named separately*:

    27 BLOCKER(S): 0 FAILED, 27 NOT EVALUATED (19 asset absent, 8 env gate unset)

and the env-gated ones should name the variable, since that is a one-line fix rather than a download.

**Same shape as the Mac's 31 silent skips, and as `scripts/gpu_gate.sh` reporting an OOM as "a CUDA forward
moved".** An absence rendered as a result, and a cause rendered as the wrong kind of cause. The
project already has the rule — *a skip is not a pass* — and these are the corollary: **a skip is also
not a failure, and a gate that cannot say which it had is asking the operator to guess.**

~~**B7 · `aikit_version` is a hand-maintained input to a computed gate**~~ **Done, checked 2026-11-09 (mbp2-fit):** the parity manifest has no aikit field;
`deps_hash` reads the kernel fingerprint table at hash time (`decoder/parity_manifest_test.go`, the manifest's doc), and
`decoder/aikit_pin_test.go:TestAikitPinsAgree` holds every module to the root's pin. Kept as written: — `linux`, **found 2026-08-12
during the v1.17.0 bump; MEASURED AND STILL LIVE 2026-09-06 — see the box immediately below**

> **STATUS 2026-09-06: CONFIRMED LIVE, AND A RELEASE WAS CUT THROUGH IT. ONE ACTION OUTSTANDING.**
>
> The prediction below ("a green that means 'nothing asked'") was checked against the file for the
> first time during v0.16.0's post-tag queue walk. It was true: `aikit_version` read **v1.19.0**
> against a `go.mod` of **v1.34.0**, so `deps_hash` had not moved across **fifteen** aikit versions
> and no goldens re-ran in that span. **v0.16.0 was therefore tagged on a §C1 green that vouched
> for nothing** — the gate did not fail, it was never asked.
>
> **The interlock itself works.** Setting the field to its true value re-stales every family, on
> demand. And a full `EMIT_MANIFEST=1 go run ./cmd/gate parity` at `d8a62210` (the v0.16.0 tag
> commit) with the field corrected **passed every real-model gate** — cohere, cohere2,
> deepseek_v2/v3, gemma3, gemma4-26B, glm4_moe, gpt2, gpt-oss, granite, granitemoehybrid, laguna,
> lfm2, llama, llama4, mellum, mistral, mixtral, nemotron_h, nemotron3nano, phi3, qwen2,
> qwen2_5_vl, qwen2_moe, qwen3, qwen3_5_moe, qwen3_next, qwen3.8 — with the only blocker being
> `TestParityManifest_fresh` itself, correctly reporting its own un-recorded state. **So the
> numerics did not drift, and that is not luck**: aikit's own bit-identity discipline is the
> mechanism that held, exactly as this entry predicted. What was luck is that nobody had to
> discover it from a published tag.
>
> **OUTSTANDING, and it needs the Linux box for ~2 hours.** That validating run was against the
> PRE-REBASE source; eleven commits landed under it (including two new families, qwen3_moe and
> Granite 4.2 dense, taking the manifest from 28 to 30 families, plus edits to `registry.go`,
> `gguf.go`, `weights.go`, `config.go`). Its result does not transfer. To close this:
>
> 1. set `aikit_version` to the `go.mod` value — every family will go stale, which is correct;
> 2. `EMIT_MANIFEST=1 go run ./cmd/gate parity -logdir <A DIRECTORY THAT EXISTS>` — the gate writes
>    per-cell JSON there and a missing dir makes every cell read back EMPTY and report a fabricated
>    blocker count; that misfire cost two runs on 2026-09-05/06 alone;
> 3. commit the merged rows and the corrected field together, so the field is never truthful while
>    the hashes are stale (that state is a red `main`).
>
> **Until step 3 lands, `origin/main`'s parity green remains uninformative** — it currently reads
> "30/30 families enforced" on a `deps_hash` computed from a stale aikit version.
>
> The durable fix is still the one below: derive the field, do not type it. This box records what
> is true today so the next person does not re-derive it from scratch.
>
> **RESOLVED (verified 2026-10-06): the field no longer exists.** `5ed2d2ab` (G-01) derives it from `go.mod`
> (`rootAikitVersion`, `decoder/parity_manifest_test.go`), `testdata/parity_manifest.json` has no `aikit_version`, and the
> v0.21.0 sweep merged the manifest on the derived value (`a70b2bed`). Nothing outstanding here.

`testdata/parity_manifest.json` carries an `aikit_version` field that is **mixed into `deps_hash`**,
so the staleness gate re-stales every family when it changes. That is the right design and it works.
The gap is that **nothing computes the field** — it is typed in by hand. At the v1.17.0 bump it read
`v1.12.0` against a `go.mod` that said `v1.16.0`.

**What the drift means, stated precisely, because it is narrower than it first looks.** An aikit bump
that does not touch the field changes no manifest input, so `deps_hash` does not move, so the
staleness gate stays green and **no goldens run**. At least one prior bump went through that way.
The gate did not fail; it was never given the input that would have made it fire. This is the
absence-of-signal shape — a green that means "nothing asked" rather than "nothing changed".

**Why it is a B and not an A.** goinfer's numerics did not silently drift: aikit's own bit-identity
discipline (`be049df`, `TestKernelFMALint`) is what held, and the v1.17.0 bump was checked by hand
and by a goldens run. So this is a *missing interlock*, not a live defect. It also means the fix
cannot be "trust the field more".

**The fix is to derive it.** Read the aikit `require` lines out of the `go.mod` files at manifest-
build time and fail if they disagree with each other or with the recorded value — the same
derive-both-sides rule `scripts/selector_coverage.py` follows for its selectors. Two versions matter,
not one: the root module *and* `gpu/`, which are separate tag series that do not track each other
(see E6). A single `aikit_version` string cannot represent both, so the field likely becomes a small
object. Until then the enforcement is the bump ritual in `docs/RELEASING.md`, i.e. a person.

**THE SHAPE, which is why this is filed as a class and not a chore.** A hand-maintained constant that
duplicates a value computed elsewhere is **sibling drift with a literal as one of the siblings**. The
existing two shapes are a *check* naming one member and a *dispatch* naming one member (B6,
`docs/parity-coverage-policy.md`); this is the third — a *constant* restating one. The recognition
test is unchanged: **is this value maintained anywhere else?** If yes, the copy will drift, and being
data rather than code buys it nothing — it buys it less, because no compiler, vet or lint reads it.
The remedy is unchanged too: derive it.

Two instances landed the same day, which is what promoted it from a chore to a class. This one, and
`RELEASING.md`'s version-alignment step, which named the versions to align on and went stale
**twice** before being rewritten to read them (`0898295`). Both were literals restating something a
`go.mod` already knew.

*Cross-reference:* B6 carries the check/dispatch shapes; this is the constant shape, and the three
belong to one class.

**B1 · Env-var lint** *Checked 2026-11-09 (mbp2-fit): the registry half is DONE: `testdata/env_reads.txt` lists every production
`GOINFER_*` read and `decoder/envvars_registry_test.go:TestEnvVars_docAndCodeAgree` fails on one missing from it or from
`docs/env-vars.md`, and operator knobs are snapshotted at `Load` (`decoder.Model.Knob`, `TestKnobDrift_firesOnPostLoadSetenv`).
The package-initialiser half is GUARDED: `decoder/envvars_pkginit_test.go:TestEnvVars_noNewPackageInitRead` fails
on a new production package-level `var` initialised from the environment (a direct `os.Getenv`/`os.LookupEnv`, or a
`GOINFER_*` literal passed to a helper such as `envBoolDefault`). Thirteen such reads remain, listed there
(`pkgInitEnvReadsKnown`), out of reach of `t.Setenv`; the list only shrinks. OPEN: moving those thirteen to load-time knobs
or test hooks, one at a time, where a test needs to set one.* — either box

`cc238c6` landed the `GINFER_`→`GOINFER_` rename (31 files, real work) and an env-var
classification as `docs/env-vars.md`. The classification is the expensive part and it's done. What's
missing is that it be **executable**.

Convert that table into the Go source of truth and have a lint read it — **do not write a second
registry beside the document**, which leaves two lists to drift apart. The lint fails on any
`os.Getenv` in the tree naming a variable absent from the registry.

**Also catch env reads at package initialisation.** A `var x = os.Getenv(...)` at package scope is
read before any test runs, so `t.Setenv` cannot override it — a test that sets it silently gets the
default and its result reads as a measurement. That cost a full six-minute 26B run on 2026-08-12
(`GOINFER_A1_PROBE`), and the only reason it was caught is that the probe asserted it had recorded
something. The lint has the `os.Getenv` call sites already; flagging the ones in package-level
initialisers is the same pass. Folded in here rather than filed separately, because a second env
registry is exactly what B1 exists to prevent.

Why it matters: 105 variables, exactly one of which anything has ever set. Six have no prefix at all
(`ZZBASE`, `GEMMA3_4B`, `G4_TRACE`, `NOISE_FLOOR_CKPT`, `ROUTER_CAPTURE_OUT`, `GIW_BIG`) and are
only findable *as a class* if something enumerates `os.Getenv` mechanically. A markdown table
maintained by intention drifts on the first variable someone adds.

~~**B2 · Gate reconciliation — one entry point**~~ **Superseded, checked 2026-11-09 (mbp2-fit):** both scripts are gone; `go run ./cmd/gate gpu` is the one
entry point, with the heavy main tier and a vacuous cell counted as a failure (`cmd/gate/gpu.go`). Kept as written: — `linux`

Two mechanisms now exist for running the heavy tier: `scripts/gpu_gate.sh` group 2c (linux) and
`scripts/heavy_gate.sh` (`8fecfad`, mac).

Resolve to one: **`scripts/gpu_gate.sh` always declares the heavy group.** When not requested it emits a
counted skip with its reason and the verdict line carries it. Fast runs stay fast; no run silently
omits the tier. `scripts/heavy_gate.sh` becomes the implementation group 2c invokes, or it goes. Two files
is fine; two entry points isn't, because **the verdict has to come from one place**.

**B18 · Release-path restructure (T0–T5)** — `linux` (the diagnosis it's built from is
CUDA-side), **filed 2026-08-16**. Decided 2026-08-12 by Francis as "the first thing after the
release"; v0.13.0 shipped before this was recorded, and it was reconstructed from the
conversation that produced it. Design page:
a private task doc — the context, the
evidence and the acceptance criteria per item live there; this entry is the claimable work.

**Why:** v0.13.0's tag took two days. Day one found real defects (the 26B slot-cap bug, goldens
covering f32 only, an aikit decode regression, 35 dropped errors). Day two — almost entirely the
CUDA tier — found zero production defects: three test defects, one test-interaction phenomenon
(A13) no shipped path can reach, and a lot of careful measurement establishing exactly that. The
rigor wasn't the problem; it was pointed at something that couldn't affect what ships.

**Five items, budgeted (an afternoon + two days total; overrun >50% on any one item stops and
reports rather than continuing):**

- **T2 — triage before diagnosis, DO FIRST.** Rule for `RELEASING.md` +
  `parity-coverage-policy.md`: a red gate's first question is "can any shipped path reach this?",
  answered by enumeration, not mechanism-hunting. Reachable → blocks the tag; not reachable → file
  it named, don't block. (A12/A13's enumeration took an hour and settled the tag question — done
  on day two, after the mechanism hunt already cost a day.)
- **T1 — instruments are not gates.** `TestAllocFloor`, the A10 probes, the reservation/VRAM
  sweeps deliberately create device states no shipped path creates — move them out of the gated
  package (own package or build tag), results to `docs/measurements/`, not a gate verdict.
- **T3 — four gate outcomes, PARTLY DONE.** `parity-coverage-policy.md` already defines
  pass/fail/cannot-evaluate/first-run; only **fail** should block a tag — enforcement is what's
  missing (a correct decline on an 8GB card blocked a release once already).
- **T4 — re-tier by cost, this is B3 (above), promoted.** Measured wall-clock per tier, printed
  by the gate, not estimated.
- **T5 — the gate owns its environment.** A co-tenancy check at start (refuse with
  cannot-evaluate naming any process already holding device memory, rather than an ambiguous
  result) and a derived unmarked-drainer assertion (free VRAM recorded at test boundaries, fail
  if an unmarked test drains below a floor).

**Explicitly out of scope:** splitting the repo — the coupling that cost the two days was between
kinds of test inside one package, not between modules.

**Acceptance criteria are per-item in the design page** (e.g. T1: the gated package contains no
test that drives the device to refusal; T3: mutation-checked both ways — missing asset →
cannot-evaluate, wrong number → fail).

**B4 · Label or drop `stash@{0}`** — **REOPENED. Absent on `linux-62gb`, UNSEARCHED on
`macbook-arm64`.**

`git stash list` is empty in all four repos here. That is a result about **this box**, and closing
the item on it would repeat the exact distinction the SHA lint learned this turn: a search that could
not have seen the object does not report its absence. `stash@{0}` may only ever have existed on the
mac. **In the mac batch below.**

**macbook-arm64 searched (2026-08-12):** `git stash list` = **0** in `goinfer`, `aikit`, `wgpu`. The
original `stash@{0}` (the "item2 unload-close fix + tests (wip)") DID live here and was **backed up to
`~/goinfer-stash-backup/*.patch` then cleared** — preserved as patches, not lost; the mac stash is now
empty. So goinfer/aikit/wgpu are **closed on both boxes**. **One residue with an owner:** `cpubrrr` is
**not present on macbook-arm64** (could-not-search here), and `linux-62gb`'s "empty in all four repos"
did **not enumerate cpubrrr** — so its status is unconfirmed by name. **Owner `linux-62gb`:** run
`git stash list` in `cpubrrr` specifically and record it as searched (with count) or could-not-search.
That single confirmation closes B4.

**B8 · Position-keyed pins — audited 2026-08-12; the gates are clean, the PROSE is not**

`TestDispatchCensus` went red on a pure line shift (the fused gate+up guard in `decoder/mlp.go`, site
unchanged) and was
re-keyed on trimmed line content. Everything else pinned this campaign was swept for the same
property:

| pin | keyed on | positional? |
|---|---|---|
| `TestDispatchCensus` | trimmed line content | **no** — re-keyed `3d6ae1e` |
| `TestKernelLocalMemoryCensus` | kernel **name** (`moe_route`, `rope_kv`…) | no |
| `TestMoERouteFirstLaunchReservation` | byte value (138,412,032) | no |
| `TestMoERouteDemandThreshold` | byte values (286,916,608 / 289,013,760) | no |
| `TestSlotAllocation_matchesGranularityForm` | measured strides + quantum | no |
| `TestSlotCapArithmetic` | measured free/strides | no |
| `TestInt4_forwardParity` | fixture **name** → recorded metrics | no |
| `applySoftcap` threshold | size value | no |
| queue SHA lint index | sha → **subject** (content) | no |

**No gate remains position-keyed.** The residual surface is **14 `file:line` citations in this file's
prose**, which no lint covers and which drift silently. Already stale, checked:

- `backend/cuda/backend.go:cudaBackend.BuildResident` — cited as `allocSlots`'s call site; now points at a bare `//` (A9-FIX
  inserted the warm-up above it).
- `backend/cuda/resident.go:cudaResident` — cited for audit C-08's `_ = gpu.Upload`; now a comment about backend locals.
- two citations were **unresolvable**, because they omitted the repo — an aikit `linalg/quant.go`
  line and a bare `decoder/weightmat.go` one. Both
  are aikit paths written as if they were local ones; the SHA lint learned this distinction for
  commits and the same gap exists for paths.

**FIXED in the same change as the lint that found them** (`scripts/queue_citation_lint.py`), because
a lint landing red on its first run is a lint nobody adopts. The stale `allocSlots` call-site
line was corrected (it had drifted when A9-FIX inserted the warm-up above it);
the two bare `decoder/weightmat.go` / `decoder/mlp.go` references repo-qualified or de-numbered; the
`linalg/quant.go` reference resolves in aikit once the lint searches the sibling set (line 113 at the
time — the scalar `int8→f32` widen loop this citation was making the point about; that code is gone,
replaced by the SIMD widen at `linalg/quant.go:q8SpanColumn` (shifted from `:216` by the 2026-09-16 aikit
v1.44.0 bump; previously shifted from `:138` by the 2026-09-03 aikit v1.33.0 bump) once aikit
v1.18.0/P2 landed and goinfer bumped to v1.19.0, 2026-08-15 — retargeted so the citation still
resolves).

**And one turned out not to be a line drift at all.** `backend/cuda/resident.go:cudaResident` was cited for audit
C-08 — `_ = gpu.Upload(...)` discarding errors. That code is **gone**: `recordUpload` captures the
first error into `r.setupErr` and the build declines gracefully. The citation was stale because the
CLAIM was stale, and F2 had been listing a fixed critical as open. A line-number check would have
reported a shift; the content check reported that the file no longer supports what was said about
it, which is the difference worth having.

**B7 · Off-origin work — swept, 2026-08-12** — `linux` for the local half, `mac` for the rest

Branches with no upstream, across all four repos on this box:

| repo | branch | unique commits | action |
|---|---|---|---|
| goinfer | `test/strengthen-mamba-deltanet-goldens` | **1** (`98936cf` strengthen mamba-2 + deltanet parity fixtures) | **PUSHED** |
| goinfer | `task/gemma4-moe-phase1a` | 0 — fully merged | leave; delete when convenient |
| aikit | `decoder-m2-tokenizer` | 0 — fully merged | leave; delete when convenient |
| wgpu, goduct | none | — | — |

Stashes: **none, in any of the four.**

**MAC BATCH — one session, not three interruptions.** Collected because each item needs that machine
and none needs this one:

1. **C3, the Metal consumer window — FIRST.** The largest completely uncovered surface, and it sank
   once already. Ordering it behind the two chores below is how that happened; a session that runs
   out of time should lose a chore, not this.
2. **Push `metal-rope-merge`** so `d682315` resolves from anywhere and P4's "already implemented,
   snapshot-golden byte-exact" becomes checkable. It does not need merging to be safe.
3. **B4's stash check** — `git stash list` in all four repos; the stash is absent here and unsearched
   there.
4. **arm64 f32 goldens read — TAG-GATE (NEW, created 2026-08-12). Minutes.**

   **WHY IT IS OWED — primary reason: the correctness argument has per-architecture branches, and
   only the stronger one has been exercised.** aikit's comment on the rework justifies bit-identity
   **per architecture** (`linalg/matmul_blocked.go`), and the two branches are not equally strong:

   - **amd64** — `dotFMA8` already reduces in-register, so the removed round trip was "32 adds of
     which 24 added literal `0.0`". Adding `0.0` is exact in IEEE-754: **structural**, it cannot move
     a bit whatever the inputs.
   - **arm64** — "the four lanes per column are **real partial sums** and `dot8ColsInto` folds them
     in **this same left-to-right order**". An **ordering claim about the new implementation**, not a
     structural impossibility. f32 addition is not associative, so if the fold order differs anywhere,
     the sums move.

   **goinfer's green goldens ran on amd64 and therefore exercised the STRUCTURAL branch. The weaker
   branch is the one nothing has tested.** That is what this gate closes, and it is why the argmax
   margin needs re-confirming on arm64 rather than being a separate claim about byte-agreement.

   **Secondary reason (independent, and it also holds): the refresh's arch was never recorded.**

   **Provenance — created, not overlooked.** This gate came into existence on 2026-08-12, the moment
   the architecture-exception clause met the aikit **v1.17.0 f32 blocked-matmul rework** (an
   expression-rewrite to a float path, still live in v1.17.1). It did **not** exist before that rework,
   so any earlier search that looked and found nothing **searched correctly — there was nothing to
   find.** Do not record this as a pre-existing gate someone skipped; that distinction is what keeps
   the search trustworthy next time. (The check on `2e8dfb6` — its 19 f32 rows carry no arch, the
   trailer didn't stamp one, git notes are empty, the manifest `machine` field is the preserved *T3*
   machine not the refresh's — asked whether the v1.17.1 refresh *incidentally* discharged the new
   gate. It didn't: the arch isn't recorded and every pointer, incl. today's box refreshes and the
   18/23 `linux-62gb` validation, points to amd64. So the gate is **open**, never yet run on arm64.)

   **What a green PROVES — written here so a green is not over-read.** The f32 goldens are
   **argmax + cosine, not bit-identity.** A green therefore does **NOT** show byte-agreement across
   arm64/amd64 — that cross-arch divergence is real, expected, and decision-irrelevant
   (`parity-coverage-policy.md` "arch-scoped"). What it proves is narrower and exact: **the argmax
   margin survives the summation-order change on the architecture that contracts `x*y+z`** (arm64 fuses
   FMA; amd64's baseline does not). The FMA campaign's **114,431× headroom was measured for the code as
   written**; the rework **changed the summation order**, so that headroom is no longer known to hold.
   Re-confirming it on the fusing arch is the **entire content** of this gate — nothing more, nothing
   less.

   **What a red MEANS — pre-registered, before it can be argued after.** A failure is **the headroom
   collapsing** — the reordered summation pushed a decision across the ~2×10⁻⁵ argmax tolerance on
   arm64 — **not a flaky fixture.** A red is a real numeric finding about the rework and is treated as
   one; it does not get waved off as fixture noise after the fact.

   **How.** Run `scripts/refresh_parity_hashes.sh` (or the f32 forward goldens) on `macbook-arm64`; the
   new `arch=arm64` trailer records the discharge. Second tag-gate alongside the prefill measurement —
   both attach to the same aikit-bump change.

   **DISCHARGED 2026-08-13 on `macbook-arm64` (`f8c4777`). Evidence, not inference.**

   First run (`53a96f6`) was PARTLY discharged — 8 f32, the Mac lacking the gitignored fixtures. The
   fix was NOT "regenerate on arm64" (my earlier claim, **wrong — I inferred it**): the box's 19 f32 run
   on **tiny synthetic fixtures** (`torch.manual_seed(0)`, "sub-second, no download") — deterministic,
   arch-independent data files, ~38M. Nothing ties them to the generating machine; the gitignore keeps
   them out of the *repo*, not off other *machines*. So I **rsync'd the 14 the Mac lacked from the box
   (~38M, minutes)** and re-ran:
   - **arch stamp present** in the proof block (*"forward goldens green at f8c4777 on arch=arm64"*) and
     the trailer (`Deps-Hash-Refresh: f8c4777 goldens=22 arch=arm64`).
   - **Composition: 22 passed / 0 failed / 20 skipped.** Of the 22, 3 quantized → **19 f32 rows green on
     arm64 — equal to the box's 19.** Up from 8. The argmax margin survives the v1.17.0 summation-order
     change across all 19 (Cohere×2, Gemma4 dense×2 / MoE×3 / logit×2, LoRA, Mixtral, Deepseek, Granite,
     Llama4, Nemotron, Phi3, Glm4Moe, Kimi, Gemma3VL, Qwen25VL, Qwen35). **No headroom collapse.**
   - **0 deps_hash lines changed** (both runs): the arch-independence claim holds on arm64. The "hash
     moves on arm64" finding did not trigger.
   - **Residual is arch-INDEPENDENT, not an arm64 gap.** The still-skipped f32 families need **real
     checkpoints absent on BOTH machines** — `qwen2.5-0.5b`, `qwen3-1.7b`, `tinymistral-248m`, `gpt2`,
     `llama-3.2-1b`, `gemma-3-270m` (HF downloads) — plus `tiny-qwen2-moe` (transferred, but its test
     has a secondary file check that still skips; worth a look, 1 family). The box's f32 run **could not
     cover these either**, so they are not a discharge gap for this gate — they are the general
     "we don't keep real checkpoints" tier, equal on amd64. Gate discharged to the box's f32 standard.
   - **Nothing committed** — 0 hash Δ → no refresh commit; this entry is the record.
**Still outstanding, and it needs the mac:** `metal-rope-merge` carrying `d682315`. It is not on
origin and resolves in no clone here, so **P4's "already implemented, snapshot-golden byte-exact" is
unverifiable from any machine but that one**. Pushing the branch is enough — it does not need merging
to make the claim checkable.

**B4 (original) · Label or drop `stash@{0}`** — superseded

"item2 unload-close fix + tests (wip)", a +32 hunk in the admin-unload source file. That filename
resolves in no repo here, so the stash cannot be reconstructed from its description either. Almost
certainly adds `Close()` to the
admin unload path — the change that converts a bounded leak into a use-after-free through the
`pick()`-to-`enter()` window. The safe version needs the drain, which is now implemented
(`588052b`), so this stash may simply be superseded. Either retitle it to say what it is, or drop
it. **An untitled WIP that looks ready is a trap.**

**B6 · Sibling-drift enumeration** — either box

A check that fails when one member of a sibling pair carries a fix or invariant the other does not.
The class is written up in `docs/parity-coverage-policy.md` ("Sibling drift"); this is the executable
half.

Known instances: **W8A8 / W4A8 `Workspace`**; **dense `mlp` / `moeMLP` `decodeScratch`**; **batched
GEMV int8 / int4**; ~~**`capSlots` and its inline copy in `allocSlots`**~~ (closed by A5 `6091e7a` —
`allocSlots` now calls `capSlots`); **SIMD / scalar widen**; and **the final-logit softcap, five
members**.

The softcap set is the largest found so far and is worth writing out, because P3 named exactly one
of them:

| site | status |
|---|---|
| `backend/cuda/resident.go` (decode) | **shares `applySoftcap`** (`4c26a58`) |
| `backend/cuda/prefill.go` | **shares `applySoftcap`** (`4c26a58`) |
| `internal/runtime/cpuengine/forwardn.go:Engine.LMHeadN` | unchanged (softcap logic itself; line shifted again by later edits elsewhere in the file, retargeted 2026-09-16; previously retargeted 2026-08-24, and 2026-08-15 after P1's edit) — `decoder/` core changes ride the goldens-proof requirement, not a version-gated freeze |
| `decoder/model_forward.go:Model.ForwardSubCapture` | unchanged — same freeze |
| `backend/metal/model.go:buildResident` | unchanged — Metal is on hold for core-numerics surfaces |

The three unchanged members are a **deliberate** partial fix, not an oversight, and they are the
reason this row exists: had P3 been taken at face value and only `backend/cuda/resident.go` parallelised,
even the second CUDA site would have drifted from it. Adopting `applySoftcap` (or its equivalent) at
the remaining three is the work that closes the row, and it unblocks with the freeze.

**Enumerate the members; do not name one.** A test that names one member is exactly what the passing
sibling already had — it reproduces the class rather than closing it. Where enumeration cannot be
mechanical, the invariant's own comment carries the full set, so the next fix is written by someone
who has been told the set exists.

**B17 · CI staticcheck verdicts are toolchain-nondeterministic** *Checked 2026-11-09 (mbp2-fit): addressed in
practice. CI builds staticcheck v0.8.1 from `.github/actions/staticcheck`'s own `go.mod` (x/tools pinned), under the Go that
`go.mod` names (`go-version-file`), and `go run ./cmd/lint` checks a local binary is that build and runs a canary first.
Francis's decision is left open here, since it was his to make.* — either box. Filed 2026-08-14,
decider Francis.

`ci.yml` runs `go run honnef.co/go/tools/cmd/staticcheck@2025.1.1` (root and backend jobs). The
version pin does not pin the verdict: staticcheck's checks track the Go toolchain it is *built*
with, and `go run @version` builds it with whatever toolchain the box or runner has. aikit
diagnosed exactly this on 2026-08-13 (its `docs/task-gpu-lint-staticcheck-drift.md`): identical
linter version, Mac go1.26.1 vs Linux go1.26.5 → ST1000/ST1023 findings on one box only, green
elsewhere. Consequence here: a box can be red where CI is green (or the reverse) at the same
pinned version — the local-vs-CI relationship B0 exists to keep declared. Remedy shape per aikit's
task doc: make the linter's build toolchain part of the pin (pinned-toolchain build or a prebuilt
binary), so the verdict is a function of the pin. The "Pinned like fin/ken" comment (`ci.yml`)
marks where else the same class may live.

### C. Verification surfaces never exercised

**G25 · The idle guard is now written twice, in two languages, from two independent
rediscoveries** — unclaimed. Filed 2026-08-28.

Within one day the same guard was arrived at twice, by different work, without either knowing about
the other: `bpGateCellIdle()` in `cmd/repotool/bench_peer_run.go:bpGateCellIdle` (re-check before every cell, refuse on
timeout), and a `settle()` in the snapshot-cost driver on the `linux` box. Both started as
check-once-at-start, both were found insufficient the same way, and **both converged on the same
non-obvious rule: refuse rather than proceed.**

That rule is the part worth centralising, because it is counter-intuitive enough to be re-litigated
by whoever writes the third one. A loop that waits and then measures anyway does not fail loudly —
it launders a contaminated run into a plausible-looking one. Measured both times: the contaminated
snapshot-cost run gave 0.544% against the clean 0.531–0.537%, close enough to have been believed and
published. **Contamination that produces obviously-wrong numbers is harmless; contamination that
produces plausible numbers is the dangerous kind, and only the second kind survives review.**

Shape, if taken: one helper carrying (a) the loadavg cap and its env override, (b) wait-then-REFUSE
rather than wait-then-proceed, (c) the per-cell re-check rather than start-only, and (d) recording
the observed loadavg into the artifact regardless of outcome — the recording is what caught the
2026-08-27 contamination that the start-only gate missed. `scripts/` has no shared library module
today, so this is partly a question of where such a thing lives.

**Do not fold in the goinfer-side settle loops without checking they want the same policy.** A gate
that refuses is right for a measurement; it is not obviously right for a long-running sweep where
refusing discards hours of completed cells. `bench_peer.py` is resumable and can afford to refuse;
that is a property of that harness, not a universal one.

**G23 · The T3 cosine bar is calibrated for int8 and there is now an int4 T3 under it** —
unclaimed. Filed 2026-08-26 from `qwen3_next`'s first real-checkpoint run.

`decoder/real_oracle_test.go` gates every `real-model-oracle` family on one hardcoded threshold,
and the comment beside it names its population: `if cos < 0.99 { // int8 W8A8 vs bf16 — same bar as
the deepseek real gates }`. Every family under it so far has been int8.

`qwen3_next` cannot be. 80B at int8 is ~80 GB against 62 GB of RAM, so its precision is **forced by
capacity**; it ran int4 weights / f32 activations and measured **0.989876** — 0.000124 under a bar
set for a strictly gentler quantization, with **argmax and all six continuation tokens exact**. The
evidence that this is quant noise and not a defect is in
`docs/measurements/qwen3next-t3-int4-2026-08-26.md`: the same checkpoint through the same loader at
**f32** scores cosine **1.00000000**.

**The question is what the int4 bar should be, and it must not be answered by this family alone.**
One data point, from the family that benefits from a looser answer, is how a threshold gets set to
wherever the number landed. Candidates for a second: `nemotron3nano` (already characterised at two
precisions, 0.978 int8int8 vs 0.9977 int8) and any family that fits int4 *and* int8 so both can be
measured on the same weights — that comparison is what actually calibrates the offset, rather than
inferring it.

**A second defect this exposed, and it belongs with the first.** `emitParityRow` is a no-op when the
gate fails, so a run that misses the bar records **nothing** — right for a failing gate, wrong for a
*calibration* miss, where the measured number is exactly what the next decision needs. As it stands
the only trace of a 0.989876 is a log file somebody has to know to look for. Whoever sets the bar
should decide whether a below-bar run should record a row marked as such.

**G21 · The bench-disk rule is enforced in the two shell/python harnesses and NOT in `cmd/gate`** —
unclaimed. Filed 2026-08-26 when the rule was consolidated.

`go run ./cmd/repotool bench-peer` and `scripts/bench_compare.sh` now REFUSE a checkpoint that resolves under
`/srv/models` or `/Volumes/` (realpath, so a symlink out of `~/models` is caught). `cmd/gate` reads
`GOINFER_GATE_MODELS` in two places — `cmd/gate/configs.go:heavyConfig` and `cmd/gate/gpu.go:runGPU`, both defaulting to
`$HOME/models` — and accepts whatever it is given.

Correctness tests do not care what disk they read from, so this is not urgent. The throughput tests
in the same packages do: `TestProdThroughput`, `TestE2EDecodeThroughput_synthetic`,
`TestDecodeDepthThroughput` and the bandwidth tests all report rates, and a rate measured off a
5400 rpm SMR disk is wrong without being an error. **Whoever takes this should check first whether
those tests are actually disk-sensitive** — a fully-resident decode may touch the checkpoint only at
load — and enforce only where a number depends on it. An unnecessary guard on a correctness runner
is worse than none, because it makes the rule look arbitrary.

Related: the rule's prose was consolidated the same day (`CLAUDE.md` states it and names both
roots; `docs/benchmarks.md` § "Model storage" is the authority). It had lived in three places and
was complete in one — the other two named only `/Volumes/`, which does not exist on Linux, while
`/srv/models` is a local mount on the box that measures every CUDA row.

**G20 · `TestMoERouteDemandThreshold`'s WARM branch has been unreachable since 2026-08-21** —
unclaimed. Found 2026-08-26 while re-deriving the pins for P16's re-anchor; recorded rather than
fixed in the same change, because changing what a gate asserts and re-anchoring its constants in one
commit makes neither reviewable.

The discriminator is `warm := firstPass.freeBefore < pinnedDeviceFloor`. In the warm regime the
demand IS the residual, so that condition can only hold when **the floor exceeds the residual**.
That was true when the floor was 151,191,552 (> 138,412,032 residual) and has been false ever
since — 54,263,808 from 2026-08-21, and 1,769,472 from the 2026-08-26 re-anchor. So:

- the WARM branch is now dead code, and
- a warm run does not skip the check, it takes the COLD branch and goes **red**, reporting a broken
  demand identity when nothing is broken.

It has never fired because the drain group always runs this test cold, in its own process. That is
the shape this section exists for: not a check that cannot fail, but a check whose *other* branch
cannot be reached, so the gate silently covers one regime while claiming two. It is also the same
class as `TestMoERouteFirstLaunchReservation`'s unstated must-run-first precondition (A12 resolution,
`e682eb2`) — a test whose correctness depends on process state that nothing asserts.

**Do not "fix" it by widening the comparison until it passes.** The question is what a warm regime
actually costs now that the floor is 1.7 MB, which is an empirical question needing a warm
measurement — run the launch with another CUDA context already alive and see what `freeBefore`
reads. If the warm and cold demands are no longer distinguishable at this floor, the honest fix may
be to delete the regime split and say so, not to repair it.

**D1 · Trace tap and the launch-site coverage table** — `linux`, before D2's migration

For each of the 48 launch sites, two columns: which traces observed it, **and is it covered by any
asserting gate**. The trace proves the migration is faithful, not that the pre-migration mapping was
correct — so any site with no asserting gate carries its current mapping across unverified.
`moe_route` is one known member; enumerate the rest before migrating.

Run traces across sequential prefill, batched prefill, decode, an MoE model, and a partial-rotary
model.

**D2 · Launch-wrapper commit 1, then the migration** — `linux`

Design approved and fully specified. Positional parameters, one generated named type per
**(parameter name, C type)** — 13 names carry more than one C type, so name-only keying is
ambiguous. Buffers typed too. Returns `[]KernelArg` rather than launching, so `r.launch`'s sticky-
error accumulator stays intact and `backend/cuda/prefill.go` and tests share the wrappers.

Extraction: `cuda/internal/gen` parsing `__global__ void NAME(params)`, comments stripped before
splitting, **hard-failing on any parameter outside the closed 9-type table — never skipping**.

aikit's two shipped GEMVs (`gemv_w4a8_fwd`, `gemv_w8a8_fwd`) are **derived, not transcribed** —
aikit ships `gemv_quant.cu` inside the module, resolvable via `go list -m`. The generated header
records aikit's module version; the diff test distinguishes "vendored, `.cu` legitimately absent →
counted skip" from "module dir resolves, file gone → loud failure".

Three gates: byte-compare regenerated against committed; coverage (every `.visible .entry` in
embedded PTX has a wrapper); and the PTX cross-check as a standing assertion, since `glue.ptx`
proved `.cu` and `.ptx` can diverge for months. Plus a second lint: **every generated wrapper is
called at least once from non-test code**, or is on an explicit test-only list — that closes
embedded-but-never-bound, the last uncovered member of the dead-code family.

Commit 1 changes no call sites and must be provably inert. Then migrate per file (`backend/cuda/resident.go` 36,
`backend/cuda/prefill.go` 11, testhooks 1) with a trace comparison at each step.

State the **641 → 0** figure in the commit message with its limit: zero counts cross-name
transpositions the type system prevents; passing a wrong *value* of the right kind still compiles.
The failure moves from an invisible positional slip to a legible mis-assertion at the call site.
**Do not write "eliminates transposition bugs".**

**E7 · No Python in the repo by v1.0** — `linux`/`mac`, **INVENTORY DONE; no migrations until after the v0.13.0 tag (§C1 + CUDA gate first).** Decided 2026-08-12 by Francis.

**Scope of the decision:** the repo contains no Python by v1.0. Analysis moves to Go tests; shell is
minimized to process orchestration. **The reference-tensor / pin-fixture generation is OUT (item 7),
blocked on Francis's torch-replacement research — do not attempt it or design around a guess at it.**

**Inventory (67 tracked Python files, 6843 lines), split by the only axis that matters here — does it need an ecosystem Go cannot reach:**

- **57 scripts import torch / transformers / safetensors / numpy** → the reference-tensor surface. **OUT OF SCOPE** (item 7). ~5000 lines: the whole `scripts/pin_*` family plus the torch oracles, golden/ref generators, and analysis probes (kda-oracle, gptoss oracle/golden, chat/tool golden gen, eagle parity ref, mxfp4 extract, gemma4 recon / scale-probe / 12b-trace, and similar).
- **10 stdlib-only scripts** → the migratable set (~1827 lines). Ranked by **load-bearing × easy** (first migrations cut the most risk per hour):

| # | script | lines | what it decides/produces | CI/gate dep today | difficulty | rank rationale |
|---|---|---|---|---|---|---|
| 1 | `scripts/skip_census.py` | 174 | PASS/SKIP/FAIL census, SKIPs bucketed by reason (release ritual) | release ritual | **stdlib Go** — and *strictly better*: reads `go test -json` structured events instead of scraping text | load-bearing × easy, and the Go version is a *reader* not a parser. **Migrate first.** |
| 2 | `scripts/sweep_composition.py` | 167 | prints the parity-sweep coverage composition along family×quant×loader | `scripts/parity_sweep.sh` + `scripts/refresh_parity_hashes.sh` | **stdlib Go** (grep test source for the quant literal + `go test -json`) | release-gate axis print; high load-bearing, easy |
| 3 | `scripts/ci_checks.py` | 108 | DERIVES CI's hygiene check-set from the CI workflow so the gate can't drift from CI | `scripts/gpu_gate.sh` | **stdlib Go, probably** — it already uses `re` on the workflow, no YAML lib. **Check the actual workflow shape reads with stdlib BEFORE reaching for YAML.** If a real parser is needed → `tools/` module, not main `go.mod` (item 4). | high load-bearing, medium |
| 4 | `scripts/selector_coverage.py` | 117 | tests that EXIST vs tests any selector RUNS (the difference) | census (not a hard gate) | **stdlib Go** | medium load-bearing, easy |
| 5 | `scripts/queue_citation_lint.py` | 773 | validates the queue's commit-SHA + file:line citations | **CI** (the only Python in CI) | **stdlib Go, HARD** — git via `os/exec`, module-cache path resolution against the required aikit version, orphan/reachability, generated index. No external ecosystem, but 773 lines. | **highest load-bearing, lowest easy** — the capstone: do it after the easy wins prove the pattern; it is what actually removes Python from the CI critical path. |
| 6 | `scripts/bench_peer.py` | 229 | goinfer-vs-peer decode A/B over both HTTP servers | `scripts/bench_compare.sh` | **stdlib Go** (`net/http`, `os/exec`) but larger | low load-bearing (benchmark, not a gate) |
| — | `scripts/chatml_tiny_fixture.py` (97), `scripts/diff_gemma4_12b.py` (53), `scripts/bench_prompts_calibrate.py` (41) | | fixture-gen / debug-diff / bench-prompt calibration | none | stdlib | low priority tail — opportunistic |

**Separate category — build tooling / FFI: `backend/cuda/nvrtc_compile.py` (68) — DECIDED 2026-08-12 (Francis): "no Python" COVERS it; do it, LAST, low priority.** It compiles a `.cu` to PTX via **NVRTC** (invoked by `backend/cuda/build_ptx.sh` → `scripts/gpu_gate.sh`); the runtime never calls it (goinfer ships committed PTX, loaded via gocudrv), so it fires only when a `.cu` changes, on the GPU-gate path — **not** always-on CI. Replacement:

- **Mechanism: a purego NVRTC binding**, ~6 C-ABI functions (`nvrtcCreateProgram` / `nvrtcCompileProgram` / `nvrtcGetPTXSize` / `nvrtcGetPTX` / `nvrtcGetProgramLog` / `nvrtcDestroyProgram`), same shape as the Metal binding. **purego is already in the cuda/metal dependency set → no new ecosystem.** A `cuda/cmd/ptxgen` (run from `backend/cuda/build_ptx.sh` / `go:generate`) reads the `.cu`, passes the arch options (`--gpu-architecture=compute_75` for Turing, etc.), writes the `.ptx`. Build tooling only — **not** in the main `go.mod` (item-4 constraint holds by construction).
- **Load-bearing constraint (from the split-KV / cap-bump PTX discipline):** `ptxgen` must dlopen the **PINNED** `libnvrtc.so` (explicit path, e.g. 12.6.85 — not "whatever's on the box"), or a regen is a toolchain bump masquerading as a kernel change. Acceptance = the relay's byte-identical control: the Go tool must reproduce **every currently-committed `.ptx` byte-for-byte** from the current `.cu` at the pinned version before the Python is deleted (criterion **a**), and rebuild-unchanged → identical sha.
- **Honest limit:** removes the *Python*, not the *NVRTC dependency* — someone must still compile `.cu`→PTX, which irreducibly needs libnvrtc at regen time (the Python helper needs it too; no new burden). "No Python," not "no CUDA build dep."
- **Priority: LAST E7 item**, after the `queue_citation_lint` capstone proves the pattern — nvrtc is hardware-gate-path and rarely invoked, unlike the CI-critical citation lint. Independent of the `oracle/` plan; shares nothing with it. Deletes `backend/cuda/nvrtc_compile.py` in the landing commit (criterion **c**).

**Acceptance criterion per migration (non-negotiable, from Francis):**
- **a.** Run the Python and the Go against the current tree; outputs must **agree**. Any disagreement is **investigated before the swap**, not explained after.
- **b.** Mutation-check the Go both ways: introduce the defect it exists to catch → assert RED; remove it → assert GREEN.
- **c.** **Delete the Python in the same commit that lands the Go** — the two never coexist as sources of truth (B7's constant shape, applied).
- **d.** The **scope line survives**: whatever the Python printed about what it did and did NOT validate, the Go prints too.

**Dependency constraint:** **no tooling dependency in the main module's `go.mod`.** Stdlib-only where possible; a separate **`tools/` module with its own `go.mod`** where a parser is genuinely needed (the ci-checks YAML question is the only candidate). A consumer's module graph must not grow because a lint changed language.

**Shell — minimize, harden what stays (item 6 audit, 9 shell scripts):**
- **Keep (orchestration):** `scripts/parity_sweep.sh`, `scripts/gpu_gate.sh`, `scripts/heavy_gate.sh`, `backend/cuda/build_ptx.sh`, and the two demo asset-build scripts under `demo/chat/` and `demo/agent/`. **Move (reads tree + decides):** `scripts/mutation_check.sh` MOVED 2026-08-21 (`gate mutation`, script deleted); the deciding half of `scripts/refresh_parity_hashes.sh` remains a candidate; `scripts/bench_compare.sh` folds into the bench-peer Go successor.
- **Rule audit (the four rules):**
  - **Rule 3 (`set -euo pipefail`):** `scripts/refresh_parity_hashes.sh` and the three build scripts compliant. **Violations:** `scripts/bench_compare.sh` (`set -u` only) and `scripts/mutation_check.sh` (`set -u` only) — add `pipefail`. *(mutation_check.sh was deleted 2026-08-21 by E8; its finding died with it rather than being fixed, which is what the do-not-harden-the-condemned rule predicted.)* The gate scripts (`scripts/gpu_gate.sh`, `scripts/heavy_gate.sh` are `set -u`; `scripts/parity_sweep.sh` is `set -uo pipefail`) **omit `-e` DELIBERATELY** — they run N families/packages and tally, and `-e` would abort on the first failure and lose the tally. The real requirement there is per-command rc / `PIPESTATUS` capture, which they already do; **do not blanket-add `-e` to a tallying gate.** Document the reason inline so it is not "fixed" into a regression.
  - **Rules 1/2/4:** no violations found in a targeted pass. The scripts show awareness — the mutation checker's header explicitly records fixing the `command -v staticcheck && staticcheck` (rule 1+4) anti-pattern (that header now lives in `cmd/gate/mutation.go`); `scripts/gpu_gate.sh`'s `command -v nvidia-smi` is backend *detection*, not a skipped check; the `grep -c … || true` counts guard the pipe's exit correctly. A full line-by-line pass on the keep-set is deferred with the migration.

**Item 7 — OUT OF SCOPE of E7's migration, owner named:** the pin-fixture and reference-tensor generation (the 57 torch/HF scripts). **Francis owns it.** Do not start it in parallel and do not design the tooling migration around a guess at what he finds.

**Replacement research: DELIVERED as a scoping plan — a private task doc.** The design questions are resolved there (verdict: buildable; a pure-Go `oracle/` submodule with its own `go.mod`, independent safetensors reader + f64 math, anchored against HF once per architecture, emitting the existing golden schema — Python shrinks from ~50 per-model generators to a handful of per-architecture anchor runs, not to zero). It is a **plan, not a start**: still Francis's go/no-go to fund, and gated behind v0.13.0 (§C1 + CUDA gate) like the rest of E7. Its Phase 0 (cluster the 57 by shared forward-math to size the real kernel surface) is the first work if funded — the E7 inventory counted the scripts but did not cluster them by math.

**PARKED, 2026-08-18 (Francis):** the v0.13.0 freeze cleared, but Francis reviewed the plan and declined to fund it now — not rejected, may be picked up someday as a low-priority item, no active trigger. See the status line at the top of a private task doc for the record. A future revisit should also fold in aikit's own ~23-file torch-oracle cluster (`aikit/scripts/oracle/*.py`) as one joint Phase-0 pass across both repos, not two separate plans.

**E8 · One Go gate-runner over `go test -json` — collapse the tallying shell + census Python** — `linux`/`mac`, **IN PROGRESS — runner + first two configs LANDED 2026-08-20.** Decided 2026-08-12 by Francis.

**Landed:** `cmd/gate` (stdlib-only, no module's graph grew) with the `census` and `heavy` configs; `scripts/skip_census.py` and `scripts/heavy_gate.sh` deleted in the same commit. Acceptance (a) proved by pointing BOTH programs at one captured `go test -json` stream — byte-identical output and identical rc in both modes (PASS 884 / SKIP 79 / FAIL 0 of 963; rc 1 under `GOINFER_REQUIRE_FIXTURES=1`). Acceptance (b) is in-tree (`cmd/gate/gate_test.go`), against the real toolchain over scratch modules.

**Three findings, recorded in `docs/completed/task-gate-runner.md` §8:** (1) the two migrated scripts DISAGREED about whether subtests count — heavy_gate's column-0 grep counted top-level only, skip_census's JSON keying counted them all — so it is a per-config knob, not a house style; (2) keying results on `(Package, Test)` silently UNDERCOUNTS a matrix that runs one package under several tag sets, which is exactly what the two unmigrated gates do — caught by the tally-integrity mutation test, not by review; (3) `skip_census.py` exits 0 on a package-level failure (build error / native crash), preserved for acceptance (a) but now ANNOUNCED — **flipping it is a verdict change and therefore Francis's call.**

**Step 2 LANDED 2026-08-21:** `gate parity` + `gate composition` + `gate selector`, replacing `scripts/parity_sweep.sh`, `sweep_composition.py` and `selector_coverage.py`. The two censuses were a HARD dependency, not a convergence — both PARSED the shell script (`sweep_composition` regexped its `GATES=(…)` array; `selector_coverage` did the same for its selector), so deleting the sweep would have broken them outright; both now read the same Go gate list the sweep checks. The sweep is a CHECKSET, not a tally: **MISSING** (a named gate that produced no result at all) is an outcome a pass/skip/fail count cannot see, and it blocks. Acceptance (a): both sides run with `EMIT_MANIFEST=1` and the mutated files reverted between them — identical verdict (2 blockers, rc 1), all 50 per-gate rows identical, and the manifest+matrix mutation **byte-identical**; both censuses byte-identical.

**The sweep is RED on this tree, it is not E8's doing, and it is now BISECTED** — `TestQwen35GGUF_gate` / `_weightDiff` fail identically under the unmodified shell script. Culprit is **`6d4fc79`** ("qwen35 family: quantize the projections that were f32 at every quant"): parent `33879dd` PASSES at cosine min 0.99298 / argmax 69/80, `6d4fc79` FAILS at 0.98740 / 68/80. The Go 1.27 bump was the obvious suspect and is REFUTED — bit-identical 0.98740 at go 1.26.6 and go 1.27.0. Not an unnoticed regression but a deliberate bandwidth trade whose cost the commit measured on the SIBLING gate (`TestQwen35Real_gate2FullModel`, floor ≥0.98, re-baked green) while this one's hard-coded 0.992 floor, set at `2583a2b`, was never revisited. It shipped silently because the gate is `realckpt`+heavy: CI never builds it and only the release sweep runs it. **Remedy is a judgement call, not taken:** see `docs/completed/task-gate-runner.md` §9.

**Step 3 LANDED 2026-08-21 — E8 IS STRUCTURALLY COMPLETE:** `gate gpu` replaces `scripts/gpu_gate.sh` (715 lines, the largest of the six). Six scripts → one runner + configs, as the plan claimed. Acceptance (a) on the CUDA half, both sides running the FULL gate including the ~28min heavy tier: identical group accounting (9 declared → 9 reported), identical 9 pass / 1 skip / 2 fail, identical 12 per-check verdict lines, the same two failing tests, identical partition reconciliation, identical FAIL verdict. Two lines differ: the heavy tier's wall clock, and a RUN-line count where **the shell was right and my first version was wrong** — `go test -v` does not indent a subtest's `=== RUN` line, so `grep -cE '^=== RUN'` counts subtests while the `--- SKIP` grep beside it does not. Matched exactly (verified by re-parsing the saved -json stream, not by re-running the gate) and flagged: "ran 238 tests, skipped 22" mixes units.

**Two reds on this box, neither E8's, both reported identically by the script:** `TestQwen36_35B_cache` failed on a STALE ASSET (the 35B `.giw` was format version 2; the build reads 3..6) — **FIXED 2026-08-21** by regenerating from the Q8_0 GGUF (now GINFW v6, 26.4→22.1 GB, smaller because `6d4fc79` also int4s the projections the old bundle stored f32). That uncovered a second defect: the test's tokenizer step had no `.giw` arm although `.giw` is its own default path, so the default invocation could never reach its decode; every passing run had pointed `GOINFER_QWEN36_35B` at the `.gguf`. Both fixed — passes at 14.09 tok/s, 75.5% hit rate, and `TestMoERouteDemandThreshold` broke the demand identity — **DIAGNOSED AND FIXED 2026-08-21, and the gate's own conclusion was wrong.** It blamed the KERNEL; the kernel did not move. The value is bit-stable across four runs (so my "it is moving between runs" note was itself wrong — it came from comparing logs written by two different versions of the test), and it is IDENTICAL at `c6760d7`, the commit that recorded 141557760 and pinned against it. What moved is the DEVICE FLOOR: `TestAllocFloor` now measures 54263808, not 151191552, and the identity then closes to the byte (54263808 + 138412032 = 192675840). It accused the kernel because its comment claimed "the residual and the floor are each pinned by their own gate" — true of the residual, FALSE of the floor, since `TestAllocFloor` says outright "Not a threshold assertion: the number is the finding". An unpinned number another gate depends on does not stop being load-bearing; it stops being watched. Fixed by pinning the floor (to a window — it is a machine property) where the floor lives, and by rewriting the demand message to check components before blaming the kernel. **Safety unaffected in the safe direction:** a smaller floor = more headroom, margin clears by 332.2 MiB. Both pins mutation-checked with `gate mutation`.

**Metal half VERIFIED on the Mac 2026-08-21 — E8 is complete.** Same method (retired script extracted from git, both run against the CURRENT tree so the seven post-deletion `metal/` commits could not confound it), same standard: identical verdict (`FAIL … rc 1`, both failing on the same machine-local `c8b65ba` citation orphan, not a Metal fact), 7 declared → 7 reported, 6 pass / 2 skip / 1 fail, every verdict line matching **including the evidence lines**, skip-notes identical. Homebrew-bash dependency confirmed GONE (stock `/bin/bash` 3.2 runs the binary). **A FOURTH latent shell bug exposed:** the retired script's Darwin selector (its line 617) `MINE='-darwin$'` went to `grep -Eq "$MINE"` without `--`, so the leading dash parsed as FLAGS and every job misclassified as skip — the block printed `PASS 0 CI hygiene check(s) reproduced locally`, a green having run nothing, in the block written to stop exactly that. Invisible on Linux, whose pattern has no leading dash. The Go port reports the correct 8 pass / 14 skip (corroborated on the Linux box against `ci_checks.py`: 22 rows, 8 in `-darwin` jobs). **Loose end:** the INCONCLUSIVE verdict arm was read from source but never demonstrated live — every fresh-clone attempt hit the pre-existing Metal `fault 0x10` crash, 6 of 7 attempts (a rate well above the day's ~50% baseline, and itself worth noting). See `docs/completed/task-gate-runner.md` §12. **`mutation_check.sh` MIGRATED 2026-08-21** as `gate mutation` — the last item §6 named. Agreement: four scratch scenarios (happy / vacuous-expression / already-red-baseline / gate-blind-to-the-mutation) byte-identical including exit codes AND the restored file, plus the documented real example (`int4-quantizer` over `decoder/weightmat.go` against `TestInt4_forwardParity`) identical and tree-restored on both sides.

Distinct from E7 (which migrates scripts one-for-one): **E8 recognizes that six scripts are one program.** The three tallying shell gates (`scripts/parity_sweep.sh`, `scripts/gpu_gate.sh`, `scripts/heavy_gate.sh`) and the three census Python scripts (`scripts/skip_census.py`, `scripts/sweep_composition.py`, `scripts/selector_coverage.py`) all run `go test -json` across a *package × family × quant × tag* matrix, tally PASS/SKIP/FAIL (SKIPs bucketed by reason), and decide — differing only in matrix and decision. **One runner (`cmd/gate`) + committed configs subsumes all six** (~6 scripts → 1 runner + configs).

Why Go is *strictly better* here, not just same-language — it dissolves the item-6 audit's footguns by construction: the deliberate-omit-`-e` tally tension vanishes (Go has no abort-on-error — capture `rc`, append, never lose the count); `PIPESTATUS` capture is direct via `os/exec`; the `command -v tool && tool` silent-skip (the one the mutation checker records fixing) can't recur (`exec.LookPath` miss is an explicit error). Backend/asset detection → SKIP-with-reason in Go, where it can't fail open.

**Stays shell (pure glue, per the decides-vs-orchestrates line):** `backend/cuda/build_ptx.sh`, the two `demo/*` asset-build scripts, env-then-run-one-command wrappers. The runner **shells out to** `go test -json` (stdlib `os/exec`) — orchestrates it, doesn't reimplement it; **no new main-`go.mod` dependency.**

**Acceptance = E7's a–d verbatim** (agree-before-swap incl. the tally-integrity mutation case; delete the script in the same commit; the skip-reason scope line survives). **Sequencing note:** do **not** harden shell you're about to delete — the item-6 `pipefail` fixes for `scripts/bench_compare.sh` and `scripts/mutation_check.sh` were moot (both were on the migration list; mutation_check is now deleted); add `pipefail` only to the surviving glue shells.

**Full plan: `docs/completed/task-gate-runner.md`** (matrix-config shape, core loop, hardware detection, order-within-E8, not-in-scope). E8 and E7's census migrations converge — the three census scripts fold in as configs as each matching gate lands, rather than being migrated twice.

**F2 · §2/§3 criticals — SWEPT 2026-08-12** — `linux`, **most were already fixed; two lack an anchor**

| finding | state | anchor |
|---|---|---|
| C-05 gemma-4 stride on snapshot restore | **fixed**, with a gate | `decoder/kvsnapshot_gemma4_test.go:TestSnapshot_refusesNonUniformKVWidth_C05` |
| C-06 unvalidated tensor shapes | **fixed**, break-it-first gate | `internal/runtime/giwcodec/serialize_shapecheck_test.go:TestValidateShapes_catchesArchMismatch` |
| C-08 `_ = gpu.Upload` over zeroed weights | **fixed** — `recordUpload` → `setupErr` → graceful decline | `backend/cuda/resident.go:cudaResident.recordUpload` |
| C-14 CUDA argmax has no index tie-break | **fixed** at `c6600fc`, gated | `backend/cuda/argmax_tiebreak_test.go:TestArgmaxTieBreak` |
| C-31 `make([]byte, u32)` unbounded | **fixed** — bounded against the remaining file size before the allocation | `internal/runtime/giw/bundle.go:ReadTokFile` |
| C-21 embeddings batch cap, un-queued | **fixed** — `checkEmbedInputBounds` caps the input count, gated at the boundary and at +1; the un-queued half is a *documented deliberate decision*, not an omission. The body-cap tests are a different concern (bytes, not count) — covered-by-something-else, which is why they did not answer this | `internal/app/serveapp/embeddings.go:maxEmbedInputs` |
| C-22 shutdown lock, swallowed second signal | **fixed**, with a named gate — the checkpoint cannot block forever on a busy model, and a second Ctrl-C always kills | `internal/app/serveapp/main.go:Main` |
| C-30 no mutex in the paging paths | **fixed** — both pagers carry an internal mutex, each citing the audit finding | `internal/runtime/paging/layerpaging.go:LayerPager` |

**These are correctness and security items, so a wrong entry costs more here than in P or B — in both
directions.** Five listed as open were fixed, which wastes attention; and had any been listed as fixed
while open, the cost would have been the reverse and worse. That asymmetry is why every row above
carries an anchor now: **the lint keeps them honest without anyone re-reading the code.**

**Every listed critical is fixed.** The whole F group was stale.

**And two of the three "open" verdicts in the first pass of this sweep were MY search failing, not the
entries.** C-30 was recorded as "unverifiable — names a paging path that is not a file"; the files are
`decoder/layerpaging.go` and `decoder/moepaging.go`, and the glob used was `decoder/paging*.go`, which
could not have matched them. C-21/C-22 were recorded "unverified" after looking only at the body-cap
tests, which measure bytes where the finding is about counts.

That is **exactly the distinction the citation lint learned this turn** — a search that could not have
seen the target does not report absence — applied to commits and paths on the same day, and then not
applied to my own sweep of the F group. The recognition test is not "did I look" but **"could what I
ran have found it"**, and it has to be asked of prose sweeps, not only of tooling.

**F3 · G-01 class — confirm the sub-shapes landed** — `linux`, **status unconfirmed**

The class entry in `parity-coverage-policy.md` should carry **exercised but never triggered** —
`allocSlots` runs in every MoE test and caps in none of them, so a safety branch reads as fully
covered by every measure the project has. Recognition test: **does any test reach the branch**, not
just the function.

### G. New capability, scoped but not started

**G3 · Consumer-resolution gate — the aikit twin** — either box, **docs-only now; code after the
v0.13.0 tag (§C1 + CUDA gate first)**. Filed 2026-08-14, decider Francis.

Verify from a consumer's position that every published goinfer module resolves and builds through
the Go module proxy — the B-01…B-07 class ("the tagged submodules don't build for anyone",
2026-08-05 audit), which aikit hit independently on 2026-08-12: eight backend modules never tagged,
`require …/gpu v0.0.0` → 404 for any consumer, invisible in-tree because replaces + the gitignored
`go.work` mask it by construction. Nothing inside a repo can see this class; the manual
scratch-module step in `RELEASING.md` is the only current guard and runs at most at tag time.

The shape is built and proven in aikit (merged 2026-08-13, green on both real runner OSes):
`tools/gate` (matrix runner — one cell per check, ok / n-a / FAIL plus INCONCLUSIVE = exit 2, the
count never lost) + `tools/consumergate` (resolve tier: `go get` + `go mod download` per
module@version against the proxy only, no `,direct` fallback; compile tier: `go build module/...`,
wrong-OS modules n/a not FAIL) + a tag-triggered job and a scheduled two-OS watch whose compile
union covers what no single OS can. Port the shape, don't re-derive it. goinfer's set: five modules
(root, `gpu`, `cuda`, `metal`, `demo/agent`); tag patterns `v*`, `gpu/v*`, `cuda/v*`, `metal/v*`,
`demo/agent/v*`. `RELEASING.md`'s out-of-tree verification prose becomes an invocation of the tool,
same commit.

Scoping check before build: whether `ken` is multi-module — it is a promoted repo now, and if
multi-module it is the third instance of the class; the same tool shape covers it as its own task
there.

## Draft: contents of the next release

**STALE — checked 2026-10-06.** Every release since this section was written has shipped (v0.12.0 to v0.21.0, and v0.22.0 is cut), so it is not a draft of anything. The release notes are `CHANGELOG.md`; read that. Kept, not deleted, because the text below carries findings other entries cite.

## B14 — the gate needs the FOURTH outcome implemented (policy filed, code pending)

`docs/parity-coverage-policy.md` now defines four T3 outcomes: pass / fail / cannot-evaluate /
**first-run**. `scripts/parity_sweep.sh` implements three — `classify()` returns PASS / FAIL / SKIP /
MISSING, and everything that is not PASS increments `blockers`.

**What has to be built.** A gate cannot know it is on its first run without a record of prior runs,
so first-run needs a **ledger of gates that have a confirmed prior result**. A gate that produced a
result and is absent from the ledger is `first-run`; the sweep prints it on its own line, counts it
separately, and does **not** increment `blockers`.

**The ledger is the "someone decided it is correct" record**, which is the point rather than an
implementation detail — a gate enters it by a human promoting an observed value to a baseline, never
by the sweep observing itself. Auto-promotion would turn "never checked" into "expected" in one
silent step.

### Ledger entry — the fields, fixed before it is built

Every entry carries all five. An entry missing any of them is not a confirmation, it is a note.

| field | why it is there |
|---|---|
| **gate name** | what the entry is about |
| **confirmed value** | the result a human declared correct — the baseline itself, not a pointer to one |
| **who promoted it** | a confirmation is an act by a person; an entry with no author is an assertion with nobody behind it |
| **when** | absolute date |
| **the commit it was confirmed against** | the state of the tree the human was looking at when they said "this is correct" |

### What the sweep reconciles, and what it reports

Three checks, every sweep, reported next to the counts:

| condition | outcome |
|---|---|
| **gate with no ledger entry** | **`first-run`** — the normal path into the new outcome |
| **ledger entry with no matching gate** | **stale — report and ignore.** Never fail on it: a removed or renamed gate is ordinary, and a ledger that blocks on its own leftovers trains people to delete entries |
| **entry whose gate's source has changed since the confirming commit** | **"confirmed before the gate last changed"** — printed as a **warning beside the counts** |

### Why the third check is the one that matters

**Renaming a gate reverts it to `first-run`, which is SAFE.** The name stops matching, the entry goes
stale, the gate has no confirmation, and it re-enters triage. Loud and harmless.

**A gate KEEPING its name while its assertion changes is not safe.** The ledger then compares a
confirmed value against **different semantics** and reports **pass** — a green built on a
confirmation of something else, with nothing in the name, the count, or the result to reveal it.

**This is the same staleness the citation lint's content keys catch, and it takes the same remedy.**
That lint deliberately does not key on line numbers: a citation survives a line move but breaks when
the cited *content* changes, because the content is what the claim was about. The ledger entry must
bind to the gate's **source content**, not merely to its name — so editing the assertion invalidates
the confirmation while reformatting around it does not.

**The warning does NOT block, and must never become one.** It exists so that a human promoting a
value can see **which confirmations have outlived the code they confirmed** — exactly the list you
want in front of you at the moment you are deciding what is correct, and one nobody can assemble
after the fact.

**IMPLEMENTED 2026-08-14** — `scripts/gate_ledger.py` + the `FAIL` branch of `parity_sweep.sh`. (Both since moved into Go: the sweep is `go run ./cmd/gate parity`, and the ledger `go run ./cmd/gate ledger`, 2026-09-25.)

| behaviour | verified |
|---|---|
| no ledger entry, gate exists | `FIRST-RUN` |
| entry present, source unchanged | `CONFIRMED` |
| entry present, **function body edited** | `SOURCE-CHANGED` |
| edit **elsewhere in the same file** | still `CONFIRMED` — the key is the function body, not the file |
| name in no `_test.go` at all | `UNKNOWN-GATE` |
| **no ledger file at all** | `CONFIRMED` |

**Two safety properties that were NOT in the original design and are the reason it is safe to ship:**

1. **An absent ledger means "we have no idea", not "nothing has ever run."** If a missing file
   produced `FIRST-RUN`, then deleting it — or merely shipping this before anyone seeded it — would
   make **every failing gate non-blocking**. That is a safety regression wearing a new outcome's
   clothes. The mechanism is **inert until the ledger is deliberately created**, and inert means the
   old behaviour: a failure blocks.
2. **`UNKNOWN-GATE` for a name that exists in no test file.** A first-run is a gate that *ran* and
   produced a result with no baseline. A name nobody can locate is a typo or a deleted test, and
   granting it first-run amnesty would hand a free pass to precisely the cases no one can inspect.
   Found by the end-to-end mutation check, not by design.

**Seeded:** 47 of the 48 required gates, from the 2026-08-13 sweep, marked `BULK-SEEDED` **per
entry** — because pretending a bulk import is 48 individual human judgements would be the
false-confirmation this ledger exists to prevent. Upgrade one at a time with
`gate_ledger.py promote`. The 48th, `TestW4A8DecodeParity`, is correctly `FIRST-RUN`: it has never
produced a result at all (its int8 `.giw` half has never been built).

**Reconciliation** runs every sweep and prints next to the counts: first-run, stale (reported and
ignored), incomplete entries, and *"confirmed before the gate last changed"* as a **warning that
does not block**.

## B16 — SHARED ASSET REGISTRY: preflight and gates now apply ONE predicate (IMPLEMENTED)

**Implemented 2026-08-14.** The sweep's preflight and every heavy gate each decided "is this asset
present" separately — the preflight in bash with `[ -e "$path" ]`, each gate inline with its own
default path and its own `os.Stat`. Two implementations, free to disagree, and they did.

**What the divergence actually cost, in three observed forms:**

1. **A directory satisfies `-e`.** Three preflight entries named a directory where the loader wanted
   the `.gguf` file inside it; preflight reported them RESOLVED. **Four gates were costed by that.**
2. **`GOINFER_QWEN35_GOLDEN`'s real requirement is a readable `manifest.json` INSIDE the directory.**
   `-e` on the directory cannot express that, so preflight said present and the gate skipped anyway.
3. **`GOINFER_PREQUANT_GGUF` had three different fallbacks across four call sites** — and at
   `loadInt4Model`, **none at all**, so that one gate skipped whenever the variable was unset while
   its three siblings fell back to `../testdata`. The same box ran different gates against different
   files, with nothing in any output naming the difference.

**The fix is not a better `-e`.** Presence is now DEFINED IN ONE PLACE — `testdata/assets.json`,
carrying `kind`, `members`, `members_any`, `min_bytes` and the candidate paths — and every consumer
applies that definition instead of approximating it.

| piece | what it is |
|---|---|
| `testdata/assets.json` | the registry: 10 assets, each with its predicate and its `used_by` gates |
| `cmd/repotool/asset_registry.go` (`go run ./cmd/repotool asset-registry`) | `preflight` / `check` / `list` / `verdicts` / `census` |
| `decoder/asset_registry_test.go` | `assetPath(t, env)` + `lookupAsset(env)`, and the registry's own gates |
| `scripts/parity_sweep.sh` | preflight now sources the registry; its own resolution table is deleted |

**TWO IMPLEMENTATIONS, COMPARED RATHER THAN TRUSTED.** Bash cannot read JSON and Go cannot be called
from the preflight, so the predicate necessarily exists twice. What makes that acceptable is
`TestAssetRegistry_agreesWithPreflight`, which asks the script for its verdict on all 10 and asserts
the Go side agrees — **and agrees on the same path**, since two sides can both report success about
different files.

**Verified by mutation, both directions:**

| mutation | expected | result |
|---|---|---|
| drop Go's is-a-directory check | disagreement | **neutralised by `IsRegular` downstream — tested nothing** |
| drop Go's is-a-directory *and* `IsRegular` checks | disagreement | ✅ `PREDICATES DISAGREE — python ok=false, Go ok=true` |
| two valid candidates, Go iterates them reversed | same verdict, different path | ✅ `both resolve, but to DIFFERENT paths` |
| re-introduce a direct `os.Getenv` of a registered var | drift gate red | ✅ names the file and the replacement |
| registry unreadable | preflight's loud branch | ✅ fires; the sweep says the blocker count is about the failure, not the tree |
| a `used_by` gate that does not exist | red | ✅ **caught a real one** — the entry named `TestMoonlightReal_gate`; the gate is `TestDeepseekMoonlightReal_gate` |

The first row is the one worth keeping: **a mutation that the code neutralises downstream proves
nothing**, and it looked like a passing check until the verdict was read.

**Also fixed, found while replacing the block:** the preflight's closing line read *"all 10 assets
resolved"* above a table of **nine** rows — a hardcoded count in the sentence announcing that
everything was fine. The count is derived from the registry now. `GOINFER_QWEN35_REAL` was never in
that table at all and is registered (bringing it to a genuine 10).

**THE DENOMINATOR, reported rather than implied.** `asset_registry.py census` classifies all **124**
`GOINFER_*` asset-candidate variables **by USE, not by name**: 10 registered, **34 path-shaped but
unregistered**, 51 switch/scalar, **29 UNCLASSIFIED**. Enforcement is scoped exactly to the
registered set; the rest is counted, not policed.

*The universe is `read-by-a-test OR registered`, not `read-by-a-test`* — and that correction was
itself forced by this change. Registering an asset REMOVES its `os.Getenv` from the test sources,
which is the entire point, so a universe of "variables read by tests" shrank by nine the moment the
conversions landed and the four buckets stopped summing to the total. **The numerator-vs-universe
defect, in the tool built to report it.** The census now asserts its buckets partition the universe,
so that cannot recur silently.

*Unclassified is a real outcome, not a leftover.* `GOINFER_SERVE_MODEL` is a path by any human
reading, but its value flows into a struct field and never touches a filesystem call — no local rule
can see it. Folding it into "switch" would be a bucket absorbing what the rule did not determine,
which is the census failure this line of work exists to stop. An earlier proximity rule ("any
filesystem call within N lines") called `GOINFER_HEAVY_TESTS` — a pure on/off switch — path-shaped;
following the bound identifier fixed that and exposed the third bucket.

**One deliberate behaviour change**, marked at the site: `loadInt4Model` previously skipped whenever
`GOINFER_PREQUANT_GGUF` was unset and now resolves through the candidate list like its three
siblings. Under the sweep nothing changes (the preflight exports the variable either way); under a
bare `go test ./decoder`, `TestDecodeParityInt4` now RUNS where it used to skip. Note that
**B13** records
this gate as **already red for at least two days** — so expect it red, and do not read that as caused
by this change. *(Resolved 2026-08-15 `8f63a7d`: red since 2026-06-14, a stale golden pinning a
superseded W4A8 kernel — so this behaviour change did not cause it, it REVEALED it, and the "two
days" was the visible floor. The gate is green now; a private queue carries the close-out.)*

**End-to-end proof:** `TestPhi3GGUFReal_gate` under `-tags realckpt` loads its model through
`assetPath` and passes (argmax 3681 = golden, continuation exact). **Note the tag**: the 24
`realckpt` files are not compiled by a bare `go vet ./decoder/`, so an earlier "PASS" of this gate
had in fact run **no tests at all**. Vet is clean under `realckpt`, `goinfer_testhooks`, `gpu` and
`race` as well as the default.

**Not done:** the 34 path-shaped unregistered variables. Registering them is the campaign, and it
overlaps **B13**
— the two lists should be reconciled before either is worked, since a dark test and an unregistered
asset are frequently the same test.

## B11 — TWO SERIALIZATION PATHS DIFFER BY 8 BYTES (FIXED)

**Fixed 2026-08-14.** The 8 bytes were `len("int8int8")`: `writeHeadGlobals` decided whether to
write the v5 quant-label field on `wr.sink == nil` — "are we the buffered writer" — as a proxy for
"do we have the real weight data yet". Those agree for the true incremental GGUF streaming
transcode (which writes the header on an all-zero `Layers` slice before any layer streams in — see
below for why that path genuinely can't resolve a label). They **disagree** for a caller that
already holds a fully-loaded `*Weights` and simply chooses the streaming API for its I/O shape:
`internal/runtime/prequant` and the qwen35 GGUF branch (a dedicated loader that fully materializes `w`,
*then* calls `SerializeWeightsTo`) both do exactly this, and both — along with this test — were
needlessly dropping a field the buffered path wrote.

**Fixed by testing the real thing:** `hasPopulatedLayers()` checks whether any body matmul weight
actually has `Rows() > 0`, and `writeHeadGlobals` gates the label on that instead of on which
writer is in use. `decoder/arch/serialize.go:Weights.HasPopulatedLayers` (`hasPopulatedLayers`).

**The other half mattered more than the byte count.** `quantLabel()`'s own "nothing matched" case
returns `"native"` — a real, valid quant mode, not an empty string. Measured directly on an
unpopulated `Weights{Layers: make([]LayerWeights, 4)}`: `quantLabel()` returns `"native"`. So the
naive fix (drop the `wr.sink == nil` check and always call `quantLabel()`) would have **baked a
false `"native"` label into every genuinely-streamed bundle** — trading an 8-byte omission for a
silently wrong claim in the header. `TestSerialize_unpopulatedLayersOmitsLabel` gates this
specifically, mutation-verified: removing the `hasPopulatedLayers()` guard reproduces exactly this
failure (`label field = "native" on an UNPOPULATED w`).

**Neither side was ever corrupt.** The old comment already documented the fallback: a v5 bundle
with an empty label field is read exactly like a pre-v5 bundle — `LoadSerializedWeights` leaves
`bakedQuant` empty and `Model.Quant()` falls back to re-deriving `quantLabel()` from the loaded
tensor kinds, the same function that would have written the label. So a streamed .giw missing the
optimization hint produces the identical answer at load time as one that has it — the label is
provably cosmetic, and its absence was never a data-loss risk. This resolves the open question
below without qualification, not by trusting the design intent but by tracing the actual fallback
path both ends use.

**Original entry, corrected in place, for the record:**

`TestSerializeWeightsTo_matchesBuffer` fails:

```
streamed length 632821543 != buffered 632821551
```

The assertion is `decoder/serialize_test.go:TestSerializeWeightsTo_matchesBuffer`.

**632,821,551 − 632,821,543 = 8 bytes. One uint64.** On a ~633 MB payload that is not drift or a
rounding artifact — it is one field written by one path and not the other, or at a different width.

**CORRECTION — this is NOT a first-run.** The original entry claimed the gate "did not start
failing, it started running", on the belief that `GOINFER_PREQUANT_GGUF` had never been set. It had.
This test **failed identically on 2026-08-12**, in the very sweep C1a was discharged on. It is a
**known-bad of at least two days' standing**, not a newly-exposed unknown, and it is **not** caused
by anything in v0.13.0.

What still stands:

1. ~~There is no basis yet for saying which side is correct.~~ **RESOLVED above** — the streamed
   side was correct to omit the field where it genuinely lacked the data (the true transcode); it
   was wrong to omit it where it had the data in hand (this test, `internal/runtime/prequant`, qwen35).
2. ~~If the streamed path is the short one, anything it has written may be affected.~~
   **RESOLVED.** All five real `.giw` files on this box (`gemma4-26b-int4`, `GLM-4.5-Air-Q2_K.int4`,
   `mellum2.int4`, both `qwen3.6-35b-a3b-int4*`) were hand-parsed at the header: every one is
   `weights_v2`/`v3`/`v4` — **pre-v5**, so the label field this bug concerns doesn't exist in any
   of them at all. Not "unaffected because harmless" — unaffected because the field they'd need to
   have gotten wrong didn't exist yet when they were written. Two were also load-tested end to end
   post-fix (`mellum2.int4.giw` → `Quant()="int4mix"`, `gemma4-26b-int4.giw` → `Quant()="int4"`),
   both correct, both via the pre-v5 inference fallback exactly as before.

**Verification:** `TestSerializeWeightsTo_matchesBuffer` passes (632,821,551 bytes, byte-identical).
Both new/changed behaviors mutation-verified — reverting the `hasPopulatedLayers()` guard to the
old `wr.sink == nil` reproduces the original 8-byte failure exactly; removing the guard entirely
reproduces the `"native"`-mislabel hazard exactly. Full `decoder` serialize/giw test group green
(18 tests). `go build`, `go vet -tags goinfer_testhooks ./...` clean.

## B12 — the selector census could not see a gate nobody was running (FIXED)

**RE-FILED 2026-08-13** — destroyed by the same `--update` bug.

`scripts/selector_coverage.py` analysed gating **only for the 49 SELECTED tests**. The 286 "reached
by NONE" were printed as a bare count and never attributed, so an env-gated test that no selector
reaches was invisible *as* env-gated.

A **defect in the census, not a process failure**: nobody ignored a warning, because the information
was never produced. The count was accurate and told you nothing.

**Fixed:** the unselected bucket is now broken down by what *also* gates it, and the report ends with
the env vars gating otherwise-unreached tests — **42 of them**.

## B13 — 42 ENV-GATED TEST SETS THAT NOTHING SELECTS. One campaign, budgeted, AFTER the tag.

**RE-FILED 2026-08-13** — destroyed by the same `--update` bug. **DO NOT ENABLE ANY BEFORE THE TAG.**

**REWRITTEN 2026-10-06 — what the surface really is, measured today. (The note that stood here said 96 variables; that figure came from a review agent's report and was not checked. The command reports 61 variables behind 73 tests. The 42 below was the August figure.)**

`go run ./cmd/gate selector` (it scans `decoder/` only; output saved in `docs/measurements/b13-dark-gates-2026-10-06/gate-selector-2026-10-06.txt`): 1,003 tests, 931 named by no gate selector. Most of those are not dark: 449 are ordinary tests that `go test ./decoder` runs, 275 are asset-gated and run when the sweep has the checkpoint, 76 sit behind `realckpt`, 34 behind `goinfer_testhooks`, and so on. **The env-gated part is 73 tests behind 61 variables** (1 more among the selected ones: `GOINFER_INT4_GOLDEN_UPDATE`). Reading each group's own skip text and code, they are not 73 dark gates:

| what | tests | examples |
|---|---|---|
| not a gate at all: the test sets the variable itself, reads it as an optional override of a default it runs anyway, or uses it as a label | about 24 | `GOINFER_CPU_FAST_ATTENTION` and `GOINFER_MOE_PREAD_CPU` (the test calls `t.Setenv`), `GOINFER_CPUBATCH_MODEL` and `GOINFER_MC3C_MODEL` (the test runs on `testdata/llama-tiny` and the variable swaps in a bigger model), `GOINFER_TEST_MODEL` and `GOINFER_MOE35` (a default path under `~/models`, behind `GOINFER_HEAVY_TESTS`), `GOINFER_MANIFEST_MACHINE` (a label), `GOINFER_PREFILL_LEN` |
| measurement and prototype probes, opt-in by design: their own skip text says "measurement", "prototype", "Phase 0", "kernel comparison" | about 40 | `GOINFER_P19*`, `GOINFER_A3_FANOUT`, `GOINFER_G24`, `GOINFER_CPUBATCH_S0/S1_*`, `GOINFER_MC2*` (a throughput run), `GOINFER_PERROW_PHASE0/0B`, `GOINFER_CPUINT4_*`, `GOINFER_SPEC_SUFFIX_IN` (step 2 of a two-step probe) |
| **correctness gates that skip without the variable** | **2 functions (5 with their siblings)** | `GOINFER_MOE_GIW` (`TestExpertPaging_bitExact`) and `GOINFER_SPEC_TARGET` (`TestSpeculativeGreedyParity_draftTarget`) |

The classification is by reading, not by running the probes, and the three bands are approximate. **The two real gates were run today** (`docs/measurements/b13-dark-gates-2026-10-06/`):

- `TestSpeculativeGreedyParity_draftTarget` with the 1.5B Coder GGUF as the target: **PASS**, 34 s.
- `TestExpertPaging_bitExact`: **it had been failing since 2026-09-23** and nothing knew. The S4 working-set guard (8f34a177) refuses the test's own 512 MB-budget paged load on a big MoE (predicted 1.95 tok/s against a 2.0 floor, and the error tells you to pass `AcceptSlowMoE`), and the test never set it; it had no caller. That is this entry's thesis, found again in the first batch: a dark gate hides when it broke. The fix is one test option (`AcceptSlowMoE: true`, commented). With it and the intended asset, `qwen3.6-35b-a3b-int4-v12.giw`: **PASS**, paged decode byte-identical over 24 tokens at a 512 MB budget, 4,753 hits, 5,487 misses, 5,143 evictions, 277 s cold and 67 s warm. Against `gemma4-26b-int4.giw` the same test stops at "no tokens generated", which was not investigated: probably the wrong asset for an arbitrary prompt, possibly not.

**So the campaign this entry asked for is mostly done, and it is small.** Both real gates run in under 6 minutes together (`run-dark-gates.sh`, tested end to end), so there is nothing to put on the night queue for them. What is NOT done, and is the actual remaining decision: neither gate is in any gate list, so they will go dark again. Registering them (the heavy tier, or a nightly cell) is an owner decision, since it adds a 35B load to a tier.

**REGISTERED AS A NIGHT-TIER CHECK 2026-10-06 (owner: "lets do nightly").** `run-dark-gates.sh` is a row in CLAUDE.md's gate-tier table and runs both gates against a detached worktree of `origin/main` (a skip counts as a failure; a missing model exits 2 rather than skipping). It is queued with `night.py add`, which is a one-shot queue with no recurrence, so "nightly" means it is re-queued each evening unless a recurring trigger is added; that is the open choice. The morning reader's check is `python3 scripts/night.py morning`, and a red there is a regression in one of the two gates, found within a day instead of 13.

**The census itself overstates.** It counts a variable the test sets with `t.Setenv` and an optional override with a default as "env-gated". Teaching `gate selector` to tell "skips when unset" (a `t.Skip` guarded by the variable) from "reads it" would turn this list into the real one. Not built.

**Not examined here:** the tag-gated and asset-gated tests (76 behind `realckpt`, 34 behind `goinfer_testhooks`, 275 asset-gated). Whether the sweeps ever select them is a different question from this one.

**Rationale.** Enabling these converts a **bounded release into an unbounded investigation**: each
failure needs a bisect against the previous tag before anyone can say whether it blocks. **Nothing
about this surface got worse because v0.13.0 happened** — it has been dark for as long as the
selectors have existed.

**Sharpened by what the preflight actually found.** The original entry argued the yield would be high
because one variable was set and produced two failures. The 2026-08-12 comparison shows those two
were **already failing**, so the correct statement is stronger and simpler: **the dark surface hides
standing failures, not just unknowns.** Three of the gates reachable this way
(`TestDecodeParityInt4`, `TestSerializeWeightsTo_matchesBuffer`, `TestQwen35GGUF_vsSafetensors`) have
been red for at least two days with nobody informed.

**"At least two days" was the visible floor, and it was off by a factor of thirty.**
`TestDecodeParityInt4` was bisected 2026-08-15 to `7deb368` (2026-06-14) — **red for two months**,
because it was skipping for all but the last few days of that. The dark surface did not merely hide
a standing failure; it hid **when** the failure started, and therefore what caused it. That is the
argument for the campaign at full strength: the cost of a dark gate is not the red you eventually
see, it is the attribution you lose in between. (Resolved as a stale golden, not a defect — the
W4A8 scale-fold kernel that bump carried made int4 *more* faithful to f32, 5 → 11 leading ids. See
a private queue; two of the three remain in this campaign.)

**After the release:** batches, each failure triaged by **(a) can a shipped path reach it** and
**(b) is it older than the current tag**, with a **budget that stops the campaign** rather than the
list stopping it.

**COUNT — two numbers, recorded rather than smoothed.** The census says **42**; an independent
re-derivation counting only variables read *inside a test body* says **41**. The difference is
`GOINFER_QWEN35_REAL`, read in a file-level helper. Both attributions are defensible. The next person
to count will get 41 and should know why.

The 42, and the test count behind them (47 test functions), are reproduced by
`go run ./cmd/gate selector` — the report is the list, so it cannot go stale here.

Seven non-`GOINFER_` variables also gate unselected tests and are excluded as out of scope:
`G4_TRACE`, `GEMMA3_4B`, `GOMEMLIMIT`, `HOME`, `NOISE_FLOOR_CKPT`, `ROUTER_CAPTURE_OUT`, `ZZBASE`.

## B19 — the parity sweep is UNOBSERVABLE for its first 30-60 minutes (post-1.0)

**Found 2026-08-19 during the v0.14.0 release prep**, while trying to answer "how far along is it?"
and having nothing but RSS to go on.

`scripts/parity_sweep.sh` phase 1 is one command:

```sh
go test -v -timeout "$TIMEOUT" ./decoder/ ./tokenizer/ >>"$LOG" 2>&1
```

**`go test -v` BUFFERS PER PACKAGE when it is given more than one package.** Nothing reaches `$LOG`
until `./decoder/` completes in full — measured: the log sat at **0 bytes for 30+ minutes** while
the binary ran at 595% CPU and ~78 GB RSS. The run is healthy and completely opaque, which is the
combination that makes a watcher wonder whether to kill it.

`scripts/gpu_gate.sh` does not have this problem, and the reason is instructive: it runs a SINGLE
package (`./cuda/`) per invocation and streams one line per test. Same tool, different arity.

**The fix (small, and NOT to be applied while a sweep is running — bash reads a script lazily by
byte offset, so editing an executing one can corrupt it mid-flight):**

```sh
for pkg in ./decoder/ ./tokenizer/; do
  go test -v -timeout "$TIMEOUT" "$pkg" 2>&1 | tee -a "$LOG" | grep --line-buffered -E '^(--- |ok |FAIL)'
done
```

One package per invocation restores streaming; `tee` keeps the full log the classifier already
parses; the `grep` gives the operator the same one-line-per-test view the GPU gate has. Check the
exit status via `PIPESTATUS`/`set -o pipefail` so a pipe does not swallow a failure — that is the
one trap in this change.

**Why it is worth doing rather than tolerating:** a release ritual that cannot be watched gets
watched by proxy — `ps`, `free`, `/proc/PID/maps` — and the fallback for "is it stuck?" becomes
"kill it and re-run", which on a 2-3 hour sweep is the most expensive possible answer. It also
makes a HANG indistinguishable from a slow real-model gate for the first hour.

**Deferred to post-1.0 deliberately** (the v1.0 gate's §7 scope discipline): it changes the release
tool during a release. File, do not touch mid-flight.

## B20 — `residentPrefillSeed`'s batched-prefill decline is invisible to the operator (FIXED)

**Found 2026-09-04, deliberately left open by V-05 of `docs/completed/review-2026-09-04.md`**, which fixed the
finding it names (a shared-memory launch past 48 KB failing SILENTLY, ~9x slower prefill with no
error) by making `PrefillLast`'s launch REFUSE loudly instead of crashing — but the caller one level
up still throws the refusal away.

`decoder/model.go`'s `residentPrefillSeed`:

```go
if pf, ok := m.resident.(Prefiller); ok {
    ...
    if lg, perr := pf.PrefillLast(embs, from); perr == nil {
        return lg, nil
    }
    // perr is never read past this point.
}
// falls through to the sequential per-token loop
```

`perr` is discarded unconditionally — not logged, not counted, not surfaced anywhere. An operator
whose long prompt silently takes the ~9x-slower sequential path (V-05's own trigger: a prompt past
the shared-memory boundary on `-ctx 16384`) sees only a slow TTFT, with nothing in the logs naming
why. V-05's own fix (`checkPrefillShmem` naming the layer, the bytes needed, the device limit) is
reachable and CORRECT, but this swallow means the message it constructs never reaches anyone.

**Why V-05 did not fix this too.** The swallow is not new and not scoped to V-05's shmem case — it
covers EVERY static decline that can reach `PrefillLast` (MoE, K=V, non-uniform geometry, all
pre-existing, all accepted as "the batched path does not implement this shape"). Logging only the
ONE new class this review added, while leaving the rest silent, would be inconsistent: an operator
would see logs for shmem declines and nothing for the others, with no way to tell "this decline is
now visible" from "this decline is still silent" without reading the source. Fixing this properly
means deciding, for ALL of `PrefillLast`'s decline reasons at once: log at what level (a slow first
prompt is normal for MANY operators and should not be a startup-log-volume regression), rate-limit
or dedupe per reason so a chatty decline doesn't spam a long session, and whether `checkPrefillShmem`
et al. should carry a machine-readable reason code rather than only a formatted string, so the
caller can decide log-vs-silent per REASON rather than blanket-logging everything `PrefillLast`
declines.

**Fix, sketched, not designed:** thread `perr` (or a summarized reason) through to a single
warn-once-per-reason log at `residentPrefillSeed`'s fallback, keyed on the error's message or a new
typed reason so repeats within one session do not spam. Needs its own gate: a fixture that forces a
decline and asserts the operator-visible log line names the reason, mirroring how V-05's own tests
verify the decline message's CONTENT rather than only that a decline occurred.

**DISPOSITION — FIXED, 2026-09-12.** The swallow this entry describes was already gone by the time
it was checked: `5cc4854` (2026-09-04, later the same day as the review that filed V-05) wired
`warnPrefillDeclined(len(suffix), perr)` into `residentPrefillSeed`'s fallback as part of closing
that commit's own observability gap — `perr` is read, checked for `context.Canceled` /
`context.DeadlineExceeded` (a cancelled prefill is returned, not swallowed), and otherwise logged
to stderr once via `prefillDeclineOnce` naming the prompt length and the decline's `%v`. That
already covers every reason reaching `residentPrefillSeed`, shmem (V-05) included, since
`checkPrefillShmem`'s error propagates unwrapped through `prefillChunked`/`PrefillLast`.

What was missing, and is now closed here: the gate this entry itself asked for. Nothing asserted
on the log line's CONTENT — `TestResidentPrefillSeed_DeclineIsLoggedWithReason`
(`decoder/prefill_decline_warn_test.go`) now drives a fake declining `Prefiller` through
`Model.Generate` and asserts the captured stderr contains the decline's exact reason string, that
the sequential fallback still completes the request, and (mutation-proven: deleting the
`warnPrefillDeclined` call reddens it) that the log line is not merely present by construction.

One piece of this entry's own sketch was NOT built, by a considered choice rather than an
oversight: **per-reason** dedupe. The shipped mechanism (`prefillDeclineOnce`, a single
process-lifetime `sync.Once`) logs only the FIRST decline a process ever sees, of any reason,
ever again. `TestWarnPrefillDeclined_FiresOncePerProcess` pins this coarser behaviour so a future
change to it is a decision, not drift. It is adequate for the actual call shape:
`prefillCore` checks `prefillStaticDecline()` (MoE, K=V, non-uniform geometry) BEFORE
`checkPrefillShmem`, so a resident that declines statically never reaches the shmem check at
all — one resident, in practice, only ever produces ONE decline reason across its whole process
lifetime, which is exactly what a plain `sync.Once` reports correctly. The machine-readable
reason-code plumbing this entry sketched would only earn its keep for a resident whose decline
reason can change turn to turn, which none of today's backends are.

### B15 — the `EMIT_MANIFEST=1` merge can write a method or status the tier rules reject

*(This entry's heading was lost; its body sat under B20's heading with no title while a private queue and RELEASING.md kept citing `[[B15]]`. Restored 2026-10-06.)* **FIXED:** `emitParityRow` checks the method against the closed vocabulary at the source (`decoder/parity_emit_test.go`, `knownParityMethod`), and `TestParityManifest_methodTier` refuses a validated row whose method is not a T3 one. The v0.21.0 merge was checked against both.

**Found 2026-08-13 by running the sweep with `EMIT_MANIFEST=1`.** The merge wrote:

| family | committed | emitted |
|---|---|---|
| `glm4_moe`, `mixtral`, `qwen2_5_vl`, `qwen2_moe` | `experimental` / `tiny-golden` | **`validated`** / `tiny-golden` |
| `mellum` | `validated` / `real-model-oracle` | `validated` / **`real-oracle`** |

Two distinct defects: it **promotes status without upgrading the method**, and it **corrupts a valid
method string** (`real-model-oracle` → `real-oracle`, which is not a T3 method).

**`TestParityManifest_methodTier` caught it** — it passes on the committed manifest and fails on the
emitted one. Without that gate this run would have silently upgraded four families to *supported* in
the published capability matrix on tiny-golden evidence. That is the gate doing exactly the job it
was written for, against the tool that writes the file.

**The emission was DROPPED, not committed.** The manifest stays at its committed state. Commit Y for
this release therefore contains **no manifest change**, and that is the honest outcome rather than a
missing step.

**Not fixed.** The emitter needs the promotion rule and the method-name handling repaired before
`EMIT_MANIFEST=1` is trusted again; until then the flag writes claims the tier gate has to catch.

## Moved here at the archive of the comment diet and the Claude Code hygiene tasks (2026-11-04)

Open rows moved from `docs/completed/task-code-comments-2026-10.md` §10 and `docs/completed/task-claude-code-hygiene-2026-10.md`
(DX11). The full text stays in the archived docs.

- **Comment diet: CC6 diff mode, warning or refusal.** Owner decision, open since CC4 finished. The pre-push census
  (`go run ./cmd/repotool comment-census diff`) is a warning today. Owner (Francis) to choose.
- **Comment diet: open work with no owning doc.** Each item is still unowned: `backend/webgpu/kv_slots.go:slotsBeforeContext` (a discrete
  Vulkan measurement); `backend/webgpu/attention.go` (Metal's `float(pos)*invf[dd]` pattern at long context, unmeasured);
  `backend/metal/batch.go:promptStepAboveFloor` and `backend/metal/paged_fence.go:pagedFenceOn` (off, no queue entry);
  `backend/cuda/internal/towers/vision_encoder.go:addInPlaceHost` (tower residual add round-trips through the host); `cmd/gate/grade_parity.go:whyNoResult`
  (build-tag reachability); `tokenizer` `byteLevelKnobs` (GGUF `pre="default"`); `Options.LoadAbort` in the decoder package (GGUF direct path only);
  `decoder/weights.go:LoadWeights` (bf16/f16 widen to f32 on load); `decoder/forwardn.go:Model.specRollbackSafe`;
  `internal/runtime/mem/probe/physical_linux.go:Physical` (cgroup `memory.max` not read); `chat/tools.go:Template.RenderToolsSegments`;
  `internal/app/serveapp` (compute-time LoRA not wired into prefix reuse); `decoder/fitguard.go:guardGIWFit` (Metal's per-projection copies).
- **Comment diet: test-side claims with no owner.** The coverage claims in the CC5 list (see the archived doc) whose bodies do not assert
  them; each comment now says what its body asserts, but the tests do not yet assert the claimed coverage.
- **DX11 · Claude Code hygiene, the coordinator's review of the goinfer and tack PRs, and Francis or the coordinator's pick of the slimming
  option for tack's registration doc.** Active since 2026-10-30.
