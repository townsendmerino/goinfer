# goinfer — agent notes

Rules here are true for any contributor. A maintainer's machine names, home-directory paths, guard decisions and session
procedures live in a gitignored `CLAUDE.local.md` that Claude Code loads beside this file; nothing here depends on it.

## Working in the tree

**Layout:** `docs/layout.md` maps every directory, module and `scripts/` prefix. `scripts/make_work.sh` creates `go.work` from `go.work.example`.

**Seven Go modules**: the root, `backend/webgpu/`, `backend/cuda/`, `backend/metal/`, `demo/agent/`, `apps/sdktest/` (tests only, the official OpenAI and
Anthropic SDKs against the in-process server; never tagged) and `apps/site/` (the website generator, built by `site.yml`).
`go.work` is gitignored and **mandatory** for cross-module work. A `GOWORK=off` build of a submodule resolves the root from
the proxy at its last published tag, so "method not found" on good code is expected between releases, not a bug.

**Build tags gate real code:** `realckpt` (heavy, real checkpoints), `goinfer_testhooks` (cross-module test seams),
`cuda` / `gpu` / `metal`. A change that compiles untagged can be broken under a tag. Vet the variants your change touches:
`go vet -tags realckpt ./...`, `go vet -tags 'cuda goinfer_testhooks' ./backend/cuda/`.

**Two CI gates nothing auto-runs for you.** `gofmt -l .` across every module you touched. staticcheck: run
`go run ./cmd/lint`, which checks the binary is CI's pinned build (and prints the build command if not), proves it analyses
with a canary, runs CI's targets under `GOOS=linux` itself, and ends with a VERDICT line. An empty staticcheck result is
indistinguishable from one that never ran. Never combine `go run …staticcheck` with `GOOS=linux`: it builds a Linux binary
a darwin host cannot exec, and the shell still reports exit 0.

**Product code reaches `main` through a pull request that merges itself; do not watch CI** (maintainer decision, October 2026).
- Push your branch, open a PR, and at once, checks still pending, run `gh pr merge <n> --repo <owner/repo> --auto --merge`
  as its own bare command (no `cd`, no `&&`); then print `BRANCHES READY: #<n> <head sha>`. Never a plain `gh pr merge`
  without `--auto`. If `--auto` is denied, print `BRANCHES READY` and say so in the PR. **Never
  route around a denial** (no other merge command, no API call, no asking another session).
- The PR need not be rebased onto the newest `main`; a conflict leaves it open. Nobody holds a turn open on its checks or main's CI, polls them, or
  schedules wake-ups for them. Read the result at the next natural point (`gh pr view <n> --json state`, `gh run list
  --limit 5`: your next push, the next task, always before a tag) and report a red the moment you see it; a main run can
  cover several merges, each green on its own.
- Branch protection does not enforce this (admins are exempt); the rule does. Only two pushes go straight to `main`: a
  docs-only change (`scripts/ci_docs_only.sh`: `docs/**`, `RELEASING.md`, `.claude/**`) and a release, per `RELEASING.md`.
- **If a hook holds a push you believe is wrong, stop and report it to the maintainer. Never `--no-verify`.** A background push job
  pushes a named commit (`git push origin <sha>:<branch>`), never `HEAD`, from a worktree no one else edits.

**No new production env reads.** `testdata/env_reads.txt` lists every `GOINFER_*` variable production code reads, and
`TestEnvVars_docAndCodeAgree` fails on one not listed. A new operator choice is a `decoder.Options` field with a per-model
accessor; a new diagnostic is a test hook. The list only shrinks (`docs/env-vars.md` § "Policy — where a new setting goes").

**Before changing a memory or swap guard, read `docs/code-notes/guards.md`,** and close a guard incident by adding its row to the
incident test that page names.

**A change to any guard threshold (swap, fit, memory) needs the maintainer's word, the same as a bypass flag.** What trips, and at
what, is in that page; a Linux load's per-process threshold is 512 MB. A night plan that pins another value records who approved it and when (`swap_guard_approved_by` and
`swap_guard_approved_on`, which `repotool night add` enforces); only the maintainer writes `swap_guard_approved_by`, and an agent that
writes it has made the slip a bypass flag is (the timed-run skill, § "Guard thresholds").

**Never `git add -A` / `git add .`.** It sweeps generated fixture metadata into git, and dir-only skip-guards then read a
fixture as present. Stage explicit paths.

**`main` moves under you.** `git fetch` and merge `origin/main` into your branch before pushing: no rebase and no force-push,
because a cited commit id must stay valid. Changes you did not make in a file you are editing are
someone else's in-flight work: commit *your* hunks, leave theirs in the tree.

## Models and benchmarks

**Every timed run reads its checkpoint from fast local disk on the machine doing the timing, never from an archive or a network
share; a row measured from one is void.** `repotool bench-peer*` refuses those paths; `docs/benchmarks.md` § "Model storage" is the authority.

`docs/benchmarks.md` is provenance-gated: a number enters a table only with machine, checkpoint+quant, greedy/seed, pinned
versions, date, thermal note and local-disk path; read its Methodology first. New peer comparisons go through
`go run ./cmd/repotool bench-peer-suite` (unified single server lifecycle per `(model, engine)`, same-session interleaved,
covering prefill, decode, sampled, concurrency, multi-turn cache reuse, cold start, E2E latency and peak memory, graded by
`go run ./cmd/repotool bench-peer-grade`); `bench-peer` and `bench-peer-prefill` remain for single-phase runs. `scripts/bench_compare.sh` is for goinfer-vs-goinfer only (it times
in-process kernels, so beside a peer it divides a kernel throughput by an end-to-end one). A cross-session ratio is not a
ratio (`docs/measurements/noise-registry.md`, TE3). CUDA rows are anchored to an NVIDIA driver version; a driver change
needs a deliberate re-anchor, not a carry-forward.

## Public text

**Public docs, comments, commit messages and PR bodies name no session, no coordinator and no machine nickname;** describe a
box by its hardware ("an RTX 2070 SUPER, 8 GB"). **Record a decision as what was decided, with the date and the reason in a
sentence,** not as a quoted owner message. **Commit messages and PR bodies end with the `Co-Authored-By` line; no session
URL line.** Existing text is not rewritten for this rule; the private working record holds the history.

## Code comments

**A Go comment says what is true now:** what the code does, its contract (ownership, units, concurrency, what a caller must
check), the reason in a sentence or two where the shape is not obvious, and every guardrail, with a pointer to its evidence.
**It does not carry the history:** how a bug was found, dates, commit ids, sessions, reviewers, tracker ids as content,
measured figures, retractions and open work go to the commit message, the measurement or task doc, or the queue. Point at
docs by path and heading and at code by declaration name, never `file.go:NNN`. The test for a sentence: would someone
changing this code next week act differently because of it? Keep it. Does it explain how we came to know? Move it.

**Length is part of the rule.** Say each thing once, at the declaration it binds (an accessor comment is about six lines).
Do not restate the signature or a sibling's comment, list which backends or callers take a path, or narrate the body; a
longer design explanation goes to the doc it cites or `docs/code-notes/<package>.md`. The comments around you do not set
the style: do not rewrite comments in a file you are only passing through, or add to the history in one. Directive comments
(`//go:build`, `//go:embed`, `//nolint`, `// Output:`) are code. `go run ./cmd/repotool comment-census diff` (pre-push, a warning)
lists added comments that carry a history marker.

## Go style and structure

**Structure over growth.** Do not append unrelated state to a struct, file or package that is already large (a backend's
resident struct, `decoder`, `serveapp`): group related state into a cohesive sub-struct, or split along a clean seam early.
A new test seam is an injected option, a struct field or a constructor parameter, not a package-global `*ForTest` hook or a
side-effect `init()` registration: globals break `t.Parallel()` and hide coupling. Existing globals stay unless touched.

**An interface lives in the package that consumes it** and stays narrow (a handful of methods). Do not add a wide interface
mirroring a whole concrete type only so a test can fake it. Existing consolidated interfaces (`decoder/resident`) stay as they are.

**The standard library comes before a hand-rolled helper** (`go.mod` targets Go 1.27): `slices` (`Contains`, `Index`,
`Clone`, `Sort`, `SortFunc`, `Sorted`, `Backward`), `maps` (`Clone`, `Copy`, `Keys`), `strings` (`Cut`, `CutPrefix`,
`CutSuffix`, `SplitSeq`, `FieldsSeq`), `errors.AsType`, `sync.WaitGroup.Go`, `cmp.Or`, `min`/`max`, `for range n`,
`new(expr)` and `math/rand/v2`. Keep `math/rand` v1 only where seeded output parity depends on its generator
(`internal/runtime/sampling/sampler.go`). Run `go fix -diff` on the packages you touch and review each suggestion before
applying it: check that a hand-written map copy's source can never be nil before accepting `maps.Clone` (`maps.Clone(nil)`
returns `nil`, so later writes panic — when the source can be nil, keep `make` + `maps.Copy`), rename any local named `maps`
before accepting a `maps.Copy`/`maps.Clone` rewrite so `go fix` does not alias the import, and regroup imports afterwards.

**One receiver kind per type:** do not mix pointer and value receivers; a type with mutating methods, a lock or a large
body takes pointer receivers. Return a modified slice instead of taking a `*[]T` out-parameter; explicit allocation-free
scratch reuse and `sync.Pool` buffers are fine.

## Tests

Each rule's story is in the model-bring-up skill, `.claude/skills/model-bring-up/SKILL.md`.
- **A SKIP IS NOT A PASS.** `go test` prints `ok` when every test skipped; confirm with `-v` and read for `--- PASS`.
- **A new fixed-resolution real-checkpoint golden, or any over ~1 MB, is written `.json.gz`** (Python `gzip.open(OUT, "wt")`)
  and read via `decoder.ReadGoldenJSONForTest` (in-package: `readGolden`); small `.json` goldens stay. Measurement raw data
  over ~1 MB (ncu CSVs, sweep dumps) is committed `.gz` from the start, and the record names the `.gz` path.
- **A new family's golden is generated by a pinned refforward tag** (a `//go:generate` line beside the test), and its parity
  record's `reference` names refforward and the anchor. Python anchors the architecture in refforward once, from a committed
  script; `TestParityManifest_referenceNamesRefforward` refuses the rest, and its list of older families only shrinks.
- **A unit test that supplies its own calling convention proves nothing about the callers:** when a contract depends on how
  often or under what condition a component is called, test it through its caller.
- **A doc comment claiming coverage is not coverage:** the body must contain an assertion naming the thing claimed.
- **`go test -v ./a/ ./b/` prints nothing until `./a/` finishes:** one package per invocation, `tee` to watch.
- **A minimal repro can be minimal in exactly the dimension that hides the bug:** ask what is identically zero at that size
  (n=1 kills interaction terms, softmax over one element is 1.0, RoPE at position 0 is trivial).
- **Difference per layer against HF's `output_hidden_states`, not from final logits.** Its last row is after the final
  norm, and a matching argmax means nothing.
- **A per-family struct literal will omit a field, and zero looks legal:** check at the chokepoint every family passes
  (`resolveArchitecture` → `validateResolved()`), and test that guard directly.
- **A tight real-checkpoint bar can catch a bug in the reference:** sanity-check `persistent=False` buffers computed in
  `__init__` (RoPE tables, chiefly) for NaN and magnitude before calling a disagreement goinfer's.
- Heavy tests need `GOINFER_HEAVY_TESTS=1` and their assets (`testdata/assets.json`); `go run ./cmd/gate` is the runner.

## Rigor matched to stakes

Maintainer decision, 2026-10-30: match the process to what the result decides.
- **Full measurement discipline** (pre-registration, registered gates, stopping rules, a measurement record) only when a
  number will be published, or will settle a direction: adopt or kill a feature, choose a model, a default or a guard threshold.
- **Ordinary engineering** (refactors, test moves, tooling, bug fixes, docs): a red-first test where behavior changes,
  `repotool touched` and the lint passing, and a PR. No registration section and no measurement record.
- **A registration is short:** about one screen at most (question, metric, threshold, stopping rule, what each outcome
  means). History goes in the record, not the registration.
- **When unsure which applies, take the lighter one and say so in the PR.**

## Testing tiers

**Register every gate at the lowest tier that can answer it** (a gate the stakes call for, above): tier 0 (seconds; deterministic
counters, bit-identity on tiny fixtures) by default; tier 1 (one small real model, by day, wall time stated first); tier 2
only for a published number or a small-effect decision. Never re-measure an unchanged arm; stop when the answer is clear;
fit-check every load before a timed run or night job. **Tier 1 GPU runs hold the timing lock exclusively**
(`repotool timing-lock run`), so two sessions' GPU checks do not share the card. Never-swap gates, fit checks on an 8 GB CUDA card, the desktop
compositor's CUDA context and `cuMemAlloc`'s 2 MiB rounding: the timed-run skill, § "Testing tiers".

## Day loop

**The day loop is seconds:** `go run ./cmd/repotool touched` builds, vets and tests what the diff touches, runs every
source-scan test that reads a changed file (a new one goes in `cmd/repotool/touched_scans.go`, or `cmd/repotool/batch7_test.go`
fails), and ends with a VERDICT line. No `go run ./cmd/gate quick` (the pre-tag tier), whole-package `go test` or CUDA suite
by day. Once, right before a push and after the last merge of `main`: the citation lint, and the parity refresh
(`scripts/refresh_parity_hashes.sh`) when the code of a non-test file in a `testdata/parity/shared_sets.json` set or in a
family's `own` list changed. For a model-family PR, also run `scripts/preflight_family.sh` (~30s: `-tags quality_scan`,
pinned `decoder` guard/oracle tests, and CUDA pipeline/FMA/PTX lint on Linux). Fix a red CI run by its one test.
A change that forces a long run by day is a modularity bug: say so, naming the edge.

## Run budget

**Read the timed-run skill, `.claude/skills/timed-run/SKILL.md`, before any timed run, night job or gate
registration;** it has the full rules and the gate-tiers table. In short: timed runs go by day, through the timing lock
(`repotool timing-lock run`, or a harness that takes it), one per box, with the start and expected finish time stated first.
Night (`repotool night`) is only for a job the fit guard refuses while the owner's desktop apps are open, or one over about 2 hours.
Any other build or test you run holds the lock shared (`go run ./cmd/repotool timing-lock run --shared --label <what> -- <cmd>`); never delete
the lock file; a command that touches the other box checks its lock in the same command and ends if held. Comparisons run
A B B A in one session on one box; a cell started under heavy load is void (re-run, listed, never averaged). An explicit
instruction from the maintainer to run now means run now.

## Gate tiers

Every gate names its tier, instrument, stopping rule and cost basis (`docs/measurements/noise-registry.md` §8); the table
is in the timed-run skill, and the release tier is `RELEASING.md`'s.

## Long-running work

Anything over a few minutes you launch is detached (`setsid nohup … </dev/null &`, PPID 1); on macOS, `launchctl submit -l
<label> -- /bin/bash -lc "…; launchctl remove <label>"` (without the remove, the job restarts on exit and overwrites its
log). Archive logs somewhere durable, never `/tmp`. Prefer committed increments to one big commit.

## Citations and the pre-push hook

The citation lint, `go run ./cmd/repotool citation-lint`, runs in the pre-push hook, which refuses a red push (the generated index sits beside the queue, in the notes checkout); it ends with
a VERDICT line, so never read its exit code through a pipe. A backtick-quoted path under a **gitignored** directory is a
forbidden destination, in any repo: describe the record in prose. **Cite code by declaration, never by line**
(`chat/chat.go:Template.Render`); a dated record (audit, review, measurement write-up) is instead pinned with
`<!-- citations-at: <commit> -->` (the commit its numbers were true at) and its `path:line` citations are checked there;
`path:line` in an unpinned doc is red. `CANNOT SEARCH — no module cache` is a missing download (after an aikit bump, or in
a fresh worktree): `go run ./cmd/repotool citation-lint --pinned-modules | xargs go mod download`, never `--update`.

<!-- citation-lint: allow-path file.go the placeholder in this repo's own descriptions of the citation forms (file.go:NNN, file.go:NN), not a citation -->
<!-- citation-lint: allow-path path.go the placeholder in the symbol-citation examples (path.go:Name, path.go:Type.Method), not a citation -->

## Task docs: the ledger, and closing as you go

Task docs, queues and plans live in the maintainer's private notes checkout (a sibling `../goinfer-notes`: `tasks/`, `queues/`,
`plans/`); the scripts read them there, fall back to `docs/` without it, and CI has no checkout. A live task doc carries one
ledger under its status block: `<!-- ledger -->`, then `| id | state | next | evidence |`, one row per item (open, active,
blocked, decision, done, killed, moved: the row names where; prose below is history). **Change the row when the work lands**
(a commit in the notes checkout; the goinfer commit subject names the item ID); a move leaves a link back in the destination.
**Closing the last row archives the doc:** `go run ./cmd/repotool task-docs archive <doc> --status <file>` prints the plan; read
it, then add `--apply --stage` (in the notes layout it moves inside the notes repository and leaves no stub). A new task doc
starts with a ledger, and commit subjects name items by an ID the doc owns (`KV4`, not a bare `S4`). `repotool task-docs rank` and
`check` list recent and closable docs.

## Measurement discipline

The measurements are the product; each rule's evidence is in the timed-run skill, § "Measurement discipline".
- **Difference matched observations; do not pool them** when variants can be interleaved on the same input.
- **A bit-identical speed change ships even under its registered bar** when all four hold: bit-identical outputs; scratch and
  allocated memory not higher; faster on at least 9 of 10 timed pairs; it replaces code rather than adding a second path (a
  test-only switch back is not one). The registered bar still decides any change that alters outputs.
- **A lossless opt-in feature merges at median ≥ 1.05× with at least 9 of 10 timed pairs faster** (bit-identical, or inside a
  registered fidelity gate); its PR states device and host bytes and any effect on the longest context that fits.
  **Changing a default** also needs the gain judged against its memory and the maintainer's call. An investment bar is not a merge bar.
- **Include the do-nothing arm. Pre-register the decision rule** for a number that will be published or a result that
  settles a direction ("Rigor matched to stakes"), with an explicit *ambiguous → parked* band. **Commit negative results** with the same care; move a bar only with a mechanism.
- **Read prior art before re-deriving,** for what it concluded: a doc may say something narrower than its headline.
- **A marginal stopping rule assumes a curve shape:** when it is unknown, run the full ladder, and pre-register two things
  that can disagree. **A guard that inverts under its own condition is worse than none:** key a budget on a quantity you
  compute, never the OS's account of what remains. **Quote a slice as a slice,** not as the model.
- **A retraction is not done until it reaches every page quoting the figure:** `grep` the figure with its unit, then and there.

## Releases

`RELEASING.md` is the authority: seven workspace modules (five tagged in a two-step release; `apps/sdktest` and `apps/site` are never tagged), and a GitHub Release on the root tag only as a non-optional
final step. Do not restate its version numbers; read them with the command it gives.
