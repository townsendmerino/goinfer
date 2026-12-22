# goinfer — agent instructions

`AGENTS.md` is the canonical instruction file for every coding agent and contributor working in this tree (`CLAUDE.md` symlinks
here; `GEMINI.md` points here). Maintainer-local machine names, home-directory paths, guard approvals and session procedures
live in a gitignored `CLAUDE.local.md`; nothing here depends on it.

- **Package-local rules:** Read `internal/runtime/mem/AGENTS.md` before changing memory placement, fit checks or swap guards,
  and `internal/runtime/scheduler/AGENTS.md` before changing admission or placement scheduling.
- **On-demand skills** (`.agents/skills/<name>/SKILL.md`, mirrored from `.claude/skills/`):
  - `timed-run`: read before any timed run, benchmark, night-queue job, gate registration or never-swap gate.
  - `model-bring-up`: read when adding a model family, pinning a golden or debugging a reference divergence.
  - `doc-review`: read when auditing or archiving a task, scoping, plan or spec doc.
  - `night-start`, `night-start-nobara` and `rule-review`: maintainer-invoked only. Never run them on your own initiative, and
    never write under `.claude/`.

**Hard stops** (hook-enforced in Claude Code; binding on every agent):
- **Never `git add -A`, `git add --all` or `git add .`:** stage explicit paths (`git add <path>...`). Wildcard staging sweeps
  generated fixture metadata into git and trips dir-only skip-guards.
- **Never skip a git hook** (`--no-verify`, `git commit -n`, `-c core.hooksPath=...`). If a hook holds a commit or push you
  believe is wrong, stop and report it to the maintainer.
- **Never rebase or force-push:** `git fetch` and merge `origin/main` so cited commit IDs stay valid. Leave uncommitted hunks
  you did not write untouched; they belong to another session.
- **Never set `GOOS` by hand on `staticcheck`:** run `go run ./cmd/lint`. Combining `GOOS=linux` with `go run ...staticcheck`
  on darwin builds a Linux binary the host cannot exec while exiting 0.
- **Never delete `~/.goinfer-timing.lock`** (its holder keeps `flock` on the unlinked inode, letting two runs share the box),
  and **never create worktrees inside `.claude/`**.
- **Gates, defaults, guard thresholds and tags are the maintainer's:** never change a swap/fit/memory threshold, default,
  parity gate, delivered-precision list, shrinking-only ratchet/pin or tag without explicit maintainer approval.

## Working in the tree

- **Layout:** `docs/layout.md` maps every directory, module and `scripts/` prefix. Run `bash scripts/make_work.sh` to create
  `go.work` from `go.work.example`.
- **Seven Go modules:** the root, `backend/webgpu/`, `backend/cuda/`, `backend/metal/`, `demo/agent/`, `apps/sdktest/` (tests
  only, running the official OpenAI and Anthropic SDKs against the in-process server; never tagged) and `apps/site/` (the
  website generator, built by `site.yml`). `go.work` is gitignored and **mandatory** for cross-module work: a `GOWORK=off`
  build of a submodule resolves the root from the module proxy at its last published tag, so "method not found" on valid new
  code is expected between releases, not a bug.
- **Build tags gate real code:** `realckpt` (heavy, real checkpoints), `goinfer_testhooks` (cross-module test seams), and
  `cuda` / `gpu` / `metal`. Code that compiles untagged can still break under a tag; vet the variants your change touches
  (`go vet -tags realckpt ./...`, `go vet -tags 'cuda goinfer_testhooks' ./backend/cuda/`).
- **Two CI gates nothing auto-runs for you:**
  - `gofmt -l .` in every module you touched must print nothing.
  - `go run ./cmd/lint` verifies CI's pinned staticcheck binary (printing the build command if missing), proves analysis ran
    via a canary, checks CI's targets under `GOOS=linux` internally, and ends with a `VERDICT` line. An empty raw staticcheck
    output is indistinguishable from one that never ran.
- **Product code reaches `main` through a pull request that merges itself; do not watch CI** (maintainer decision, October 2026):
  - Push your branch, open a PR, and at once — checks still pending — run
    `gh pr merge <n> --repo <owner/repo> --auto --merge` as a bare command (no `cd`, no `&&`), then print
    `BRANCHES READY: #<n> <head sha>`. Never run `gh pr merge` without `--auto`. If `--auto` is denied, print `BRANCHES READY`,
    say so in the PR, and **never route around a denial** (no other merge command, API call or second session).
  - Do not rebase onto newest `main`; a conflict leaves the PR open. Never hold a turn open on PR or `main` CI, poll checks or
    schedule wake-ups. Check outcomes at the next natural point (`gh pr view <n> --json state`, `gh run list --limit 5`: next
    push, next task, always before a tag) and report any red immediately; one `main` run can cover several green merges.
  - Branch protection exempts admins; this rule enforces the boundary. Only two pushes go straight to `main`: docs-only
    (`scripts/ci_docs_only.sh`: `docs/**`, `RELEASING.md`, `.claude/**`) and a release per `RELEASING.md`.
  - Background push jobs push a named commit (`git push origin <sha>:<branch>`), never `HEAD`, from an unshared worktree.
- **No new production env reads:** `testdata/env_reads.txt` lists every `GOINFER_*` variable production code reads
  (`TestEnvVars_docAndCodeAgree`). Operator choices go on `decoder.Options` with a per-model accessor; diagnostics use test
  hooks. The list only shrinks (`docs/env-vars.md` § "Policy — where a new setting goes").
- **Memory and swap guards:** Read `docs/code-notes/guards.md` before changing any memory, fit or swap guard, and close an
  incident by adding its row to the incident test named there. Changing any threshold needs the maintainer's word (Linux
  per-process load swap threshold is 512 MB). Night plans pinning another value carry `swap_guard_approved_by` and
  `swap_guard_approved_on` (`repotool night add`); only the maintainer writes `swap_guard_approved_by`
  (`.agents/skills/timed-run/SKILL.md` § "Guard thresholds").

## Models and benchmarks

- **Fast local disk only:** Every timed run reads its checkpoint from fast local disk on the timing machine, never from an
  archive or network share; a row measured from one is void. `repotool bench-peer*` refuses archive paths;
  `docs/benchmarks.md` § "Model storage" is the authority.
- **Provenance gate:** A number enters `docs/benchmarks.md` (or any doc) only with machine hardware, checkpoint+quant,
  greedy/seed, pinned versions, date, thermal note and local-disk path; read `docs/benchmarks.md`'s Methodology first. Describe
  any dataset from the file itself, not from memory.
- **Peer and internal benchmarks:**
  - New peer comparisons run through `go run ./cmd/repotool bench-peer-suite` (single server lifecycle per `(model, engine)`,
    same-session interleaved across prefill, decode, sampled, concurrency, multi-turn cache reuse, cold start, E2E latency and
    peak memory) and are graded by `go run ./cmd/repotool bench-peer-grade`; `bench-peer` and `bench-peer-prefill` remain for
    single-phase reproductions.
  - `scripts/bench_compare.sh` is for goinfer-vs-goinfer only (it times in-process kernels, so beside a peer it divides kernel
    throughput by end-to-end server throughput).
  - Never take a cross-session ratio (`docs/measurements/noise-registry.md`, TE3).
  - CUDA rows are anchored to an NVIDIA driver version; a driver change requires a deliberate re-anchor, never a carry-forward.

## Public text

**Public docs, comments, commit messages and PR bodies name no session, no coordinator and no machine nickname;** describe a
machine by its hardware ("an RTX 2070 SUPER, 8 GB"). **Record a decision as what was decided, with the date and a one-sentence
reason,** never as a quoted owner message. **Commit messages and PR bodies end with `Co-Authored-By`; include no session URL
line.** Do not rewrite existing historical text for this rule; the private working record holds history.

## Code comments

- **State what is true now:** what the code does, its contract (ownership, units, concurrency, caller preconditions), a
  sentence or two on why when the shape is non-obvious, and every guardrail with a pointer to its evidence.
- **Carry no history in source comments:** how a bug was found, dates, commit IDs, sessions, reviewers, tracker IDs as content,
  measured figures, retractions and open work belong in the commit message, the measurement or task doc, or the queue. Point to
  docs by path and heading and to code by declaration name, never `file.go:NNN`. Keep a sentence only if someone changing the
  code next week would act differently because of it; if it explains how we learned something, move it.
- **Length is part of the rule:** say each thing once at the declaration it binds (an accessor comment is roughly six lines).
  Do not restate the signature or a sibling's comment, enumerate callers or backends, or narrate the function body; longer
  design notes belong in the cited doc or `docs/code-notes/<package>.md`. Do not rewrite comments in files you are only passing
  through. Directives (`//go:build`, `//go:embed`, `//nolint`, `// Output:`) are code. `go run ./cmd/repotool comment-census diff`
  warns pre-push on added comments carrying history markers.

## Go style and structure

- **Structure over growth:** Do not pile unrelated state onto an already large struct, file or package (backend resident
  structs, `decoder`, `serveapp`); group related fields into a cohesive sub-struct or split along a clean seam early. New test
  seams use injected options, struct fields or constructor parameters — never new package-global `*ForTest` hooks or
  side-effect `init()` registrations, which break `t.Parallel()` and hide coupling. Existing globals stay unless touched.
- **Narrow consumer interfaces:** Define interfaces in the consuming package with only the methods needed. Do not mirror a full
  concrete type just to fake it in tests. Existing consolidated interfaces (`decoder/resident`) stay as they are.
- **Standard library before hand-rolled helpers** (`go.mod` targets Go 1.27): prefer `slices` (`Contains`, `Index`, `Clone`,
  `Sort`, `SortFunc`, `Sorted`, `Backward`), `maps` (`Clone`, `Copy`, `Keys`), `strings` (`Cut`, `CutPrefix`, `CutSuffix`,
  `SplitSeq`, `FieldsSeq`), `errors.AsType`, `sync.WaitGroup.Go`, `cmp.Or`, `min`/`max`, `for range n`, `new(expr)` and
  `math/rand/v2` (keep `math/rand` v1 only in `internal/runtime/sampling/sampler.go` where seeded parity depends on it). Run
  `go fix -diff` on touched packages and inspect every suggestion: verify a map source cannot be nil before accepting
  `maps.Clone` (`maps.Clone(nil)` returns `nil`, panicking on later writes — keep `make` + `maps.Copy` when nil is possible),
  rename any local variable named `maps` before accepting a rewrite so imports are not aliased, and regroup imports afterwards.
- **Receivers and slices:** Use one receiver kind per type (pointer receivers if any method mutates, holds a lock or has a
  large body). Return modified slices rather than taking `*[]T` out-parameters; explicit allocation-free scratch reuse and
  `sync.Pool` buffers are fine.

## Tests

Full bring-up stories live in `.agents/skills/model-bring-up/SKILL.md`.
- **A SKIP IS NOT A PASS:** `go test` prints `ok` when every test skipped; confirm with `-v` and read for `--- PASS`.
- **CI runs no CUDA or Metal device test:** Green CI or goldens from another architecture do not verify a GPU backend change.
  Say in the PR which device tests ran and on which hardware, or say none did.
- **Never regenerate a golden to turn a test green:** A moved decision census is a red run first; state which groups moved and
  why before `-census.update` (`internal/runtime/mem/AGENTS.md`), and get the maintainer's word before `-sched.update`
  (`internal/runtime/scheduler/AGENTS.md`). Never raise a shrinking-only ratchet or pin without the maintainer's word.
- **Compress large goldens and raw dumps (`.gz`):** Write new fixed-resolution real-checkpoint goldens, or any golden over
  ~1 MB, as `.json.gz` (Python `gzip.open(OUT, "wt")`) and read via `decoder.ReadGoldenJSONForTest` (in-package: `readGolden`);
  small `.json` goldens stay. Commit measurement raw data over ~1 MB (ncu CSVs, sweep dumps) as `.gz` and cite the `.gz` path.
- **New family goldens come from a pinned `refforward` tag:** Generate via `//go:generate` beside the test, naming refforward
  and the anchor in the parity record's `reference`. Python (transformers, PyTorch) anchors the architecture once in
  [refforward](https://github.com/townsendmerino/refforward) from a committed script in refforward's `docs/anchors.md`;
  `TestParityManifest_referenceNamesRefforward` refuses the rest, and its legacy list only shrinks.
- **Test caller-dependent contracts through the caller:** A unit test supplying its own calling convention proves nothing about
  how often or under what condition callers invoke the component.
- **A doc comment claiming coverage is not coverage:** The test body must assert the specific property claimed.
- **Watch multi-package `-v` one package at a time:** `go test -v ./a/ ./b/` buffers `./a/` until completion; run one package
  per invocation and `tee` if watching live.
- **Beware minimal repros that zero out the bug's dimension:** Ask what vanishes at small sizes (`n=1` kills interaction terms,
  1-element softmax is identically `1.0`, RoPE at position `0` is trivial).
- **Diff per layer against HF `output_hidden_states`, not final logits:** The last entry is post-final-norm, and matching
  argmax proves almost nothing about numerical parity.
- **Validate per-family struct literals at the chokepoint:** Zero-valued omitted fields look legal; enforce invariants in
  `resolveArchitecture` → `validateResolved()` and unit-test that guard directly.
- **Sanity-check reference buffers too:** Tight real-checkpoint tolerances can expose reference bugs; check `persistent=False`
  buffers computed in `__init__` (especially RoPE tables) for NaN and magnitude before blaming goinfer.
- **Heavy tests:** Require `GOINFER_HEAVY_TESTS=1` and their registered assets (`testdata/assets.json`); run via
  `go run ./cmd/gate`.

## Rigor matched to stakes

Maintainer decision, 2026-10-30: match process overhead to what the result decides.
- **Full measurement discipline** (pre-registration, registered gates, stopping rules, measurement record) applies only when a
  number will be published or will settle a direction (adopt or kill a feature, pick a model, set a default or guard threshold).
- **Ordinary engineering** (refactors, test moves, tooling, bug fixes, docs) takes a red-first test where behavior changes,
  `repotool touched` and `cmd/lint` passing, and a PR — no registration section and no measurement record.
- **Keep registrations short:** one screen at most (question, metric, threshold, stopping rule, meaning of each outcome); put
  history in the record, not the registration.
- **When unsure which applies, take the lighter path and say so in the PR.**

## Testing tiers

**Register every gate at the lowest tier that answers it** (when stakes call for a gate, above):
- **Tier 0 (seconds; default):** deterministic counters and bit-identity on tiny fixtures.
- **Tier 1 (by day):** one small real model, stating expected wall time before starting; GPU runs hold the timing lock
  exclusively (`repotool timing-lock run`) so two sessions never share the card.
- **Tier 2:** only for published numbers or small-effect decisions.

Never re-measure an unchanged arm; stop once the answer is clear; fit-check every load before a timed run or night job. Details
on never-swap gates, 8 GB CUDA fit checks, desktop compositor CUDA contexts and `cuMemAlloc` 2 MiB rounding live in
`.agents/skills/timed-run/SKILL.md` § "Testing tiers".

## Day loop

**Keep the day loop in seconds:**
- **While iterating:** Run `go run ./cmd/repotool touched` (builds, vets and tests touched packages plus every source-scan test
  reading a changed file — register new scans in `cmd/repotool/touched_scans.go` or `cmd/repotool/batch7_test.go` fails; ends
  with a `VERDICT` line). Do not run `go run ./cmd/gate quick` (the pre-tag tier), whole-package `decoder/` `go test` or GPU
  suites as routine day checks; if a change forces a long day run, call out the modularity edge.
- **Before every push (after merging `origin/main`):**
  1. `gofmt -l .` in every touched module (prints nothing).
  2. `go run ./cmd/lint` and `go run ./cmd/repotool touched` (both end with `VERDICT: ... PASS`).
  3. `go run ./cmd/repotool citation-lint` (ends with a `VERDICT` line) and `go run ./cmd/repotool comment-census diff`.
  4. `scripts/refresh_parity_hashes.sh` whenever non-test code in `testdata/parity/shared_sets.json` or a family's `own` list
     changed.
  5. `scripts/preflight_family.sh` (~30s: `-tags quality_scan`, pinned `decoder` guard/oracle tests, and CUDA pipeline/FMA/PTX
     lint on Linux) on any model-family PR.
- **Red CI:** Reproduce and fix by the single failing test.

## Run budget

**Read `.agents/skills/timed-run/SKILL.md` before any timed run, night job or gate registration.** In short:
- Timed runs execute by day under the exclusive timing lock (`repotool timing-lock run`, or a harness that acquires it), one
  per machine, with start and expected finish times stated up front.
- Queue to `repotool night` only when the fit guard refuses while desktop apps are open, or when runtime exceeds ~2 hours.
- Every other build or test holds the shared lock
  (`go run ./cmd/repotool timing-lock run --shared --label <what> -- <cmd>`); never delete `~/.goinfer-timing.lock`. Any
  command touching a remote machine checks that machine's lock in the same command and exits if held.
- Run comparisons interleaved `A B B A` in one session on one machine; a cell started under heavy load is void (re-run,
  recorded as void, never averaged). An explicit maintainer instruction to run now means run now.

## Gate tiers

Every gate states its tier, instrument, stopping rule and cost basis (`docs/measurements/noise-registry.md` §8); see
`.agents/skills/timed-run/SKILL.md` for the gate-tiers table and `RELEASING.md` for the release tier.

## Long-running work

Detach anything running longer than a few minutes (`setsid nohup ... </dev/null &`, PPID 1; on macOS,
`launchctl submit -l <label> -- /bin/bash -lc "...; launchctl remove <label>"` so launchd does not restart the job on exit and
overwrite its log). Write logs to a durable directory, never `/tmp`, and prefer incremental commits over one large commit.

## Citations and the pre-push hook

`go run ./cmd/repotool citation-lint` runs in the pre-push hook and refuses a red push (its generated index lives beside the
queue in the notes checkout). Always inspect its `VERDICT` line directly rather than piping its exit status:
- **No gitignored paths in backticks:** A backtick-quoted path under any gitignored directory is forbidden across all repos;
  describe local scratch or ignored records in plain prose.
- **Cite code by declaration, never line numbers:** Write `chat/chat.go:Template.Render`, never `file.go:NNN`. Dated records
  (audits, reviews, measurement write-ups) instead pin `<!-- citations-at: <commit> -->` so `path:line` citations verify at the
  commit measured; `path:line` in an unpinned live doc fails the lint.
- **Missing module cache (`CANNOT SEARCH — no module cache`):** After an `aikit` bump or in a fresh worktree, run
  `go run ./cmd/repotool citation-lint --pinned-modules | xargs go mod download` (never pass `--update`).

<!-- citation-lint: allow-path file.go the placeholder in this repo's own descriptions of the citation forms (file.go:NNN, file.go:NN), not a citation -->
<!-- citation-lint: allow-path path.go the placeholder in the symbol-citation examples (path.go:Name, path.go:Type.Method), not a citation -->

## Task docs: the ledger, and closing as you go

Task docs, queues and plans live in the maintainer's private notes checkout (sibling `../goinfer-notes`: `tasks/`, `queues/`,
`plans/`); repo tools read them there, fall back to `docs/` when absent, and skip private rows in CI.
- Every live task doc carries one ledger under its status block (`<!-- ledger -->` followed by `| id | state | next | evidence |`
  with states `open`, `active`, `blocked`, `decision`, `done`, `killed` or `moved`; prose below is history).
- **Update the ledger row when work lands** (commit in `../goinfer-notes`, naming the doc-owned item ID such as `KV4` — not a
  bare `S4` — in the goinfer commit subject; add a row if none owns the work, and leave a back-link when moving an item).
- **Closing the last row archives the doc:** inspect `go run ./cmd/repotool task-docs archive <doc> --status <file>`, then add
  `--apply --stage` (moves inside the notes repo with no stub). Use `repotool task-docs rank` and `check` to list recent and
  closable docs.

## Measurement discipline

Measurements are the product; full evidence for each rule is in `.agents/skills/timed-run/SKILL.md` § "Measurement discipline".
- **Difference matched observations; never pool them** when variants can be interleaved on the same inputs.
- **Bit-identical speed changes ship even below a registered bar** when all four hold: outputs are bit-identical; scratch and
  allocated memory do not grow; at least 9 of 10 timed pairs are faster; and the new code replaces the old path rather than
  adding a second path (a test-only toggle does not count against it). Any output-altering change still answers to its
  registered bar.
- **Lossless opt-in features merge at median ≥ 1.05× with ≥ 9 of 10 timed pairs faster** (bit-identical or within a registered
  fidelity gate), with PR notes stating device/host byte deltas and max-fitting context impact. **Changing a default** additionally
  weighs memory cost and requires the maintainer's call. An investment bar is not a merge bar.
- **Include the do-nothing arm and pre-register decision rules** (including an explicit *ambiguous → parked* band) whenever
  stakes call for full discipline ("Rigor matched to stakes"). **Commit negative results** with equal care; move a bar only with
  a mechanism.
- **Read prior art for its actual scope**, which may be narrower than its headline.
- **Run the full ladder when curve shape is unknown** (marginal stopping rules assume one) and pre-register two metrics that
  can disagree. **Key memory budgets on quantities you compute, never OS "free/remaining" reports** (guards that invert under
  pressure are worse than none). **Quote a slice as a slice,** never as the whole model.
- **Retractions must reach every page quoting the figure:** `grep` the number with its unit immediately and update every match.

## Releases

`RELEASING.md` is the authority: seven workspace modules (five tagged in a two-step release; `apps/sdktest` and `apps/site` are
never tagged), ending with a mandatory GitHub Release on the root tag only. Never hardcode current version numbers in docs;
read them with the command `RELEASING.md` gives.
