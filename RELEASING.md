# Releasing goinfer (root + backend/webgpu + backend/cuda + backend/metal + demo/agent)

goinfer has **seven Go modules** in its workspace — five that are tagged and released together (`github.com/townsendmerino/goinfer` at `.`,
`github.com/townsendmerino/goinfer/backend/webgpu` at `backend/webgpu/`, `github.com/townsendmerino/goinfer/backend/cuda` at `backend/cuda/`,
`github.com/townsendmerino/goinfer/backend/metal` at `backend/metal/`, and the ancillary `github.com/townsendmerino/goinfer/demo/agent` at
`demo/agent/`), plus two that are never tagged (`github.com/townsendmerino/goinfer/sdktest` at `apps/sdktest/`, tests only, and
`github.com/townsendmerino/goinfer/site` at `apps/site/`, the website generator; an eighth `go.mod` in `.github/actions/staticcheck/`
only pins the CI linter build). This file is the tag ordering
that produces a consistent, go-gettable set, plus the module-graph fixes that must land with it.
It exists because four release blockers in the 2026-08-05 audit (§1a/§1b: B-01…B-07) were "the
tagged submodules don't build for anyone" — the gitignored `go.work` masks it locally, so it
survives to a tag unless caught here.

> **M-19 broke the requirement cycle — this is now a TWO-step tag, not three.** The audit-era
> flow tagged the root *twice* because the graph was a cycle (root → gpu/cuda/metal → root). M-19
> moved the backend imports out of the root (`cmd/serve`/`demo` build tags became no-op guards),
> so the **root no longer requires `backend/webgpu`/`backend/cuda`/`backend/metal`** — the graph is one-way: submodules
> require the root, the root requires none of them. Tag the root **once**, then the submodules;
> there is no second root tag. Confirm before starting: `grep -E "goinfer/(backend/(cuda|webgpu|metal)|cuda|gpu|metal)" go.mod`
> in the root prints nothing. (git history holds the obsolete three-step flow.)

## Invariants (why the steps are shaped this way)

- **Submodule go.mods carry NO `replace` (2026-08-15).** The dev-convenience
  `replace github.com/townsendmerino/goinfer => ../` was **removed** from `backend/webgpu`/`backend/cuda`/`backend/metal`/
  `demo-agent` go.mods, because a committed replace makes **`go install …/backend/metal/cmd/serve@vX`
  fail** — `go install pkg@version` treats the target as main and rejects replace directives (C3
  finding, `docs/measurements/c3-metal-consumer-window.md`). The replace was only ever "ignored by
  consumers" on the *require* path; the *binary* path could not `go install`. Every submodule still
  must `require` a **real, published** root tag (`v0.0.0-00010101…` placeholder = B-01, a pseudo-
  version = B-05 — both publish a broken dependency permanently). **Do NOT re-add the replace.**
- **`go.work` is gitignored, per-machine, and now MANDATORY for cross-module dev.** With the replaces
  gone, a submodule build outside a workspace resolves the root from the proxy; local cross-module
  work needs a `go.work` covering **all seven workspace modules** (`.`, `./backend/webgpu`, `./backend/cuda`, `./backend/metal`,
  `./demo/agent`, `./apps/sdktest`, `./apps/site`). It stays dev-only — nothing in the shipped tag may depend on it, which the
  `standalone-build` workflow proves. That workflow runs on TAG pushes, not on every push, and
  the reason is structural rather than a preference: a submodule built with `GOWORK=off`
  resolves the goinfer root from the proxy at its LAST PUBLISHED TAG, so between releases it
  legitimately fails on perfectly good code that uses a root symbol added since. At tag time the
  root tag is published, which is when the answer means anything. Until 2026-09-02 the sentence
  here claimed a CI step that did not exist, and Step 2 below was the only thing checking it.
- **Version alignment (B-07):** all five tagged modules must agree on `aikit`. **Read the versions, do not read them
  here.** No module requires `aikit/gpu`: the device package is goinfer's own since Track AX
  (`backend/cuda/internal/gpudev`, `backend/metal/internal/gpudev`), and `internal/guard/movedpaths` fails on a require of it.
  The `aikit` they agree on must be a **tag**: `main` may require an aikit pseudo-version between weekly aikit
  tags, a release may not (owner decision SD3). `gate release`'s pins row is OWED on a pseudo-version; tag aikit
  and bump to the tag first.

  ```sh
  for m in . backend/webgpu backend/cuda backend/metal demo/agent; do printf '%-16s ' "$m"; grep -h aikit $m/go.mod | tr '\n' ' '; echo; done
  ```

  This used to name the versions, and it has gone stale **twice** — first telling you to align on
  `aikit/gpu v0.25.2` when that had become a downgrade, then naming `v1.16.0`/`v0.27.0` after the
  v1.17.0 bump. A release checklist that restates a value maintained somewhere else is a second copy
  that drifts, which is the defect this repo keeps finding; the command above has no such failure
  mode. Act only if a module actually disagrees, **never downgrade**, and tidy the root last.

  One thing the command will not tell you, so it is stated rather than restated: `metal` needs an
  explicit `aikit` require, because it imports `aikit/linalg` and `aikit/mmap`. (That was B-02; it is
  present now, and the command above is what confirms it still is.)

## Pre-flight (before touching versions)

**`go run ./cmd/gate release vX.Y.Z` runs the reads below as rows** (pending gates, the module pins, the cold-user record, both GPU-gate records, the hardware matrix and its never-executed diff, unmerged fix branches, the CHANGELOG check, gofmt, the citation lint, CI at HEAD, the §C1 parity sweep's record, the deferred tests' record from each box): each is `done`, `OWED` or `UNKNOWN`, with the record that proves it or is missing, and the exit code is 0 only when all twelve are done. It refuses off `main`, on a dirty tree, or for a tag that exists. The list below is what each row reads and why; the command is the check, so read the rows, not this list, to learn what is owed. (Reads 1 and 2, the API blockers and the audit's "before the tag" set, are historical and are not rows.)

**A red gate record the owner has read and accepted: `docs/releases/vX.Y.Z-accepted.json`.** The GPU-gate, `quick -full` and parity rows are OWED while their newest
record at HEAD's code is not a PASS. If Francis has read that record's failures and accepted them, the file says so, and the row prints `accepted` with the entries
instead of `OWED`; it does not count against the tag, it is never `done`, and the report counts it apart ("n of m done, k accepted"). Schema 1:

```json
{"schema": 1, "release": "vX.Y.Z", "accepted": [
  {"record": "cuda-20261105T022250Z-ccdfb3ad.json", "item": "cuda-heavy-kernels: TestAttnBatchedBandwidth",
   "class": "test-bug", "evidence": "docs/measurements/.../README.md", "accepted_by": "Francis", "accepted_on": "2026-11-05"}]}
```

One entry per accepted failure. `record` is the record's file name; the row builds it from the failing record it judged (backend or system, time, commit), so an entry for a
different record, or for a rerun, does not match. `class` is one of `test-bug`, `gate-definition`, `fixture`, `toolchain-artifact`, `environment`, `stale-golden`: a product
defect is not a class, it is fixed or the tag waits. `accepted_by` must read `Francis` and `accepted_on` be a date; an entry that is not complete leaves the row OWED and says why.
**A record is accepted only when its entries name as many distinct items as it has reds**: a GPU record's failed groups plus its vacuous and empty cells, a `quick -full` record's failed
tests, a parity record's blockers (a record that is not a PASS with none of those, a dirty tree or a narrowed run, has one). Fewer entries leave the row OWED and name how many are unlisted, so a new red
is never hidden behind an accepted one. Records hold counts, not the names of what failed, so the gate compares counts and cannot match the items to the failures: the entries are what the reader of
the report is shown. Only Francis adds an entry, as with `swap_guard_approved_by`; the commit that adds one cites where he gave the word. Code: `cmd/gate/grade_release_accepted.go`.

1. All §1 API blockers are in (B-08…B-14 — see `docs/completed/audit-2026-08-05.md`; B-09/B-10/B-11/B-13
   landed 2555edc; B-08/B-12 must be done first — they are breaking-to-fix-after-tag).
2. `docs/completed/audit-2026-08-05.md` §9 "before the tag" set (C-18/C-19 in; confirm nothing regressed).
3. **§C1 parity re-validation** (below, real T3 on the box) is scheduled — it is the one ⛔ gate.
4. Working tree clean; on `main`; `gh auth switch --user townsendmerino`.
5. **A cold-user run on the previous tag**, per `docs/measurements/cold-user-protocol.md` — a fresh window, an
   empty directory outside the repo, the published assets only. It is a 15-minute run and it is the
   only gate that reads the product from outside: v0.16.0 shipped a README naming a binary that was
   not in the release and a Mac asset that could not use the GPU, and every internal gate was green.
   The report goes in `docs/measurements/cold-user-<date>.md`, verbatim.
6. **No required gate pending since before the previous release** (audit-2026-09-10 G-03):
   `GOINFER_RELEASE_TAG=vX.Y.Z go test ./cmd/gate/ -count=1 -v -run '^TestParity_noPendingGateOutlivesARelease$'`.
   A gate in `awaitingFirstConfirmation` may ride through one release unconfirmed, never two: a
   failure in a pending gate reads as an item, not a blocker. The previous release is the newest
   dated CHANGELOG header that is not vX.Y.Z, so it gives the same answer before or after the
   release's section is written. A red names each gate. Run it and promote it
   (`go run ./cmd/gate ledger promote --gate <gate> --value PASS --by <you>`), or move it to
   `neverConfirmed` in `cmd/gate/parity.go` with the reason it will never be confirmed. Between
   releases nothing is enforced, and `release-assets.yml` runs the same check as a backstop.
7. **Read the never-executed list** (hardware-coverage H6): the "Verified on" section at the end of `docs/hardware-matrix.md`, generated from `docs/hardware-coverage.json`, names every
   hardware-selected path with no record of ever running. Read it before tagging, and make sure nothing in the release notes, the README or the site claims support for hardware on that list.
   If this release changed a hardware-selected path, add its record (or its absence) to the census first; the matrix test goes red until the generated section is regenerated
   (`go test ./decoder -run HardwareMatrix -update`).
   **If this release changes which backends the startup self-test covers, or which adapters it skips,** edit its three statements by hand (the matrix test does not see them): the self-test paragraph in `docs/server.md`,
   "What it has been run on" in `README.md`, and the same section in `apps/site/internal/site/templates/download.html`. The site's output check requires that section to exist, not what it says about coverage.
8. **The GPU gate, on BOTH boxes** (§C1-M on the Mac, §C1-C on the Linux box): `go run ./cmd/gate gpu`, the same command, a different backend. Neither is run by CI. v0.21.0 and v0.22.0 had the Metal run and no
   recorded CUDA one. Queue the CUDA run at night (about 2 h 20 min) as soon as the release commit is chosen; a run at an earlier commit counts only if nothing under `backend/metal/`, `backend/cuda/`, `backend/webgpu/` or `decoder/` changed since.
   Every run writes a record, `docs/measurements/gpu-gate/<backend>-<time>-<commit>.json`: **commit it** (the Mac's from the Mac, as a model transfer is). `go run ./cmd/gate gpu-records` then says, per backend, `done` or `OWED` against HEAD, by that rule: the newest record made at the same code decides, and only a PASS on a clean tree with the heavy tier run (no `GOINFER_GATE_SKIP_HEAVY`) counts. Exit 0 only when both backends are done.
   **The tests the day loop defers, on BOTH boxes:** `go run ./cmd/gate quick -full -base <the previous tag>`. By day `gate quick` leaves out each
   package's real-checkpoint tests and, for a change that does not touch `backend/metal/`, `backend/webgpu/` or `backend/cuda/`, that module's long kernel tests; it prints each as
   `DEFERRED`. `-full` runs them all against everything since the last tag. About 10 minutes on the Mac; night-queue it with the GPU gate. Each run writes a
   record, `docs/measurements/quick-full/<os>-<arch>-<time>-<commit>.json`: **commit it**. `gate release` has a row for it: per box (darwin, linux),
   the newest record made at the same code decides, and only a `-full` PASS on a clean tree counts. A change under `docs/`, `apps/site/`, `.github/` or `changelog.d/`,
   or to a top-level `.md` file, does not void a run; any other change does.
9. **The CHANGELOG names what changed**: `go run ./cmd/gate changelog -section vX.Y.Z` (or without `-section` before the release's section is written; it then reads the entries in `changelog.d/`). It compares the tree with the newest v* tag and lists each
   new HTTP route (read from `serve`'s registrations with `go/ast`), new or removed `serve` flag (`docs/flags.meta.json`), new model family (`docs/capability-matrix.json`) and a moved aikit pin that the
   section does not name; exit 1 means something is owed. A whole-string match (a route's `{id}` placeholders read as `{}`, a new route's sub-routes ride with it); anything that is not release-note material
   goes in `docs/changelog-waivers.txt` as `<kind> <name> <reason>` (a route's name is its method and path), the reason mandatory. aikit has the same rule for exported API
   (`tools/releasegate`, "changelog-api"). `-base` and `-head` run it against a past release.
10. **The CPU suites under Intel SDE, when this release moved a kernel or the decoder, or bumped aikit** (hardware-followups item 2):
   queue `docs/measurements/sde-2026-10-04/run-sde-goldens.sh` on nobara (the night queue's `sde-goldens`) and read its `summary.txt` before tagging.
   It runs aikit's `linalg` suite and goinfer's tiny-fixture goldens under `-hsw` (the control), `-icx` and `-spr`; a difference under the
   VNNI targets is arithmetic, not emulation noise. Not a CI job: SDE is a click-through-license download. The same item applies at every aikit bump.

## The two-step tag (post-M-19)

The root no longer requires the submodules, so tag the root **once**, push it, then bump and tag
the submodules against that published root. The example uses `v0.10.1`.

**Step 1 — tag the root, push FIRST.** The submodules `go get` the root from the proxy, so it must
be published before Step 2 runs.
```
# align aikit ONLY if a module actually disagrees (B-07 above) — as of v0.10.3 they all agree.
go mod tidy
git commit -am "release: v0.10.1 (<one-line summary>)"
git tag v0.10.1
git push origin main v0.10.1        # published BEFORE any submodule go-gets it
```

> **If `git commit -am` says "nothing to commit", that is expected — tag HEAD instead.** This step
> assumes the CHANGELOG's `[vX]` section is written *here*: `go run ./cmd/repotool changelog release vX --date YYYY-MM-DD`
> collects the entries in `changelog.d/` (one file per change since the last release) into it, under `[Unreleased]`, and
> removes them; the Highlights are then rewritten by the tagger as before. When that move already landed
> in an earlier commit (it usually has, if the release was staged over more than one sitting) and
> `go mod tidy` is a no-op, there is nothing left for a release commit. Do **not** force an empty
> one: `git tag vX` on the current HEAD and push. Observed on the v0.10.3 run.

> **Do not use `git commit -am` with unrelated work in the tree.** Both this step and Step 2 stage
> every tracked modification. Stash anything not part of the release first (`git stash push -u --
> <paths>`) — Step 2 in particular runs `-am` four times across four modules.

**Step 2 — point each submodule at the tagged root, prove the standalone build, tag.**
Do `backend/webgpu/`, `backend/cuda/`, `backend/metal/` first, then `demo/agent/` LAST (it also requires `goinfer/backend/webgpu`, so
`backend/webgpu/vX` must be tagged and pushed before demo/agent can `go get` it).
```
cd <mod>
# The go.mods are replace-free (2026-08-15) — nothing to remove/restore. Just point at the tag:
GOWORK=off go get github.com/townsendmerino/goinfer@v0.10.1        # B-01/B-05: real version, not placeholder/pseudo
GOWORK=off go get github.com/townsendmerino/goinfer/backend/webgpu@v0.10.1    # demo/agent ONLY (it requires goinfer/backend/webgpu too)
GOWORK=off go mod tidy                                             # B-02/B-03/B-04: complete go.sum for the SELECTED versions
GOWORK=off go build -tags <cuda|gpu|metal> ./...                  # PROVE it builds with no workspace
# NO replace to restore — do not re-add it (it breaks `go install …@vX`; see the Invariants).
```
`metal` on a Linux box prints `matched no packages` (its files are darwin-gated) — that is
EXPECTED; the `go mod tidy` go.sum bump is the deliverable, and macOS/CI runs the real build gate.
Then commit the go.mod/go.sum bumps and tag. **`git tag` takes ONE name per call** (unlike
`git push`, which takes many):
```
git commit -am "release: backend/{webgpu,cuda,metal} require goinfer v0.10.1"
git tag backend/cuda/v0.10.1 ; git tag backend/webgpu/v0.10.1 ; git tag backend/metal/v0.10.1
# a SEPARATE commit for demo/agent (requires goinfer + goinfer/backend/webgpu):
git commit -am "release: demo/agent requires goinfer + goinfer/backend/webgpu v0.10.1"
git tag demo/agent/v0.10.1
git push origin main backend/cuda/v0.10.1 backend/webgpu/v0.10.1 backend/metal/v0.10.1 demo/agent/v0.10.1
```

## The site (goinfer.dev) deploys itself after a root tag

When `release assets` finishes for a `v*` tag, the `site` workflow builds the site from **that tag's commit** and deploys it to
Cloudflare Workers (`.github/workflows/site.yml`; `apps/site/README.md`, "Policy"). Nothing to do by hand, but two
things are worth checking after a release: that the `site` run is green (a failing gate leaves the last good site up), and that
`https://goinfer.dev/download/` shows the new tag. A push to `main` never deploys; it only validates. A manual run of the workflow
(Actions → site → Run workflow) deploys the ref it is run on, for a fix between releases. The Download page needs the release's
assets to be attached first, which is why the deploy waits for `release assets`.

## GitHub Release (non-optional final step)

Every version also gets a **GitHub Release on the ROOT tag only** (13/13 prior versions; never
per-submodule).

**M-43 (docs/audit-2026-09-10.md): `release-assets.yml` now creates this automatically if it
does not exist yet** — Step 1's root tag push above is what TRIGGERS that workflow, so following
these steps in the order written means the tag exists (and the workflow has already started, or
finished) before a human gets here; `publish`'s own "ensure the GitHub Release exists" step runs
`gh release view "$TAG" || gh release create "$TAG" --latest` right before it uploads assets, so
the release is never missing one when `gh release upload` needs it, regardless of exactly when
a human runs the command below. That auto-created release is **non-draft, `--latest`, titled and
noted from `--generate-notes`** (GitHub's own commit-log summary) — good enough to exist, not
necessarily the release you want to point users at. Give it a real title and notes from the
CHANGELOG once the workflow has attached assets. **Check which case you're in first** —
`gh release create` on a tag that already has a release ERRORS (`release already exists`), it does
not update one:
```
# If the workflow's auto-create step already ran (the common case — check `gh release view v0.10.1`
# first), EDIT it instead of trying to create it again:
gh release edit v0.10.1 \
  --title "goinfer v0.10.1 — <one-line descriptor>" \
  --notes-file <notes-from-changelog> \
  --latest

# Only if `gh release view` says no such release exists yet (the workflow hasn't run/finished, or
# this is being done by hand ahead of it):
gh release create v0.10.1 \
  --title "goinfer v0.10.1 — <one-line descriptor>" \
  --notes-file <notes-from-changelog> \
  --latest
```
**Then check what the Release carries** — this is the moment it becomes something users see:
```
scripts/check_release_assets.sh v0.10.1
```
It fails if the Release has zero assets, or fewer than the nearest earlier release that has any.
v0.18.0 is why: its asset run failed, `publish` never ran, and the Release was created here anyway
with 0 assets against v0.17.x's 27 — a normal-looking releases page with nothing to download. The
same script runs as `release-assets.yml`'s last job (`if: always()`, so it runs even when the build
failed). A red result means: fix the cause, re-run the workflow (`workflow_dispatch` with the tag),
and check again. A deliberate drop (the 1.5B tier opted out) passes with `ALLOW_FEWER_ASSETS=1`;
zero never does.

**And read the build stamp off a published asset** — v0.17.0 to v0.20.0 shipped binaries that printed `-dirty`, and only this
reads the thing the user sees (R18, `docs/completed/task-first-hour.md`; the workflow runs the same check before upload):
```
gh release download v0.10.1 --repo townsendmerino/goinfer -p 'goinfer-serve-linux-amd64' -D /tmp/asset-check
scripts/check_asset_vcs.sh /tmp/asset-check/goinfer-serve-linux-amd64
```
It fails on `vcs.modified=true` and on a binary with no stamp at all. The defect was measured on the `goinfer-serve` darwin-arm64 and linux-amd64 assets; the workflow check covers every chat, serve and embedded asset.

Notes come from the CHANGELOG section for that version (Added/Changed/Fixed); keep any BREAKING
marker honest even on a patch bump. `go get` resolves from the git tag via the proxy and needs no
Release object — this step is for the rendered notes + the watcher notification.

**The GitHub Release body is CANONICAL for release notes.** `docs/internal/RELEASE-*.md` is a
**working draft**: it is gitignored, so it exists on one machine and in no clone, and it **stops
being authoritative the moment the Release is published**. Edit the Release, not the draft, once it
is out — otherwise the only copy anyone can read and the only copy anyone is updating are different
documents, and the divergence is invisible to everyone but the person holding the draft.

## The container image

The root tag also starts `.github/workflows/release-containers.yml`. It builds the `Dockerfile` for linux/amd64 and linux/arm64,
runs each image, and publishes `ghcr.io/townsendmerino/goinfer:vX.Y.Z`; `latest` moves only when the tag is the newest release.
- **The first time only:** GitHub creates a container package private. Set it public in the package's settings, then check
  `docker pull` while logged out.
- **After a failed run:** start the workflow by hand with the tag and `publish` ticked. Without `publish` it builds and tests only,
  and with no tag it does that for the ref it is started on.

## Homebrew and winget (after the assets are attached)

`repotool packaging` renders the package files from the tag and the release's own `checksums.txt`. It downloads nothing and
publishes nothing, and it refuses a list that lacks a binary a package needs:
```
gh release download v0.10.1 --repo townsendmerino/goinfer -p checksums.txt -D /tmp/pkg
go run ./cmd/repotool packaging --tag v0.10.1 --checksums /tmp/pkg/checksums.txt --out /tmp/pkg
```
The list carries no version, so take it from the tag you name. Then, by hand:
- **Homebrew:** copy `homebrew/Formula/goinfer.rb` to `Formula/` in `townsendmerino/homebrew-tap` and run
  `brew install townsendmerino/tap/goinfer && brew test goinfer` before pushing it. It installs `goinfer-serve` and
  `goinfer-chat`, with Metal on macOS and CUDA on Linux.
- **winget:** copy `winget/manifests/` into a fork of `microsoft/winget-pkgs`, run `winget validate` on the version's directory
  on a Windows machine, and open the pull request. It installs `goinfer-serve` only: a portable package is one executable.

## Release assets embed somebody else's weights — check the pins (M-33)

`.github/workflows/release-assets.yml` attaches 12 `goinfer-chat-{0.5b,1.5b}-*` binaries with a
Qwen2.5-Coder-Instruct GGUF **compiled in**. Those assets are a redistribution of Apache-2.0
weights, which is why the workflow also attaches `QWEN2.5-CODER-LICENSE.txt` (§4(a)) and `NOTICE.txt`
(§4(c)), and why `NOTICE` carries an "Embedded model" section. Until 2026-09-02 `NOTICE` said the
project "does not embed or distribute any model weights itself" while exactly that shipped, no
license travelled with the asset, and the GGUF was fetched from `resolve/main` with **no digest** —
so a re-upload upstream, or a `workflow_dispatch` re-run under the same tag, silently changed the
model inside an already-published release.

Nothing to do per-release while the pins hold: the workflow verifies each weight file's sha256 and
the license's, and **fails the build on a mismatch**. What that failure means is that upstream
MOVED — go read the model repo's history and update the matrix deliberately. It is not a flake, and
deleting the check is not the fix. If the tier list or the model ever changes, `NOTICE` and
`THIRD_PARTY_LICENSES.md` ("Embedded model weights", hand-maintained — `go-licenses` will not
regenerate it) both have to move with it.

## Queue-gated follow-ups — consult QUEUE.md at each tag (B5)

A tag is the natural checkpoint to review what is outstanding, and the release process is read at
exactly the moment those triggers fire. **After pushing the tags, open the four queues — a private queue first, then
performance/correctness/engineering (`docs/QUEUE.md` indexes them) — and action any
item whose trigger is a release or an aikit bump.** The queue is the list; this line is what makes a
tagger look at it — a file nothing reads is inert the first week nobody opens it.

First concrete customer:

- **C3 · Metal consumer window.** If THIS release carries an **aikit bump** (`aikit` and/or `aikit/gpu`
  increased vs the previous tag — the B-07 version-alignment step above is where you'd have seen it),
  then **C3 runs on `macbook-arm64` against this tag**. *(The condition is the bump, deliberately —
  no version floor. A number standing in for the real condition is a literal that drifts; QUEUE.md's
  copy carried "≥ v0.13.0" and was corrected 2026-08-12 for that reason.)*: an out-of-tree consumer evaluation of the
  cgo-free Metal backend (build with no Xcode, decode tok/s vs the 73.6 claim, bit-identity, and
  whether the tautological-gate shape is live on Metal). See `docs/QUEUE.md` → "C3 · Metal consumer
  window" for the full scope, trigger, and bound. **This line is the durable carrier** — read by
  whoever cuts the tag, dependent on no session or cron surviving.

## The standalone-build gate (make B-01…B-04 catchable next time)

Add to CI, one job per submodule — **no workspace**, so `replace` and the borrowed root
`go.sum` cannot mask a missing require/hash:
```
cd <mod> && GOWORK=off go build -tags <tag> ./... && GOWORK=off go vet -tags <tag> ./...
```
`backend/cuda` runs on the Linux/NVIDIA runner; `backend/metal` on macOS; `backend/webgpu` anywhere with the `gpu` tag.
Also add `./backend/cuda` and `./demo/agent` to the dev `go.work` (B-05) so local backend work resolves
from the tree, and document that a workspace is mandatory for cross-module development.

## §C1 — parity re-validation (the ⛔ numeric gate)

**The sweep leaves a record, and row 11 of `gate release` reads it.** `go run ./cmd/gate parity -logdir <durable dir>`
(on nobara, at night; it takes hours) writes `docs/measurements/parity-sweep/parity-<time>-<commit>.json`: the commit, the
verdict, the cells and what ran. Commit it. The row is `done` only when the newest record made at the same code is a
complete sweep: no blocker, a clean tree, the real-checkpoint tier run (`REALCKPT=1`), not narrowed by `GATE_RUN`. "The
same code" is every file the parity manifest hashes plus `decoder/`, `backend/cuda/`, `backend/metal/` and `backend/webgpu/`
(`cmd/gate/parity_record.go:parityQualifyingPaths`); a change to any of them after the sweep makes the row `OWED`
again and names what changed. A sweep made before the record existed (v0.21.0's, in
`docs/measurements/release-v0.21.0/parity-sweep-2026-10-06.md`) does not count for a later tag.

The pre-tag campaigns (spec tree-attention in `forwardn.go`, the Cohere `lmHeadN` logit-scale
path, gemma4_text merges) and the audit fixes touched hashed-core files. Before the tag:
- `go test ./decoder -run ParityManifest` must be green. Non-numeric refreshes use
  `scripts/refresh_parity_hashes.sh` (goldens-gated, `validated_at` preserved) — those prove
  only the paths the *committed* fixtures exercise.

  **Quote the script's COUNTS, not the fact that it passed, and record the machine.** A refresh's
  green is exactly as wide as the fixtures that machine has, and skips are silent — they are
  missing assets, not failures, and the run still reads PASS. Measured on the MacBook 2026-08-31:
  **28 ran / 20 skipped / 0 failed**, and among the skips were **all eleven GGUF quant gates**
  (`no GGUF at ../testdata/tinyllama-gguf/…`) plus two of the three int8×int8 goldens. int4 and one
  int8×int8 golden did run. The same script on the box proves a different set. See
  `docs/parity-coverage-policy.md` §"Scoped: a goldens green names the quantizations that actually
  RAN". **It runs on EITHER machine** (it ran on
  `linux-62gb` repeatedly on 2026-08-12), not the mac — earlier text here calling it "the Mac
  tool" was wrong. **Its proof trailer records the goldens count but NOT the execution arch**
  (now `arch=` — see the script), so a *past* refresh with only `goldens=N` cannot tell you whether
  its f32 goldens ran on arm64 or amd64.
- **Arch exception for a float expression-rewrite.** When a bump carries an expression-rewrite to a
  **float** path (e.g. a reworked matmul inner loop), the argmax+cosine goldens can pass on one arch
  and breach on the other — arm64 fuses FMA where amd64's baseline does not (`parity-coverage-policy.md`,
  "arch-scoped"). So the f32 goldens must be run **on arm64 explicitly**, and the run must **say so**;
  an amd64-only refresh does not discharge it. And a green proves the **argmax margin survives the
  reordered summation** on the FMA-fusing arch — **not** cross-arch byte-identity, which f32 goldens
  (argmax+cosine) never show. (Concretely: `2e8dfb6`'s 19 f32 rows carry no arch, and the aikit v1.17.0
  f32 blocked-matmul rework is exactly such a rewrite — so this is a **new gate created 2026-08-12**,
  open, not a pre-existing one that was skipped. See `docs/QUEUE.md` mac batch.)
- **On the box:** run the real T3 suite (`go run ./cmd/gate parity` / the `-tags cuda` real
  parity) on real checkpoints, then `-update` the manifest (bump `validated_at` + metrics) at
  the freeze commit. That is the true validation; the Mac refresh is not a substitute.

    **Run the sweep with `-logdir <a durable directory>`** (`go run ./cmd/gate parity -logdir "$LOG"`). The raw `go test -json`
    streams otherwise go to `$TMPDIR` as `gate_parity_<cell>.json`, and the next run overwrites them: the v0.21.0 sweep's
    timeout panic was in one of those and was gone by the next morning. The cell timeout defaults to 180m (`TIMEOUT`;
    it was 120m, which the v0.21.0 sweep's real-checkpoint cell outran when its checkpoints loaded from the `/srv/models`
    archive), and a cell that hits it now says so in the verdict (`TIMED OUT at -timeout …`, the tests in flight)
    instead of reading as a crash. If it still happens, re-run just the gates after the in-flight one with `GATE_RUN`
    (`docs/measurements/release-v0.21.0/run-scoped-unreached.sh` is the template).

    **§C1 HAS TWO HALVES, AND THE SECOND CAN FAIL SEPARATELY.** The wording above assumed an
    emitter that stamps *truthfully*, so that "run the sweep" and "`-update` the manifest" read as
    one step described twice. **B15 disproves that assumption.** They are separate obligations:

    | half | what discharges it |
    |---|---|
    | **evidence** | the sweep runs green on real checkpoints |
    | **stamp** | the manifest records what the sweep actually proved |

    **The stamp half can be UNSATISFIABLE while the evidence half is met.** At v0.13.0 the emitter
    would have promoted `glm4_moe`, `mixtral`, `qwen2_5_vl` and `qwen2_moe` from `experimental` to
    **`validated`** while leaving `method: tiny-golden`, and rewritten `mellum`'s
    `real-model-oracle` to `real-oracle` — not a T3 method at all. `TestParityManifest_methodTier`
    catches it, which is why it did not ship.

    **When the stamp cannot be made truthfully, TAG WITHOUT IT and record the exception** — here,
    in the tag's own record, and in the queue entry for the emitter defect.
    **Committing a known-false promotion to satisfy a checklist is worse than an openly unmet
    item**: the checklist is a proxy for the claim, and satisfying the proxy by falsifying the claim
    inverts the point of having it. An unmet item is visible and fixable; a false `validated` row is
    neither.

    The decision is the release owner's — waiting for the emitter fix is equally legitimate. What
    is **not** legitimate is proceeding quietly: either way it gets **written down as a decision**
    rather than skipped as a step.

    **§C1 HAS A THIRD OBLIGATION: PROMOTE WHAT THE SWEEP CONFIRMED.** A gate with no entry in
    `testdata/gate_ledger.json` is FIRST-RUN, so its failure is reported as an ITEM and **cannot
    block the next tag**. The sweep never writes that record itself — auto-promotion would turn
    "never checked" into "expected" in one silent step — and `gate ledger reconcile` only
    *prints* the first-run list. So after a green sweep, promote each gate the sweep confirmed:

    ```
    go run ./cmd/gate ledger promote --gate <G> --value PASS --by <you> \
        --commit <sweep SHA> --note "<the sweep log this came from>"
    ```

    Skipping this is not inert: the ledger was seeded once on 2026-08-14 and left alone, and five
    required gates — including `TestInt4_forwardParity`, the broadest quant check in the checkset —
    were still non-blocking two and a half weeks later **while a PASS for each sat in the v0.15.0
    sweep log** (audit-2026-09-02 G-04). `TestParity_everyRequiredGateIsConfirmed` now fails CI on
    a required gate that is neither in the ledger nor in `neverConfirmed` with a written reason.

## §C1-M — the Metal device gate (manual, and what "green" means)

**CI cannot run it, and that is a property of the runner, not a choice.** `macos-latest`'s
paravirtual Metal/objc layer SIGSEGVs inside purego's `objc_msgSend` the moment a test touches the
device (measured: a near-null crash in `objc.ID.Send`), and the abort takes the whole test binary
down — so the package's device tests cannot even attempt-and-skip. `.github/workflows/ci.yml`'s
`gpu-darwin` job's Metal part therefore runs **build + vet + one device-free test**
(`TestParity_NaNCosineFailsTheGate`) and nothing else. Everything device-bound rests on a human
running it on a real Metal box. Writing that down is the point of this section: at 1.0 the run is a
ritual with a stated meaning, not a habit someone remembers.

**The exact command**, on a Mac with the checkpoints in `$HOME/models`:

```
go run ./cmd/gate gpu                       # auto-detects darwin ⇒ metal
GOINFER_GATE_BACKEND=metal go run ./cmd/gate gpu   # explicit
GOINFER_GATE_MODELS=/path/to/models go run ./cmd/gate gpu
```

**What green means — all four, or it is not green:**

1. **All 9 declared check groups report a verdict** (N-53, docs/audit-2026-09-10.md: `parity` and
   `webgpu` joined since this said 7). Metal declares
   `cleangpu seam suite parity cgofree lifecycle prefill webgpu repo`. The script reconciles
   declared against emitted, because a block that died mid-run used to vanish and still report
   PASS (audit G-01). A group that emits nothing is itself a FAIL.
2. **Zero FAIL**, and the verdict line names the commit. A dirty tree is reported as a
   PROVENANCE failure even when every check passed — the verdict names a commit, and an
   uncommitted edit means it does not describe what that commit contains.
3. **A SKIP IS NOT A PASS.** Go prints `ok` for a package whose tests all skipped, so the script
   counts real runs and lists every skip under "this gate does NOT cover". Read that list; it is
   the honest scope of the run. `RAN == 0` prints `NO GATE` and exits non-zero.
4. **The log is archived, not `mktemp`'d.** C1a's lesson: a verdict nobody can re-check is not
   evidence. Paste or commit the output with the tag record.

**What the Metal run vouches for has WIDENED, so re-read it rather than assuming the old scope:**
gpt-oss Metal residency (G10) and the Mellum2 real-weight resident-parity gate (G11) both landed
after the last ritual was written.

**RESOLVED 2026-08-06 (`160dc3f`) — was known-red, is not any more, and the safety condition
below is the record of how that was checked, not a live warning.** `TestMetalSnapshotGolden` was
EXPECTED to fail on the Mac until its goldens were re-baked
(`GOINFER_UPDATE_GOLDENS=1 go test -run TestMetalSnapshotGolden ./backend/metal/`) after audit G-02, fixed
on Linux where the suite cannot run: the checkpoint call now drives `ForwardEmb` with the
production-scaled embedding row and `Forward`/`ForwardArgmax` apply the arch embed scale. The
re-bake was only legitimate if **`gemma4-dense-scaled` entries moved** (it has
`EmbedScale = √hidden`) **and `mixtral-tiny` entries did NOT** (it has no embed scale) — confirmed
exactly that shape (`160dc3f`'s own commit message has the diff), and `TestMetalSnapshotGolden`
has been green on the Mac since. Re-confirmed green again 2026-09-06
(`docs/measurements/parity-sweep-metal-2026-09-06.md`'s companion `cmd/gate gpu` run).

## §C1-C — the CUDA device gate (manual, the other half of the same command)

**CI cannot run this one either, for the other reason: it has no GPU.** `ci.yml` only BUILDS and VETS under `-tags cuda`; every CUDA correctness claim rests on a human running the gate on the Linux/NVIDIA box.
It is the SAME command as §C1-M and was left unnamed here. v0.21.0 and v0.22.0 were tagged with a recorded Metal run and no recorded CUDA one, so this
section exists to stop that happening a third time.

**The exact command**, on the Linux box with the checkpoints in `$HOME/models` and an IDLE GPU (it refuses to run beside a stray goinfer process):

```
go run ./cmd/gate gpu                              # auto-detects cuda
GOINFER_GATE_BACKEND=cuda go run ./cmd/gate gpu    # explicit
```

**As a night job** (the timing lock, an idle GPU and about 2 h 20 min rule out running it by day): `docs/measurements/gate-gpu-night-2026-10-06/run-gate-gpu.sh` tests a detached worktree of `origin/main` with the
gitignored fixtures linked in and a `go.work` (the cuda module must build against THIS tree's root, not the last published tag), counts a missing PASS verdict as a failure, and writes `provenance.txt`
and the log to `~/goinfer-logs/gate-gpu-night-<date>/`. Queue it with `go run ./cmd/repotool night add gate-gpu-cuda --est 150 --by "<who>, <release>" --doc a private queue -- bash docs/measurements/gate-gpu-night-2026-10-06/run-gate-gpu.sh`.

**What it costs, measured:** everything outside the heavy real-model tier took **4 min 54 s** on 2026-10-06; the heavy tier (`GOINFER_HEAVY_TESTS=1`, set by the gate itself) is now about 2 h 15 min. Its main group runs as two
processes split by test name, each about an hour under its own 120 m timeout, then the fresh-process tests (about 11 min) and the drain
group. The whole run is about 2 h 20 min (basis: `docs/code-notes/cmd-gate.md`, "cudaHeavy: main-tier timeout"). `GOINFER_GATE_SKIP_HEAVY=1` skips the heavy tier and is for CONTROLS of the plumbing, never for a tag.

**What green means — all four, or it is not green:**

1. **All 10 declared check groups report a verdict** (`cleangpu seam suite parity heavy graphsforced cgofree ptx webgpu repo`; read the current list in `cmd/gate/gpu.go`, which this file must not restate). A group that
   emits nothing is itself a FAIL (audit G-01).
2. **Zero FAIL**, and the verdict line names the commit; a dirty tree is a PROVENANCE failure.
3. **The heavy tier ran.** A SKIP IS NOT A PASS: with `GOINFER_GATE_SKIP_HEAVY` the verdict can read PASS while the 26B expert streaming, the real-weight GEMV parity, the resident spec-serve and the bandwidth benchmarks
   did NOT run, and the gate lists that under "this gate does NOT cover". For a tag that list must not contain the heavy tier, unless an exception is written down in the tag's record.
4. **The log is archived, not `mktemp`'d**: commit it (or paste it) with the tag record, as for §C1-M.

**Both halves are owed at a tag:** run §C1-M on the Mac and this on the Linux box, at the same commit or at commits that differ by nothing in `backend/metal/`, `backend/cuda/`, `backend/webgpu/` and `decoder/`, and record both.

## Test hooks build tag (`goinfer_testhooks`)

Cross-module test-only hooks (the `*ForTest` / `Set*ForTest` seams a backend's tests use to
poke the decoder — audit B-08) live in `testhooks.go` files under
`//go:build goinfer_testhooks`, so they are **not** part of the public API. Any test file that
calls one carries the tag too (`//go:build … && goinfer_testhooks`). Consequences:

- **Every test invocation that must exercise those tests passes `-tags goinfer_testhooks`**
  (combined with `gpu`/`cuda`/`metal` as needed). CI does this; `go run ./cmd/gate census`
  defaults to it. A plain `go test ./...` without the tag still compiles — it just *skips* the
  tagged tests (they do not run, and are not a silent failure because CI runs them with the tag).
- **Shared test helpers must NOT live in a tagged file** — put them in an untagged
  `*_test.go` (e.g. `backend/metal/testshared_test.go`), or an untagged sibling test can't see them.
- Production `go build ./...` (no tag) must stay clean — the hooks are absent, proving they
  are not referenced by non-test code.

## Freeze rule

Once §C1 passes: **no edits** to `serialize.go` / `weights.go` / `gguf.go` / core (`model.go`,
`mlp.go`, `arch.go`, `kvcache.go`, `forwardn.go`) / any `forward_*.go` until the tag lands.
Each such edit resets §C1. Land the tag; resume on the next patch.
