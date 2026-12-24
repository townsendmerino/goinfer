# scripts/ — what's here and whether to run it

58 files: shell gates and CI helpers, a handful of Python fixture generators tied to one model family, the web UI's
browser gates, and benchmark input data. Most of the repository's own tooling (the citation lint, the day loop, the
timing lock, the night queue, the peer benchmarks, the CI and doc helpers) was ported to Go and now runs as
`go run ./cmd/repotool <subcommand>` ([`cmd/repotool`](../cmd/repotool/main.go)) or `go run ./cmd/gate <subcommand>`
([`cmd/gate`](../cmd/gate/main.go)), with the same subcommands and flags as the scripts they replaced (underscores
become hyphens). This page lists both, so "is this still useful, should I run it" doesn't require opening each one.
Grouped by what they're *for*, not alphabetically — alphabetical is what `ls` already gives you.

Two tags used throughout:
- **[repeatable]** — rerun this whenever its trigger condition recurs (a new family, a drifted
  fixture, a routine sweep). Safe and expected to be run again.
- **[one-off]** — built for one specific debugging/decision session. Left in the tree as a record
  of how a question was answered, and as a template for the next similar question, not as
  something to rerun as-is. Several hardcode a session-specific path or a checkpoint that isn't
  committed.

## Doc & repo hygiene

| tool | what it checks | repeatable? |
|---|---|---|
| [`repotool citation-lint`](../cmd/repotool/citation_lint.go) | every citation in the live docs (indexed in the generated `citation-index.md` beside the queue, `queues/` in the notes checkout) still resolves, cross-repo (aikit) citations against the **pinned** go.mod version. Runs as the **pre-push hook** — see root `CLAUDE.md` §"Citations and the pre-push hook" for its traps. With the private notes checkout present (a sibling `../goinfer-notes`, or `--notes PATH`) it also examines the checkout's documents and takes the queue and its index from `queues/` there; without one (CI) it says so, and when no queue file exists at all it prints `PRIVATE ROWS SKIPPED` and still checks every public doc. | yes, every push |
| [`repotool doc-id-collisions`](../cmd/repotool/doc_id_collisions.go) | a queue-item ID (`P24`, `G23`, `B8`, ...) defined twice in `queue-*.md`/`QUEUE.md` (`queues/` in the notes checkout, else `docs/`). Found real collisions 2026-09-13 (G23, B8, P24). Read-only, not a push gate. | run before filing a new item, or periodically |
| [`repotool doc-review-staleness`](../cmd/repotool/doc_review_staleness.go) | whether a task doc's (`tasks/` in the notes checkout, else `docs/tasks/`) `<!-- doc-reviewed: YYYY-MM-DD -->` footer predates a change to the doc itself, a goinfer file it cites, or (via `git log -G aikit` on the `go.mod` files) the aikit pin. Read-only. | run before a `/doc-review` sweep, to see what's actually worth reviewing |
| [`repotool task-docs`](../cmd/repotool/task_docs.go) | the task docs as a set: `rank` (most recently created or worked on any branch, plus uncommitted docs in any worktree and docs another session is already archiving), `check` (closable ledgers, archives without the ARCHIVED header, README counts, pointer stubs, dangling paths), `evidence DOC` (the commits that name each item ID), and `archive DOC --status FILE` (doc-review's §3 ritual done the same way every time; a dry run unless `--apply`; never commits). `check` is read-only. Reads the task docs from the notes checkout when it has a `tasks/` directory (`--notes PATH`, or a sibling `../goinfer-notes`) and from `docs/` otherwise; in the notes layout `archive` moves inside the notes repository and leaves no pointer stub. | when work closes a doc's last ledger row; at the start of a close-out sweep |
| [`repotool touched`](../cmd/repotool/touched.go) | the day loop: builds, vets and tests what the diff against the merge-base with `origin/main` touches, plus every source-scan test that reads a changed file (the table in [`touched_scans.go`](../cmd/repotool/touched_scans.go)); ends with a VERDICT line. See root `CLAUDE.md` § "Day loop". | yes, every change |
| [`repotool book-link-lint`](../cmd/repotool/book_link_lint.go) | every GitHub-blob and relative-image link in `docs/book/` resolves to a real tracked path. | **CI-wired** (`ci.yml`, the `lint` job) |
| [`repotool comment-census`](../cmd/repotool/comment_census.go) | `report` is the per-package comment census; `diff` is the pre-push **warning** for history markers in added comments (never refuses; `--strict` exits 1). | yes, pre-push |
| `repotool comment-diet` (in [`comment_census.go`](../cmd/repotool/comment_census.go)) | the Go comment-diet tooling (`blocks`, `census`, `pointers`); see `docs/completed/task-code-comments-2026-10.md`. | when trimming a package's comments |
| [`repotool migrate-citations`](../cmd/repotool/migrate_citations.go) | rewrites `path:line` citations in a live doc to `path:Name` (by declaration). Built for the one-time migration; `--dry-run` shows what it would change. | **[one-off]**, reusable on a doc that regressed |
| [`repotool ci-checks`](../cmd/repotool/ci_checks.go) | parses `.github/workflows/ci.yml` itself and derives the repo-hygiene command set (gofmt, build, vet, staticcheck, module-boundary guard) with correct per-job env, so a local pre-push gate can't silently drift from what CI actually runs. | consult when writing/updating local gate tooling |
| [`readme_smoke.sh`](readme_smoke.sh) | every root-`README.md` command marked `<!-- smoke -->` actually runs, from a throwaway module outside the repo (`GOWORK=off`) — simulates a cold first-time reader. Written after a real cold-user run found an undocumented-but-required build step. | **CI-wired** (`ci.yml`, the `readme-smoke` job); also before a release |
| [`check_release_assets.sh`](check_release_assets.sh) | the published GitHub Release for a tag carries assets: fails on zero, or on fewer than the nearest earlier release that has any (`ALLOW_FEWER_ASSETS=1` for a deliberate drop). Written after v0.18.0 published with 0 assets against v0.17.x's 27 while every page looked normal. | `release-assets.yml`'s `assets-guard` job + `RELEASING.md`'s GitHub Release step |
| [`check_asset_vcs.sh`](check_asset_vcs.sh) | every release binary's embedded build info says `vcs.modified=false`; `--selftest` proves the check can go red. | **CI-wired** (`release-assets.yml`, `webgpu-assets.yml`) |
| [`apidiff_check.sh`](apidiff_check.sh) | the v1.0 public-API-compatibility gate — diffs decoder/tokenizer/chat/constrain against a baseline tag, fails only on a **hard-tier** (`testdata/apidiff/hard_tier.txt`) break. | **CI-wired** (`ci.yml`, the `lint` job) / pre-release |
| [`install-git-hooks.sh`](install-git-hooks.sh) | installs the local opt-in pre-push hook ([`pre-push.sh`](pre-push.sh): gofmt, the main-branch rule in [`pre_push_range.sh`](pre_push_range.sh), the citation lint, `TestParityManifest_fresh` and the comment-census warning), calling the same entry points CI uses. | once per fresh clone |
| [`ci_docs_only.sh`](ci_docs_only.sh) | classifies a change for CI's quick path (`BASE HEAD` prints `true`/`false`; `--classify`, `--read PATH`, `--selfcheck`); also decides which pushes may go straight to `main` (root `CLAUDE.md`). | CI + pre-push |
| [`ci_skip_count.sh`](ci_skip_count.sh), [`ci_fail_summary.sh`](ci_fail_summary.sh) | pass/skip/fail counts and a readable failure summary from a `go test -json` file, for the lanes with no Python (the Windows lanes). Report, never judge. | **CI-wired** (`ci.yml`) |
| [`regen_matrices.sh`](regen_matrices.sh) | regenerates every derived capability/hardware/support/KV/option-grid doc and JSON from code (`--reset` first clears merge-conflict markers). | after merging `origin/main` when generated tables conflict |
| [`make_work.sh`](make_work.sh) | creates `go.work` from `go.work.example` when absent; `--check` verifies the example lists exactly the workspace modules. | once per fresh clone or worktree |
| [`worktree_fixtures.sh`](worktree_fixtures.sh) | copies the main checkout's gitignored test fixtures into a fresh worktree, so tiny-fixture tests run instead of skipping. | per fresh worktree |
| [`preflight_family.sh`](preflight_family.sh) | ~30 s pre-flight for a model-family PR: `quality_scan` checks, fast decoder guard/oracle tests, CUDA pipeline/FMA/PTX lint. | before pushing a family PR |

CI and release helpers that are not lints, all [`repotool`](../cmd/repotool/main.go) subcommands:
[`ci-test-summary`](../cmd/repotool/ci_test_summary.go) (the readable half of a `go test -json` file, per-test timings),
[`ci-pr-covered`](../cmd/repotool/ci_pr_covered.go) (whether a green PR run already covers a push to `main` on the identical tree),
[`ci-flakes`](../cmd/repotool/ci_flakes.go) (a read-only record of the last day's failed CI jobs, to tell flakes from defects),
[`changelog`](../cmd/repotool/changelog.go) (`render` the unreleased `changelog.d/` fragments; `release vX.Y.Z` writes the CHANGELOG section),
[`cuda-device-suite`](../cmd/repotool/cuda_device_suite.go) (judges a `go test -json` run as a device run: all-skipped is not a pass),
[`cuda-device-suite-issue`](../cmd/repotool/cuda_device_suite_issue.go) and [`device-suite-heartbeat`](../cmd/repotool/device_suite_heartbeat.go)
(turn that verdict into a GitHub issue, and flag a suite that stopped running).

## Parity fixtures & goldens

Each of these regenerates one committed golden/fixture consumed by a specific Go test. Rerun only
when that fixture needs to change (a new family, a changed reference implementation, a bit-packing
format update) — the output is what's committed, not the script's own execution.

- [`gptoss_hf_oracle.py`](gptoss_hf_oracle.py) — real `openai/gpt-oss-20b` HF reference golden for the `-tags realckpt` logit-parity gate.
- [`chatml_tiny_fixture.py`](chatml_tiny_fixture.py) — tiny tokenizer-only ChatML/Qwen GGUF fixture for the M25 EncodeSegments gate (replaced a hardcoded personal-machine path).
- [`make_gemma4_moe_unified.py`](make_gemma4_moe_unified.py) — re-keys the tiny gemma4-MoE checkpoint under the real 26B-A4B "unified" `model.language_model.*` layout, weights byte-identical, to test the loader without the 51GB download.
- [`mk_phi3_synth.py`](mk_phi3_synth.py) — a random Phi-3 checkpoint with phi3-mini-4k's per-layer dims but few layers (numpy only); `--outlier` plants a massive-activation channel.
- [`qwen35vl_images.py`](qwen35vl_images.py) — deterministic procedural test images (numpy-only PNG writer) for the Qwen3.5+ vision gates.
- [`gen_glm_ocr_doc_images.py`](gen_glm_ocr_doc_images.py) — renders the three GLM-OCR gate documents (invoice, ruled table, formula); procedural, not real scans.
- [`make_resample_clips.py`](make_resample_clips.py) — the audio-resampling gate's inputs, made from the committed LibriSpeech clip with ffmpeg and scipy (tools independent of goinfer).
- [`inkling2/convert_tiny.py`](inkling2/convert_tiny.py), [`inkling2/compare_real.py`](inkling2/compare_real.py) — convert the tiny inkling2 model with llama.cpp's converter, and difference goinfer's per-visit layer outputs against llama.cpp's.
- [`convert_dflash_f32.py`](convert_dflash_f32.py) — converts a z-lab DFlash drafter checkpoint bf16→f32 safetensors so the Go loader can read it. Speculative decoding is still live in the tree (`backend/cuda/drafter.go`), so rerun if a new DFlash checkpoint needs the same conversion.
- [`repotool shard-checkpoint`](../cmd/repotool/shard_checkpoint.go) — splits a single-file safetensors checkpoint into an HF-shaped multi-shard layout, to exercise the sharded loader without a real multi-GB sharded download.
- [`repotool slice-checkpoint-layers`](../cmd/repotool/slice_checkpoint_layers.go), [`repotool slice-gguf-layers`](../cmd/repotool/slice_gguf_layers.go) — cut a safetensors or GGUF checkpoint down to its first N layers (GGUF also takes a comma list of layers) as a real-weights fixture.
- [`repotool gguf-same-weights`](../cmd/repotool/gguf_same_weights.go) — proves two GGUF files carry bit-identical per-tensor weights even when whole-file MD5 differs (Ollama's import reorders tensors). `go run ./cmd/repotool gguf-same-weights A.gguf B.gguf`.
- [`repotool asset-registry`](../cmd/repotool/asset_registry.go) — the one canonical "is this test asset present" implementation (`testdata/assets.json`); subcommands `preflight`/`check --env`/`list`/`verdicts`/`census`. Cross-checked against `internal/testassets/assets_test.go`.
- [`refresh_parity_hashes.sh`](refresh_parity_hashes.sh) — refreshes the provably-non-numeric `deps_hash` in the parity records (`testdata/parity/`) after a comment-only/non-semantic decoder edit re-stales `TestParityManifest_fresh`, without the multi-hour full sweep. Commit with a `Deps-Hash-Refresh: <sha> goldens=<N> arch=<arch>` trailer.
- The gate ledger is `go run ./cmd/gate ledger promote|classify|reconcile|seed` ([`internal/guard/gatehygiene/ledger.go`](../internal/guard/gatehygiene/ledger.go)).

**Removed generators.** The `pin_*.py` family (one HF `transformers` golden generator per family and variant) and the
other HF oracle/golden generators (`gen_chat_goldens.py`, `gen_tool_goldens.py`, `gptoss_tiny_golden.py`,
`extract_mxfp4_golden.py`, `kda_oracle.py`, ...) were deleted. Their goldens stay committed in `testdata/`; a new
family's golden comes from the pinned refforward tool through a `//go:generate` line beside the test (root `CLAUDE.md`
§ "Tests"), and the old generators remain in git history.

## Benchmark harnesses & run tooling

- [`repotool bench-peer`](../cmd/repotool/bench_peer_run.go) — the real goinfer-vs-peer (Ollama) harness: interleaved, server-restarted, decode-only timing from first streamed token, full provenance stamped. This is what backs `docs/benchmarks.md`.
- [`repotool bench-peer-prefill`](../cmd/repotool/bench_peer_prefill.go) — companion for prefill/TTFT: reports both `ttft_tok_s` (with request overhead) and `marginal_tok_s` (overhead-free, least-squares fit) since they can disagree by multiples.
- [`repotool bench-prompts-calibrate`](../cmd/repotool/bench_prompts_calibrate.go) — (re)builds `scripts/prompts.json` (the token-depth prompt fixtures the harnesses above consume) by measuring real `usage.prompt_tokens` against a running server, since word count doesn't map reliably to tokens across tokenizers.
- [`bench_compare.sh`](bench_compare.sh) — goinfer-only in-process Go benchmarks. **Not** for peer comparisons — its own header says so; that mixing produced the retired "0.5B 1.78×" claim (see root `CLAUDE.md`).
- [`repotool night`](../cmd/repotool/night_cli_unix.go) — the overnight queue for long runs (owner rule 2026-09-28: quick by day, long by night). Sessions `add` long jobs during the day with an estimate; `start` (or the always-on `serve` runner) runs them one at a time, detached, keeps the machine awake, does not start a job that would end after 06:30, and writes `SUMMARY.md` under `~/goinfer-logs/night/runs/<date>/`. `list` / `status` / `stop` / `morning` / `drop` / `pause` / `resume`. [`install-night-agent.sh`](install-night-agent.sh) installs `serve` under launchd or a systemd user service. See root `CLAUDE.md` § "Run budget". **[repeatable]**
- [`repotool timing-lock`](../cmd/repotool/timing_lock_unix.go) — one timed run per box (TE9, `docs/completed/task-test-efficiency-2026-09.md`): an exclusive `flock` on `~/.goinfer-timing.lock` for the length of a timed run. The `bench-peer` harnesses and every night job take it; a second timed run refuses, naming the holder (`BENCH_LOCK_WAIT=<s>` waits instead), and the holder's children inherit it. `run -- CMD` wraps a timed command (`--shared --label <what>` for an ordinary build or test); `status` says who holds it. **[repeatable]**
- [`repotool power`](../cmd/repotool/power.go) — N before a gate is registered (TE3, `docs/completed/task-test-efficiency-2026-09.md`): looks a cell's A/A noise up in `docs/measurements/noise-registry.json` and prints the paired blocks that resolve a bar, or "cannot resolve at a feasible N — change the instrument"; `binomial` / `ece` subcommands size evaluation runs; `fidelity` / `worstcase` size a fidelity gate's prompts for `internal/fidelity` (TE12); `verify` re-checks the registry's computed rows. **[repeatable]**
- [`repotool void-rule`](../cmd/repotool/void_rule.go) — the heavy-load void rule for a timed cell, one definition every runner calls: a cell starts only if available memory covers its fit need and the 1-minute load is not above half the core count, and is void if the measured server's own swap rises above zero during it, or was not read. System swap, swap I/O and memory stalls are recorded and printed and void nothing. The runner names the server to the watcher: `watch --server-pid-file F` with the server's pid written to `F` once it starts, then `end --peak-json`. **[repeatable]**
- [`repotool mem-darwin`](../cmd/repotool/mem_mac.go) — the Mac memory instrument: a served model's memory through two long cold prompts, and the machine's memory around it. Host memory readings are `go run ./cmd/hostmem` ([`cmd/hostmem`](../cmd/hostmem/main.go)).
- [`swap_killwatch.sh`](swap_killwatch.sh) — an out-of-process swap-growth kill switch for a run that loads a checkpoint the machine cannot comfortably hold. **[repeatable]**
- [`serve_logged.sh`](serve_logged.sh) — reached through a `<binary>.logged` symlink, runs a goinfer server as the same process and appends its stdout and stderr to a log, whoever starts it.
- [`readbw.c`](readbw.c), [`readbw_arm64.c`](readbw_arm64.c) — read-only DRAM bandwidth ceilings (AVX2 on amd64, a NEON thread ladder on Apple Silicon) for roofline comparisons. Build line in each file's header.

The transcript, split-KV, tool-failure, tool-union and CUDA-sidecar harnesses (`bench_peer_transcript.py`,
`bench_splitkv.py`, `bench_tool_failure.py`, `tool_union_cmp.py`, `bench_tool_union_cost.py`, `bench_sidecar_cuda.py`)
were removed as completed one-offs; their records stay in `docs/measurements/`, and the scripts in git history.

## Site / book build

- [`build_book_src.sh`](build_book_src.sh) — stages `docs/book/` into a clean Jekyll source directory (chapters, figures, generated `_config.yml`, search index, search UI). **CI-wired** (`site.yml`).
- [`repotool build-search-index`](../cmd/repotool/build_search_index.go) — builds the client-side heading-level search index for the book; `build_book_src.sh` calls it.
- [`repotool book-pager`](../cmd/repotool/book_pager.go) — writes previous/next front matter onto the staged copy of the book.
- [`repotool site-release-data`](../cmd/repotool/site_release_data.go) — writes the release facts (assets, sizes, checksums) the goinfer.dev Download page is built from.

`repotool book-link-lint` is listed above under hygiene since it's a lint, not a build step.

## One-off scripts

Each of these was built to answer one specific question or make one specific change. Kept as a record and as a template,
not as routine tools.

- [`s10j_served_reference.sh`](s10j_served_reference.sh) — the served first-token top-5 reference on one image for two serve binaries (hardcodes their paths). **[one-off]**
- [`layout/tier2-1.sh`](layout/tier2-1.sh), [`layout/tier2-2.sh`](layout/tier2-2.sh) — the repository layout moves (GPU backends under `backend/`; the `internal/` regroup). Already applied. **[one-off]**
- [`aikit_surface/`](aikit_surface/README.md) — the `gofmt -r` rules of the aikit linalg surface rewrite. Already applied. **[one-off]**

The other investigation scripts (probes, per-layer trace diffs, quantization studies, drafter acceptance replays) were
removed as completed; the two MoE routing-trace replays (`g33_replay.py`, `g34_blockverify_replay.py`) and four study
scripts moved under `docs/measurements/` beside their records.

## Web UI

| script | what it checks | repeatable? |
|---|---|---|
| [`webui_md_gate.mjs`](webui_md_gate.mjs) (+ [`webui-gate/md-harness.html`](webui-gate/md-harness.html)) | the web UI's Markdown renderer (`internal/app/serveapp/webui/ui/markdown.js`, W1) in headless Chrome: hostile Markdown rendered into live DOM with a canary that must never fire, pathological inputs under a render-time budget (ReDoS), structural correctness. Runs from `go test` as `TestWebUI_markdownGateInBrowser`. | yes — after any change to `ui/markdown.js` |
| [`webui_app_gate.mjs`](webui_app_gate.mjs) | the shipped web UI page end to end, driven through its own `send()` with a fake SSE stream: streamed Markdown (W1); Copy on both clipboard paths, a stopped answer, and a re-render (W2); and persistence across real page reloads — restore, a mid-stream reload, unreadable storage, quota failure, New chat, tab sync, hostile stored content (W3); the system prompt as actually sent, its persistence and tab sync (W4); loading a pulled model from the page — the path posted, heartbeat, selection, failures, already-loaded (W5); thinking folded above the answer, including replayed real serve output from `webui-gate/captured-thinking.json` (W6); regenerate, edit-and-resend and delete, with exactly what is sent, shown and saved after each (W7); the context meter against `context_window`, server-reported usage, and the context wall explained (W8); separate conversations — the list, generated titles, rename, delete, tab sync and migration of the W3 store (W9); sampling controls — exactly what is sent, out-of-range values refused before anything changes, persistence (W10); image attach — picker/paste/drop, conversion and scaling checked by decoding the result, only the newest image sent, hostile stored images never rendered (W11); errors that say what to do, replaying real serve error bodies from `webui-gate/captured-errors.json` (W13); export — the exact Markdown and JSON a download would save (W14); theme, with WCAG contrast measured on every real surface in each colour scheme (W15); phone layout at an emulated 400 and 360 px (W16); keyboard — Enter-sends setting, input-method composition, ↑ and Esc (W17); which model answered — labels, paths and model-change dividers (W18). Each phase also ends with a rendering check: nothing marked hidden may take up space. Each W-item adds its checks here. Runs from `go test` as `TestWebUI_appGateInBrowser`. | yes — after any change to the web UI |
| [`webui-gate/cdp.mjs`](webui-gate/cdp.mjs) | shared headless-Chrome driver for both gates. Loads pages from `file://`; `cdp()` sends raw DevTools commands (media and viewport emulation, screenshots); one browser per run, on a port Chrome picks and reports in the run's own profile, killed as a process group with its profile removed afterwards (it used to leak every browser it started); exit 0 pass / 1 fail (including a page that navigates mid-gate, or a gate program that throws because the page is in the wrong state) / 2 ONLY when Chrome could not be launched or reached — `go test` skips on 2, so nothing page-side may produce it. | library, not run directly |
| [`webui_csp_smoke.mjs`](webui_csp_smoke.mjs) | the web UI under its Content-Security-Policy, opened from a running server so the browser enforces the policy (the `file://` gates above cannot). `node scripts/webui_csp_smoke.mjs <url>`. | after a web UI change that adds a script or handler |
| [`webui_schema_real_smoke.mjs`](webui_schema_real_smoke.mjs) | the response-schema control (W36) against a real `serve -web` with a vision model loaded. Not in CI. | by hand, after a change to the schema control |
| [`webui-gate/captured-thinking.json`](webui-gate/captured-thinking.json), [`captured-errors.json`](webui-gate/captured-errors.json), [`captured-jobs.json`](webui-gate/captured-jobs.json) | real serve output replayed by `webui_app_gate.mjs`. | data |

## Other

- `prompts.json`, `prompts-sp2-codemath.json`, `s896_prompts.json`, `w4_transcript_base.json`, `w4_transcript_edited_turn6.json` — **data, not scripts.** `prompts.json` is `repotool bench-prompts-calibrate`'s output, consumed by the `bench-peer` harnesses; `prompts-sp2-codemath.json` is the code-and-math prompt set of the SP2 measurement (`docs/measurements/sp2-2026-10/`); `s896_prompts.json` is read by `backend/cuda/s896_gate_test.go`. The two `w4_transcript_*.json` files are a scripted multi-turn agent conversation (its replay harness was removed). Left in `scripts/` rather than `testdata/` because they're benchmark inputs, not test fixtures.
- [`build_webgpu_serve.sh`](build_webgpu_serve.sh) — builds `goinfer-serve` with the WebGPU backend for the host and smoke-tests it. **CI-wired** (`webgpu-assets.yml`).
