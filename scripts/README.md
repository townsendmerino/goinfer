# scripts/ — what's here and whether to run it

143 files, most of them one-shot fixture/golden generators tied to a specific model family or a
specific debugging session. This page exists so "is this still useful, can I delete it, should I
run it" doesn't require opening each one. Grouped by what they're *for*, not alphabetically —
alphabetical is what `ls` already gives you.

Two tags used throughout:
- **[repeatable]** — rerun this whenever its trigger condition recurs (a new family, a drifted
  fixture, a routine sweep). Safe and expected to be run again.
- **[one-off]** — built for one specific debugging/decision session. Left in the tree as a record
  of how a question was answered, and as a template for the next similar question, not as
  something to rerun as-is. Several hardcode a session-specific path or a checkpoint that isn't
  committed.

## Doc & repo hygiene

The tools this session added, plus the two they lean on:

| script | what it checks | repeatable? |
|---|---|---|
| [`queue_citation_lint.py`](queue_citation_lint.py) | every `path:line` citation in the live docs (indexed in the generated `citation-index.md` beside the queue (`queues/` in the notes checkout), which lived inside `docs/QUEUE.md` until 2026-09-24) still resolves, cross-repo (aikit) citations against the **pinned** go.mod version. Runs as the **pre-push hook** — see root `CLAUDE.md` §"Citations and the pre-push hook" for its traps. With the private notes checkout present (a sibling `../goinfer-notes`, or `--notes PATH`) it also examines the checkout's documents and takes the queue and its index from `queues/` there; without one (CI) it says so, and when no queue file exists at all it prints `PRIVATE ROWS SKIPPED` and still checks every public doc. | yes, every push |
| [`cmd/repotool doc-id-collisions`](../cmd/repotool/doc_id_collisions.go) | a queue-item ID (`P24`, `G23`, `B8`, ...) defined twice in `queue-*.md`/`QUEUE.md` (`queues/` in the notes checkout, else `docs/`). Found real collisions 2026-09-13 (G23, B8, P24). Read-only, not a push gate. | run before filing a new item, or periodically |
| [`cmd/repotool doc-review-staleness`](../cmd/repotool/doc_review_staleness.go) | whether a task doc's (`tasks/` in the notes checkout, else `docs/tasks/`) `<!-- doc-reviewed: YYYY-MM-DD -->` footer predates a change to the doc itself, a goinfer file it cites, or (via `git log -G aikit` on the four `go.mod` files) the aikit pin. Read-only. | run before a `/doc-review` sweep, to see what's actually worth reviewing |
| [`cmd/repotool task-docs`](../cmd/repotool/task_docs.go) | the task docs as a set: `rank` (most recently created or worked on any branch, plus uncommitted docs in any worktree and docs another session is already archiving), `check` (closable ledgers, archives without the ARCHIVED header, README counts, pointer stubs, dangling paths), `evidence DOC` (the commits that name each item ID), and `archive DOC --status FILE` (doc-review's §3 ritual done the same way every time; a dry run unless `--apply`; never commits). `check` is read-only. Reads the task docs from the notes checkout when it has a `tasks/` directory (`--notes PATH`, or a sibling `../goinfer-notes`) and from `docs/` otherwise; in the notes layout `archive` moves inside the notes repository and leaves no pointer stub. | when work closes a doc's last ledger row; at the start of a close-out sweep |
| [`readme_counts_check.py`](readme_counts_check.py) | whether `docs/README.md`'s stated file counts (design records, `measurements/`, `completed/`, ...) match what's actually on disk. Found real drift 2026-09-13 (`measurements/` claimed 151, actually 75). Read-only. | run whenever `docs/README.md` is touched, or periodically |
| [`book_link_lint.py`](book_link_lint.py) | every GitHub-blob and relative-image link in `docs/book/` resolves to a real tracked path. | **CI-wired** (`.github/workflows/ci.yml:110`) |
| [`readme_smoke.sh`](readme_smoke.sh) | every root-`README.md` command marked `<!-- smoke -->` actually runs, from a throwaway module outside the repo (`GOWORK=off`) — simulates a cold first-time reader. Written after a real cold-user run found an undocumented-but-required build step. | run before a release / when the README's Quick Start changes |
| [`cmd/repotool ci-checks`](../cmd/repotool/ci_checks.go) | parses `.github/workflows/ci.yml` itself and derives the repo-hygiene command set (gofmt, build, vet, staticcheck, module-boundary guard) with correct per-job env, so a local pre-push gate can't silently drift from what CI actually runs. | consult when writing/updating local gate tooling |
| [`check_release_assets.sh`](check_release_assets.sh) | the published GitHub Release for a tag carries assets: fails on zero, or on fewer than the nearest earlier release that has any (`ALLOW_FEWER_ASSETS=1` for a deliberate drop). Written after v0.18.0 published with 0 assets against v0.17.x's 27 while every page looked normal. | `release-assets.yml`'s last job (`if: always()`) + `RELEASING.md`'s GitHub Release step |
| [`apidiff_check.sh`](apidiff_check.sh) | the v1.0 public-API-compatibility gate — diffs decoder/tokenizer/chat/constrain against a baseline tag, fails only on a **hard-tier** (`testdata/apidiff/hard_tier.txt`) break. | CI / pre-release |
| [`audit_gate_bars.py`](audit_gate_bars.py) | scans `*_test.go` for loose numeric tolerance bars (cosine/rel-err thresholds) that lack an explanatory comment. Purely informational, never fails. Motivated by a real incident (G25, an undocumented tolerance that hid a bug). | periodic inventory sweep |
| [`install-git-hooks.sh`](install-git-hooks.sh) | installs the local opt-in pre-push hook (citation lint + `TestParityManifest_fresh`), calling the same entry points CI uses. | once per fresh clone |

## Parity fixtures & goldens (non-`pin_*` generators)

Each of these regenerates one committed golden/fixture consumed by a specific Go test. Rerun only
when that fixture needs to change (a new family, a changed reference implementation, a bit-packing
format update) — the output is what's committed, not the script's own execution.

- [`gen_chat_goldens.py`](gen_chat_goldens.py), [`gen_tool_goldens.py`](gen_tool_goldens.py) — byte-exact chat-template / tool-calling render goldens per family, from HF's real `apply_chat_template`, for the `chat` package's renderer tests.
- [`gptoss_hf_oracle.py`](gptoss_hf_oracle.py) — real `openai/gpt-oss-20b` HF reference golden for the `-tags realckpt` logit-parity gate.
- [`gptoss_tiny_golden.py`](gptoss_tiny_golden.py) — synthetic tiny gpt-oss GGUF + golden for the fast forward-parity gate (experts kept F32 on purpose — aikit doesn't dequant MXFP4 GGUF yet).
- [`extract_mxfp4_golden.py`](extract_mxfp4_golden.py) — bit-exact MXFP4 unpacker golden, extracted from a real locally-installed gpt-oss:20b GGUF via the Ollama blob store.
- [`chatml_tiny_fixture.py`](chatml_tiny_fixture.py) — tiny tokenizer-only ChatML/Qwen GGUF fixture for the M25 EncodeSegments gate (replaced a hardcoded personal-machine path).
- [`shard_checkpoint.py`](shard_checkpoint.py) — splits a single-file safetensors checkpoint into an HF-shaped multi-shard layout, to exercise the sharded loader without a real multi-GB sharded download. Referenced directly from `decoder/sharded_test.go`.
- [`make_gemma4_moe_unified.py`](make_gemma4_moe_unified.py) — re-keys the tiny gemma4-MoE checkpoint under the real 26B-A4B "unified" `model.language_model.*` layout, weights byte-identical, to test the loader without the 51GB download.
- [`gguf_same_weights.py`](gguf_same_weights.py) — proves two GGUF files carry bit-identical per-tensor weights even when whole-file MD5 differs (Ollama's import reorders tensors). `python3 scripts/gguf_same_weights.py A.gguf B.gguf`.
- [`kda_oracle.py`](kda_oracle.py) — NumPy reference for the Kimi Delta Attention recurrence, validated against `fla`'s own implementation; the durable deliverable for a future KDA parity gate, same pattern as `pin_qwen35_deltanet.py`.
- [`cmd/repotool asset-registry`](../cmd/repotool/asset_registry.go) — the one canonical "is this test asset present" implementation (`testdata/assets.json`); subcommands `preflight`/`check --env`/`list`/`verdicts`/`census`. Cross-checked against `internal/testassets/assets_test.go`.
- `gate_ledger.py` — **retired 2026-09-25**: the gate ledger (B14) is now `go run ./cmd/gate ledger promote|classify|reconcile|seed` (`cmd/gate/ledger.go`), same file format and source key, verified side by side before the script was removed.
- [`comment_diet.py`](comment_diet.py) (+ [`test_comment_diet.py`](test_comment_diet.py)) — the Go comment-diet tooling (`blocks`, `census`, `apply` with verbatim move to `docs/code-notes/`, `pointers`); see `docs/completed/task-code-comments-2026-10.md`.
- [`comment_census.py`](comment_census.py) (+ [`test_comment_census.py`](test_comment_census.py)) — `report` is the per-package comment census; `diff` is the pre-push **warning** for history markers in added comments (never refuses; `--strict` exits 1).
- [`refresh_parity_hashes.sh`](refresh_parity_hashes.sh) — refreshes the provably-non-numeric `deps_hash` in `testdata/parity_manifest.json` after a comment-only/non-semantic decoder edit re-stales `TestParityManifest_fresh`, without the multi-hour full T3 sweep. Commit with a `Deps-Hash-Refresh: <sha> goldens=<N> arch=<arch>` trailer.

## Benchmark harnesses

- [`bench_peer.py`](bench_peer.py) — the real goinfer-vs-peer (Ollama) harness: interleaved, server-restarted, decode-only timing from first streamed token, full provenance stamped. This is what backs `docs/benchmarks.md`.
- [`bench_peer_prefill.py`](bench_peer_prefill.py) — companion for prefill/TTFT: reports both `ttft_tok_s` (with request overhead) and `marginal_tok_s` (overhead-free, least-squares fit) since they can disagree by multiples.
- [`bench_peer_transcript.py`](bench_peer_transcript.py) — W4 harness replaying a scripted multi-turn agent tool-calling conversation as growing prefixes, measuring per-turn TTFT and prompt-cache reuse — models an agent loop (Claude Code, opencode), not single-shot throughput.
- [`bench_splitkv.py`](bench_splitkv.py) — split-KV decode attention ON vs OFF, paired per (geometry, depth) cell. Imports `bench_peer.py` for primitives but drives no external peer.
- [`bench_prompts_calibrate.py`](bench_prompts_calibrate.py) — (re)builds `scripts/prompts.json` (the token-depth prompt fixtures the harnesses above consume) by measuring real `usage.prompt_tokens` against a running server, since word count doesn't map reliably to tokens across tokenizers.
- [`bench_tool_failure.py`](bench_tool_failure.py) — T0 of the tool-grammar task: replays the 12-tool agent transcript under `tool_choice: auto` (greedy + seeded samples) and classifies every reply (parsed / unknown name / unparsed / truncated / unwrapped / prose). `T0_KEEP_RAW=1` keeps full outputs for byte-identity checks; [`tool_union_cmp.py`](tool_union_cmp.py) does that comparison between two arms. Records: `docs/measurements/tool-call-failure-t0-2026-09-23.md`, `tool-union-2026-09-24.md`. **[repeatable]**
- [`bench_tool_union_cost.py`](bench_tool_union_cost.py) — gate B / B′ of `docs/measurements/tool-union-2026-09-24.md`: decode tok/s of a prose `auto` turn with the multi-tool union on vs `GOINFER_TOOL_UNION=0`, fresh server per arm, ABBA. **[repeatable]**
- [`bench_sidecar_cuda.py`](bench_sidecar_cuda.py) — CUDA `serve` with the `.giw` sidecar default vs `-direct-load`: output identity, decode tok/s, load wall (`docs/measurements/cpu-giw-vs-direct-2026-09-24.md`). **[repeatable]**
- [`bench_compare.sh`](bench_compare.sh) — goinfer-only in-process Go benchmarks. **Not** for peer comparisons — its own header says so; that mixing produced the retired "0.5B 1.78×" claim (see root `CLAUDE.md`).
- [`night.py`](night.py) — the overnight queue for long runs (owner rule 2026-09-28: quick by day, long by night). Sessions `add` long jobs during the day with an estimate; the owner runs `start` at bedtime; it runs them one at a time, detached, keeps the machine awake, does not start a job that would end after 06:30, and writes `SUMMARY.md` under `~/goinfer-logs/night/runs/<date>/`. `list` / `status` / `stop` / `morning` / `drop`. See root `CLAUDE.md` § "Run budget: quick by day, long by night". **[repeatable]**
- [`timing_lock.py`](timing_lock.py) — one timed run per box (TE9, `docs/completed/task-test-efficiency-2026-09.md`): an exclusive `flock` on `~/.goinfer-timing.lock` for the length of a timed run. The three `bench_peer*.py` harnesses and every `night.py` job take it; a second timed run refuses, naming the holder (`BENCH_LOCK_WAIT=<s>` waits instead), and the holder's children inherit it. `run -- CMD` wraps a timed command in a `run-*.sh`; `status` says who holds it. Tests: [`test_timing_lock.py`](test_timing_lock.py), run directly. **[repeatable]**
- [`cmd/repotool power`](../cmd/repotool/power.go) — N before a gate is registered (TE3, `docs/completed/task-test-efficiency-2026-09.md`): looks a cell's A/A noise up in `docs/measurements/noise-registry.json` and prints the paired blocks that resolve a bar, or "cannot resolve at a feasible N — change the instrument"; `binomial` / `ece` subcommands size evaluation runs; `fidelity` / `worstcase` size a fidelity gate's prompts for `internal/fidelity` (TE12); `verify` re-checks the registry's computed rows. Tests: `go test ./cmd/repotool/...`. **[repeatable]**

## Site / book build

- [`build_search_index.py`](build_search_index.py) — builds the client-side heading-level search index for the published book site (GitHub Pages' Jekyll safe mode can't run a search plugin). **CI-wired** (`.github/workflows/book-pages.yml:112`).

`book_link_lint.py` is listed above under hygiene since it's a lint, not a build step.

## The `pin_*.py` family (90 files)

Every `pin_*.py` script builds or loads **one specific model/config** in HuggingFace
`transformers`, runs a fixed short prompt through it (float32/bf16, CPU), and dumps a golden JSON
(last-token logits, argmax, usually a short greedy continuation) that a corresponding Go test
compares goinfer's own forward pass against. They are the project's per-architecture logit-parity
fixtures — one per family, sometimes several per family (dense/MoE/vision/tiny/real variants).

Two shapes, distinguishable by name:
- **`_tiny` variants** (e.g. `pin_flint_tiny.py`) construct a small
  random-weight checkpoint from scratch with a hand-picked minimal config that still exercises
  every structurally interesting code path (MLA, MoE routing, sliding-window attention, ...).
  Fast, offline, safe for CI — both the synthetic checkpoint and its golden are committed to
  `testdata/`.
- **`_real` variants** (or bare names, e.g. `pin_gemma4_12b.py`, `pin_qwen3vl_tower_real.py`) require
  a genuine multi-GB HF checkpoint on disk, path given via an env var (see the script's header). Slow,
  best run when the machine is idle, gated behind `-tags realckpt`. Only the resulting golden JSON
  is committed — the real weights stay gitignored.

Both shapes are **[repeatable]** golden generators, not one-offs: they're the backbone of the
model-family parity gate system, rerun whenever a family's reference implementation or fixture
needs regenerating. Individual files aren't enumerated here — the naming convention
(`pin_<family>[_variant]_{tiny,real}.py`) is the index; `grep -l <family>` finds the right one.

## One-off investigation scripts

Each of these was built to answer one specific question during one specific debugging or
architecture-decision session. They're kept as a record of how the question was answered — and as
a template for the next similar one — not as routine tools. Several hardcode a session-specific
path or depend on a checkpoint/trace file that was never committed (noted below where that makes
the script currently non-runnable as-is, not just historical).

- [`analyze_j6_bench.py`](analyze_j6_bench.py) — paired-ratio analysis of `bench_j6_scheduling.py`'s raw output against `docs/measurements/j6-prefix-scheduling-PREREGISTERED.md`'s pass/kill/void rule. **[one-off]**
- [`vision_tower_downstream.py`](vision_tower_downstream.py) — R8 gate 4 driver (`docs/measurements/vision-tower-downstream-PREREGISTERED.md`): serves gemma-3-4b-it on CUDA under each vision-attention arm and compares greedy outputs + logprobs on real images (hardcodes this box's image paths). **[one-off]**
- [`diff_gemma4_12b.py`](diff_gemma4_12b.py), [`dump_gemma4_12b_trace.py`](dump_gemma4_12b_trace.py) — paired scripts that localized a Gemma-4 12B forward-pass bug to a specific layer via per-layer cosine diffing against an HF trace. **Currently non-runnable**: both hardcode `~/mycode/goinfer/testdata` (not this checkout's `~/tmcode/goinfer`) and their input trace JSONs were never committed. The underlying bug is resolved (`docs/completed/task-gemma4-moe.md`).
- [`g33_replay.py`](g33_replay.py), [`g34_blockverify_replay.py`](g34_blockverify_replay.py) — replay a captured MoE expert-routing trace (`docs/measurements/g33-routing-trace.json`, still present) through a simulated LRU cache to answer two queue items (G33, G34; both have RESULT entries in `docs/QUEUE.md`). Runnable as committed.
- [`gemma4_int8_restore_probe.py`](gemma4_int8_restore_probe.py), [`gemma4_quant_recon.py`](gemma4_quant_recon.py), [`gemma4_scale_probe.py`](gemma4_scale_probe.py) — a three-part NumPy investigation into int4/int8 quantization reconstruction quality on real gemma-4-26b-a4b-it weights (symmetric vs affine, zero-point vs scale). Hardcoded checkpoint paths.
- [`probe_tool_templates.py`](probe_tool_templates.py) — rendered a fixed tool-calling conversation through each family's HF chat template to design goinfer's tool-call rendering. No golden output, just prints; rerunnable if a new family needs the same design pass.
- [`ref_dflash_accept.py`](ref_dflash_accept.py), [`ref_dspark_accept.py`](ref_dspark_accept.py) — ran the upstream (z-lab DFlash / DeepSpec DSpark) speculative-decoding drafter's own verbatim acceptance-rate loop against goinfer's benchmark suite, to attribute a low acceptance rate to environment vs a genuine gap (P10 kill-gate decisions). `ref_dspark_accept.py`'s default `DEEPSPEC_DIR` points at a session-scoped `/tmp/claude-.../scratchpad/DeepSpec` path that no longer exists — override via env var and re-clone DeepSpec to rerun.
- [`convert_dflash_f32.py`](convert_dflash_f32.py) — converted a z-lab DFlash drafter checkpoint bf16→f32 safetensors so the Go loader can read it. Speculative decoding is still live in the tree (`backend/cuda/drafter.go`), so rerun if a new DFlash checkpoint needs the same conversion.

## Web UI

| script | what it checks | repeatable? |
|---|---|---|
| [`webui_md_gate.mjs`](webui_md_gate.mjs) (+ [`webui-gate/md-harness.html`](webui-gate/md-harness.html)) | the web UI's Markdown renderer (`internal/serveapp/webui/ui/markdown.js`, W1) in headless Chrome: hostile Markdown rendered into live DOM with a canary that must never fire, pathological inputs under a render-time budget (ReDoS), structural correctness. Runs from `go test` as `TestWebUI_markdownGateInBrowser`. | yes — after any change to `ui/markdown.js` |
| [`webui_app_gate.mjs`](webui_app_gate.mjs) | the shipped web UI page end to end, driven through its own `send()` with a fake SSE stream: streamed Markdown (W1); Copy on both clipboard paths, a stopped answer, and a re-render (W2); and persistence across real page reloads — restore, a mid-stream reload, unreadable storage, quota failure, New chat, tab sync, hostile stored content (W3); the system prompt as actually sent, its persistence and tab sync (W4); loading a pulled model from the page — the path posted, heartbeat, selection, failures, already-loaded (W5); thinking folded above the answer, including replayed real serve output from `webui-gate/captured-thinking.json` (W6); regenerate, edit-and-resend and delete, with exactly what is sent, shown and saved after each (W7); the context meter against `context_window`, server-reported usage, and the context wall explained (W8); separate conversations — the list, generated titles, rename, delete, tab sync and migration of the W3 store (W9); sampling controls — exactly what is sent, out-of-range values refused before anything changes, persistence (W10); image attach — picker/paste/drop, conversion and scaling checked by decoding the result, only the newest image sent, hostile stored images never rendered (W11); errors that say what to do, replaying real serve error bodies from `webui-gate/captured-errors.json` (W13); export — the exact Markdown and JSON a download would save (W14); theme, with WCAG contrast measured on every real surface in each colour scheme (W15); phone layout at an emulated 400 and 360 px (W16); keyboard — Enter-sends setting, input-method composition, ↑ and Esc (W17); which model answered — labels, paths and model-change dividers (W18). Each phase also ends with a rendering check: nothing marked hidden may take up space. Each W-item adds its checks here. Runs from `go test` as `TestWebUI_appGateInBrowser`. | yes — after any change to the web UI |
| [`webui-gate/cdp.mjs`](webui-gate/cdp.mjs) | shared headless-Chrome driver for both gates. Loads pages from `file://`; `cdp()` sends raw DevTools commands (media and viewport emulation, screenshots); one browser per run, on a port Chrome picks and reports in the run's own profile, killed as a process group with its profile removed afterwards (it used to leak every browser it started); exit 0 pass / 1 fail (including a page that navigates mid-gate, or a gate program that throws because the page is in the wrong state) / 2 ONLY when Chrome could not be launched or reached — `go test` skips on 2, so nothing page-side may produce it. | library, not run directly |

## Other

- `prompts.json`, `w4_transcript_base.json`, `w4_transcript_edited_turn6.json` — **data, not scripts.** `prompts.json` is `bench_prompts_calibrate.py`'s output, consumed by the `bench_peer*` harnesses. The two `w4_transcript_*.json` files are the scripted conversation `bench_peer_transcript.py` replays. Left in `scripts/` rather than `testdata/` because they're benchmark inputs, not test fixtures.
