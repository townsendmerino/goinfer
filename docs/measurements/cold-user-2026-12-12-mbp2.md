# Cold-user run: goinfer v0.27.0, mbp2 (Intel MacBook Pro, Kubuntu, amd64, CPU only), 2026-12-12

Measurement record, not polished. All times Pacific (PST). Work folder: `~/gi-cold-2026-12-12`.

## Contamination note

- **Who ran this:** a Claude Code background session, model Claude Fable 5.2 (`claude-fable-5-2`), started by the project's maintainer side from inside a goinfer checkout (`~/tmcode/goinfer`). Not a stranger.
- **What the harness loaded into my context at start, before the brief:** the checkout's `CLAUDE.md` (agent rules: module layout, CI gates, benchmark and measurement discipline, the swap guard's 512 MB default, timing lock, testing tiers), a private `CLAUDE.local.md` (machine table, swap-guard policy, landing rules), the titles of nine memory notes, the git status and the subjects of the five newest commits, and a list of skill names. I opened no file in any checkout, no docs, no git history, no earlier report.
- **What I therefore knew about goinfer beforehand:** that it is a pure-Go inference library with CPU/CUDA/Metal backends, that it has a swap guard (512 MB default) and a fit guard, that a `-stream-weights`-style MoE path exists, and that this machine is "mbp2". I did not know the CLI flags, the HTTP surface, the Go API or the model list; those came from the allowed sources. Nothing about goinfer from training.
- **Sources used:** the GitHub README (fetched through the GitHub API `readme` endpoint, so it is the default branch's README, not the tag's), the release API (tag, assets, checksums, and the first ~80 lines of the release body), each binary's `--help` / `--version` / error text, and pkg.go.dev pages for `decoder`, `chat`, `tokenizer` (doc comments lifted from source, at v0.27.0). The README links to `docs/…` pages many times; I did not open them.
- **Not goinfer sources, used by necessity:** opencode's and Ollama's GitHub release assets, PyPI (`openai`, `pillow`), the Go module proxy. The opencode config was written from my own prior knowledge of opencode.
- **Cold start:** `XDG_CACHE_HOME` was a new empty folder inside the work folder in every command; `GOPATH`, `GOMODCACHE`, `GOCACHE`, the Python venv, opencode's `HOME`/`XDG_*`, Ollama's `HOME` and `OLLAMA_MODELS` were all inside the work folder too. Nothing cached by an earlier run was reused.
- **Machine state:** i5-8257U (4 cores / 8 threads, 1.40 GHz nominal), 15.8 GB RAM, **swap only 511 MB, 220 MB already used at the start** (pswpout 327780). Uptime 17 days, load 0.43 at start, 6 logged-in users, a locked KDE desktop (plasmashell 2.1 GB RSS), and this Claude session's own processes (a few hundred MB, some CPU between commands). No other inference job seen. Free disk 49 GB at start and at the end. Swap filled during the run (see D) and was 511/511 MB used at the end, so E and F ran with no free swap.
- **My own mistakes that cost time (not goinfer's):** a typo in `GOFLAGS` (C, 6 s), and leaving stdin open for `ollama run` (E, 10 minutes of hang).

## Versions (`--version`)

| binary | version |
|---|---|
| `goinfer-chat-0.5b-linux-amd64` | `goinfer-chat-0.5b v0.27.0 (3e61316ee63e)`, backends: cpu cuda, go1.27.5 linux/amd64, embedded: tier=0.5b quant=int8int8 |
| `goinfer-serve-linux-amd64` | `goinfer-serve v0.27.0 (3e61316ee63e)`, backends: cpu cuda, go1.27.5 linux/amd64 |
| Go library | `github.com/townsendmerino/goinfer v0.27.0` (with `aikit/v2 v2.2.1`), built with go1.27.0 |
| `opencode` | v2.5.1 |
| `ollama` | 0.40.22 |
| `openai` (Python) | 3.68.0, Python 3.14.4 |
| curl / jq | system |

Release tag read from `api.github.com/repos/townsendmerino/goinfer/releases/latest`: **v0.27.0**, published 2026-12-12T04:17:49Z. Both downloaded binaries matched `checksums.txt`.

## Summary

| scenario | reached | result |
|---|---|---|
| A try it | yes | download 12.65 s, run 5.03 s, correct answer |
| B tools | yes | curl ok, `openai` ok, opencode connects but makes no edit (**dead end**); first agent request 7,169 prompt tokens, 156 s to first token |
| C embed | yes | 40 lines, compiled first try from pkg.go.dev, 8.98 s run |
| D bigger than hardware | yes, stopped by rule 2 | tool told before machine: **no** on the plain run; `fit` says so if asked. `-stream-weights` not attempted (**dead end by stop rule**) |
| E control (Ollama) | yes | download 45.5 s, run 7.96 s |
| F screenshot | yes | TTFT 5.79 s / 3.47 s / 5.78 s |

Dead ends: 2 (B agent edit; D stopped at first pageouts before `-stream-weights`).

---

## A. Try it (08:05:41 to 08:06:15)

Path taken: the model-included binary, because the README says "model included — nothing else to fetch".

| leg | what | number |
|---|---|---|
| download | `curl -fsSL -o … /releases/latest/download/goinfer-chat-0.5b-linux-amd64` | 689,443,079 B in **12.65 s** (54.5 MB/s) |
| run | `./goinfer-chat-0.5b --temp 0 -p "Write a Go function that reverses a string. Keep it short."` | **5.03 s** wall, exit 0 |
| | load | 149 ms ("loaded 24-layer model … [backend=cpu decode=cpu (int8int8)]") |
| | decode | 193 tokens, 39.9 tok/s (the binary's own line) |
| | peak RSS | 690 MB |
| | swap | pswpout unchanged (327780), swap used unchanged (220 MB) |

Answer was a correct rune-reversing Go function. No swap guard line is printed by `goinfer-chat`.

Friction:
- 08:06 **Guessed**: the README shows only the bare `./goinfer-chat-1.5b-…` (a REPL). The one-shot `-p` flag came from `--help`.
- 08:06 **Wanted and absent**: a short help. `--help` is the usage block plus every flag's full essay (the chat binary's is several screens per flag), with internal references a stranger cannot follow: `task-never-swap-2026-09.md S4`, `R9`, `Phase-2`, a commit id `66d0a05`, a machine name (`nobara-pc` appears in `models` output).
- 08:06 (good) stderr says `backend: cpu (auto: cuda is built in, but no CUDA device answered)`.

## B. Point my tools at it (08:06:28 to 08:16:05)

Server: `goinfer-serve -model demo:1.5b -ctx 16384 -log-requests` (the README says to start with `-ctx 16384` for an agent).

`swap guard` lines the server printed (first server start, 08:07):

```
swap guard: armed — server swap (VmSwap of this process and its descendants) +512 MB over baseline, system swap +4096 MB as a backstop
swap guard: baseline 0.00 GB (server swap), 0.27 GB of swap free — less than its +512 MB threshold, so this source cannot trip unless swap frees up
swap guard: baseline 0.26 GB (system swap), 0.27 GB of swap free — less than its +4096 MB threshold, so this source cannot trip unless swap frees up
```

| step | number |
|---|---|
| `goinfer-serve` download | 55,587,079 B in 2.26 s |
| server start to first answer on `/v1/models` (includes fetching `demo:1.5b`) | 32 s (08:06:54 to 08:07:26): 1.0 GiB q4_k_m download ≈ 27 s, transcode to a `.giw` sidecar 3.2 s (1,155 MB more on disk), load 18 ms |
| curl `/v1/chat/completions`, temperature 0 | 200, **7.33 s**; prompt 43 tok, completion 138 tok; `timings`: ttft 699 ms, decode 6,629 ms (≈20.8 tok/s) |
| `openai` 3.68.0 (venv; `pip install` 11 s) | same request 6.70 s, `prefill_reused_tokens=42`; streamed request first chunk 0.52 s |
| opencode v2.5.1 download | 134 MB tarball, 3.6 s |
| opencode, small request (session title) | 463 prompt tokens, ttft 18.8 s (attempt 1), 19.1 s (attempt 2); it ran at the same time as the big request |
| **opencode, first agent request** (`usage` as logged by `-log-requests`) | **prompt_tokens = 7,169**, completion 49, **ttft 156.3 s**, total 161.9 s, reused 0 |
| opencode attempt 2 (server restarted with `-lenient-tool-calls`) | prompt_tokens = 7,169, completion 75, ttft 154.6 s, total 163.3 s |
| `goinfer-serve check` (08:15:04 to 08:16:05) | exit 0, "9 of 11 checks passed (2 skipped)"; chat streamed TTFT 0.49 s, 21.3 tok/s; long prompt (~2000 words) TTFT 37.16 s, 7.3 tok/s |
| server peak RSS during the 7,169-token prefill | VmHWM 1.99 GB, VmSwap 0 kB, ≈450% CPU, load average 7.4 |

**Dead end (two attempts): the agent makes no edit.** Task: a one-line bug in `add.go` ("Add subtracts. Fix it."), `opencode run --standalone --auto`. Both times the model (Qwen2.5-Coder-1.5B q4_k_m, int4, CPU) answered with one fenced JSON block naming a tool opencode had not offered (`"name": "subprocess"`, then `"name": "python"`), opencode printed it as text and exited 0, and `add.go` was unchanged. `-lenient-tool-calls` did not help, as its help text predicts (the name must be a supplied tool). The README does warn that only one checkpoint (Qwen2.5-7B on an 8 GB CUDA card) is measured to hold up under an agent; on this CPU-only machine I did not try a 7B (a 7,169-token prefill on the 1.5B already takes 2.6 minutes).

Friction:
- 08:07 **Wanted and absent**: the README has no curl or `openai` example; it points to `docs/server.md`. I guessed the OpenAI shape and the model id (the server prints the id in its banner and at `/v1/models`, which was enough).
- 08:07 **Guessed**: any `api_key` string is accepted when no `-api-key` is set. Right.
- 08:08 **Wanted and absent**: how to point opencode at it. The README points to `docs/integrations/`; inside the allowed sources there is nothing. My config (provider `@ai-sdk/openai-compatible`, `baseURL` `http://127.0.0.1:8080/v1`) came from prior knowledge and worked first try.
- 08:09 **Error (confusing text)**: the banner says "prefill path: batched shape (… one weight stream for the whole prompt) — describes weight streaming, not throughput; this path is single-threaded" while the server ran the prefill at ≈450% CPU.
- 08:11 **Error (mismatch)**: `goinfer-serve check` reports "tools, harness-scale … ok … among 12 tools" for this model, and `goinfer-chat models` says of the 0.5B "harness-scale (12 tools): skip — too small"; the real agent got no tool call from the 1.5B in two tries. The check passing did not predict the agent working.
- 08:11 README says "A coding agent's first request is about 11,000 tokens"; opencode v2.5.1's was 7,169.
- 08:07 The swap guard's own banner says it "cannot trip" on this machine (swap free 0.27 GB is below both thresholds). True and honest, but it means the guard is inert here.
- 08:10 **Swap movement, recorded without stopping**: pswpout 327780 → 335631 (+7,851 pages ≈ 31 MB) some time between 08:07 and 08:10:18, system swap used 220 → 250 MB. The server's own VmSwap stayed 0 kB and no further pageouts came in the next 4 minutes, so I read it as a small movement (rule 2's last sentence), not as the stop condition. That is my reading of the rule.

## C. Embed it (08:16:18 to 08:17:05)

`embed/main.go`, exactly 40 lines: `tokenizer.Load` → `chat.DetectFor` → `decoder.Load(path, Options{Quant: "int4"})` → `Template.Render` → `Tokenizer.Encode` → `Model.Generate` with `StopIDs: tmpl.StopIDs(tk)` → `Tokenizer.Decode`. Written from pkg.go.dev only (doc comments lifted from source).

| step | number |
|---|---|
| `go version` | go1.27.0 linux/amd64 (README: "Requires Go 1.27+") |
| README's `go get …/decoder@latest …/tokenizer@latest` | 15.89 s, added goinfer v0.27.0 |
| `go build` (cold build cache) | 9.43 s, **compiled on the first try**, binary 17.2 MB |
| run on the cached `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`, same question | **8.98 s** wall, exit 0, correct answer, peak RSS 1,085 MB, nothing on stderr |
| swap | pswpout unchanged |

Friction:
- 08:16 (mine) first `go` call failed on my typo `GOFLAGS=-modcacheRW`.
- 08:10 **Wanted and absent**: the README says `apps/examples/embed/main.go` "is a complete 40-line program" but does not show it, and I may not open the repo. The `Generate` doc on pkg.go.dev names it as `examples/embed/main.go`, a different path from the README's.
- 08:10 **Guessed**: that `Generation.Err` is a method ("check Err after the range loop"); that `Render("", turns)` with an empty system string is right; that `Options{Quant: "int4"}` matches the CLI default. All compiled and ran.
- 08:17 Observation, unexplained: at temperature 0 my program's answer names the function `reverseString`; the server's answer for the same model and question named it `reverse`. I did not chase which default differs (system prompt, head quant).
- 08:17 The library read (and would have written) a `.giw` sidecar beside the `.gguf` without saying so; here the server had already made it.
- 08:16 `go.mod` lists goinfer as `// indirect` until `go mod tidy` (ordinary Go behaviour after `go get` before the import exists).

## D. Run bigger than my hardware (08:17:19 to 08:21:50)

**Did the tool tell me before the machine did: no.** (On the command the tool itself told me to run. `goinfer-chat fit`, if you know to ask it first, does say so in under a second.)

Model: `gpt-oss-20b` (the README's own example of a model too big for 16 GB), 11.3 GiB MXFP4 GGUF; the machine had about 10.3 GiB available.

| step | number |
|---|---|
| `df -h /` before | 46 GB free |
| `goinfer-chat-0.5b pull gpt-oss-20b` | 11.3 GiB in **219.95 s** (52.9 MiB/s), sha256 verified; prints "run it: goinfer-chat-0.5b --model <path>" |
| swap during the download | pswpout 335631 → 344318 (+8,687 pages ≈ 34 MB), swap used 250 → 284 MB (recorded, not stopped: before any load) |
| `goinfer-chat-0.5b fit <gguf>` | 0.84 s, exit 1, refusal text below |
| plain run, the command `pull` printed, plus `--temp 0 -p …` | started 08:21:17; **no refusal, no swap guard line**; killed by my watchdog at 08:21:50 |
| what it did in those 33 s | printed "loading + quantizing…", then "stream-weights: transcoding gpt-oss-20b-MXFP4.gguf → ….giw (int4, one-time — minutes + ~model-size on disk)…"; wrote a 12.32 GB temp sidecar (free disk 34 GB → 23 GB) |
| pageouts | at 08:21:48, pswpout 344318 → 394236 (**+49,918 pages ≈ 195 MB in one second**); system swap used 284 → 482 of 511 MB; the process's own VmSwap 12 MB, VmHWM 2.47 GB |
| swap after | 469 of 511 MB used |

`fit` output (verbatim, path shortened):

```
cpu     NOT PLANNED @ int4
        load …/gpt-oss-20b-MXFP4.gguf: decoder: gpt-oss-20b-MXFP4.gguf needs ~10.98 GiB resident at quant int4 + 6.01 GiB KV + 4.58 GiB reading the checkpoint (the .gguf pages the build holds mapped at once) + 0.11 GiB heap beside it = 21.68 GiB; this machine currently has 10.33 GiB of memory available (budget 7.23 GiB = 70% of that).
  Loading it would page to swap rather than run, so it was NOT loaded.
  Re-run goinfer-serve with -stream-weights: it caches the model as a sidecar .giw once, then pages weights out of it on demand instead of holding them all resident.
  Or run a smaller model.
  Set GOINFER_NO_FIT_GUARD=1 to load anyway if this machine really fits it
cuda    no memory probe available (driver/device not found) — skipped
```

**Stopped by rule 2** at the first pageouts. Because of the stop, the README's and `fit`'s advice (`goinfer-serve -stream-weights -weight-cache …`) was **not attempted**: dead end by the stop rule, not by a failure of that path. I do not know whether the plain run would have refused after finishing the transcode; the machine paged out first.

Friction:
- 08:21 **Error**: the plain `--model` run of a model `fit` calls "NOT PLANNED" does not refuse up front. It first writes a model-sized sidecar (12.3 GB, 31 s of heavy disk writes), and the pageouts came during or right after that write. `fit` and the load disagree about what happens first.
- 08:21 **Error**: the killed run (SIGTERM) left an orphan `gpt-oss-20b-MXFP4.int4.cpu-amd64.v19.<pid>-<hex>.tmp.giw` of 12,317,608,571 bytes beside the model. I deleted it by hand.
- 08:21 **Wanted and absent**: the disk cost stated before writing. "~model-size on disk" is printed as the write starts; nothing checks or states free space. Here it took a quarter of the free disk.
- 08:21 **Wanted and absent**: `fit` is not in the README (found in `--help`). `pull` of a model larger than this machine's memory printed only "run it:", with no word that it will not fit, although `goinfer-chat models` describes it as "bring -moe-cache-experts or -stream-weights".
- 08:21 `fit` priced a 16,384-position context (6.01 GiB of KV) that I had not asked for; the header says `ctx=16384` without saying where it came from.
- 08:21 `goinfer-chat` prints no `swap guard` line at all; only the server does. The README says `-stream-weights` "applies to `goinfer-serve`; `goinfer-chat` holds all weights resident", yet the chat binary printed "stream-weights: transcoding…".

## E. Control: Ollama (08:22:34 to 08:33:45)

Ollama v0.40.22 from its GitHub release tarball, no sudo, unpacked in the work folder; `HOME` and `OLLAMA_MODELS` (empty, 0 entries) inside the work folder; `OLLAMA_HOST=127.0.0.1:11435`. Same question, model `qwen2.5-coder:0.5b` (Ollama's default tag).

| leg | Ollama | goinfer (A) |
|---|---|---|
| download: tool | 1,681,162,041 B in 32.3 s, extract 3.2 s (2.5 GB unpacked) | (one file) |
| download: model | `ollama pull` 10.04 s (380 MB on disk) | (inside the binary) |
| **download leg total** | **45.5 s** | **12.65 s** (689 MB) |
| start a daemon | 0.34 s | none |
| **run leg** | **7.96 s** wall (`ollama run … --verbose`, stdin closed) | **5.03 s** |
| load | 0.80 s | 0.149 s |
| prompt | 43 tokens, 0.21 s (207 tok/s) | not reported separately |
| decode | 358 tokens, 6.94 s, **51.60 tok/s** | 193 tokens, **39.9 tok/s** |

Not like for like, and stated as such: Ollama ran its default sampling and a Q4_K_M file, goinfer ran greedy on a baked-in int8int8 model; the answers had different lengths (358 vs 193 tokens), so the run legs measure different amounts of decoding. Per token Ollama was faster here (51.6 vs 39.9 tok/s); end to end goinfer was faster on both legs. One run each, on one machine, with swap nearly full during E.

Friction:
- 08:23 (mine, peer tool) attempt 1 of `ollama run` hung for 10 minutes with no output: it was reading my harness's open stdin. `goinfer-chat -p` under the same stdin had not waited. Killed at 08:33:37; attempt 2 with `</dev/null` worked.
- 08:34 **Swap movement, recorded**: pswpout 394236 → 401761 (+7,525 pages ≈ 29 MB) at some point between 08:22 and 08:34, swap used 469 → 503 of 511 MB. I did not sample finely enough to say whether it was during Ollama's download, its idle hang or its run; the scenario had finished when I read it.

## F. Show it a screenshot (08:34:02 to 08:36:00)

Model: `qwen3.5-0.8b` (`goinfer-chat models` calls it the one for "reading a screenshot or a simple picture with no GPU"). The images are two 800×480 PNGs I drew with Pillow (`mkimg.py`): a fake terminal with a failing test (27,766 B, sha256 dc763b95…) and a fake disk-usage dialog (14,532 B, sha256 6baa794c…). Not real screenshots: the desktop was locked and not mine to capture.

Server: `goinfer-serve -model <dir>/Qwen3.5-0.8B -log-requests`; started in 2 s (transcode to a 419 MB sidecar 1.0 s, load 18 ms). Its guard lines: "swap guard: baseline 0.00 GB (server swap), 0.00 GB of swap free — less than its +512 MB threshold, so this source cannot trip unless swap frees up" and "baseline 0.54 GB (system swap), 0.00 GB of swap free — less than its +4096 MB threshold…". `/v1/models` reports `"vision": true`.

Requests: OpenAI chat completions, one `image_url` data URI plus one text part, streamed, temperature 0, max_tokens 96 (`f_vision.py`). TTFT is the client's time to the first content chunk; the server's `ttft` is beside it.

| # | image | question | **TTFT (client)** | ttft (server log) | total | prompt tok | reused | server's vision line |
|---|---|---|---|---|---|---|---|---|
| 1 | shot1 (first time) | What text is shown…? Which test failed? | **5.79 s** | 5,756 ms | 9.95 s | 401 | 0 | "encoded a 27766-byte image in 2.275s … a resend of it will skip this" |
| 2 | shot1, byte-identical | How many seconds did the lexer test take? | **3.47 s** | 3,449 ms | 5.99 s | 398 | 0 | "reused the cached encode of this image" |
| 3 | shot2 (different) | Which category uses the most disk space, and how many GB? | **5.78 s** | 5,756 ms | 8.88 s | 402 | 0 | "encoded a 14532-byte image in 2.253s" |
| 4 (extra) | shot1 and request 1's exact question again | | 3.67 s | 3,648 ms | 7.84 s | 401 | 0 | "reused the cached encode" |

| other | number |
|---|---|
| `pull qwen3.5-0.8b` | 1.6 GiB in 47.48 s (≈37 MiB/s), every file sha256 verified |
| server peak RSS | VmHWM 1.88 GB, VmSwap 0 kB |
| pageouts during the four requests | none (pswpout 403282 throughout); +1,521 pages during the pull before it |

The answers were right: request 2 "0.18s", request 3 "Videos (52 GB)" with all three bars read correctly, request 1 transcribed the log lines until max_tokens cut it.

Friction:
- 08:35 A resend of the same image saves the tower's 2.3 s and nothing else: `prefill_reused_tokens` is 0 on all four requests, including request 4, which was byte for byte request 1. The ~3.5 s that remains is the ~400-token prompt read again ("prefill path: sequential" in the banner).
- 08:35 **Guessed**: the OpenAI `image_url` data-URI shape (the README says images work on the OpenAI endpoint and points to `docs/multimodal.md`). Right first time.
- 08:35 `goinfer-chat models` says "about 1 GB resident … plus the vision tower: about 0.35 GB"; measured peak RSS was 1.88 GB.
- 08:35 The sidecar `.giw` (419 MB) is written beside the model directory, in its parent folder, unannounced beyond the transcode line.
- 08:34 (good) the pull message "nothing was published until the whole set was" verified, and the banner line "Qwen3.5 vision … tower (CPU) loads on first image" made the first-image cost predictable.

---

## Friction log, in time order

| time | scn | tag | entry |
|---|---|---|---|
| 08:06 | A | Guessed | one-shot flag `-p` (README shows only the REPL form) |
| 08:06 | A | Wanted and absent | a short `--help`; the full one carries internal task ids, a commit id and a machine name |
| 08:07 | B | Wanted and absent | a curl / `openai` example in the README |
| 08:07 | B | Guessed | model id and that any API key string works |
| 08:07 | B | (note) | swap guard states it "cannot trip" on a machine with 511 MB of swap |
| 08:08 | B | Wanted and absent | an opencode recipe inside the README (it links to `docs/integrations/`) |
| 08:09 | B | Error | banner says the prefill path "is single-threaded"; observed ≈450% CPU |
| 08:10 | B | (swap) | +7,851 pages paged out, swap used +30 MB, server VmSwap 0; not stopped |
| 08:11 | B | Error | agent attempt 1: fenced JSON naming an unsent tool, no edit |
| 08:14 | B | Error | agent attempt 2 with `-lenient-tool-calls`: same; **dead end** |
| 08:16 | B | Error | `serve check` passes "tools, harness-scale" for a model the real agent got no call from |
| 08:16 | C | (mine) | `GOFLAGS` typo |
| 08:16 | C | Wanted and absent | the 40-line example shown in the README; two different paths named for it |
| 08:16 | C | Guessed | `Generation.Err()` is a method; empty system string; `Quant: "int4"` |
| 08:17 | C | (note) | library answer differs from server answer at temperature 0; unexplained |
| 08:21 | D | (swap) | +8,687 pages during the 11.3 GiB download; not stopped |
| 08:21 | D | Wanted and absent | `fit` in the README; a will-not-fit warning from `pull` |
| 08:21 | D | Error | plain load of a "NOT PLANNED" model transcodes 12.3 GB to disk instead of refusing; +49,918 pages paged out; **stopped by rule 2** |
| 08:21 | D | Error | 12.3 GB orphan `.tmp.giw` left after SIGTERM |
| 08:21 | D | Wanted and absent | free-disk check or a stated size before the sidecar write |
| 08:23 | E | (mine) | `ollama run` waited 10 minutes on an open stdin |
| 08:34 | E | (swap) | +7,525 pages some time in E; swap 503/511 MB |
| 08:35 | F | Guessed | `image_url` data-URI request shape |
| 08:35 | F | (note) | identical resend reuses the image encode only; `prefill_reused_tokens` 0 |
| 08:35 | F | (note) | documented ~1.35 GB resident, measured 1.88 GB peak RSS |

## Swap and disk record

| time | pswpout | system swap used (of 511 MB) | event |
|---|---|---|---|
| 08:05 | 327780 | 220 | baseline |
| 08:06 | 327780 | 220 | after A |
| 08:10 | 335631 | 250 | during B agent prefill |
| 08:17 | 335631 | 250 | start of D |
| 08:21:05 | 344318 | 284 | after the 11.3 GiB pull |
| 08:21:48 | 394236 | 482 | D plain load, stop |
| 08:22 | 394236 | 469 | start of E |
| 08:34 | 401761 | 503 | end of E |
| 08:35 | 403282 | 503 | after F pull; unchanged through F's requests |
| 08:36 | 403282 | 511 | end |

The +512 MB swap-growth stop could never fire on this machine (511 MB of swap in total); the pageout counter was the only live stop condition. Free disk never went below 23 GB (D, 08:21); 49 GB free at the end.

## What is left in the work folder

Kept: this report, `notes.md` (raw running notes), `logs/` (every command's output, the release JSON, the README as fetched, both help texts), `pkgdoc/` (the pkg.go.dev pages), my programs (`embed/`, `b_openai.py`, `f_vision.py`, `mkimg.py`, `watch.sh`, `agent/run_oc.sh`, `agent/proj/`), `img/`, `venv/`, `gopath/`, `bin/goinfer-serve`.
Deleted: every downloaded model and sidecar (`cache/goinfer`), `bin/goinfer-chat-0.5b` (it contains a model), Ollama and its models, the opencode binary and tarball.
