# goinfer v0.26.0 — cold-user run on mbp2 (Kubuntu, Intel i5-8257U, 15.5 GB RAM, CPU only) — 2026-12-07

## Contamination note

- **Who ran this:** a Claude session, model **Claude Sonnet 5.5** (`claude-sonnet-5-5`), running as a Claude Code background job started by the project maintainer's side. It is not a human stranger.
- **What the harness loaded at start:** the session's working directory was `~/tmcode/wgpu`, a git repository. The harness put that repo's git status into my context, including recent commit subjects that name goinfer ("docs: add RecordSteps handoff brief for goinfer", "docs: goinfer caller-side decode analysis (read-only)", "feat: ComputePassEncoder.RecordSteps — batched single-crossing dispatch recording"), and the git user's name. The list of available skills also included one-line descriptions of `goinfer-close-out` and `goinfer-coordinator` (they mention task docs, background sessions on "the Mac, nobara and mbp2", Gemini reviews and release tagging). I did not load or open either skill. No CLAUDE.md content and no memory file content appeared in my context. I did not open any file under `~/tmcode`, `~/goinfer-work`, `~/goinfer-relaunch` or `~/cold-user-*`.
- **Accidental exposure:** my first baseline command (`ps aux --sort=-%cpu | head -8`) printed the command line of a running coordinator Claude session. That command line names `~/goinfer-relaunch/coord-restart-2026-11-13.md` and says mbp2 had rebooted. I did not open that file.
- **Prior knowledge of goinfer:** none that I can identify, beyond the context listed above. Everything about goinfer's usage below comes from the v0.26.0 README, the release notes (release API `body`), `--help`/error text, and pkg.go.dev (C only).
- **pkg.go.dev:** used in scenario C for `decoder`, `chat` and `tokenizer`. Its doc comments are lifted from the source. The `decoder.Model.Generate` comment points to `examples/embed/main.go`, which I did not open.
- **Outside the allowed sources:** to install the agent CLI and the peer tool, I read the GitHub release APIs of `anomalyco/opencode` (`sst/opencode` redirects there) and `ollama/ollama`. They were used only to find asset URLs. I wrote the opencode provider config from general knowledge, not from goinfer's `docs/integrations`.
- **Machine state that could affect the numbers:**
  - Uptime 12 days. Load average 0.06 at 10:03 and 2.09 at 10:29 (the 2.09 is mostly my own runs).
  - Running at the same time: a long-lived Claude coordinator session (`claude --resume … --remote-control coordinator --model claude-opus-5-5`), Claude daemon and bg-spare processes, and plasmashell. 5 users were logged in.
  - Memory at start: 15833 MB total, 5030 MB used, 10802 MB available.
  - **Swap was already full at baseline: 510 of 511 MB used, `pswpout 312501`.** The ">512 MB swap growth" stop rule could therefore never fire on this machine, so pageouts (`pswpout`) were the only working guard.
  - Disk at start: 21 GB free on `/`.
- **Cold start:** every goinfer, go, pip and ollama command ran with `XDG_CACHE_HOME` set to a new, empty folder under `~/gi-cold-2026-12-07/cache/<scenario>`. I slipped once: the first `goinfer-serve --help` ran without it, which only printed the default cache path. Ollama ran with `HOME` and `OLLAMA_MODELS` inside the work directory. `OLLAMA_MODELS` held 0 entries at start. Go used `GOPATH` inside the work directory.
- **Time zone:** all times are Pacific (PST).

## Release installed

- Tag **v0.26.0**, "goinfer v0.26.0 — structured output for real schemas, faster Phi-3, Mellum GGUFs fixed", published 2026-11-29T15:58:04Z. I read it from `api.github.com/repos/townsendmerino/goinfer/releases/latest` at 10:04. There are 31 assets.
- All downloaded assets passed `sha256sum -c` against `checksums.txt`.

### `--version` of every binary used

```
goinfer-chat-0.5b-linux-amd64 v0.26.0 (7786a59e9bc9)
backends: cpu cuda
go: go1.27.4 linux/amd64
embedded: tier=0.5b quant=int8int8 (baked at build time; --quant has no effect on this binary)

goinfer-serve-linux-amd64 v0.26.0 (7786a59e9bc9)
backends: cpu cuda
go: go1.27.4 linux/amd64

goinfer-chat-linux-amd64 v0.26.0 (7786a59e9bc9)
backends: cpu cuda
go: go1.27.4 linux/amd64

opencode v2.4.5
ollama version is 0.40.21   (client; "could not connect to a running Ollama instance" before serve was started)
go version go1.27.0 linux/amd64
Python 3.14.4; openai 3.65.0 (venv); Pillow (venv, latest at 10:27)
```

## Summary

| scenario | reached? | result |
|---|---|---|
| A. Try it | yes | 17.25 s download (684 MB), 0.61 s run to the correct answer |
| B. Point my tools at it | yes; **stopped by the swap rule** after the agent's request | curl and the openai package worked first time. opencode worked but answered wrongly after a 286 s prefill. Agent's first request: 459 prompt tokens (title call). First agent turn: **7160 prompt tokens**. pswpout +2 in attempt 1 (download) and +59 in attempt 2 (agent run). |
| C. Embed it | yes (2nd attempt) | 39-line program, correct answer, 1.36 s run |
| D. Bigger than my hardware | **dead end (disk)** | **The tool told me first: yes.** `fit` refused before loading. `-stream-weights` refused because its 14.1 GB sidecar would not fit on disk. `pull` had no disk check; my watchdog killed the 14.4 GB pull. |
| E. Control (Ollama) | yes | 28.6 s + 6.1 s extract + 11.0 s model pull; cold run 1.34 s, **wrong answer ("Sydney")**; warm run 0.16 s, correct |
| F. Screenshot | yes (2nd attempt; attempt 1 **stopped by the swap rule**, +209 pages during transcode) | TTFT 6.19 s (new image), 3.78 s (same bytes, new question), 8.05 s (different image); all three answers correct |

Dead ends: D (disk). Swap-rule stops: B attempt 1, B at the end, F attempt 1.

---

## A. Try it: from nothing to an answer

Asset chosen: `goinfer-chat-0.5b-linux-amd64`. The README calls it "runtime **and** model in one file — no download, no install".

| leg | start | end | wall | notes |
|---|---|---|---|---|
| download | 10:04:13 | 10:04:35 | **17.25 s** (curl) | 684,495,111 bytes; checksum OK; then `chmod +x` |
| run | 10:04:44.4 | 10:04:45 | **0.61 s** (`/usr/bin/time`) | `-p "What is the capital of Australia? Answer in one sentence."` → `The capital of Australia is Canberra.` |

- The run used 680 MB maxrss. Stderr:

  ```
  backend: cpu (auto: cuda is built in, but no CUDA device answered)
  mapping weights…
  loaded 24-layer model (hidden 896, vocab 151936) in 144ms [backend=cpu decode=cpu (int8int8)]
  chat template: chatml
  [7 tok, 16.4 tok/s]
  ```

- pswpout went 312501 → 312501 (+0).
- Nothing → answer took about 32 s of wall clock, including reading the release page by hand.

## B. Point my tools at it

The server was `goinfer-serve-linux-amd64 -model demo:1.5b -ctx 16384`. I chose `-ctx 16384` because the README says agent recipes use it. `demo:1.5b` resolved to `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` q4_k_m.

**Attempt 1 (10:05:08):**
- The 1.0 GiB fetch took about 25 s. The transcode to a 1155 MB `.giw` sidecar took 2 s.
- The server was serving by 10:05:35.
- pswpout went 312501 → **312503** during the download and transcode, so I stopped the scenario under rule 2. The server's own VmSwap was not checked in attempt 1. pswpout then moved +0 over 60 s of idle.

**Attempt 2 (10:06:58):** restart with the cached model. The server was serving after **0.57 s**.

Swap guard lines printed by the server:

```
swap guard (load): armed for …/qwen2.5-coder-1.5b-instruct-q4_k_m.int4.cpu-amd64.v18.giw: server swap (VmSwap of this process and its descendants) +512 MB over baseline, system swap +4096 MB as a backstop
swap guard: armed — server swap (VmSwap of this process and its descendants) +512 MB over baseline, system swap +4096 MB as a backstop
swap guard: baseline 0.54 GB (system swap)      ← printed only after the first request, not at startup
swap guard: baseline 0.00 GB (server swap)
```

| step | wall | prompt tok | completion tok | notes |
|---|---|---|---|---|
| curl, non-stream, temp 0 | 1.15 s | 41 | 7 | prefill 822 ms, decode 328 ms (from the response's `timings`). Correct. |
| `pip install openai` in venv | 11.09 s | | | openai 3.65.0 |
| openai, non-stream | 0.40 s | 41 | 7 | `prefill_reused_tokens=40`. Correct. |
| openai, stream ("Name three Go keywords.") | TTFT 0.24 s, total 3.31 s | | | `break`, `case`, `default` |
| opencode v2.4.5 download (133 MB tgz) | 2.95 s | | | static binary, no sudo |
| opencode request 1 (title generation) | 21.41 s | **459** | 3 | first request the agent sent |
| opencode request 2 (the agent turn) | **286.37 s** | **7160** | 20 | 12 tools, 32,036-byte body, stream |
| `opencode run` end to end | 289.36 s | | | answer: "The `main.go` file will print the value of the `main` variable to the console." **Wrong**: it prints `hello`. |

- **Prompt token count of the agent's first request (`usage`):** 459. That was opencode's title-generation call. The first request carrying the agent's system prompt and tools had **7160** prompt tokens.
- I got the `usage` values from a 40-line Python logging proxy (`progs/usage_proxy.py`, port 8081 → 8080), because the server log prints no per-request line.
- The 7160-token prefill ran at about 25 tok/s. The startup banner had said: `prefill path: batched shape (CPU forwardLayersN, one weight stream for the whole prompt) — describes weight streaming, not throughput; this path is single-threaded`.
- **Swap:** pswpout went 312503 → **312562 (+59 pages)** during the agent run. Server VmSwap was 0 kB and VmHWM 2.58 GB, so other processes were paged out. The server's swap guard did not trip and could not have: it watches server swap, and system swap was already full. **B stopped here under rule 2.**

## C. Embed it

- Wrote `progs/embed/main.go` (39 lines) from pkg.go.dev docs. It uses `tokenizer.LoadGGUF`, `decoder.Load(path, Options{Backend:"cpu", Quant:"int4"})`, `chat.Detect`, `Template.Render`, `Tokenizer.Encode`, `Model.Generate` and `Tokenizer.Decode`.
- Setup: `go mod init`, then `go get …/decoder@latest …/tokenizer@latest` (16.5 s), then `go build` (9.2 s). After `go get`, go.mod lists `goinfer v0.26.0 // indirect`.
- **Attempt 1** used `tokenizer.Load(path)` on the `.gguf` and panicked: `tokenizer.Load: parse …/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf: invalid character 'G' looking for beginning of value`. It took 1.17 s and reached 1.1 GB maxrss before failing. `Load` only reads tokenizer.json; the error does not mention `LoadGGUF`.
- **Attempt 2** used `tokenizer.LoadGGUF(path)` on the GGUF from B. It printed `The capital of Australia is Canberra.`

| measure | value |
|---|---|
| lines | 39 |
| go get | 16.50 s |
| build | 9.20 s |
| run (load + generate) | 1.36 s wall, 1,040,800 KB maxrss |
| pswpout | +0 |

## D. Run bigger than my hardware

**Did the tool tell me before the machine did? YES.** For memory, `goinfer-chat fit` refused the load in about 1 s, with no swap. For disk, `goinfer-serve -stream-weights` refused up front. `pull` did **not** warn about disk space.

- `goinfer-chat models` lists sizes and resident estimates. Too big for this machine: `gemma-4-26b-a4b` (14.44 GB) and `gpt-oss-20b` (12.11 GB).
- `fit gemma-4-26b-a4b` treats the short name as a path: `open config.json: no such file or directory`. `fit hf:…` would load (download) the checkpoint; there is no header-only fit.
- **10:14:45: `pull gemma-4-26b-a4b`** with 16.5 GB free. No disk-space check; the download started. My watchdog killed it at **4.97 GB free** at 10:20:03, after 11.1 of 13.4 GiB (36 MiB/s). Under rule 4 that is a dead end. I deleted the partial file.
- **10:20:14: `pull gpt-oss-20b`** finished in 5m15s with the sha256 verified. It left 4.9 GB free.
- **10:25:37: `goinfer-chat fit <gpt-oss gguf>`** refused, exit 1, pswpout +0:

  ```
  cpu     NOT PLANNED @ int4
          load …/gpt-oss-20b-MXFP4.gguf: decoder: gpt-oss-20b-MXFP4.gguf needs ~10.98 GiB resident at quant int4 + 6.01 GiB KV + 4.58 GiB reading the checkpoint (the .gguf pages the build holds mapped at once) + 0.11 GiB heap beside it = 21.68 GiB; this machine currently has 10.44 GiB of memory available (budget 7.31 GiB = 70% of that).
    Loading it would page to swap rather than run, so it was NOT loaded.
    Re-run goinfer-serve with -stream-weights: it caches the model as a sidecar .giw once, then pages weights out of it on demand instead of holding them all resident.
  ```

- **10:25:43, attempt 1: `goinfer-serve -stream-weights -weight-cache 6 -model <gguf>`** exited in about 2 s:

  ```
  stream-weights: refusing to transcode gpt-oss-20b-MXFP4.gguf — projected sidecar size ~14.1 GB exceeds 5.2 GB free on this disk (a half-written sidecar on a full disk is worse than refusing up front); free some space and retry, or pass -direct-load to skip the sidecar entirely
  ```

- **10:25:51, attempt 2:** the same command plus `-direct-load`, as the error suggests. The refusal was identical. `--help` for `-direct-load` says: "Ignored with -stream-weights, which always needs the sidecar's mmap". The error's advice contradicts the help.
- **Dead end (disk).** I deleted gpt-oss.

| measure | value |
|---|---|
| gemma-4-26b pull, killed | 5m18s, 11.1 GiB transferred, no disk pre-check |
| gpt-oss-20b pull | 5m15s, 12.11 GB |
| fit verdict | ~1 s, refused, 21.68 GiB needed vs 10.44 GiB available |
| stream-weights sidecar projection | 14.1 GB needed vs 5.2 GB free (larger than the 12.1 GB GGUF) |
| tokens produced | 0 |
| pswpout during D | +0 |

## E. Control: Ollama

- Ollama v0.40.21, `ollama-linux-amd64.tar.zst` (1.68 GB; needs zstd, which was present), installed under `tools/` without sudo.
- `ollama serve` ran with `HOME` and `OLLAMA_MODELS` inside the work directory; `OLLAMA_MODELS` started empty.
- The model was `qwen2.5-coder:0.5b`, the closest match to A's model. It is not like-for-like: Ollama's tag is q4_k_m, while goinfer's bundled 0.5B is int8int8.
- Ollama's log: "dropping integrated GPU; to enable, set OLLAMA_IGPU_ENABLE=1" (Iris Plus 645). CPU, 10.5 GiB available.

| leg | wall | notes |
|---|---|---|
| download, tool | 28.63 s | 1,678,084,821 bytes |
| extract | 6.11 s | 2.6 GB on disk |
| download, model (`ollama pull`) | 11.02 s | 380 MB |
| **download total** | **45.8 s** | (10:26:05.8 → 10:26:59.3 including serve start) |
| run, cold (`ollama run … "<question>"`) | **1.34 s** | `The capital of Australia is Sydney.` — **wrong** (default sampling) |
| run, warm | 0.16 s | `The capital of Australia is Canberra.` |

- Side by side with A: download 17.25 s vs 45.8 s, cold run 0.61 s vs 1.34 s.
- pswpout +0.

## F. Show it a screenshot

- **Model:** `qwen3.5-0.8b`. `goinfer-chat models` lists it as "box class S: reading a screenshot or a simple picture with no GPU".
- **Pull:** 10 files, 1.6 GiB, 36.0 s, every file sha256 verified.
- **Images:** two synthetic screenshots made with Pillow. I did not grab the real desktop.
  - `shot1.png`: a terminal showing a Go build error, 900×360, 16,911 B.
  - `shot2.png`: a bar chart, 800×500, 11,360 B.
- **Requests:** OpenAI `/v1/chat/completions` with an `image_url` data URI, `stream:true`, `temperature:0`, `max_tokens:120`. TTFT is measured client-side to the first content delta.
- **Attempt 1 (10:28:05):** startup transcoded a 419 MB `.giw` in 2 s. pswpout went 312562 → **312771 (+209 pages)**, so **F stopped under rule 2.** Server VmSwap was 0 and VmHWM 1.82 GB. pswpout moved +0 over 40 s of idle.
- **Attempt 2 (10:29:05):** the server was up in about 1 s. Results:

| # | image | question | TTFT (client) | server prefill | total | prompt tok | answer (abridged) |
|---|---|---|---|---|---|---|---|
| 1 | shot1.png (new) | What error does this terminal screenshot show? | **6.19 s** | 6153 ms | 8.51 s | 335 | undefined `parseConfig` at line 14:2 of `cmd/app/main.go` — correct |
| 2 | shot1.png (byte-identical resend) | Which file and line number does the error point to? | **3.78 s** | 3752 ms | 9.06 s | 333 | `main.go`, line 14 — correct (hit max_tokens) |
| 3 | shot2.png (different) | Which month has the highest value…? | **8.05 s** | 8019 ms | 11.72 s | 430 | Feb, 340 — correct |

Server log for the three requests:

```
vision: encoded a 16911-byte image in 2.262s (sha256 a9d180ac); a resend of it will skip this
vision: reused the cached encode of this image (16911 bytes, sha256 a9d180ac)
vision: encoded a 11360-byte image in 3.109s (sha256 0efcb5c8); a resend of it will skip this
```

- On the resend, the image encode was reused, but `prefill_reused_tokens` was 0. The 333-token LLM prefill still cost 3.75 s. The banner had said: "prefill path: sequential — this arch has its own per-token forward (no batched CPU prefill)".
- pswpout +0 in attempt 2. Server VmHWM 1.02 GB.

---

## Friction log (Pacific)

- 10:03 **Error** (machine) — baseline swap 510/511 MB used, pswpout 312501. The swap-growth guard cannot trigger on this machine; pageouts are the operative guard.
- 10:04 obs — latest release tag v0.26.0. The README's asset table maps the 4 binary kinds clearly.
- 10:04 **Guessed** — chose `goinfer-chat-0.5b-linux-amd64` for "nothing → answer".
- 10:04 obs — the banner explains the backend choice: "auto: cuda is built in, but no CUDA device answered".
- 10:05 **Guessed** — chose demo:1.5b with `-ctx 16384` for the server.
- 10:05 obs — `goinfer-serve --help` names the cache dir and says XDG_CACHE_HOME moves it. (I ran this one without XDG_CACHE_HOME; my slip.)
- 10:05 **Wanted and absent** — the banner says the CPU prefill path "is single-threaded" on an 8-thread CPU, with no hint how to change it.
- 10:05 **Error** (swap rule) — pswpout +2 during the demo:1.5b download and transcode. B attempt 1 stopped.
- 10:06 **Wanted and absent** — no `swap guard: baseline` line at startup; it appears only after the first request.
- 10:06 **Wanted and absent** — the swap guard's system backstop is "+4096 MB" over baseline. On a host with 511 MB of swap that is already full, it can never trip.
- 10:07 obs — curl and the openai package worked first time; responses carry `timings`.
- 10:07 **Guessed** — no agent CLI was installed and there was no node. Took opencode's static binary; wrote its openai-compatible provider config myself.
- 10:08 **Wanted and absent** — no per-request log line in the server, so I had to put a logging proxy in front to read the agent's `usage`.
- 10:12 **Error** — the agent's 7160-token prompt took 286 s to prefill on CPU, and the answer was wrong.
- 10:12 **Error** (swap rule) — pswpout +59 during the agent run, with server VmSwap 0. B stopped.
- 10:13 obs (my slip) — `pkill -f`/`pgrep -f` on the binary name killed my own shell twice.
- 10:13 obs — the `Generate` doc on pkg.go.dev points at `examples/embed/main.go`, which my rules forbid opening.
- 10:14 **Error** — `tokenizer.Load` on a `.gguf`: "invalid character 'G' looking for beginning of value". Fixed with `LoadGGUF`; the error could name it.
- 10:14 obs — after `go get`, go.mod marks goinfer `// indirect`.
- 10:14 **Wanted and absent** — `fit` does not accept the short names that `pull` and `models` use.
- 10:14 **Wanted and absent** — `pull` has no free-disk check; the gemma pull was killed by my watchdog at 4.97 GB free.
- 10:25 obs — `fit` refused gpt-oss-20b with a full memory breakdown and a pointer to `-stream-weights`. This is how the tool told me before the machine did.
- 10:25 **Error** — `-stream-weights` refused: the sidecar would take ~14.1 GB with 5.2 GB free. It was a clean up-front refusal. But the 12 GB `pull` had already succeeded, so I learned the sidecar size only after downloading.
- 10:25 **Error** — the error suggests `-direct-load`; with it, the refusal is identical, and `--help` says it is ignored with `-stream-weights`. Contradictory advice. D dead end.
- 10:26 obs — Ollama installed without sudo (1.68 GB tarball). Its cold answer was wrong ("Sydney").
- 10:27 obs — `pull qwen3.5-0.8b` by its short name worked, with the safetensors set verified.
- 10:28 **Guessed** — used synthetic screenshots, not the real desktop.
- 10:28 **Error** (swap rule) — pswpout +209 during the vision model's first start (transcode). F attempt 1 stopped.
- 10:29 obs — the vision encode cache works on a resend (`reused the cached encode`), but the LLM prefill is not reused, so the second TTFT is still 3.78 s.

The raw log with the same entries is `logs/friction.md`.

## Swap / pageout record

| time | pswpout | event |
|---|---|---|
| 10:03 | 312501 | baseline (swap 510/511 MB) |
| 10:04 | 312501 | after A |
| 10:05:35 | 312503 | B attempt 1, after demo:1.5b download and transcode → stop |
| 10:08:06 | 312503 | before opencode |
| 10:12:56 | 312562 | after opencode's 286 s request → B stop |
| 10:25 | 312562 | D (fit, two refused serve starts) |
| 10:27 | 312562 | E |
| 10:28:08 | 312771 | F attempt 1, first start with transcode → stop |
| 10:29:40 | 312771 | after F attempt 2 |

## Files

- `cold-user-2026-12-07-mbp2.md` — this report
- `logs/` — README and release-notes snapshots, release JSON, help text, server logs, curl/openai/opencode output, proxy usage log and the agent's request body, fit/pull/serve logs for D, Ollama logs, vision JSONL, pkg.go.dev text, `friction.md`
- `progs/` — `embed/` (main.go, go.mod, go.sum), `b_openai.py`, `usage_proxy.py`, `f_vision.py`, `make_images.py`
- `images/` — `shot1.png`, `shot2.png`
- `agent/` — the opencode config and sandbox
- `bin/` — goinfer-serve and goinfer-chat (non-model binaries)
- `venv/` — Python venv

**Deleted at the end:** every model download, the 0.5B bundled binary, the transcoded `.giw` sidecars, Ollama and its models, opencode, the Go module cache and the build cache. Free space on `/` is back to 21 GB.
