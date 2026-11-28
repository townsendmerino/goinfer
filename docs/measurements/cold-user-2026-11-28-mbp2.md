# Cold-user run, goinfer v0.25.0, mbp2, 2026-11-28 (measurement record, not polished)

## Contamination note

I am a Claude session (Sonnet 5.5) started by the project's coordinator. I have not read the goinfer source tree, its docs/ or its git history on this machine. A checkout exists at ~/tmcode/goinfer. Claude Code loaded its CLAUDE.md and CLAUDE.local.md into my context at session start, because that is how this session was launched. They contain the maintainer's rules (machines, guards, benchmark rules, a table that says mbp2 is CPU only). I did not use them to pick commands, but I cannot claim I forgot them. The harness also auto-attached the current branch name and recent commit titles (merge commits about pointer receivers, idioms), unread by me and irrelevant to the task.

What I knew beforehand: general knowledge of GGUF, OpenAI/Anthropic API shapes, Ollama and the Go toolchain. I had no pre-existing knowledge of this project's flags or APIs. The task file named the allowed sources, and I stayed inside them: the GitHub README (raw main, which may be newer than the v0.25.0 tag), the release API and assets, `--help` and error text, and pkg.go.dev. **I used pkg.go.dev for scenario C. Its text is doc comments lifted from source.** The README links to docs/*.md and apps/examples/embed/main.go. I did not open any of them, because only the README itself was allowed.

Machine state that contaminates numbers:
- ~/.cache/goinfer already held the 0.5B model from an earlier run. The first `pull` said "done in 0s". I then set `XDG_CACHE_HOME` to a folder under the work dir to get a true cold fetch, and all numbers below use that folder.
- Swap was already nearly full before I began: 474 of 511 MB used. The swap guard's system-swap baseline therefore printed 0.50 GB. Growth of more than 512 MB was impossible, so the pageout counter was the only usable stop signal.
- Another Claude session may have been running on the box. I did not measure load.

Environment: mbp2, Kubuntu (Linux amd64), CPU only (no NVIDIA), 8 logical CPUs, 15.8 GB RAM, `/` was 128 GB with 22 GB free at start. Swap guard: `grep pswpout /proc/vmstat` was **195285 at start and 195285 at the end. There were zero pageouts in the whole run.**

## Versions

| binary | `--version` |
|---|---|
| goinfer-serve-linux-amd64 | `v0.25.0 (d0da204c4b7a)`, backends: cpu cuda, go1.27.4 |
| goinfer-chat-linux-amd64 | `v0.25.0 (d0da204c4b7a)`, backends: cpu cuda, go1.27.4 |
| Go toolchain | go1.27.0 linux/amd64. The goinfer module resolved to v0.25.0 and aikit v1.78.0. |
| python openai SDK (venv) | 3.60.0 |
| Ollama (control) | 0.40.19 (linux-amd64.tar.zst from GitHub releases) |
| claude (Claude Code) | 2.1.332. It was present, and it was never run successfully (see B). |

Both binaries' sha256 matched `checksums.txt`. I did not run `gh attestation verify`.

## Friction log (timestamps are PST, 2026-11-28)

Tags: **Guessed** (I had to guess), **Wanted and absent**, **Error**. "OK" entries are not friction and are kept for context.

```
11:40:40 [START] baseline swap: SwapTotal 524284 kB, SwapFree 38328 kB, pswpout 195285
11:40:56 [A] OK: README read; serve+chat linux-amd64 downloaded (1.8 s + 1.6 s); sha256 match; --version works; `goinfer-chat models` read.
11:41:03 [A] Wanted and absent: nothing in `pull` output says the file was already cached from an earlier run; it prints "done in 0s - sha256 verified". Clear enough, but note it (contamination).
11:41:26 [A] OK: cold pull 8.6 s (0.47 GiB); `-p` answer in 7.9 s wall; 338 tok at 50.2 tok/s; CPU; 0 pageouts.
11:41:26 [A] Guessed: README's first-run is `./goinfer-chat-1.5b-...` (a 1.8 GB single file) or `pull`. I chose `pull qwen2.5-coder-0.5b` + `--model <path> -p`, and it worked at once. The path to pass is printed by pull ("run it:").
11:41:26 [A] Wanted and absent (minor): `--version` says "backends: cpu cuda" on a box with no NVIDIA card. The auto line later says "cuda is built in, but no CUDA device answered", which is accurate.
11:41:37 [B] OK: serve started in <6 s. Printed "swap guard: baseline 0.50 GB (system swap)" and "swap guard: baseline 0.00 GB (server swap)".
11:41:37 [B] Guessed: README's example is `goinfer-serve -web -model ...`, and I wasn't sure of the flag style. The `-model` and `-addr` single-dash forms worked.
11:41:54 [B] OK: openai python SDK against /v1: non-stream and stream both worked first try (base_url http://127.0.0.1:8080/v1, any api_key). /v1/messages (Anthropic shape) worked with curl, x-api-key: x.
11:41:54 [B] Wanted and absent: the server warns "no -api-key set - any web page open in your browser can silently send requests". Fair, but nothing in README's quickstart says whether `x` is accepted as a key when none is set; it is.
11:42:07 [B] Error (harness, not goinfer): I tried `claude -p "..." --dangerously-skip-permissions` with an isolated HOME, a dummy ANTHROPIC_AUTH_TOKEN and ANTHROPIC_BASE_URL pointed at goinfer. This session's permission classifier DENIED the command ("Undermining Oversight"). I did not retry or work around it. The agent-CLI half of B therefore has no result. I did not try opencode and did not install any agent.
11:42:07 [B] Guessed: README sends agent recipes to docs/integrations, which I could not open under the rules. So I did not know the intended env vars. What I tried was my own guess.
11:42:17 [C] Guessed: README's "Use it as a library" has a `go get` line plus a link to apps/examples/embed/main.go (unreadable under the rules). pkg.go.dev's Index of package decoder is a huge flat list (hundreds of functions) and the package doc is not first. Finding decoder.Load took one grep on the saved page. Model.Generate takes token ids ([]int), so I also needed tokenizer.LoadGGUF, tok.Encode, chat.Detect and tpl.Render. The README does say "resolve the checkpoint's own template with chat.Detect", which is what led me to chat.
11:42:29 [C] Wanted and absent: the Meta struct for chat.Detect needs ChatTemplate and HasToken. I found `tok.ChatTemplate()` and `tok.Has` on pkg.go.dev by searching. No single "load a gguf and chat" helper is evident from pkg.go.dev.
11:43:22 [C] OK: 38-line main.go builds and runs: 1.5 s wall, prints "Hello! How can I assist you today?".
11:43:22 [C] Guessed: the README says the `go get ...decoder ...tokenizer` line is enough for every other package in the same module. I ran a second `go get .../chat@latest` anyway as a precaution (9 s), so I never tested the claim.
11:43:22 [C] Error-ish: plain `decoder.Load` printed to stderr "stream-weights: transcoding ... (one-time - minutes + ~model-size on disk)..." then "cache ready (459 MB) in 1 s", and wrote a 459 MB .giw sidecar beside the .gguf. A library user who never asked for stream-weights gets a message that sounds alarming and a surprise file in the model cache dir. I worked out from the context that this is the default sidecar path, but the log wording is the confusing part.
11:43:28 [D] START: plan pull gpt-oss-20b (12.1 GB), `fit`, then `goinfer-serve -stream-weights -weight-cache 6 -model <gguf>` exactly as README shows.
11:47:54 [D] OK: pull gpt-oss-20b took 4m24s for 12.1 GB (about 46 MB/s, sha256 verified). Disk free dropped from about 22 GB to 11 GB.
11:48:04 [D] OK: `goinfer-chat fit <gguf>`: "cpu NOT PLANNED @ int4 ... needs ~28.38 GiB ... budget 9.19 GiB ... Re-run goinfer-serve with -stream-weights". A clear refusal with a fix.
11:48:04 [D] Wanted and absent: `fit` is chat's subcommand, but its advice names goinfer-serve. README says -stream-weights applies to serve and chat holds all weights resident, so it is consistent, just a trip across binaries.
11:49:04 [D] Error (attempt 1): serve refused: "refusing to transcode gpt-oss-20b-MXFP4.gguf - projected sidecar size ~14.1 GB exceeds 10.8 GB free on this disk (a half-written sidecar on a full disk is worse than refusing up front); free some space and retry, or pass -direct-load". The refusal was clean: no file written, nothing broken, exit before load. This is a good guard.
11:49:04 [D] Wanted and absent: the README says -stream-weights caps memory near -weight-cache, but says nothing about needing a sidecar roughly 1.2x the checkpoint size on disk in addition to the download (12.1 GB + 14.1 GB = 26 GB for this model). The 12 GB model plus a 14 GB sidecar needs about 26 GB of free disk, and this box had 22 GB.
11:49:04 [D] DEAD END: attempt 2 would need 3.3 GB more free disk. The most I could reclaim inside my work dir was about 1.5 GB. `-direct-load` would load about 11 GB against a 9.19 GiB budget, which means swapping, which the swap rule forbids. I deleted the gguf.
11:49:09 [E] OK: Ollama 0.40.19 installed without sudo. https://ollama.com/download/ollama-linux-amd64.tgz now redirects (307) to a github.com release asset, and the asset is .tar.zst (1.65 GB; needs zstd; the tarball is only the CPU-capable build with bundled libs). Unpacked into the work dir, OLLAMA_MODELS and OLLAMA_HOST set to my own values.
11:50:03 [E] Guessed: I ran `ollama pull` a few seconds before `ollama serve` was ready ("could not connect to a running Ollama instance"). My own race, not a defect.
11:50:23 [E] OK: `ollama pull qwen2.5-coder:0.5b` 397 MB in 10.4 s. Same prompt, temperature 0, seed 1: 321 tokens, load 0.81 s then 0.001 s, 51.5 and 52.2 tok/s.
11:51:14 [F] OK: `pull qwen3.5-0.8b` in 45.9 s (a bf16 checkpoint directory, not a GGUF). Serve started in about 10 s and wrote a 419 MB .giw sidecar on first load ("one-time - minutes", really 1 s).
11:52:13 [F] OK: a PNG sent as an OpenAI image_url data URI. See numbers. The answers were about the screenshot and roughly right: T1 read "main.go / 3 tests passed, 1 failed"; T2 said the button is red, which is correct.
11:52:13 [F] Wanted and absent: on the second turn (same image in the history, new question) the server logged "vision: reused the cached encode of this image", so the 1.4 s image encode was skipped. But `prefill_reused_tokens` was 0 and prefill time did not drop (4.35 s against 4.14 s on turn 1), so none of the 245-token prefix was reused from the KV cache. The README's "session reuse: on (4 conversations kept prefilled)" banner line did not apply to this vision turn on the CPU path. I do not know whether that is intended.
11:52:13 [END] pageouts at the end: 195285 (unchanged). Swap used at the end: 474 MB (unchanged).
```

## Numbers

| scenario | what | result |
|---|---|---|
| A | cold `pull qwen2.5-coder-0.5b` (q4_k_m, 0.47 GiB) | 8.6 s |
| A | `goinfer-chat -p "Write a Go function that reverses a string." --temp 0`, CPU | 7.9 s wall, 338 tok, 50.2 tok/s (reported by the binary) |
| A | nothing to first answer, total | about 16.5 s from a downloaded binary (pull 8.6 s + run 7.9 s), not counting the 1.8 s binary download |
| B | serve start to ready | under 6 s |
| B | chat completion "Say hi in 5 words", 0.5B | 0.39 s wall; prefill 231 ms, decode 155 ms (9 tokens) |
| C | program size | 38 lines (gofmt clean; under 40) |
| C | `go get` of decoder+tokenizer (cold module cache) | 24 s; `go get .../chat` 9 s |
| C | run | 1.5 s wall including a one-off 459 MB sidecar transcode |
| D | `pull gpt-oss-20b` | 4 m 24 s for 12.1 GB; the load was refused (disk), so there is **no run** |
| E | Ollama 0.40.19, same question, temp 0, seed 1 | 321 tok at 51.5 / 52.2 tok/s; load 0.81 s |
| E | goinfer, same question | 338 tok at 50.2 tok/s. **Not a ratio:** different files (469 MiB vs 397 MB), single runs, no A B B A interleave, and other load on the box was unknown. |
| F | turn 1 (image + question) | prefill 4143 ms (245 tok, including a 1.397 s vision encode), decode 120 tok in 5.5 s, 9.67 s wall |
| F | turn 2, same image carried in history, new question | prefill 4351 ms (380 tok), `prefill_reused_tokens` 0, 7.97 s wall |
| F | same request as turn 1, sent again | prefill 2740 ms, encode cache hit; 8.1 s wall |

Scenario reach: A done. B half done (OpenAI SDK and Anthropic-route curl worked; the agent CLI was blocked by the harness). C done. D dead end (disk), and it was never run. E done. F done.

## What this record cannot say

- Swap-guard behaviour under real pressure: nothing ever swapped, so the guard never had to act. The `swap guard: baseline` lines recorded: 0.50 GB (system swap) and 0.00 GB (server swap) on every serve that loaded.
- Whether the README's -stream-weights claim holds on this box. Scenario D stopped before any load.
- Whether `GOINFER_NO_FIT_GUARD` or `-direct-load` would have worked; I did not try either, for the swap-rule reason above.
- No claim about goinfer against Ollama beyond "similar on one CPU single run".
- Claude Code as an agent against goinfer: untested.
