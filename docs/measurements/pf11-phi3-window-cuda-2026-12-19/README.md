# Phi-3-mini-4k's 2,047-token window on CUDA (PF11, 2026-12-19)

goinfer gives a Phi-3-mini-4k GGUF that omits its sliding window the 2,047 tokens the model was trained with, since #1939. The
[first record](../pf11-phi3-window-2026-12-18/README.md) measured that on Metal only. This one asks the same on CUDA: are the replies right, and
what does the window cost? Measurement only; no product code changed.

**Arms.** A: the commit before the merge, `c785ff1ae` (no window). B: the merge, `e6dd2e1dd` (window). C: B with `--kv f16`.

**Machine.** RTX 2070 SUPER, 8 GB, driver 620.70.06, with a desktop session on the card; Ryzen 9 5900XT, boost on, memory at 2,133 MT/s. go1.27.2. `--backend cuda
--quant q4k --ctx 4096`, greedy, seed 1. `Phi-3-mini-4k-instruct-q4.gguf` from local NVMe (sha256 `8a83c7fb9049…ff2edef`).

## Replies

The same question over a longer and longer text ([`untimed.log`](untimed.log)):

| prompt tokens | A, no window | B, window |
|---:|---|---|
| 864 | sensible | the same text |
| 2,595 | 48 newlines | "The text above provides an overview of the forward-architecture baseline for a tokenizer in a multi-GPU environment…" |
| 3,244 | digits | "The text above discusses the forward-architecture baseline for a token decoder, focusing on the decoding process on different GPU backends…" |
| 3,843 | digits and newlines | "The forward-architecture baseline for `decoder/fwd.go` shows that most models run on GPUs, but some models run on CPUs or WebGPU…" |

The three timed prompts of about 3,900 tokens say the same: A answers all three with digits and fragments, B and C with a description
of the document. C was not asked the questions in the table. The window does not make every reply clean: among six follow-up answers at about 2,550 tokens, B (f32)
broke off mid-sentence in two ("the rationale behind each family' Writes:"), and C repeated a phrase in one. B's two are the model's own replies ("Two broken follow-ups" below).

## Speed

Served, A B C C B A, a fresh server a cell, three prompts of each size, 64 new tokens. Medians of 6; no cell was void (load at start 1.2 to 1.5,
no swap), and a prompt's two readings in one arm differ by at most 1.2% ([`timed.log`](timed.log)).

| | A, no window | B, window | B ÷ A | C, window and f16 | C ÷ A |
|---|---:|---:|---:|---:|---:|
| first token, about 512 tokens, s | 0.222 | 0.240 | 1.083 | 0.236 | 1.066 |
| first token, about 3,890 tokens, s | 2.356 | 2.436 | 1.034 | 2.242 | 0.952 |
| decode at 512, tok/s | 121.6 | 118.4 | 0.973 | 121.7 | 1.000 |
| decode at about 3,890, tok/s | 74.2 | 80.9 | **1.090** | 87.1 | **1.173** |

Every pair of every cell points the same way as its median, except decode at 512 in C, which does not differ from A. A uses f16 KV, so B ÷ A mixes two changes: the window,
and the f32 KV that `--kv auto` picks with it. C ÷ A is the window alone.

Two clients at once (A B B A, 128 new tokens each, medians of 6) and a copy of Go code with `--spec ngram` (A B B A, 210 tokens):

| | A, no window | B, window | B ÷ A |
|---|---:|---:|---:|
| two clients, about 500-token prompts, tok/s together | 62.0 | 59.8 | 0.963 |
| the later first token, s | 3.08 | 3.21 | 1.043 |
| two clients, about 2,600-token prompts, tok/s together | 43.0 | 39.4 | 0.917 |
| the later first token, s | 4.45 | 4.91 | 1.104 |
| `--spec ngram`, decode tok/s | 264.3 | 126.1 | **0.477** |

## Memory and KV

| | A, no window | B, window | C, window and f16 |
|---|---:|---:|---:|
| KV type | f16 (`auto`) | f32 (`auto`) | f16 |
| KV rows a conversation holds | 4,096 | 2,559 | 2,559 |
| conversations resident (4 asked for) | 2 | 2 | 4 |
| KV in the plan | 3.13 GiB | 4.00 GiB | 3.88 GiB |
| peak GPU memory, serving | 5,874 MiB | 6,550 MiB | 6,422 MiB |
| peak host memory, the served cells | 7.0 GB | 8.1 GB | 5.3 GB |

Host memory includes the saved copies of long prompts: 1,844 MiB for a 2,595-token prompt in f32, 912 to 960 MiB in f16.

## Fast paths

- **Lost with the window: `--spec ngram`.** Every request falls back to plain decode, at any prompt length, with no message: the startup line still
  says "speculative: n-gram". On Metal that cost nothing. Here it halves the speed of a copy (A accepts 182 of 206 drafts). The text is the same.
- **Refused: `--kv i8`.** "int8 KV on CUDA does not cover sliding-window layers yet". Without the window it loads, with 4 conversations.
- **Narrower: the prompt passes.** Up to 512 rows a pass, against 2,048.
- **Not lost: the step for several conversations at once.** The window removes it on Metal. On CUDA a `q4k` model with 32-weight activation blocks never had it, so both
  arms serve one generation at a time, and the two-client cost above is the cost of the single requests.
- **Kept:** the fused prompt attention and the fast prompt path, and reuse. With prompts of 2,530 to 2,604 tokens, a follow-up reuses all but 15
  tokens in B and C, and its first token comes in about 0.1 s, as in A ([`paths.log`](paths.log), untimed).

In every arm a 510-token prompt takes 1.23 to 1.33 s to its first token and a 513-token prompt 0.22 to 0.24 s: the fast `q4k` prompt path starts at 512 tokens.
It is why the first client of some two-client rounds waits a second. The window has no part in it.

## Two broken follow-ups: the model's own, not the reuse

Both came after the conversation passed 2,559 positions, where a windowed layer starts to overwrite its oldest rows, so reuse was the suspect. The two conversations (three turns each,
prompts of 2,475 to 2,604 tokens, 40 new tokens, greedy, f32) were replayed with each turn's log-probabilities, untimed: as served, cold (a fresh server a turn), with every position kept
(`--windowed-kv=false`), with `--exact-prefill`, and on the CPU (f32, exact prefill, no reuse: other kernels, the same weights and window).

| compared with the served replies | turns with the same tokens | where they differ |
|---|---|---|
| every position kept, with reuse | 6 of 6 | nothing; every reported log-probability is equal too |
| cold | 5 of 6 | a near tie at token 15 of one follow-up ("-" by 0.03 against a newline by 0.11) |
| the CPU, cold | 4 of 6 | the same near tie (by 0.03 against 0.02), and one at token 9 of a first turn (by 0.03 against 0.06) |

- **The broken words are in the CPU's replies too,** at the same tokens: "the rationale behind each family' Writes:" and "the recurrent hybrid architecture Qwen3-5 Written in a formal…". The model
  gives " Writ" a probability of only 13% and 6% there, and it is still its first choice.
- **Reuse adds nothing:** with `--exact-prefill`, reused and cold are bit-identical. On the default path they differ slightly, and the reused replies are no further from the CPU's than the cold ones.
- The second conversation's middle turn, in full, the same served, cold and on the CPU: "The second main point of the document is a speculation on a recurrent hybrid architecture, Qwen3-5.33b with
  D1noara, as a recurrent speculation".

So the f32 replies are the model's own (a 3.8B model at 4 bits), and the reuse is sound. **f16 was replayed the same way:** keeping every position changes nothing, and reused and cold pick the same tokens. But
f16 leaves the f32 CPU reply in all five turns whose prompts match, three times where the CPU is clear (it gives f16's choice 0.25 to 2.0 less log-probability than its own). Whether that matters needs a gate.
Files: [`reuse/`](reuse/).

## `--spec ngram` on a windowed model now costs nothing

Checked on `main` at `618abe391` (with #1943 and #1944), untimed, `--quant int4 --ctx 4096`, the flag off and on. A `q4k` Phi-3 cannot show it, because it never batches here.

- **Gemma 3 1B** (512-token window) batches without the flag. With it, the startup says "n-gram asked for, not used (a sliding attention window cannot be rolled back)", and everything else it prints about
  memory, slots and concurrency is the same: 4 conversations of 4,096 positions, 4 generations at once. Two clients' replies overlap in both (160 tokens each, interleaved), with the same text.
- **Spark 2.5 1.7B** (512-token window, a thinking block) serves one generation at a time with and without the flag, so it says nothing about batching. Its thinking is cut at the same point in both: at `max_tokens` 16,
  48, 120 and 400 the thinking, the answer and the token counts are equal.

Files: [`spec-unused/`](spec-unused/).

## What follows

- The window is right on CUDA: without it the replies past the window are unusable, and with it decode at depth is faster.
- **The f32 KV is the avoidable part of the cost.** With f16 the only cost left here is 14 ms on a 512-token prompt, and twice as many conversations fit. `auto`
  keeps f32 because the sliding-window quality gate missed its bar at 8,000 keys on another family. This model has 4,096 positions and attends to
  2,047, so that cell cannot describe it. f16's quality was not checked here beyond nine long replies that read sensibly; changing `auto` needs a fidelity gate on this model first.
- `--spec ngram` could say at startup that a windowed model does not use it. (It does since #1943 and #1944; checked above.)
- llama.cpp's current release does not add the window to this file. `7eb23840e` (August 2024), the reference of the first record, did; v1.2.0 and the `llama-server` in Ollama
  0.40.24 run it with full attention and break down at 3,244 tokens as goinfer did
  ([fit checks](../peer-refresh-v0.27.0-2026-12/x86-fit-checks/fit-checks.log)).

**Files.** [`cuda-window.py`](cuda-window.py) (all the cells), [`paths.py`](paths.py) (speculation and reuse), [`kvi8.log`](kvi8.log), and the raw cells in `*.json.gz`. The prompts are
those of [`pf10-steel-vs-fused-gate-2026-12-18`](../pf10-steel-vs-fused-gate-2026-12-18/README.md). `untimed.log` passed `--kv int8`, a spelling the flag does not take; `kvi8.log` is the real check.
