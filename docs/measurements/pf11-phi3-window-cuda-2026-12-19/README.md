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
broke off mid-sentence in two ("the rationale behind each family' Writes:"), and C repeated a phrase in one.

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

## What follows

- The window is right on CUDA: without it the replies past the window are unusable, and with it decode at depth is faster.
- **The f32 KV is the avoidable part of the cost.** With f16 the only cost left here is 14 ms on a 512-token prompt, and twice as many conversations fit. `auto`
  keeps f32 because the sliding-window quality gate missed its bar at 8,000 keys on another family. This model has 4,096 positions and attends to
  2,047, so that cell cannot describe it. f16's quality was not checked here beyond nine long replies that read sensibly; changing `auto` needs a fidelity gate on this model first.
- `--spec ngram` could say at startup that a windowed model does not use it.
- llama.cpp's current release does not add the window to this file. `7eb23840e` (August 2024), the reference of the first record, did; v1.2.0 and the `llama-server` in Ollama
  0.40.24 run it with full attention and break down at 3,244 tokens as goinfer did
  ([fit checks](../peer-refresh-v0.27.0-2026-12/x86-fit-checks/fit-checks.log)).

**Files.** [`cuda-window.py`](cuda-window.py) (all the cells), [`paths.py`](paths.py) (speculation and reuse), [`kvi8.log`](kvi8.log), and the raw cells in `*.json.gz`. The prompts are
those of [`pf10-steel-vs-fused-gate-2026-12-18`](../pf10-steel-vs-fused-gate-2026-12-18/README.md). `untimed.log` passed `--kv int8`, a spelling the flag does not take; `kvi8.log` is the real check.
