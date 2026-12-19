# The Phi-3-mini-4k GGUF and its missing 2,047-token window (PF11, 2026-12-18)

Microsoft's released config for Phi-3-mini-4k gives it a 2,047-token sliding attention window. The GGUF measured here
(`Phi-3-mini-4k-instruct-q4.gguf`) has no window key, so goinfer ran it with full attention, and its replies broke down past
about 2,250 prompt tokens ([the measurement](../pf10-steel-vs-fused-gate-2026-12-18/README.md)). The question: is the missing window
the cause, and what does applying it cost?

Machine: Apple M1 Pro, 16 GB, AC power. goinfer at `main` `5b09781fd` plus the head-dim-96 prefill kernel in both arms; `--backend metal
--quant q4k --ctx 4096`, greedy, seed 1, the checkpoint on the internal SSD.

## The cause

The window forced to 2,047 and nothing else changed ([`forced-window.log`](forced-window.log)); the default and `--exact-prefill` prompt paths gave
the same text at every length.

| prompt tokens | before | with the window |
|---:|---|---|
| 864, 1,583, 1,771, 1,909 | sensible | the same text |
| 2,247 | sensible | "The document outlines an exploratory analysis of the forward-architecture baseline tokenizer's performance…" |
| 2,595 | 48 newlines | "The text above provides an exploratory analysis of the forward-architecture baseline for a tokenizer in a multi-GPU environment…" |
| 3,244 | gibberish | "The text above discusses the forward-architecture baseline for a token decoder, focusing on the CPU-only decoding process…" |

llama.cpp `7eb23840e`, which applies the same window to the same file, is sensible at all four lengths tried: 864, 2,247, 2,595 and 3,244
([`lcpp-window.log`](lcpp-window.log)). Its greedy tokens at 2,595 and 3,244 are the reference of `TestPhi3GGUFWindow_real`.

## What it costs

Served, A B B A, A without the window and B with it ([`served.log`](served.log), [`served-cells.json`](served-cells.json),
[`two-client-cells.json`](two-client-cells.json)). Medians.

| | without | with | with ÷ without | pairs better with it |
|---|---:|---:|---:|---|
| first token, 512 tokens, s | 1.539 | 1.605 | 1.043 | 2 of 6 |
| first token, about 3,890 tokens, s | 13.224 | 12.751 | 0.964 | 6 of 6 |
| decode at 512, tok/s | 35.35 | 35.60 | 1.007 | 4 of 6 |
| decode at about 3,890, tok/s | 27.09 | 27.08 | 1.000 | 3 of 6 |
| sampled decode, tok/s | 35.85 | 36.57 | 1.020 | 3 of 6 |
| two clients at once, tok/s together | 27.12 | 25.33 | 0.934 | 0 of 6 |
| two clients, the later first token, s | 2.92 | 6.52 | 2.232 | 0 of 6 |
| peak memory, MB | 7,471 and 7,328 | 5,905 and 5,858 | | |

- The 512-token prompt is shorter than the window and runs the same kernels in both arms. Its cells differ between runs of one arm by as much
  as between the arms, so the 1.043 is not a cost.
- Two clients lose because Metal's step for several conversations at once has no form for a sliding window, so a windowed model serves one
  generation at a time, whatever the prompt length.
- `--spec ngram` does not run on a windowed model: each request falls back to plain decode, and the startup line still says "speculative:
  n-gram". Here that costs nothing: a 281-token copy of code takes 7.9 to 8.0 s in both arms, with speculation accepting 240 of 287 drafts
  in the arm that runs it ([`spec-and-near-ties.log`](spec-and-near-ties.log)).
- Not measured: CUDA, where `--kv auto` keeps f32 KV for a windowed model instead of f16 and `--kv int8` is refused.

## What still works, and the limits

- **Follow-up turns reuse the conversation.** Two conversations, prompts of 2,448 to 2,618 tokens: each follow-up reuses all but about 12 tokens
  and its first token comes in 0.10 to 0.31 s, against 0.26 to 0.28 s without the window
  ([`window-test-and-reuse.log`](window-test-and-reuse.log)). With three conversations on two slots, every turn re-read its prompt: one
  saved prompt takes 816 to 936 MiB of the 1,638 MiB snapshot budget. The replies matched a cold server's, 3 of 3.
- **The CPU path agrees with the reference.** Teacher-forced on llama.cpp's 48 tokens at 2,595 and 3,244 prompt tokens, 46 of 48 match in each;
  the four others are near-ties, 0.000 to 0.126 logits apart. Without the window 2 and 1 of 48 match. The test's first rule, that the first four
  tokens match, failed on the 0.000 tie ("exploratory" against "overview") and was replaced after that result by "every disagreement is a
  near-tie".
- **Near the end of the context** (about 3,890 tokens, three documents) the replies are sensible on the default path, on `--exact-prefill` and on
  llama.cpp with the window. One default reply holds a garbled word ("underginasg") that the exact path's does not
  ([`long-replies.log`](long-replies.log)). A fourth arm, `--kv f32`, stopped after two documents when the swap guard tripped.
- **An old `.giw` whose source declared a window of 0** cannot be told from one whose source declared nothing, and gets the window too.
