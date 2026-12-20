# f16 KV for Phi-3-mini-4k with its window, on CUDA: the quality gate

**Status: AMBIGUOUS, parked (read 2026-12-19, "Result" below).** Registered 2026-12-19 15:31 PST, before any cell. A maintainer decision of 2026-12-19 asks for this gate, once the f32 follow-ups past the window were shown sound
([PF11 on CUDA](../pf11-phi3-window-cuda-2026-12-19/README.md), "Two broken follow-ups"). `--kv auto` does not change here, whatever this reads: that is the maintainer's call.

**Afterwards.** A maintainer decision later on 2026-12-19 made f16 this model's `--kv auto` on CUDA, over this reading and against the recommendation to keep f32. The grade does not change: the gate is
ambiguous, not passed ([the decision and what it buys](../../kv-precision-matrix.md), "Measured cost of the lossy cells").

**Question.** With its 2,047-token window, is Phi-3-mini-4k's f16 KV cache on CUDA as good as its f32 cache? `auto` gives every windowed family f32, because Gemma-3-4B missed the bar
at 8,000 tokens. Phi-3-mini-4k has 4,096 positions and attends to 2,047, so it cannot reach that cell. f16 halves a conversation's KV and decodes faster at depth.

**Model and path.** `Phi-3-mini-4k-instruct-q4.gguf` at `q4k`, loaded as serve loads it (the window added by the loader). The window is one token short of the flash-decode lane's 2,048-token floor, so both
arms decode on the exact attention path, as serving does.

**Cells,** each the ten texts of held-out set B and 64 scored positions:

| cell | prompt | what it covers |
|---|---:|---|
| 3,900 | one prompt | the cell the earlier gates used; far past the window, and the cache has wrapped |
| 1,900 | one prompt | all 1,964 positions inside the window |
| 2,560, follow-up | 2,500 tokens, then 40 one at a time (the previous reply), then 20 as a follow-up that reuses the cache | a reused cache scored from position 2,560 |

The largest cell ends at position 3,964, inside the model's 4,096.

**Reference.** The CPU backend with f32 weights (from the same file), f32 activations and exact attention (`TestPrefillGateReference`, row `P3M`), each cell's prompt in one cold pass. Neither arm
is a reference for the other. The November references for this row were read before the window, so all 30 are recomputed: the log must say 0 of 10 cached at each depth.

**Bar, each cell: the sliding-window f16 gate's, unchanged** ([KV4b, G4](../kv4-cuda-2026-10-21.md)), f16 against f32, both scored against the reference:
- (a) hard flips at most f32's + 2√(f32's);
- (b) mean agreement at least f32's less 1.0 point, and f16 at or above f32 on at least five of ten texts;
- (c) mean KL at most 1.10 × f32's.
- **Ambiguous, parked:** (b) within its last 0.2 point, or (c) from 1.05 to 1.10.

**Void unless:** the f16 arm's cache is f16 and half the bytes; its decode rows differ from f32's on every text; a second run of text 1 is bit-identical; no |K| or |V| reaches 32,752.

**Verdict.** PASS: all three cells pass. FAIL: any cell fails. Otherwise AMBIGUOUS. One pass, no extension, no second run, no subset read after the fact.

**Seen before this was written:** nine long f16 replies, all sensible, and the replay of two conversations on other texts, where f16 left the CPU's tokens in all five comparable turns, three of them not near ties.
No full-vocabulary figure for either arm with the window.

**What each verdict means.** PASS: evidence for `auto` = f16 on this model on CUDA, with its memory and speed (the PF11 record: 2 to 4 resident conversations, decode at 3,890 tokens 80.9 to 87.1 tok/s). FAIL or
AMBIGUOUS: f16 stays on request, and the record names the criterion.

**Cost.** The references about an hour of all CPU cores (64 minutes in November for one deeper-attending cell on an older CPU; shared lock), the gate about 8 minutes (exclusive lock). By day, untimed.

## Result (2026-12-19, 16:42 to 20:06 PST)

**AMBIGUOUS: two cells pass and the follow-up cell is parked, so the gate does not pass.** f16 stays on request.

| cell | (a) hard flips, f32 / f16 | (b) agreement, f32 / f16 | texts with f16 at or above f32 | (c) mean KL, f32 / f16 | ratio | verdict |
|---|---:|---:|---:|---:|---:|---|
| 3,900 | 0 / 0 | 98.91% / 99.06% | 9 of 10 | 0.000520 / 0.000501 | 0.963 | pass |
| 1,900 | 0 / 0 | 98.75% / 99.06% | 10 of 10 | 0.001044 / 0.000764 | 0.732 | pass |
| 2,560, follow-up | 0 / 0 | 98.75% / 99.38% | 9 of 10 | 0.000406 / 0.000434 | **1.071** | **ambiguous** (band 1.05 to 1.10) |

- The follow-up cell is parked on (c) alone; it meets (a) and (b). Its excess, 0.000029, is 3.1 standard errors above zero over the ten texts, so it is a small real cost there rather than noise.
  Its f16 mean KL is also the lowest f16 figure of the three cells: the ratio is high because f32's is lower still.
- No arm makes a hard flip in any cell.
- The follow-up cell differs from the others in length and in reusing the cache, so this does not say which of the two raises the ratio.

**The validity checks held in all three cells:** f16 bytes half of f32's; decode rows differ on all ten texts (630 rows); the repeated text is bit-identical over 64 rows; the largest |K| or |V| is 35.2
against a limit of 32,752. All 30 references were computed fresh (0 of 10 cached at each depth).

**Not covered:** other Phi-3 files or quants, follow-ups of other lengths, and free-running replies.

Run at cf600b481, driver 620.70.06, RTX 2070 SUPER. The `raw/` logs are each cell's full output. A cell that does not pass prints `--- FAIL`: the harness reports a parked decision cell that way.
