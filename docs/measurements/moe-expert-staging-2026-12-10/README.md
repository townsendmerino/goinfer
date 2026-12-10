# The expert staging buffer: reset it, extend it to the scales, or delete it

**Status:** registered 2026-12-10, before any timed cell. Not run.

**Question.** On a load whose expert stacks are a pageable file mapping, is decode faster when a missed expert goes through the
page-locked staging buffer (`backend/cuda/resident_cache.go:cudaResident.dmaExpertSlot`) than when it is uploaded straight from
the mapping? Until this change the buffer's offset was reset only on an error, so it filled in the first calls and nearly every
later upload went straight from the mapping.

**Arms** (one load, one process; all three give the same tokens and the same cache misses):

- **D**, no staging: every piece uploads from the mapping. This is what the code did after its first calls.
- **S**, the offset reset on every call: the weights go through the buffer, the scales from the mapping.
- **A**, as S and the scales through the buffer too. The buffer is already sized for them. A scale copy from the mapping may wait
  behind the weight copy queued before it, which would take S's gain away.

**Load.** An RTX 2070 SUPER 8 GB, 16 cores, 62 GB of RAM. Inkling-2-Mini UD-Q2_K_XL, its native expert blocks, from NVMe:
`-backend cuda -quant int4 -direct-load -moe-cache-experts` with `--native-experts` and serve's KV choice. Two cache settings:
serve's own slot plan, and `-moe-cache-slots 24` (more misses a token).

**Design.** One warm-up cell, then 10 rounds, alternating D S A and A S D; a cell is a 128-token prompt and 64 timed decode
tokens. A round with a cell started above a 1-minute load of 8.0 is listed, not counted and run again (20 rounds at most). Built
from `instrument.patch.txt` on this branch's fix; run by `run.sh` under the exclusive timing lock; about 15 minutes.

**Metric,** per staged arm X and per setting: R = median over rounds of (D's decode seconds / X's), W = rounds where X was faster.

**Rule.** X **helps** if a setting has R ≥ 1.02 with W ≥ 9 and no setting has R < 0.99. X **does not help** if no setting has
R ≥ 1.02 and none has R ≥ 1.00 with W ≥ 9. A over S is read the same way.

| outcome | action |
|---|---|
| A helps, and A helps over S | the weights and the scales are staged; the offset resets |
| S helps, A does not help over S | the offset resets (as in this branch) |
| neither S nor A helps | the staging buffer is deleted |
| anything else | parked: the reset ships without auto-merge, the maintainer decides |

**Void run:** a cell's tokens differ from the warm-up's, the measured cells' miss counts differ, arm D staged a byte, or S or A
staged none.
