# The expert staging buffer: reset it, extend it to the scales, or delete it

**Status:** registered 2026-12-10, before any timed cell; run the same day, 09:48 to 09:55 PST. **By the rule below the
staging buffer is deleted:** staging was slower in every round at both cache settings.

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

## Result

R is the median over rounds of D's decode seconds divided by the arm's; above 1, the arm is faster than no staging.

| setting | misses a decode token | arm | median seconds, 64 tokens | tok/s | R | rounds the arm was faster |
|---|---|---|---|---|---|---|
| serve's slot plan (82 slots) | 15.4 | D | 1.4875 | 43.0 | | |
| | | S | 1.5026 | 42.6 | 0.991 | 0 of 10 |
| | | A | 1.5001 | 42.7 | 0.991 | 0 of 10 |
| `-moe-cache-slots 24` | 123.6 | D | 2.8633 | 22.4 | | |
| | | S | 3.0352 | 21.1 | 0.943 | 0 of 10 |
| | | A | 3.0368 | 21.1 | 0.944 | 0 of 10 |

- Neither S nor A helps: no setting reaches R ≥ 1.00 for either.
- **Arm A was the same path as S.** A native stack has no scale stacks (the scales are inside the blocks), so A staged the same
  bytes as S, and A against S (0.999 and 1.002, rounds from 0.98 to 1.01) reads as the run's own noise. The registered question
  about staging the scales is not answered by this load.
- Staging added about 15 µs a missed expert at 82 slots and 22 µs at 24 (a miss uploads about 2.5 MB).
- **Valid.** 10 rounds counted at each setting, none void; every cell generated the warm-up's tokens; the measured cells missed
  the same number of times; D staged no byte, and S and A staged 7.6 GB (82 slots) or 53.1 GB (24 slots) a cell. The 1-minute
  load stayed between 1.9 and 3.4, and the box swapped nothing out during the run.

**Provenance.** The test binary (go1.27.2, linux/amd64, sha256 `bc079e8481695e73`) is commit `0099294cf`, the reset, with
`instrument.patch.txt`, which applies to that commit. NVIDIA driver 620.70.06. Checkpoint
`~/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf` (9,138,716,608 bytes, local NVMe), greedy. Raw: `raw/run.log` (the
night runner's header dropped, home paths shortened to `~`) and `raw/stage-*.json`, one per setting.

**Not checked:** an unpinned Inkling 2 `.giw` as the source, whose stacks do keep separate scales (with the buffer deleted it
uploads as it did after its first calls before), other GPUs and hosts, and a cold page cache (every timed cell ran with the
file cached).
