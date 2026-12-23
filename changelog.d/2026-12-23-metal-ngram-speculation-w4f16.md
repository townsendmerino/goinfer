- **Metal's n-gram speculation is tuned to the `W4F16` lane, and past 1,024 tokens it now gives plain decode's tokens.** The table that
  decides how many drafted tokens to check still held the older lane's costs, which made a check look dearer than it is. With the
  measured costs, edits of existing code ran 1.26x and 1.39x faster on Qwen2.5-Coder-1.5B int4 and 1.22x and 1.56x on the 0.5B; a plain
  copy ran 1% slower and a short summary 3% and 8% slower (Apple M1 Pro 16 GB, in process, 6 interleaved pairs each).
  Greedy n-gram speculation also held a mode that switched off the fast deep-context attention kernel for every sequence on the
  model, and could make its output differ from plain decode's. It no longer needs that mode: on an edit of 1,871 tokens on the 1.5B it
  went from 0.80x of plain decode's speed to 1.72x.
