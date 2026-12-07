- **`serve`: batch lines wait in order and expire, and the job journal bounds a line.** Batch lines waiting for room in a
  model's queue are now admitted oldest first, and none waits past its batch's completion window (OpenAI's
  `completion_window`, else 24 hours, counted from the batch's creation). A line still waiting then ends expired: in the
  error file with code `batch_expired` (the OpenAI batch ends `"expired"`), or as an `expired` result counted in
  `request_counts.expired` (Anthropic). `-job-dir`'s journal now reads at most 16 MiB of any one line at startup: a longer
  line before the end of the file is refused as corruption, naming the file, the line and the bound, and a longer cut-off
  last line is dropped like any torn last line. A job record that would exceed the bound is journaled without its prompt
  token ids.
