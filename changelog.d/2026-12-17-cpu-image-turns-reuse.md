- **An image conversation on the CPU reuses its prefix.** With no GPU backend, a Qwen image turn (Qwen2.5-VL, Qwen3-VL,
  Qwen3.5) now runs on a cached session that knows which image each placeholder run holds: a resend or a later turn reuses
  the rows through the image instead of re-reading the whole prompt, and runs the vision tower only for an image past them
  (`usage.prefill_reused_tokens` reports it). On the Gated-DeltaNet hybrids (Qwen3.5) the session keeps a copy of the
  recurrent state where the next turn will part from the prompt, or at its end with that row's logits, so a byte-identical
  resend prefills nothing. In `goinfer-serve` a follow-up
  that leaves the image in an earlier message still reads the prompt again from the image on: the server places the image in
  the newest user turn, so its rows move.
