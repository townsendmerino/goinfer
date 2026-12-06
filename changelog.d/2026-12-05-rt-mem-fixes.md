- **Fixes in KV reuse and MoE expert paging.** A resident KV slot no longer reuses rows it holds as plain tokens for
  positions where a new request places an image, which made the reply ignore that image. In the pread pool mode for MoE
  experts, a failed re-read of an expert from disk no longer leaves that expert computing with another expert's weights.
  After a programming error in a batched decode step that a caller recovers, the batcher no longer decodes a token for
  the generation that failed.
