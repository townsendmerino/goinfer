- **Fixes in KV reuse, MoE expert paging, the decode batcher and q4k pricing.** A resident KV slot no longer reuses rows
  it holds as plain tokens for positions where a new request places an image, which made the reply ignore that image. In
  the pread pool mode for MoE experts, a failed re-read of an expert from disk no longer leaves that expert computing with
  another expert's weights. After a programming error in a batched decode step that a caller recovers, the batcher no
  longer decodes a token for the generation that failed. A q4k model loaded from bytes (`decoder.LoadGGUFBytes`: the
  embedded chat build, `demo/agent`) is now priced as the int8 weights its Metal or CUDA build actually uploads, not as the
  file's Q5_K/Q6_K blocks it can no longer read. Such a load is priced higher, by about 3 MB for each 4096x4096 Q6_K
  projection, so a load at the edge of its device budget that was admitted before may now be declined or get a smaller
  context. On CUDA the same load previously failed its build ("blocks are unreadable"); it now builds with int8 weights.
