- **Fixes in KV reuse and MoE expert paging.** A resident KV slot no longer reuses rows it holds as plain tokens for
  positions where a new request places an image, which made the reply ignore that image. In the pread pool mode for MoE
  experts, a failed re-read of an expert from disk no longer leaves that expert computing with another expert's weights.
  After a programming error in a batched decode step that a caller recovers, the batcher no longer decodes a token for
  the generation that failed.
- **A q4k model loaded from bytes is priced as the int8 weights it uploads.** `decoder.LoadGGUFBytes` (the embedded chat
  build, `demo/agent`) closes the file it builds from, so the Metal and CUDA builds cannot upload Q5_K/Q6_K projections as
  the file's native blocks; the fit plan subtracted those savings anyway. Such a load is now priced higher, by the
  int8-minus-native difference per Q5_K/Q6_K projection (about 3 MB for a 4096x4096 Q6_K one), so a load at the edge of
  its device budget that was admitted before may now be declined or get a smaller context. On CUDA the same load
  previously failed its resident build ("blocks are unreadable"); it now builds with int8 weights.
