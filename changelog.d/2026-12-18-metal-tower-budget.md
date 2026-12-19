- **On Metal, Whisper's decoder is no longer kept off the GPU by its own encoder's memory.** When free memory, not the
  fixed share of RAM, was the limit, the memory guard counted an audio encoder already on the GPU twice, so the decoder
  could stay on the CPU with room to spare. No memory limit changed.
