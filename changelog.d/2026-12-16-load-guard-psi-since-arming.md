- **On Linux, memory pressure from before a load started no longer aborts it.** The load-time memory guard read the kernel's
  10-second pressure average. That average still holds the stall from whatever ran just before the guard armed, such as
  the page-cache pre-read of the model's own sidecar. So a load could be aborted at its first reading while nothing swapped:
  measured on `gemma-4-26b-a4b` on an 8 GB CUDA card. The guard now counts only the stall accumulated since it armed, over
  the same 10 seconds, at the same thresholds. The swap trips and the serving guard are unchanged. A stall burst during
  the load itself still trips as before. On CUDA, the MoE expert cache now fills its pinned copy by reading each expert
  from the model's `.giw` file with `pread` rather than through its memory mapping. Load time did not change measurably.
  These two changes were the maintainer's decision of 2026-12-16.
