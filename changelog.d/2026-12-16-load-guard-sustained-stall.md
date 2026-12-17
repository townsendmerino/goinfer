- **On Linux, a load is aborted for memory pressure only when the stall is sustained.** The load-time guard now judges
  the kernel's pressure stall over the last 30 seconds since it armed, not 10, at the same thresholds. A trip now needs
  3 seconds of full stall within 30 seconds after the guard armed. A burst of a second or two during the build no longer
  aborts the load: the CUDA expert cache's pinned allocation for `gemma-4-26b-a4b` on an 8 GB card caused one with nothing
  swapped. The swap trips are unchanged. This was the maintainer's decision of 2026-12-16.
