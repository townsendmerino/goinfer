- **On Linux, the serving swap guard no longer counts swap to zram as disk swap.** On a machine with zram beside a swap
  partition, another process swapping to zram (compressed RAM) made a healthy server refuse every request for about a
  minute. The guard now reads the swap partitions' own I/O counters and use, and its startup line names them. Memory
  pressure (PSI) still trips it, and every threshold is unchanged. A swap file beside zram cannot be told apart, so its
  I/O rates still include zram.
