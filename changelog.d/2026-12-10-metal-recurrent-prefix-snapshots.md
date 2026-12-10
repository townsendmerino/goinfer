- **Metal takes and restores prefix snapshots for recurrent models.** With `--kv-host-bytes` on, a Gated-DeltaNet, Mamba-2
  or short-conv (LFM2/LFM3) model's cold prefill is now cut at the preamble, last-message and Keep points and snapshotted
  there, as on CUDA, so a later request that parts after one of them restores it instead of prefilling from zero. Before,
  Metal took none for these models. Models without recurrent state are unchanged.
