- **Five families that ran on the CPU on some GPU backend now load resident there.** `docs/hardware-matrix.md` lists
  GPT-2 as resident on CUDA (it already was on Metal), Kimi K2 on Metal (it already was on CUDA and WebGPU; Metal's
  router kernel routed 256 experts and Kimi K2 has 384), and Inkling 2 Mini, LFM2.5 and Spark-X2.5 on both CUDA and
  Metal. At v0.26.0 each of them declined to the CPU on that backend. The table is generated from what each backend
  implements (`decoder.ResidentEligible`), not from device runs. On WebGPU only Kimi K2 of the five is resident.
