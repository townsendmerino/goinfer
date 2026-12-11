- **Tests: the CUDA device goldens are anchored to NVIDIA driver 620.70.06** (was 595.112.07). On an RTX 2070 SUPER
  the outputs are bit-identical under the new driver: the tower golden and the attention digests changed in their
  anchor lines only, and no hash moved. The kernel local-memory census now lists a module as not examined when it
  fails to load and targets a newer compute capability than the card (`gemm_w4a8_tc80`, built for `sm_80`, on a
  compute 7.5 card); any other load failure is still an error. The published CUDA benchmark rows stay anchored to
  595.112.07 and were not re-measured.
