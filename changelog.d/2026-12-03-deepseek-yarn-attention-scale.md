- **Fixed: DeepSeek V2/V3-style models with YaRN used the wrong attention scale.** Where a config sets `mscale_all_dim`,
  DeepSeek's modeling code multiplies the attention softmax scale by `yarn_get_mscale(factor, mscale_all_dim)²` (about 1.59×
  for DeepSeek-V2-Lite); goinfer used the plain `qk_head_dim^-0.5`. The factor is now applied on every backend, so these
  models' output changes. Configs without YaRN are unaffected.
