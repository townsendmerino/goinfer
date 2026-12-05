- **The startup self-test now checks an unquantized resident load.** A model loaded without `--quant` (f32, bf16 or f16
  weights) on `--backend cuda` or `webgpu` was built resident unchecked: every self-test fixture failed to load at quant
  "native" and the probe reported `skipped`. The fixtures now load at their own f32 precision, so the device is compared
  with the CPU at load and a device that disagrees is declined to the CPU, as a quantized load already was. Such a load
  pays the probe once per process. On Metal, which takes no f32 weights resident, the result stays `skipped` and now says why.
