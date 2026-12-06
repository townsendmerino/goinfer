- **Fixed: tool-parameter JSON encoding, sampler argmax-equivalence, CLI flag parsing, batch/interactive chat handling, lazy-masker telemetry, agent resource cleanup, and MLX dequant bounds.**
  - `chatcore.TypedParam` now emits `"null"` instead of empty bytes (invalid JSON) when a model outputs `null` for an
    `integer` or `number` parameter.
  - `sampling.Sampler.ArgmaxEquivalent` now checks `penaltiesConfigured()` instead of `penaltiesActive()`, matching
    `GreedyEquivalent`, so backends do not latch argmax-equivalent before `Observe` when repeat/presence/frequency
    penalties are configured.
  - `fitcmd.Run` now accepts flags placed before the checkpoint path (`goinfer fit -profile ... <model>`).
  - `chatapp` `--batch` no longer rejects `"tools": []`, `"tools": null`, or `"tool_calls": []`; interactive/`-p` mode
    now encodes templated prompts through `codec.EncodePrompt` so user text spelling control markers cannot forge turn
    boundaries.
  - `engine.lazyTurn` no longer sets `Report.LazyArmed = true` when phase 1 fails to start and falls back immediately
    to phase 2.
  - `demo/agent` now closes its model in `Session.Close` and cleans up partial resources on error paths in `New` and
    `loadVision`.
  - `decoder/quant` `MLXDequantNVFP4Row` and `MLXDequantMXFP4Row` return an error on a short `dst` buffer instead of
    panicking.
