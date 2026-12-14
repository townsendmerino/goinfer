- **Multi-turn agent sessions now retain reusable KV and recurrent prefix anchors across compactions and interior edits.**
  Warm in-place continuations no longer drop planned KV8 message-boundary and keep snapshots (or first-time attention
  snapshots after a short turn 1), a message-boundary anchor that coincides with the previous turn's keep point is
  preserved instead of overwritten, end-of-prompt preamble snapshots within rollback slack are marked as preamble anchors,
  and host-budget eviction drops non-preamble turn snapshots before evicting preamble anchors.
