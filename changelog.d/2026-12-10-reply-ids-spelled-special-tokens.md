- **A reply that spelled a special token out as text no longer costs the next request its cache.** A model sometimes
  writes `<tool_call>` as ordinary text tokens instead of the special token. The next request re-encodes that reply
  to the special token's id, so the prompt stopped matching the cache at the start of the reply, and the reply was
  read again. `goinfer-serve` now keeps the generated ids of such replies (up to 128 a model) and encodes the echoed
  reply with them, on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`. An entry is keyed by the prompt that
  produced the reply and matched against the echoed text, so an edited reply, or another conversation with the same
  text, does not take it. The model then reads its own spelled-out tokens where it used to read the special token, so
  replies after such a turn can differ from an earlier release's. `canon` in `--log-requests` and `--log-token-ids`
  now reads 0 for a reply that spelled a special token out; it read 1.
