- **Generation and session fixes.** A prompt token id outside the model's embedding table now ends `Generate`,
  `Session.Generate` and the image and audio generate calls with an error instead of crashing the process. A session
  turn whose `LogitProcessor` panics now leaves the session's token record matching its KV, so the next turn no longer
  reuses rows computed for other tokens. `Session.Snapshot` records the LoRA adapter the session's KV was built under,
  not one bound since, so a restored session no longer continues a base-built prefix under another adapter. `Generate`
  no longer reserves KV memory for positions past the model's context when `maxTokens` is larger than the context.
