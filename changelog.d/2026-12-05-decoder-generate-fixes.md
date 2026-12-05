- **Generation and session fixes.** A prompt token id outside the model's embedding table now ends `Generate`,
  `Session.Generate` and the image and audio generate calls with an error instead of crashing the process. A session
  turn whose `LogitProcessor` panics now leaves the session's token record matching its KV, so the next turn no longer
  reuses rows computed for other tokens. A session bound to another LoRA adapter since its KV was built now snapshots
  bound to that adapter and holding no reusable rows, so a restored session runs its next turn cold under the adapter it
  was bound to, as the in-memory session does, instead of continuing the old prefix under the new adapter. `Generate`
  no longer reserves KV memory for positions past the model's context when `maxTokens` is larger than the context.
