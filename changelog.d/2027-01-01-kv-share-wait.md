- **`serve --kv-share-wait` (off by default): a request that shares a long prefix with a prompt still being prefilled waits
  for it and copies the shared rows.** On a GPU-resident model running several generations at once, such a request
  prefilled the shared prefix a second time. It waits only where that saves at least 256 tokens of prefill, and replies are
  unchanged. Library: `decoder.Options.KVShareWait`, `decoder.Generation.KVShareWait`.
