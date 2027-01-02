- **`serve --kv-share-wait` is now on by default: a request may wait for another request's prefill.** On a GPU-resident
  model running several generations at once, a request that shares a long prefix with a prompt still being prefilled waits
  for it and copies the shared rows, where that saves at least 256 tokens of prefill. Replies are unchanged. While it waits
  it holds its `--max-concurrent` place but no KV slot, so a burst of requests on one prefix can queue unrelated ones. The
  log names each wait. `--kv-share-wait=false` restores the old behavior, and nothing waits under `--kv-share off`. In the
  library, `decoder.Options.KVShareWait` still starts false.
