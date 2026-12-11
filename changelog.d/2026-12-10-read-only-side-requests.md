- **An agent's side requests no longer cost its conversation the cache.** A request for a session title or a
  next-message suggestion ran as a turn of its own. On a recurrent model it saved its state as the slot's checkpoint,
  and two of them could push the conversation out of a two-session CPU cache, so the conversation's next request
  read its whole prompt again. A request through the fast alias (`<model>-fast`, `--fast-alias`) or one that sends
  the header `X-Goinfer-KV-Read-Only: 1` is now read-only for the cache, on the chat, completions, responses,
  messages and jobs routes. It reuses what the cache holds, saves no recurrent checkpoint and no prefix snapshot,
  and keeps the slot's checkpoint when it continues the same conversation. On the CPU, when a session is free it
  takes that one with a copy of the prefix it shares, and sessions that hold only side requests are evicted first.
  On a GPU-resident model with a spare slot, a side request that would fork the conversation's slot moves to the
  spare one when the prefix copy is cheap. In the library the switch is `decoder.KVScope.ReadOnly`.
