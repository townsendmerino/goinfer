- **Sharded safetensors checkpoints whose index names the wrong shard for a tensor still load, as in v0.26.0.** A tensor is
  taken from the shard `model.safetensors.index.json` names when that shard holds it, and otherwise from the one other listed
  shard that holds it, as Hugging Face `transformers` does; `ibm-granite/granite-4.2-3b` downloaded from its 2026-09-02
  revision names the wrong shard for 101 of its 363 tensors (corrected upstream on 2026-10-20). A tensor two shards both hold
  is now taken from the one the index names, where v0.26.0 took the copy in the shard whose name sorts last. A named tensor
  that no listed shard holds, or that two shards other than the named one hold, is refused at load. The aikit pin moves from
  v2.2.0 to v2.2.1.
