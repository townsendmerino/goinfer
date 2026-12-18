- **The memory check counts Metal's own copy of an `int4` model's output head.** A GGUF loaded directly with `--backend metal` at
  `int4` keeps its int8 head in memory and uploads a second one, but the check priced it below that, 7 to 14% under what the load
  held on two small models. A model that only just fitted may now get a shorter context or be refused.
