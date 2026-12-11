- **A Mistral Small 4 checkpoint is refused instead of loading as the wrong model.** Mistral Small 4 (119B-A6.5B)
  ships with the outer `model_type: "mistral3"` around a `text_config` whose `model_type` is `"mistral4"`, an MLA
  model with a routed MoE. The loader flattened `text_config` and kept the outer type, so the checkpoint resolved as
  a dense Ministral 3. The load now fails with `decoder.ErrUnsupportedModel`, naming `mistral4`: the family is not
  supported yet. A wrapped `ministral3`, `mistral` or `mistral3` text config loads as before.
