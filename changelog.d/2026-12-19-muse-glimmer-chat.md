- **Muse Glimmer 1.5 is served with its own chat template.** A native `muse_glimmer` renderer writes the released 1.5
  prompt, the reply's `self` channel comes back as `reasoning_content`, its ATEM tool calls come back as tool calls with
  each parameter typed by the tool's schema, and `reasoning_effort` takes `low`, `medium`, `high` or `xhigh` (the
  default). Before this, a Muse Glimmer checkpoint (1.0 or 1.5) was taken for gpt-oss and prompted in gpt-oss's format;
  Muse Glimmer 1.0 now runs its own template through the Jinja engine. Calls are parsed, not grammar-constrained: a
  forced `tool_choice` is checked after generation. Image and video input are not supported.
