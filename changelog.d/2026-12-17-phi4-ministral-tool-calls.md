- **Tool calls for Ministral 3 and Phi-4-mini, and phi-4's own chat template.** A checkpoint carrying Ministral 3's or
  Phi-4-mini's released chat template now takes tools, rendered as the template writes them. Calls are parsed and
  constrained: a `required` or named `tool_choice` holds the call to an offered tool's name and its arguments schema from
  the first token, and `auto` from the call marker. `microsoft/phi-4` is now rendered with its own template instead of as
  ChatML, which put a newline where the model expects `<|im_sep|>` and offered tools the model has no format for; it takes
  no tools. Consecutive user or assistant messages to Ministral 3 are joined with a blank line, as its template does.
