- **`serve check` says what its tools rows sent, and a new row sends a request built from an agent's source.** The `tools, harness-scale`
  and `tools, harness, Messages` rows' ok lines now say the request was short and named the tool: on 2026-12-12
  Qwen2.5-Coder-1.5B passed them on a server started with `-lenient-tool-calls` and gave opencode v2.5.1 no tool call.
  The new `tools, agent request` row sends a request built from opencode v2.5.1's source (its system prompt and tool
  list, with a task that names no tool; not a recording, and shorter than the request opencode was measured sending) and passes only on a
  well-formed call to a tool that works on the task; no call is a failure. Before sending it the row counts the
  request's tokens and times a short prefill, and where reading the prompt would take longer than the new `serve check`
  flag `-agent-budget` (default 1m) it is skipped with the estimate; `-agent-budget 0` always runs it. `goinfer-chat
  models` now lists the demo tiers, with the 1.5B's recorded tools results.
