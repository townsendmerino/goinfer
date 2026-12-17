# Agent request fixture

`opencode-v2.5.1.json` is the request `serve check`'s `tools, agent request` row sends (`ToolsAgent`): a first
request built from an agent's source, with its system prompt and tool list and a task that names no tool. It is embedded in the binary.

- `agent`: the agent and version the row prints.
- `sensible_tools`: the tools a first call on the task may go to (read, search or change the file; `shell`). A call to
  another offered tool (`question`, `skill`, `subagent`, `webfetch`, `websearch`, `execute`) fails the row.
- `request`: the OpenAI chat-completions body. The row replaces `model`, sets `temperature` 0, `max_tokens` and
  `stream` false, and drops `stream_options`.

## Where it comes from

**Built from source, not recorded.** It was built on 2026-12-17 from opencode's published source at tag `v2.5.1`
(<https://github.com/anomalyco/opencode/tree/v2.5.1>, MIT licence, copyright opencode), the version the cold-user run of
2026-12-12 used (`docs/measurements/cold-user-2026-12-12-mbp2.md`, scenario B). opencode was not installed on the
machine that built it. The setup it reproduces is that run's: `opencode run "Add subtracts. Fix it."` in a folder holding
one `add.go` (`func Add(a, b int) int { return a - b }`), default agent `build`, an `@ai-sdk/openai-compatible` provider
named `goinfer`, model `qwen2.5-coder-1.5b-instruct-q4_k_m`, a release build with default flags.

- **System message:** `packages/core/src/session/runner/prompt/system.txt` rendered by `session/system-prompt.ts` with the
  `shell`, `write` and `edit` guidance; the model identity block (`plugin/identity.ts`); the Code Mode catalog
  (`codemode/instructions.ts`); the skills list (`skill/instructions.ts`); the date and `<env>` block
  (`instructions/builtins.ts`, working directory `/home/user/proj`, not a git repository, linux, date 2026-12-12); the
  worktree note from `tool/plugin/opencode.ts`. One system message, parts joined with a newline.
- **Tools, in the order sent:** `edit`, `glob`, `grep`, `question`, `read`, `shell`, `skill`, `subagent`, `webfetch`,
  `websearch`, `write`, then `execute` (Code Mode is on for `build`; the file, shell and search tools stay direct calls),
  each from its `packages/core/src/tool/plugin/<name>.ts`. Tools behind flags that are off in a release, or that need
  a model, key or server the setup does not have (`patch`, `todowrite`, MCP, image and video generation), are left out.
- **Other fields:** `stream`, `stream_options` and `max_completion_tokens` 32000, as the provider sends them.

## How close it is

- The parameter schemas were written by hand from opencode's Effect schemas, following Effect's JSON Schema output; small
  details (key order, `minLength`, `enum` against `anyOf`) may differ.
- **It is shorter than the real request:** 4,782 prompt tokens on Qwen2.5's template, against the 7,169 the cold-user
  run measured. The missing text was not found in the source; the likeliest sources are an instruction file
  (`AGENTS.md`) or skills directory on the tester's machine, or namespaced tools sent as functions rather than through
  `execute`. A recording of opencode v2.5.1's request against a local server would settle it, and should replace this
  file when one is made.
