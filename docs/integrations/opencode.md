# opencode → goinfer

opencode speaks the OpenAI-compatible chat API through an AI-SDK provider, so it points at
`/v1/chat/completions` via a project-local `opencode.json`. This page did not exist through three
releases even though the README named opencode alongside Claude Code as "a real agent" target
(R14, docs/measurements/cold-user-2026-09-07-macbook-arm64.md) — a cold user had to reconstruct
the config below from outside knowledge of opencode itself. This page exists so the next person
does not have to reconstruct it, and it now carries a real, measured success, not only failures.

With the server running, `goinfer-serve connect opencode` prints this file with the window and output cap the server
really serves (`limit.context` and `limit.output`; without `limit.context` opencode never compacts). `-write` creates or
patches `./opencode.json` (pass `-global` for `~/.config/opencode/opencode.json`, or `-file <path>`), and
`goinfer-serve connect opencode -undo` restores what was there.

`connect` also sets `small_model`, the model opencode names its sessions with, to the server's fast alias (`<model>-fast`: the same
weights, thinking off, nothing else different) and lists the alias under the provider with the main model's limits. opencode uses
`small_model` for the session title; its context summarizer runs on the compaction agent's model, else the session's main model, so
the alias never touches it. The main model is still the one you pick with `-m`. It replaces an existing `small_model` (`-undo` restores it); a server
without the alias leaves `small_model` alone.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "goinfer": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "goinfer",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "goinfer"
      },
      "models": {
        "<served-model-name>": {
          "name": "<served-model-name>",
          "limit": { "context": 16384, "output": 4096 }
        },
        "<served-model-name>-fast": {
          "name": "<served-model-name>-fast",
          "limit": { "context": 16384, "output": 4096 }
        }
      }
    }
  },
  "small_model": "goinfer/<served-model-name>-fast"
}
```

`<served-model-name>` is whatever `goinfer-serve -model <name>=<path>` names it (default: the
file/dir basename). Run `opencode -m goinfer/<served-model-name>`.

**Run `serve check` before opencode, not after.** `goinfer-serve check <url>`'s "tools,
harness-scale" row sends a dozen-tool schema shaped like opencode's own "build" agent, in a short
request that names the tool:

```
tools, OpenAI .............  ok    call get_weather({"city": "Paris"}) → result → answer in 2 turns
tools, harness-scale ......  ok    call get_weather({"city": "Paris"}) among 12 tools, from a short request that names the tool
```

A `skip` there means stop and pick a different checkpoint. An `ok` is not enough: on 2026-12-12
Qwen2.5-Coder-1.5B passed it on a server started with `-lenient-tool-calls` and gave opencode v2.5.1
no tool call in two tries, against a request of 7,169 tokens that did not name the tool
([record](../measurements/cold-user-2026-12-12-mbp2.md), scenario B); on a default server it makes no
call in this row either. The `tools, agent request` row sends a request built from opencode v2.5.1's
source (its system prompt and tool list, with a task that names no tool; not a recording, and
shorter than the measured one), and passes only on a well-formed call to a tool that works on the task. Where that prompt would
take more than a minute to read it is skipped with the estimate; `-agent-budget 0` runs it anyway.

## The working configuration, measured

**Qwen2.5-7B-Instruct, `q4_k_m` → `--quant int4 --backend cuda --ctx 16384`, on a CUDA GPU with ≥8
GB VRAM** (measured on a Linux desktop with a Ryzen 7 3700X and an RTX 2070 SUPER, 8 GB, 2026-09-08, v0.17.2):

```
goinfer-serve -model coder=<path>/qwen2.5-7b-instruct-q4_k_m.gguf -quant int4 -backend cuda -ctx 16384
```

- Load: 26.2 s, `decode path: cuda-resident (int4)`, weights 4.8 GB resident, **6,824 / 8,192 MiB
  VRAM used** — comfortable margin, not a near-miss.
- `serve check`: **all 8 checks passed**, including `tools, harness-scale`, for the first time any
  checkpoint in this project has recorded that.
- Tool calls on this model are grammar-constrained since 2026-09-24 (T1–T3): with opencode's dozen
  tools under `auto`, a call cannot be malformed or name a tool that was not sent — on the agent
  transcript measured for it, the 7B's unusable calls went from 14 of 111 to 0
  (`docs/measurements/tool-union-2026-09-24.md`). The run below predates that and did not need it.
- opencode's real "build" agent, given *"list the files in this directory using your tool, then
  tell me what's in notes.txt"*: called `Read notes.txt` and `Glob "*.txt"` — real tool calls, not
  prose — and answered correctly, matching the file's actual content. **Two turns, 7,165 and 7,399
  input tokens, 44 and 16 output tokens, VRAM unchanged (6,824 MiB) through the whole exchange.**

This is a **CUDA-VRAM** story, not a host-RAM one, and the two are governed by different guards.
`decoder/fitguard.go`/`prefill_budget.go` (R13/R13-follow-on) price *host* RAM and ran here too,
but were never the relevant gate: with 4.8 GB of weights this box's real host-RAM headroom was
never in question. The load-bearing check for this scenario is CUDA's own `checkKVFits`
(`backend/cuda/resident.go`), which queries actual free VRAM via the driver and is what already measured
this exact card's ceiling (a private task doc: this same RTX 2070 SUPER runs a
dense 7B at int4 fine at `-ctx 20000`, refuses at `-ctx 24576`) — `-ctx 16384` sits well inside
that, which is why the margin above is comfortable rather than tight. It has no live per-request
re-check (only the fixed cap `checkKVFits` validated at load), so something else competing for
VRAM *after* load is the one failure mode it does not see — check `nvidia-smi` before starting, the
VRAM analogue of the host-RAM `ps aux` audits used elsewhere in this document's sibling reports.

## What actually happened before this, and what it taught

No run in this project completed a full opencode tool-call turn end to end until the one above.
Three earlier attempts failed for three DIFFERENT reasons, and conflating them would have hidden
which one the eventual fix needed to target:

1. **An RTX 2070 SUPER, 8 GB (CUDA), Qwen2.5-Coder-1.5B-Instruct** (R11,
   [cold-user run](../measurements/cold-user-2026-09-06-nobara-pc.md)): opencode's real "build" agent printed a
   fake JSON tool call **as prose**, twice, instead of issuing a real one. Not a memory or
   networking problem — the model itself did not hold up under a harness-scale schema.
2. **MacBook, M1 Pro, 16 GB RAM, Qwen2.5-7B-Instruct q3_k_m** (R13/R14,
   [cold-user run](../measurements/cold-user-2026-09-07-macbook-arm64.md)): the load-time check reported a
   comfortable-sounding `"79% of budget"`, then the real opencode turn pushed RSS to 14 GB and
   drove **heavy sustained swapping** (Swapouts +621,588 pages, ~9.7 GB, in under two minutes) —
   killed for machine safety before tool-calling could even be observed. Root cause: the guard
   priced against a fixed fraction of TOTAL host RAM, which a real machine with other work open
   can exceed regardless of the model's own footprint. Fixed in two passes
   (`docs/completed/task-first-hour.md`, "R13-follow-on"), each re-verified live on the same Mac.
3. **Same Mac, third live re-run, after both fixes**: `Load` correctly *refused* this exact
   model — cleanly, zero Swapouts — because it genuinely does not fit that machine's real
   available memory under ordinary desktop load. Confirms the fix; does not reach opencode either,
   for an entirely different (capacity, not correctness) reason.
4. **Same Mac, Qwen2.5-Coder-3B-Instruct**: loads comfortably (2.4 GB margin, zero Swapouts,
   `serve check` clean) — proving memory was never the reason smaller sizes hadn't been tried —
   but `tools, harness-scale` skipped, same failure mode as attempt 1's 1.5B: too small to
   tool-call under a real schema. A capability gap, not a memory one.

**The pattern across all four: memory-fit and tool-calling capability are independent axes, and
this project had never had a data point that was true on both until the CUDA-resident 7B on an
RTX 2070 SUPER, 8 GB, above.** The 16 GB Mac's available memory tops out under what a 7B model
needs; the 8 GB discrete GPU has headroom for that size. Different hardware, different bottleneck.

## Picking a model

**Qwen2.5-7B-Instruct on a CUDA GPU with ≥8 GB VRAM is now a measured, working recommendation**,
not a suggestive data point — see "The working configuration, measured" above. Off that specific
hardware profile, the measured picture is narrower:

| checkpoint | hardware tried | tools (harness-scale, 12 tools) |
|---|---|---|
| `qwen2.5-coder-0.5b` | RTX 2070 SUPER, 8 GB (CUDA) | **skip — too small** |
| Qwen2.5-Coder-1.5B-Instruct | RTX 2070 SUPER, 8 GB (CUDA) | **skip — too small** (prose, not a real call) |
| Qwen2.5-Coder-3B-Instruct | Mac M1 Pro, 16 GB (CPU, fits comfortably) | **skip — too small** |
| Qwen2.5-7B-Instruct q3_k_m | Mac M1 Pro, 16 GB (CPU) | never reached — does not fit this Mac's real available memory |
| Qwen2.5-Coder-7B-Instruct q4_k_m | RTX 2070 SUPER, 8 GB (CUDA) | **fails** — `serve check` failed 2 of 9 rows on v0.20.0 (`tools, OpenAI`, which was a goinfer bug for any single-tool request and is fixed after v0.22.0, and `stop sequences`, which is this model's own); opencode wrote its edit call as fenced JSON prose, 0 edits in 2 runs (v0.20.0, 2026-10-05, [cold-user run](../measurements/cold-user-2026-10-05-nobara-pc.md)). Same size and hardware as the working row below; a "Coder" name is not a tool-calling guarantee. With `serve -lenient-tool-calls` it read-then-edited the file in 3 of 8 runs (0 of 8 without), exploratory: [record](../measurements/lenient-tool-calls-opencode-2026-10-06/README.md) |
| **Qwen2.5-7B-Instruct q4_k_m** | **RTX 2070 SUPER, 8 GB (CUDA)** | **ok — real tool calls, real completion** |
| `phi3-mini-4k`, `granite-4.0-h-tiny`, `gpt-oss-20b`, `gemma-4-26b-a4b` | — | not yet measured |

Run `serve check` against whichever checkpoint and hardware you actually have before pointing
opencode at it — it has predicted every outcome in this table, including the success. If your
hardware is CPU-only or a smaller GPU, what is measured: nothing between 3B and 7B has been
tested, and 7B has only been shown to fit on a discrete GPU with real VRAM headroom, not on a
16 GB Mac's host RAM.

