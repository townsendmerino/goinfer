---
title: "Decisions without generating"
area: "Structured output"
order: 5
summary: "goinfer answers a choice among options from one read of the prompt, with no generation: via a trained decision head (head=DIR, Clef) or raw label scoring."
stand: "Ask a yes/no, a pick among options, or a 0-to-5 score, and goinfer answers from one read of the prompt, with a probability for each option and nothing generated — through a trained decision head or raw label scoring."
measured: 2026-09-28
reviewed: 2026-12-23
facts:
  - {label: "generation", value: "none: one read of the prompt, nothing written"}
  - {label: "endpoint", value: "POST /v1/systemone"}
  - {label: "kinds", value: "yes/no, choice, score"}
  - {label: "routes", value: "trained head (head=DIR, Clef) or label scoring (0.4197 top-1 in D6a)"}
doesnt:
  - title: "Label scoring without a trained head scores poorly."
    text: "In goinfer's graded D6a run on Qwen3.5-9B Q4_K_M (CUDA, 872 out-of-distribution questions), calibrated chat-v1 label scoring read top-1 0.4197 and ECE 0.1656 against the pre-registered 0.8881 ship bar (0.8181 build line) and 0.0632 bias-adjusted ECE bar, while bare-v1 read 0.3378 against the JEV authors' bf16 B0 0.5180 and trained head 0.9181. That failure triggered building goinfer's trained-head routes."
  - title: "Trained heads need their own checkpoint weights."
    text: "Serving a JEV head (--model name=DIR,head=DIR) or a Clef joint-head checkpoint (--model name=DIR with joint_head.safetensors) requires a model trained for decisions; without one, /v1/systemone uses the served model's raw label probabilities. It isn't TypeSafe's hosted service either."
  - title: "Its probabilities are not calibrated by default."
    text: "Every answer says \"calibrated\": false unless you supply a calibration.json, fitted on your own labelled examples under the same template. Even then, it is only as calibrated as that fit on your examples measured."
  - title: "It can't answer through an adapter."
    text: "A model served with -adapter (a LoRA adapter: a small set of fine-tuned weights applied over a base model at run time) cannot answer. Label scoring would read the base model under the adapter's name, so the server refuses with a 400 and says to ask the base model. /v1/models leaves the decisions field off such an entry, and off entries that are not generative models."
  - title: "Multi-question cost depends on the route."
    text: "A Clef joint head answers every question in a request in one backbone pass, and CPU label scoring shares the state prefix across questions, whereas GPU-resident label scoring and JEV heads run one prefill per question. Choice answers under label scoring can also lean on option order: the decide command's --permute averages over several orders, at one prefill each."
figures:
  - {text: "0.4197", source: "docs/measurements/decisions-d6a-2026-09-28.md"}
  - {text: "0.1656", source: "docs/measurements/decisions-d6a-2026-09-28.md"}
  - {text: "0.0632", source: "docs/measurements/decisions-d6a-2026-09-28.md"}
  - {text: "0.3378", source: "docs/measurements/decisions-d6a-2026-09-28.md"}
  - {text: "0.5323", source: "docs/measurements/decisions-d0-prior-art-2026-09-27.md"}
  - {text: "0.898", source: "docs/measurements/decisions-d0-prior-art-2026-09-27.md"}
  - {text: "0.5180", source: "docs/measurements/decisions-d0-prior-art-2026-09-27.md"}
  - {text: "0.9181", source: "docs/measurements/decisions-d0-prior-art-2026-09-27.md"}
  - {text: "0.0720", source: "docs/measurements/decisions-d0-prior-art-2026-09-27.md"}
  - {text: "0.0396", source: "docs/measurements/decisions-d0-prior-art-2026-09-27.md"}
  - {text: "0.8881", source: "docs/tasks/parked/task-constrained-confidence.md"}
  - {text: "0.8181", source: "docs/tasks/parked/task-constrained-confidence.md"}
  - {text: "0.05", source: "docs/tasks/parked/task-constrained-confidence.md"}
  - {text: "3/6", source: "docs/tasks/parked/task-constrained-confidence.md"}
  - {text: "1/6", source: "docs/tasks/parked/task-constrained-confidence.md"}
  - {text: "872", source: "docs/tasks/parked/task-constrained-confidence.md"}
  - {text: "0.847", source: "docs/measurements/confidence-c0-2026-09-27.md"}
sources:
  - "docs/server.md"
  - "docs/tasks/parked/task-constrained-confidence.md"
  - "docs/measurements/decisions-d0-prior-art-2026-09-27.md"
  - "docs/measurements/decisions-d6a-2026-09-28.md"
  - "docs/measurements/decisions-d7-2026-09-28.md"
  - "docs/measurements/confidence-c0-2026-09-27.md"
  - "docs/integrations/typesafe-jevx.md"
  - "internal/app/serveapp/systemone.go"
  - "internal/decide/decide.go"
  - "internal/app/decidecmd/decidecmd.go"
---

## The problem

Programs often need to pick one option from a few: which team gets this ticket, is this message urgent, how angry is this customer from 0 to 5. The usual way is to ask a model to write the answer, then parse what it wrote. A model writes one token at a time (a token is a word or a piece of one), and each token costs one decode step, a full pass through the model. The reply also carries only the answer, not how sure the model was.

goinfer can already [force a reply into a JSON schema](/different/04-a-go-struct-the-model-cant-break/). This is a lighter tool for when the answer is one label.

## What goinfer does

`POST /v1/systemone` takes a state (the text to judge) and named questions, each with a closed set of answers. It returns a probability for every option. The request and response follow the shape of TypeSafe's decisions API; TypeSafe is a hosted decisions service. So clients written for it, such as jevx (a Go command-line tool) and TypeSafe's SDKs, can be pointed at goinfer. None of them has been run against goinfer end to end yet, as [the integration guide](https://github.com/townsendmerino/goinfer/blob/main/docs/integrations/typesafe-jevx.md) says. The values below are illustrative, in the shape [the server docs](https://github.com/townsendmerino/goinfer/blob/main/docs/server.md) show, not a recorded run.

```json
{"model": "local", "state": "Help! My payouts have been failing for 3 days.",
 "questions": {"department": {"type": "choice", "instructions": "Which team should handle this?",
                              "criteria": {"billing": "Payments, invoicing, refunds", "technical": "Bugs, outages", "sales": null}},
               "is_urgent":  {"type": "noul", "instructions": "Is this urgent?"}}}
```

```json
{"model": "local",
 "answers": {"department": {"type": "choice", "choice": "billing", "confidence": 0.775,
                            "probabilities": {"billing": 0.85, "technical": 0.12, "sales": 0.03}},
             "is_urgent":  {"type": "noul", "noul": 0.91}},
 "usage": {"input_tokens": 212, "output_tokens": 0},
 "goinfer": {"route": "label", "template": "chat-v1", "calibrated": {"choice": false, "noul": false}}}
```

A `noul` question (TypeSafe's name for yes/no) returns P(true), the probability of yes. A `choice` takes 2 to 16 options. A `score` takes 2 to 10 levels and returns the expected level. `confidence` is the top probability's margin over an even split, `(n·p − 1)/(n − 1)` for n options and a top probability p: 0 when the model cannot tell the options apart, 1 when it is certain. A question that breaks a rule, such as an empty `instructions`, gets a 422 before the model reads anything. `/v1/models` lists each entry's `decisions` support, including its template and whether a calibration (below) is loaded.

## How it works

The server builds a short prompt from the state, the question and the options, with each choice labelled A, B, C and so on. With the default `chat-v1` template, that prompt goes inside the model's chat template and ends with an instruction to answer with one letter. The model reads the prompt once. That single pass is called a prefill; it is the step before a model would start writing. At the last position the model has a score for every token in its vocabulary. goinfer keeps only the scores for the label tokens (`true` and `false`, the digits, or the letters), and turns them into probabilities that sum to 1. Nothing is decoded, so `output_tokens` is 0.

Each label must be a single token in the model's vocabulary, or the server refuses that model. The probabilities are not calibrated by default; calibrated would mean that a stated 0.8 is right about 80% of the time. A calibration file adds one temperature per kind: a single number, fitted on labelled examples, that sharpens or flattens the scores before they become probabilities.

## What was measured

goinfer pre-registered a bar for raw label scoring (D6a) to decide whether label scoring alone was enough or whether trained decision heads earned their build, then ran and graded it ([`decisions-d6a-2026-09-28.md`](https://github.com/townsendmerino/goinfer/blob/main/docs/measurements/decisions-d6a-2026-09-28.md)).

Three terms first. JEV-9B is an open decision model: Qwen3.5-9B with fine-tuned weights and a small trained output layer, the "trained head", that gives the answer's probabilities. Top-1 is how often the most probable option is the right one. ECE (expected calibration error) is the average gap between how sure the answers say they are and how often they are right; lower is better.

| Evidence | Model and machine | Date | Result |
|---|---|---|---|
| The JEV authors' own run of label scoring, not goinfer: their "B0" baseline, with their bare template and 16-bit (bf16) weights | Qwen3.5-9B | 2026-09-27 (date read) | Choice top-1 0.5323 against 0.898 for their trained head. On the out-of-distribution (OOD) test split, overall top-1 0.5180 against 0.9181, and ECE 0.0720 against 0.0396 |
| goinfer's pre-registered D6a graded run of label scoring (ship without a head if top-1 ≥ 0.8881 and ECE ≤ 0.0632; build heads if top-1 < 0.8181; 872 OOD questions) | Qwen3.5-9B Q4_K_M (4-bit weights), on a Linux PC (Ryzen 7 3700X, RTX 2070 SUPER 8 GB) through CUDA | 2026-09-28 (graded 2026-09-30) | Calibrated `chat-v1` top-1 0.4197 and ECE 0.1656 (`bare-v1` control 0.3378): well below 0.8181, triggering the build of trained JEV (`head=DIR`) and Clef decision-head routes |
| A 6-question trial of the same setup, on questions outside the graded sample, seen before the bar was written and disclosed with it | Qwen3.5-9B | 2026-09-28 | chat-v1 got 3/6 right and bare-v1 1/6; the record says it decides nothing |
| A different feature, per-field confidence on constrained JSON ([How sure was it?](/different/02-how-sure-was-it/)), graded for ranking only | qwen2.5-coder-1.5b-instruct, on a MacBook Pro (M1 Pro, 16 GB) through Metal | 2026-09-27 | Enum AUROC 0.847 against a bar of 0.65. AUROC is how often a right answer carries a higher confidence than a wrong one; 0.5 is chance. It uses the same probability readout, but it does not grade label scoring |

The bias-adjusted ECE bar (0.0632) was adopted on 2026-09-28, before any graded result: the square root of 0.05 squared plus the sample's simulated floor squared, with the bare 0.05 reported beside it. Because 0.4197 fell well below the 0.8181 build line, goinfer added native support for JEV trained heads (`--model name=DIR,head=DIR`, defaulting to `int8int8` from D6b) and Cloudflare Clef joint-head checkpoints (`joint_head.safetensors`).

## Use it

```sh
# Trained decision head (JEV Route B, or Clef Route C with joint_head.safetensors):
goinfer-serve -model local=<path>/JEV-9B,head=<path>/JEV-9B
goinfer-serve -model local=<path>/clef-flash

# Raw label scoring on any instruct model (Route A):
goinfer-serve -model local=<path>/model.gguf -ctx 4096
goinfer-serve ... -decisions-template chat-v1 -decisions-calibration calibration.json
```

- `-model local=<path>` serves the model under the name `local`. With the request above saved as `request.json`, ask it with `curl -s localhost:8080/v1/systemone -d @request.json`.
- `-decisions-template` is `chat-v1` (the server default, for instruct models) or `bare-v1` (JEV's own, no chat template). `-decisions-calibration` must be fitted under the same template, or the server refuses to start.
- Send goinfer's served name as `model`; an unknown name is refused.
- To fit a calibration on your own labelled lines, or score a file without a server:

```sh
goinfer-chat decisions-calibrate --model <file.gguf> --template chat-v1 -o calibration.json labelled.jsonl
goinfer-chat decide --model <file.gguf> --template chat-v1 --calibration calibration.json in.jsonl
```

- `decide` reads one JSON line per question (`id`, `kind`, `state`, `question`, `options`) and writes one line with the distribution and the decision. Its default template is `bare-v1`, unlike the server's, so pass `--template`. `--permute n` averages a choice over n option orders, at one prefill each, to cancel a lean towards one position.
- On Metal, an explicit `--embed-int4` sends a load to the CPU, which is why it defaults off there (docs/quantization.md). The graded run is planned for the Linux PC because on the 16 GB MacBook the 9B did not fit Metal's memory budget and fell back to the CPU.
