- **Qwen3 and Qwen3.5 conversations keep their cache from turn to turn: a history turn renders the think block the
  model generated after. Outputs change.** These models' own chat templates drop the think block of every assistant
  turn before the last question, so the prompt of a new question no longer matched what the model had just read, and
  a recurrent hybrid (Qwen3.5, Qwen3.6) read the whole conversation again. goinfer now renders each history turn as
  it was generated: with its reasoning when the client sends it back, and with the empty think block where the
  generation prompt writes one (Qwen3.5 and Qwen3.6 in both thinking modes, Qwen3 with thinking off). Qwen3 with
  thinking on gets a block only on a turn that has reasoning, and Mellum2.1 is unchanged. This departs from the
  template the model was trained with, so replies after the first turn can differ from an earlier release's. On
  Qwen3.6-35B-A3B on an RTX 2070 SUPER (8 GB) with thinking off, each new question reused 21,126 of 21,126 tokens
  where the template's rule reused 0 of 20,498. Over 30 three-turn tool conversations an arm, the model answered 55
  of 60 follow-up questions correctly against 53 of 60 under the template's rule, with no malformed tool call in
  either. Record: `docs/measurements/g10-turn-reuse-2026-12-08`.
