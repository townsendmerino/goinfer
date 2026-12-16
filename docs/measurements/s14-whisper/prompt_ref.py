#!/usr/bin/env python3
"""The reference for a transcription's prompt: transformers' generate with prompt_ids (prompt_condition_type "first-segment") on the tiny random-weight
Whisper of testdata/whisper-tiny-ts, temperature=(0.0,), on two clips. The first result, "none", passes no prompt: it must equal policy_golden.json's "cond",
which ties this run to the older golden's. Writes testdata/whisper-tiny-ts/prompt_golden.json.
Run (repo root), with torch and transformers: python -I docs/measurements/s14-whisper/prompt_ref.py testdata/whisper-tiny-ts"""
import json, sys
import numpy as np, torch, transformers
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

d = sys.argv[1]
model = WhisperForConditionalGeneration.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()
fe = WhisperFeatureExtractor(feature_size=80)
SOP = model.generation_config.prev_sot_token_id


def clip(n, a, b):
    i = np.arange(n, dtype=np.uint64)
    saw1 = ((i * np.uint64(a)) % 1000) / 1000 - 0.5
    saw2 = ((i * np.uint64(b)) % 1733) / 1733 - 0.5
    env = ((i // 4000) % 3) / 2.0
    noise = ((i * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) / 4294967296.0 - 0.5
    return (0.25 * saw1 + 0.2 * saw2 * env + 0.1 * noise * (1 + ((i // 9000) % 2))).astype(np.float32)


short, long_ = [300, 41, 1207, 88], [100 + 13 * i for i in range(40)]  # the long one is over the 31 tokens of earlier text this model takes
CONFIGS = {"none": (None, True), "prompt": (short, True), "prompt_uncond": (short, False), "prompt_long": (long_, True)}
out = {"transformers": transformers.__version__, "cases": {}}
for name, (n, a, b) in {"short8s": (130000, 5, 2), "long68s": (1088000, 5, 11)}.items():
    x, long = clip(n, a, b), n > 480000
    r = fe(x, sampling_rate=16000, truncation=not long, padding="longest" if long else "max_length", return_attention_mask=long, return_tensors="pt")
    kw = {"attention_mask": r["attention_mask"]} if long else {}
    res = {}
    for cname, (prompt, cond) in CONFIGS.items():
        pk = {} if prompt is None else {"prompt_ids": torch.tensor([SOP] + prompt), "prompt_condition_type": "first-segment"}
        with torch.no_grad():
            o = model.generate(input_features=r["input_features"], task="transcribe", return_timestamps=True, return_segments=True, temperature=(0.0,),
                               condition_on_prev_tokens=cond, **pk, **kw)
        segs = [{"start": float(s["start"]), "end": float(s["end"]), "tokens": [int(t) for t in s["tokens"].tolist()]} for s in o["segments"][0] if "start" in s]
        res[cname] = {"prompt": prompt or [], "condition": cond, "segments": segs}
        print(name, cname, len(segs), "segments", [round(s["start"], 1) for s in segs], segs[0]["tokens"][:6])
    out["cases"][name] = {"samples": n, "a": a, "b": b, "results": res}
json.dump(out, open(f"{d}/prompt_golden.json", "w"))
