#!/usr/bin/env python
"""Token ids for TestMLAInt8_promptSet (decoder/), from each checkpoint's own tokenizer.

    ~/.venv-vl/bin/python scripts/mla_int8_promptset.py   -> testdata/mla_int8_promptset.json
"""
import json, os

from transformers import AutoTokenizer

PROMPTS = [
    "The capital of France is",
    "Water is made of hydrogen and",
    "def fibonacci(n):\n    ",
    "The three primary colors are",
    "In 1969, humans first",
    "To make a simple tomato sauce, start by",
    "SELECT name FROM users WHERE",
    "The main difference between a list and a tuple in Python is",
    "Once upon a time, in a small village,",
    "The derivative of x squared is",
    "Dear hiring manager, I am writing to",
    "Photosynthesis is the process by which",
]
MODELS = {"v2lite": "~/models/deepseek-v2-lite", "moonlight": "~/models/moonlight-16b"}
OUT = os.path.join(os.path.dirname(__file__), "..", "testdata", "mla_int8_promptset.json")
out = {}
for name, path in MODELS.items():
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(path), trust_remote_code=False)
    out[name] = [tok(p).input_ids for p in PROMPTS]
with open(OUT, "w") as f:
    json.dump(out, f)
    f.write("\n")
print("wrote", OUT, {k: [len(i) for i in v] for k, v in out.items()})
