#!/usr/bin/env python3
"""Builds the PEFT adapter fixture for LoRA merge-at-load on Qwen3.5 (decoder/testdata/qwen3_5-tiny-lora/).

    ~/.venv-peft/bin/python scripts/pin_qwen35_lora.py

The golden it is tested against comes from refforward (decoder/refforward_goldens_test.go). The adapter is written by
PEFT itself, from the existing tiny checkpoint, so its tensor names are PEFT's. It targets every module autotrust's JEV
recipe targets: the DeltaNet in_proj_qkv, in_proj_z and out_proj, the full-attention q/k/v/o_proj, and gate/up/down_proj,
on all four layers. PEFT initialises lora_B to zero, which would make the adapter a no-op and the gate vacuous, so A and B
are redrawn from a seeded generator, sized so each delta's RMS is about the base weight's own.
"""
import os
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.join(HERE, "..", "decoder", "testdata")
BASE = os.path.join(TD, "qwen3_5-tiny")
ADAPTER = os.path.join(TD, "qwen3_5-tiny-lora")
TARGETS = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
R, ALPHA = 4, 8
LENGTHS = [2, 5, 13, 32, 64]


base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()
vocab = base.config.vocab_size
g = torch.Generator().manual_seed(20260930)
# the prompts are not used here; drawing them keeps the generator's stream, and so the adapter's bytes, unchanged
prompts = [torch.randint(0, vocab, (n,), generator=g).tolist() for n in LENGTHS]

pm = get_peft_model(base, LoraConfig(r=R, lora_alpha=ALPHA, target_modules=TARGETS, lora_dropout=0.0, bias="none"))
scale = ALPHA / R
hit = []
with torch.no_grad():
    for name, mod in pm.named_modules():
        if not hasattr(mod, "lora_A") or "default" not in mod.lora_A:
            continue
        A, B, W = mod.lora_A["default"].weight, mod.lora_B["default"].weight, mod.base_layer.weight
        # delta = scale * B @ A, each entry a sum of R products: std(A)=std(B)=s gives delta RMS ~ scale*sqrt(R)*s^2
        s = (float(W.std()) / (scale * R ** 0.5)) ** 0.5
        A.copy_(torch.randn(A.shape, generator=g) * s)
        B.copy_(torch.randn(B.shape, generator=g) * s)
        hit.append(name)
kinds = sorted({n.rsplit(".", 1)[-1] for n in hit})
assert kinds == sorted(TARGETS), f"PEFT wrapped {kinds}, want every target in {sorted(TARGETS)}"
pm.save_pretrained(ADAPTER, safe_serialization=True)
os.chmod(os.path.join(ADAPTER, "adapter_model.safetensors"), 0o644)
os.remove(os.path.join(ADAPTER, "README.md"))  # PEFT's generated model card: boilerplate, not fixture

print(f"wrapped {len(hit)} modules ({', '.join(kinds)}); wrote {ADAPTER}")
