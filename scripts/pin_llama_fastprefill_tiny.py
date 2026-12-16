"""Write testdata/llama-fastprefill-tiny and its embedded copy decoder/selftestdata/llama-fastprefill-tiny.

The GPU self-test's long probe (decoder/selftest_gpu.go, selfTestFixtures). It is shaped to take both of CUDA's fast prefill
levers at a prompt of resident.CUDAFastPrefillFloor tokens: a dense, non-recurrent Llama (the levers stay off for a
recurrent model's GEMMs), head_dim 64 (attn_fused serves 64, 96 and 128), every GEMM's K a multiple of 32 (the tensor-core
GEMM's group size), no softcap, and a 1024-position window so the probe and its 16 spare positions fit.

Random normal weights at the HF initializer's std (0.02), RMSNorm weights 1.0, from a fixed seed, with the standard
library only: no torch or transformers, so any box writes the same bytes. Run from anywhere:

    python3 scripts/pin_llama_fastprefill_tiny.py <repo root>
"""

import json
import os
import random
import shutil
import struct
import sys

NAME = "llama-fastprefill-tiny"
SEED = 20261216

HIDDEN = 128
HEADS = 2
KV_HEADS = 1
HEAD_DIM = 64
INTER = 256
LAYERS = 2
VOCAB = 256
WINDOW = 1024
STD = 0.02

CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "dtype": "float32",
    "eos_token_id": 2,
    "head_dim": HEAD_DIM,
    "hidden_act": "silu",
    "hidden_size": HIDDEN,
    "initializer_range": STD,
    "intermediate_size": INTER,
    "max_position_embeddings": WINDOW,
    "mlp_bias": False,
    "model_type": "llama",
    "num_attention_heads": HEADS,
    "num_hidden_layers": LAYERS,
    "num_key_value_heads": KV_HEADS,
    "pad_token_id": None,
    "pretraining_tp": 1,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": VOCAB,
}

GENERATION_CONFIG = {
    "_from_model_config": True,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "output_attentions": False,
    "output_hidden_states": False,
    "use_cache": True,
}


def tensors():
    """The checkpoint's tensors in HF Llama's names, as (name, shape, is_norm), in a fixed draw order."""
    out = [("model.embed_tokens.weight", [VOCAB, HIDDEN], False)]
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        out += [
            (p + "input_layernorm.weight", [HIDDEN], True),
            (p + "self_attn.q_proj.weight", [HEADS * HEAD_DIM, HIDDEN], False),
            (p + "self_attn.k_proj.weight", [KV_HEADS * HEAD_DIM, HIDDEN], False),
            (p + "self_attn.v_proj.weight", [KV_HEADS * HEAD_DIM, HIDDEN], False),
            (p + "self_attn.o_proj.weight", [HIDDEN, HEADS * HEAD_DIM], False),
            (p + "post_attention_layernorm.weight", [HIDDEN], True),
            (p + "mlp.gate_proj.weight", [INTER, HIDDEN], False),
            (p + "mlp.up_proj.weight", [INTER, HIDDEN], False),
            (p + "mlp.down_proj.weight", [HIDDEN, INTER], False),
        ]
    out += [("model.norm.weight", [HIDDEN], True), ("lm_head.weight", [VOCAB, HIDDEN], False)]
    return out


def safetensors_bytes():
    rng = random.Random(SEED)
    header, blobs, off = {"__metadata__": {"format": "pt"}}, [], 0
    for name, shape, is_norm in tensors():
        n = 1
        for d in shape:
            n *= d
        vals = [1.0] * n if is_norm else [rng.gauss(0.0, STD) for _ in range(n)]
        b = struct.pack(f"<{n}f", *vals)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)  # the data starts 8-aligned, as the safetensors writer pads it
    return struct.pack("<Q", len(h)) + h + b"".join(blobs)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    dst = os.path.join(root, "testdata", NAME)
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
        f.write("\n")
    with open(os.path.join(dst, "generation_config.json"), "w") as f:
        json.dump(GENERATION_CONFIG, f, indent=2)
        f.write("\n")
    with open(os.path.join(dst, "model.safetensors"), "wb") as f:
        f.write(safetensors_bytes())
    emb = os.path.join(root, "decoder", "selftestdata", NAME)
    os.makedirs(emb, exist_ok=True)
    for fn in ("config.json", "generation_config.json", "model.safetensors"):
        shutil.copyfile(os.path.join(dst, fn), os.path.join(emb, fn))
    print("wrote", dst, "and", emb)


if __name__ == "__main__":
    main()
