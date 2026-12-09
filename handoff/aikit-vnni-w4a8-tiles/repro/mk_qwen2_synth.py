#!/usr/bin/env python3
"""Write a random Qwen2ForCausalLM checkpoint with a real model's dims (numpy only).
usage: mk_qwen2_synth.py OUT {0.5b|1.5b} [layers]"""
import json, os, struct, sys
import numpy as np

out, size = sys.argv[1], sys.argv[2]
DIMS = {
    # hidden, heads, kv heads, head_dim, inter, vocab, layers
    "0.5b": (896, 14, 2, 64, 4864, 151936, 24),
    "1.5b": (1536, 12, 2, 128, 8960, 151936, 28),
}
H, NH, NKV, HD, I, V, L = DIMS[size]
if len(sys.argv) > 3:
    L = int(sys.argv[3])
rng = np.random.default_rng(1234)
os.makedirs(out, exist_ok=True)

def nrm(shape, std=0.02):
    return (rng.standard_normal(shape, dtype=np.float32) * std).astype(np.float32)

tensors = {}
tensors["model.embed_tokens.weight"] = nrm((V, H))
tensors["model.norm.weight"] = np.ones(H, np.float32)
for l in range(L):
    p = f"model.layers.{l}."
    tensors[p + "input_layernorm.weight"] = np.ones(H, np.float32)
    tensors[p + "post_attention_layernorm.weight"] = np.ones(H, np.float32)
    tensors[p + "self_attn.q_proj.weight"] = nrm((NH * HD, H))
    tensors[p + "self_attn.q_proj.bias"] = nrm((NH * HD,))
    tensors[p + "self_attn.k_proj.weight"] = nrm((NKV * HD, H))
    tensors[p + "self_attn.k_proj.bias"] = nrm((NKV * HD,))
    tensors[p + "self_attn.v_proj.weight"] = nrm((NKV * HD, H))
    tensors[p + "self_attn.v_proj.bias"] = nrm((NKV * HD,))
    tensors[p + "self_attn.o_proj.weight"] = nrm((H, NH * HD))
    tensors[p + "mlp.gate_proj.weight"] = nrm((I, H))
    tensors[p + "mlp.up_proj.weight"] = nrm((I, H))
    tensors[p + "mlp.down_proj.weight"] = nrm((H, I))

header = {}
off = 0
order = list(tensors.keys())
for k in order:
    n = tensors[k].nbytes
    header[k] = {"dtype": "F32", "shape": list(tensors[k].shape), "data_offsets": [off, off + n]}
    off += n
hj = json.dumps(header, separators=(",", ":")).encode()
hj += b" " * ((8 - len(hj) % 8) % 8)
with open(os.path.join(out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(hj)))
    f.write(hj)
    for k in order:
        f.write(np.ascontiguousarray(tensors[k]).tobytes())

cfg = {
    "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "torch_dtype": "float32",
    "hidden_size": H, "intermediate_size": I, "num_hidden_layers": L,
    "num_attention_heads": NH, "num_key_value_heads": NKV,
    "max_position_embeddings": 32768, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0,
    "hidden_act": "silu", "tie_word_embeddings": True, "vocab_size": V,
    "bos_token_id": 151643, "eos_token_id": 151645,
    "attention_dropout": 0.0, "initializer_range": 0.02, "use_cache": True,
    "sliding_window": 32768, "max_window_layers": 21, "use_sliding_window": False,
}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
print("wrote", out, "layers", L, "bytes", off + 8 + len(hj))
