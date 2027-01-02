#!/usr/bin/env python3
"""BitNet b1.58 reference goldens from transformers' BitNetForCausalLM, in float32.

  pin_bitnet.py tiny <anchor.json>   writes decoder/testdata/bitnet-tiny/, and its float32 golden to <anchor.json>: the anchor of
                                     refforward, which writes decoder/testdata/bitnet_tiny_text_golden.json
  pin_bitnet.py real <checkpoint>    writes decoder/testdata/bitnet_real_golden.json.gz

AutoModelForCausalLM.from_pretrained does not load the packed checkpoint's rotary table and head correctly, so the model is
built and filled here: AutoBitLinear in every projection (never lm_head), the packed weights unpacked by its own load hook,
the head tied to the embedding, and the rotary buffer (non-persistent) rebuilt off the meta device.

The ternary weights stay bf16, which holds -1, 0 and 1 exactly, and are widened per call, so a real checkpoint's float32
forward needs about 6 GB.
"""
import gzip
import json
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # the reference functions run eagerly: torch.compile needs a C++ toolchain

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import BitNetConfig, BitNetForCausalLM
from transformers.integrations.bitnet import ActQuant, AutoBitLinear, replace_with_bitnet_linear
from transformers.models.bitnet.modeling_bitnet import BitNetRotaryEmbedding
from transformers.utils.quantization_config import BitNetQuantConfig

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.join(HERE, "..", "decoder", "testdata")
QUANT = {"quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": "offline"}


def forward_f32(self, x):
    return F.linear(ActQuant.apply(x), self.weight.to(x.dtype), None) * self.weight_scale.to(x.dtype)


def load(path):
    with open(os.path.join(path, "config.json")) as fh:
        raw = json.load(fh)
    raw.pop("auto_map", None)
    qc = raw.pop("quantization_config")
    cfg = BitNetConfig(**raw)
    with torch.device("meta"):
        m = BitNetForCausalLM._from_config(cfg, dtype=torch.bfloat16, attn_implementation="eager")
    m = replace_with_bitnet_linear(m, modules_to_not_convert=["lm_head"], quantization_config=BitNetQuantConfig(**qc))
    m = m.to(torch.bfloat16)
    with safe_open(os.path.join(path, "model.safetensors"), "pt") as f:
        sd = {k: f.get_tensor(k) for k in f.keys()}
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not missing and not unexpected, (missing, unexpected)
    for mod in m.modules():
        if not isinstance(mod, AutoBitLinear):
            for p in mod.parameters(recurse=False):
                p.data = p.data.float()
    m.tie_weights()
    m.model.rotary_emb = BitNetRotaryEmbedding(config=cfg)
    AutoBitLinear.forward = forward_f32
    assert not [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    return m.eval()


@torch.no_grad()
def greedy(m, ids, n):
    ids, out = list(ids), []
    for _ in range(n):
        nxt = int(m(torch.tensor([ids])).logits[0, -1].argmax())
        out.append(nxt)
        ids.append(nxt)
    return out


def tiny(anchor):
    out = os.path.join(TD, "bitnet-tiny")
    os.makedirs(out, exist_ok=True)
    g = torch.Generator().manual_seed(158)
    hid, inter, heads, kv, vocab, layers = 64, 96, 4, 2, 256, 2
    hd = hid // heads
    cfg = {
        "architectures": ["BitNetForCausalLM"], "model_type": "bitnet", "hidden_act": "relu2", "hidden_size": hid,
        "intermediate_size": inter, "num_attention_heads": heads, "num_key_value_heads": kv, "num_hidden_layers": layers,
        "vocab_size": vocab, "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
        "tie_word_embeddings": True, "bos_token_id": 1, "eos_token_id": 2, "quantization_config": QUANT,
    }
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")
    sd, bf = {}, torch.bfloat16
    norm = lambda n: (0.5 + torch.rand(n, generator=g)).to(bf)

    def ternary(name, rows, cols, scale):
        codes = torch.randint(0, 3, (rows, cols), generator=g, dtype=torch.uint8)
        q = rows // 4
        sd[name + ".weight"] = codes[:q] | codes[q:2 * q] << 2 | codes[2 * q:3 * q] << 4 | codes[3 * q:] << 6
        sd[name + ".weight_scale"] = torch.tensor([scale], dtype=bf)

    sd["model.embed_tokens.weight"] = (torch.randn(vocab, hid, generator=g) * 0.25).to(bf)
    sd["model.norm.weight"] = norm(hid)
    for i in range(layers):
        p = f"model.layers.{i}."
        ternary(p + "self_attn.q_proj", heads * hd, hid, 0.25 + 0.125 * i)
        ternary(p + "self_attn.k_proj", kv * hd, hid, 0.375)
        ternary(p + "self_attn.v_proj", kv * hd, hid, 0.5)
        ternary(p + "self_attn.o_proj", hid, heads * hd, 0.1875)
        ternary(p + "mlp.gate_proj", inter, hid, 0.3125)
        ternary(p + "mlp.up_proj", inter, hid, 0.4375)
        ternary(p + "mlp.down_proj", hid, inter, 0.15625)
        sd[p + "input_layernorm.weight"] = norm(hid)
        sd[p + "post_attention_layernorm.weight"] = norm(hid)
        sd[p + "self_attn.attn_sub_norm.weight"] = norm(hid)
        sd[p + "mlp.ffn_sub_norm.weight"] = norm(inter)
    save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    m, ids = load(out), [1, 7, 13, 42, 99, 200]
    with torch.no_grad():
        last = m(torch.tensor([ids])).logits[0, -1].float()
    rec = {"prompt_ids": ids, "argmax": int(last.argmax()), "last_logits": last.tolist(), "continuation_ids": greedy(m, ids, 8)}
    with open(anchor, "w") as fh:
        json.dump(rec, fh)
        fh.write("\n")
    print(rec["argmax"], rec["continuation_ids"])


def real(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    m = load(path)
    text = ("The water cycle moves water between the oceans, the air and the land. Heat from the sun evaporates water from the "
            "sea; the vapour cools, condenses into clouds and falls as rain or snow.")
    ids = [tok.bos_token_id] + tok(text, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        lg = m(torch.tensor([ids])).logits[0].float()
    # A fixed stride of the vocabulary, so the golden is small and the cosine still covers ordinary and rare ids.
    sub = list(range(0, lg.shape[1], 257))
    prompt = [tok.bos_token_id] + tok("The capital of France is", add_special_tokens=False)["input_ids"]
    rec = {"reference": "transformers BitNetForCausalLM, float32", "ids": ids, "argmax": lg.argmax(-1).tolist(),
           "margin": [float(t[0] - t[1]) for t in lg.topk(2, -1).values], "sample_ids": sub,
           "sample_logits": [[round(v, 5) for v in r] for r in lg[:, sub].tolist()],
           "prompt_ids": prompt, "continuation_ids": greedy(m, prompt, 24)}
    with gzip.GzipFile(os.path.join(TD, "bitnet_real_golden.json.gz"), "wb", mtime=0) as fh:
        fh.write(json.dumps(rec).encode())
    print(len(ids), repr(tok.decode(rec["continuation_ids"])))


if len(sys.argv) == 3 and sys.argv[1] == "tiny":
    tiny(sys.argv[2])
elif len(sys.argv) == 3 and sys.argv[1] == "real":
    real(sys.argv[2])
else:
    sys.exit(__doc__)
