"""Decouple head_dim from hidden_size/num_attention_heads in the Flint and Inkling 2 tiny fixtures, as their released
configs do, and recompute each golden through the pipeline that made it.

Both releases set head_dim 128 where hidden_size/num_attention_heads is 64 (Flint) or 96 (Inkling 2), so the q/o widths
and the 1/sqrt(head_dim) scale differ from what hidden/heads gives. Each fixture had head_dim 16 = 64/4; it becomes 32
(Inkling 2 sets swa_head_dim with it, as its release does). Every tensor whose shape depends on head_dim is redrawn with
seeded normal values at the old tensor's mean and spread (pin_tiny_released_values.normal_like, its SEED); every other
tensor is the fixture's as before.

  flint     testdata/flint-tiny and testdata/flint_tiny_golden.json. The reference is FlintForCausalLM from transformers
            0ea108daf169 (the commit that added Flint), checked by SHA-256 as the original generator did. The weights
            keep the released safetensors layout; the golden keeps its 16-token prompt with a 6-token greedy continuation
            at sliding_window 8 and its window-513 section on the same weights.
  inkling2  decoder/testdata/inkling2-loop-tiny. The fixture is a GGUF, so its transformers checkpoint is rebuilt first
            with the original generator's seeds and fills (transformers 8e094f8970); the edited checkpoint's golden holds
            every visit's output and the logits of a 12-token prompt, and llama.cpp's convert_hf_to_gguf at 9fa7a33cbb
            (scripts/inkling2/convert_tiny.py) writes the GGUF.

    PYTHONPATH=<transformers@0ea108daf169 install> python3 scripts/pin_tiny_head_dim.py flint <repo root>
    LLAMACPP_DIR=<llama.cpp@9fa7a33cbb> python3 scripts/pin_tiny_head_dim.py inkling2 <repo root> <work dir>
"""

import gzip
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import torch
import transformers

from pin_tiny_released_values import SEED, normal_like

HEAD_DIM = 32


def redraw_resized(rng, old, new_shapes):
    """old: name -> tensor at the fixture's shapes. Returns the state for new_shapes and the redrawn names."""
    if set(old) != set(new_shapes):
        raise SystemExit(f"state keys differ: {sorted(set(old) ^ set(new_shapes))}")
    state, edited = {}, []
    for k in sorted(old):
        if tuple(old[k].shape) == tuple(new_shapes[k]):
            state[k] = old[k].clone()
            continue
        arr = normal_like(rng, old[k].double().numpy(), tuple(new_shapes[k]))
        state[k] = torch.from_numpy(arr).to(old[k].dtype)
        edited.append(k)
    return state, edited


def load_checked(model, state, edited):
    model.load_state_dict(state, strict=True)
    got = model.state_dict()
    for k in edited:
        if not torch.equal(got[k], state[k]):
            raise SystemExit(f"{k} did not load as written")


# Flint

FLINT_REVISION = "0ea108daf169dd66a1800e48a56d2251d4ff76bd"
FLINT_SHA256 = {
    "configuration_flint.py": "849eee3068846081077a7568663355802c8c4eec3741d92cd578d222bd144d00",
    "modeling_flint.py": "869d318cec68654ae4f6132a6d1462cff4d6f99ae811d75e6c9e7247dd99d772",
}
FLINT_PROMPT = [1, 7, 42, 100, 5, 200, 13, 88, 3, 71, 9, 17, 60, 33, 2, 88]
FLINT_N_NEW = 6
WINDOW_513 = 513
WINDOW_513_LEN = 1100
WINDOW_513_LENGTHS = [16, 256, 511, 512, 513, 514, 515, 800, 1025, 1026, 1027, 1100]


def flint_classes():
    import transformers.models.flint as pkg

    for fn, want in FLINT_SHA256.items():
        got = hashlib.sha256(open(os.path.join(os.path.dirname(pkg.__file__), fn), "rb").read()).hexdigest()
        if got != want:
            raise SystemExit(f"transformers flint {fn}: sha256 {got}, want {want} (transformers @ {FLINT_REVISION})")
    from transformers.models.flint.configuration_flint import FlintConfig
    from transformers.models.flint.modeling_flint import FlintForCausalLM

    return FlintConfig, FlintForCausalLM


def flint_config(FlintConfig, c):
    return FlintConfig(
        vocab_size=c["vocab_size"], hidden_size=c["hidden_size"], intermediate_size=c["intermediate_size"],
        num_hidden_layers=c["num_hidden_layers"], num_attention_heads=c["num_attention_heads"],
        num_key_value_heads=c["num_key_value_heads"], head_dim=c["head_dim"], hidden_act=c["hidden_act"],
        max_position_embeddings=c["max_position_embeddings"], initializer_range=c["initializer_range"],
        rms_norm_eps=c["rms_norm_eps"], use_cache=c["use_cache"], tie_word_embeddings=c["tie_word_embeddings"],
        rope_parameters={"rope_type": "default", "rope_theta": c["rope_theta"]}, sliding_window=c["sliding_window"],
        attention_dropout=c["attention_dropout"], decoder_sparse_step=c["decoder_sparse_step"],
        moe_intermediate_size=c["moe_intermediate_size"],
        shared_expert_intermediate_size=c["shared_expert_intermediate_size"],
        num_experts_per_tok=c["num_experts_per_tok"], num_experts=c["num_experts"], norm_topk_prob=c["norm_topk_prob"],
        mlp_only_layers=c["mlp_only_layers"], layer_types=c["layer_types"], attention_bias=c["attention_bias"],
    )


def flint_to_released(sd, moe_inter):
    """transformers' keys (self_attn.sinks, fused 3D experts) -> the released layout (softmax_offset, per-expert)."""
    out = {}
    for k, v in sd.items():
        if k.endswith(".self_attn.sinks"):
            out[k[: -len(".sinks")] + ".softmax_offset"] = v.contiguous()
        elif k.endswith(".mlp.experts.gate_up_proj"):
            prefix = k[: -len(".gate_up_proj")]
            for e in range(v.shape[0]):
                out[f"{prefix}.{e}.gate_proj.weight"] = v[e, :moe_inter, :].contiguous()
                out[f"{prefix}.{e}.up_proj.weight"] = v[e, moe_inter:, :].contiguous()
        elif k.endswith(".mlp.experts.down_proj"):
            prefix = k[: -len(".down_proj")]
            for e in range(v.shape[0]):
                out[f"{prefix}.{e}.down_proj.weight"] = v[e].contiguous()
        else:
            out[k] = v.contiguous()
    return out


def flint_from_released(st, hf_keys, moe_inter):
    out = {}
    for k in hf_keys:
        if k.endswith(".self_attn.sinks"):
            out[k] = st[k[: -len(".sinks")] + ".softmax_offset"]
        elif k.endswith(".mlp.experts.gate_up_proj"):
            p = k[: -len(".gate_up_proj")]
            n = sum(1 for x in st if x.startswith(p + ".") and x.endswith(".gate_proj.weight"))
            out[k] = torch.stack([torch.cat([st[f"{p}.{e}.gate_proj.weight"], st[f"{p}.{e}.up_proj.weight"]]) for e in range(n)])
        elif k.endswith(".mlp.experts.down_proj"):
            p = k[: -len(".down_proj")]
            n = sum(1 for x in st if x.startswith(p + ".") and x.endswith(".down_proj.weight"))
            out[k] = torch.stack([st[f"{p}.{e}.down_proj.weight"] for e in range(n)])
        else:
            out[k] = st[k]
    return out


def set_flint_window(model, w):
    model.config.sliding_window = w
    for layer in model.model.layers:
        if layer.self_attn.sliding_window is not None:
            layer.self_attn.sliding_window = w


def pin_flint(root):
    from safetensors.torch import load_file, save_file

    FlintConfig, FlintForCausalLM = flint_classes()
    ckpt = os.path.join(root, "testdata", "flint-tiny")
    golden_path = os.path.join(root, "testdata", "flint_tiny_golden.json")
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    st = load_file(os.path.join(ckpt, "model.safetensors"))
    moe_inter = cfg["moe_intermediate_size"]

    old_model = FlintForCausalLM(flint_config(FlintConfig, cfg)).eval().float()
    old = flint_from_released(st, old_model.state_dict().keys(), moe_inter)
    load_checked(old_model, old, list(old))
    if flint_to_released(old_model.state_dict(), moe_inter).keys() != st.keys():
        raise SystemExit("flint layout round trip changed the key set")

    cfg["head_dim"] = HEAD_DIM
    model = FlintForCausalLM(flint_config(FlintConfig, cfg)).eval().float()
    state, edited = redraw_resized(np.random.default_rng(SEED), old, {k: v.shape for k, v in model.state_dict().items()})
    load_checked(model, state, edited)

    with torch.no_grad():
        last_logits = model(input_ids=torch.tensor([FLINT_PROMPT]), use_cache=False).logits[0, -1].float().tolist()
        cur, cont = list(FLINT_PROMPT), []
        for _ in range(FLINT_N_NEW):
            o = model(input_ids=torch.tensor([cur]), use_cache=False)
            cont.append(int(o.logits[0, -1].argmax()))
            cur.append(cont[-1])

    set_flint_window(model, WINDOW_513)
    win_ids = [(i * 31 + 7) % cfg["vocab_size"] for i in range(WINDOW_513_LEN)]
    with torch.no_grad():
        win_out = model(input_ids=torch.tensor([win_ids]), use_cache=False).logits[0].float()
    checkpoints = [
        {"len": n, "pos": n - 1, "argmax": int(win_out[n - 1].argmax()), "logits": win_out[n - 1].tolist()}
        for n in WINDOW_513_LENGTHS
    ]
    set_flint_window(model, cfg["sliding_window"])

    save_file(flint_to_released(model.state_dict(), moe_inter), os.path.join(ckpt, "model.safetensors"))
    with open(os.path.join(ckpt, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    golden = {
        "note": (
            "tiny-random FlintForCausalLM (transformers @ " + FLINT_REVISION[:10] + "), CPU fp32, head_dim "
            + str(HEAD_DIM) + " decoupled from hidden_size/num_attention_heads (scripts/pin_tiny_head_dim.py); "
            "includes 16-token prompt + 6-token greedy continuation at sliding_window=8, and 1,100-token "
            "window-boundary golden at sliding_window=513 (lengths 512, 513, 514, 1100 and intermediate positions)."
        ),
        "code_revision": FLINT_REVISION,
        "code_sha256": FLINT_SHA256,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "seed": SEED,
        "redrawn": edited,
        "config": cfg,
        "prompt_ids": FLINT_PROMPT,
        "argmax": int(torch.tensor(last_logits).argmax()),
        "last_logits": last_logits,
        "n_new": FLINT_N_NEW,
        "continuation_ids": cont,
        "window_513": {"sliding_window": WINDOW_513, "prompt_len": WINDOW_513_LEN, "checkpoints": checkpoints},
    }
    with open(golden_path, "w") as f:
        json.dump(golden, f)
    print(f"flint-tiny: head_dim {HEAD_DIM}, redrew {len(edited)} tensors, argmax={golden['argmax']} cont={cont}")
    for cp in checkpoints:
        if cp["len"] in (512, 513, 514, 1100):
            print(f"  window_513 len={cp['len']}: argmax={cp['argmax']}")


# Inkling 2

INKLING2_REVISION = "8e094f8970a60ca83052e2c199783b247b8fc13e"
LLAMACPP_REVISION = "9fa7a33cbbba2400eeb773a475038bc49e4dbe16"
INKLING2_IDS = [3, 17, 42, 5, 88, 23, 23, 61, 7, 70, 11, 54]


def inkling2_config(head_dim):
    from transformers import Inkling2LoopTextConfig

    cfg = Inkling2LoopTextConfig(
        vocab_size=96, unpadded_vocab_size=90, hidden_size=64, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=head_dim,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=head_dim,
        sliding_window_size=4, d_rel=4, rel_extent=8, log_scaling_n_floor=4, log_scaling_alpha=0.5,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        n_layers_per_attn_res_block=2, n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=16,
        loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=3, loop_gate_rank=8,
        qk_l2_clip_threshold=6.0, rel_l2_clip_threshold=3.0, mlp_gate_softcap=2.0, mlp_up_softcap=3.0,
        final_logit_softcapping=5.0, conv_kernel_size=4, route_scale=8.0, rms_norm_eps=1e-6,
        eos_token_id=89, pad_token_id=None,
    )
    cfg._attn_implementation = "eager"
    return cfg


def inkling2_original():
    """The fixture's checkpoint before this change: the original generator's config (head_dim 16), seeds and fills."""
    from transformers import Inkling2LoopForCausalLM

    torch.manual_seed(1234)
    model = Inkling2LoopForCausalLM(inkling2_config(16)).float().eval()
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or "layernorm" in name:
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith(".scale"):
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif "query" in name:
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif "e_score_correction_bias" in name:
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            else:
                fan = p.shape[-1] if p.ndim >= 2 else 1
                std = 0.5 if p.ndim < 2 else 1.0 / math.sqrt(fan)
                p.copy_(std * torch.randn(p.shape, generator=g))
        for name, b in model.named_buffers():
            if "e_score_correction_bias" in name:
                b.copy_(0.2 * torch.randn(b.shape, generator=g))
    return model


def pin_inkling2(root, work):
    from transformers import Inkling2LoopForCausalLM

    out_dir = os.path.join(root, "decoder", "testdata", "inkling2-loop-tiny")
    hf_dir = os.path.join(work, "tiny2")  # convert_hf_to_gguf names the model from this directory: general.name "Tiny2"
    os.makedirs(hf_dir, exist_ok=True)

    old = inkling2_original().state_dict()
    model = Inkling2LoopForCausalLM(inkling2_config(HEAD_DIM)).float().eval()
    state, edited = redraw_resized(np.random.default_rng(SEED), old, {k: v.shape for k, v in model.state_dict().items()})
    load_checked(model, state, edited)

    ids = torch.tensor([INKLING2_IDS])
    visits = []
    for layer in model.model.layers:
        layer.register_forward_hook(
            lambda mod, args, kwargs, out: visits.append((out[0] if isinstance(out, tuple) else out)[0].detach().clone()),
            with_kwargs=True,
        )
    with torch.no_grad():
        full = model(input_ids=ids, use_cache=False).logits[0]
    if len(visits) != 10:
        raise SystemExit(f"{len(visits)} visits, want 10")
    hid = [v.tolist() for v in visits]
    visits.clear()
    # transformers' own cached path (prefill 5, then one token at a time) must agree with the full-sequence forward.
    with torch.no_grad():
        o = model(input_ids=ids[:, :5], use_cache=True)
        cache = o.cache if hasattr(o, "cache") else o.past_key_values
        rows = [o.logits[0, i] for i in range(5)]
        for t in range(5, ids.shape[1]):
            o = model(input_ids=ids[:, t : t + 1], cache=cache, use_cache=True)
            cache = o.cache if hasattr(o, "cache") else o.past_key_values
            rows.append(o.logits[0, 0])
    cached_diff = float((torch.stack(rows) - full).abs().max())

    model.save_pretrained(hf_dir, safe_serialization=True)
    golden = {
        "input_ids": INKLING2_IDS,
        "visits": hid,
        "logits": full.tolist(),
        "note": "visits[v][t] is decoder-layer output at visit v (10 visits: 0,1, core 2,3 x3, 4,5), position t",
    }
    with open(os.path.join(out_dir, "golden.json.gz"), "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write(json.dumps(golden).encode())
    convert = os.path.join(root, "scripts", "inkling2", "convert_tiny.py")
    subprocess.run([sys.executable, convert, hf_dir, os.path.join(out_dir, "inkling2-loop-tiny.gguf")], check=True)
    print(
        f"inkling2-loop-tiny: head_dim and swa_head_dim {HEAD_DIM}, redrew {len(edited)} tensors, "
        f"cached-vs-full max|diff| {cached_diff:.3g}, argmax {full.argmax(-1).tolist()}"
    )


def main():
    print(f"torch {torch.__version__}, transformers {transformers.__version__} ({transformers.__file__})")
    which, root = sys.argv[1], sys.argv[2]
    if which == "flint":
        pin_flint(root)
    elif which == "inkling2":
        pin_inkling2(root, sys.argv[3])
    else:
        raise SystemExit(f"unknown fixture {which!r}: flint or inkling2")


if __name__ == "__main__":
    main()
