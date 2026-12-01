#!/usr/bin/env python3
"""MX3: the MTP head's draft acceptance on Qwen3.6-35B-A3B, offline, on the CPU (docs/spec/09-mtp-heads.md's measurement).

Reads TestMXRouteTrace's output: each prompt's token ids (prompt + greedy continuation from the CUDA resident) and the trunk's
residual after the last layer at every position. Runs the checkpoint's one MTP block through Hugging Face's own
Qwen3_5MoeDecoderLayer (a full-attention layer: QK-normed gated attention, partial interleaved RoPE, the routed experts and the
gated shared expert), so the block is the reference implementation rather than a second one written for the measurement:

    x_i   = fc( concat( pre_fc_norm_embedding(embed(s[i+1])), pre_fc_norm_hidden(feature_i) ) )
    o_i   = mtp.norm( block(x) )_i                          causal over the MTP rows, position i
    d1_i  = argmax( lm_head(o_i) )                          the draft of s[i+2]

and drafts K tokens per position by feeding (embed(d_k), o_k) back at position i+k, each chain attending to the MTP rows 0..i
and to its own earlier steps (the head's KV over the realized prefix, then its own drafts). accepted(i) is the leading run of
drafts equal to the target's greedy tokens s[i+2..]. Every decode position is a draft position.

feature_i is the trunk's residual at i after the model's final norm (--feature normed, the default: what vLLM's and SGLang's MTP
proposers hand the head) or before it (--feature raw, what the 0.8B probe in 09 fed). The other is reported as an ablation.

    ~/g4venv/bin/python -I scripts/mx_mtp_accept.py <mx1 dir> <checkpoint dir> [--k 6] [--feature normed|raw] [--out report.json]
"""

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class Tensors:
    def __init__(self, ckpt):
        with open(os.path.join(ckpt, "model.safetensors.index.json")) as f:
            self.map = json.load(f)["weight_map"]
        self.ckpt = ckpt
        self.open = {}

    def get(self, name):
        shard = self.map[name]
        if shard not in self.open:
            self.open[shard] = safe_open(os.path.join(self.ckpt, shard), framework="pt")
        return self.open[shard].get_tensor(name).float()


def build(ckpt):
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M

    cfg = AutoConfig.from_pretrained(ckpt).text_config
    cfg._attn_implementation = "eager"
    full = cfg.layer_types.index("full_attention")
    T = Tensors(ckpt)
    layer = M.Qwen3_5MoeDecoderLayer(cfg, layer_idx=full).eval()
    sd = {}
    for k in layer.state_dict():
        sd[k] = T.get("mtp.layers.0." + k)
    missing = [k for k in T.map if k.startswith("mtp.layers.0.") and k[len("mtp.layers.0."):] not in sd]
    assert not missing, f"mtp tensors the layer did not take: {missing}"
    layer.load_state_dict(sd, strict=True)
    norm = lambda name: _norm(cfg, T.get(name))
    head = {
        "layer": layer,
        "rotary": M.Qwen3_5MoeTextRotaryEmbedding(cfg),
        "fc": T.get("mtp.fc.weight"),
        "norm_e": norm("mtp.pre_fc_norm_embedding.weight"),
        "norm_h": norm("mtp.pre_fc_norm_hidden.weight"),
        "norm_o": norm("mtp.norm.weight"),
        "final": norm("model.language_model.norm.weight"),
        "embed": T.get("model.language_model.embed_tokens.weight"),
        "lm": T.get("lm_head.weight"),
        "cfg": cfg,
    }
    log(f"[mx3] head built: layer_idx {full} ({cfg.layer_types[full]}), fc {tuple(head['fc'].shape)}, lm {tuple(head['lm'].shape)}")
    return head


def _norm(cfg, w):
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M

    n = M.Qwen3_5MoeRMSNorm(w.shape[0], eps=cfg.rms_norm_eps)
    n.weight.data.copy_(w)
    return n.eval()


@torch.no_grad()
def mtp_forward(H, x, pos, allow):
    """x [R, hidden] MTP inputs (after fc), pos [R] positions, allow [R, R] bool (row may attend to column). Returns mtp.norm(block(x))."""
    R = x.shape[0]
    pe = H["rotary"](x[None], torch.as_tensor(pos)[None])
    mask = torch.zeros(1, 1, R, R)
    mask.masked_fill_(~allow[None, None], torch.finfo(torch.float32).min)
    y = H["layer"](x[None], position_embeddings=pe, attention_mask=mask)
    return H["norm_o"](y[0])


@torch.no_grad()
def fc_in(H, tok, feat):
    e = H["norm_e"](H["embed"][tok])
    f = H["norm_h"](feat)
    return torch.cat([e, f], dim=-1) @ H["fc"].T


@torch.no_grad()
def run_prompt(H, p, feats, K, feature):
    s = p["prompt_ids"] + p["gen_ids"]
    P = len(p["prompt_ids"])
    N = feats.shape[0]  # positions 0..N-1, N == len(s) - 1
    assert N == len(s) - 1, (N, len(s))
    h = torch.from_numpy(feats)
    hn = H["final"](h)
    # The trunk's own next-token check: argmax(lm_head(final_norm(h_i))) against s[i+1], over the decode positions.
    dec = range(P - 1, N)
    agree = sum(int(torch.argmax(hn[i] @ H["lm"].T)) == s[i + 1] for i in dec)
    fh = hn if feature == "normed" else h
    # Draft positions: every decode position whose K drafts all have a target token to compare with (s[i+K+1] exists).
    D = [i for i in dec if i + K + 1 <= len(s) - 1]
    x0 = fc_in(H, torch.as_tensor(s[1 : N + 1]), fh)  # prefix row i: (s[i+1], h_i)
    allow0 = torch.tril(torch.ones(N, N, dtype=torch.bool))
    o_prev = mtp_forward(H, x0, list(range(N)), allow0)[D]  # step-1 outputs at the draft positions
    drafts = [torch.argmax(o_prev @ H["lm"].T, dim=-1)]
    chain_x = []
    for k in range(2, K + 1):
        xk = fc_in(H, drafts[-1], o_prev)
        chain_x.append(xk)
        X = torch.cat([x0] + chain_x)
        pos = list(range(N))
        for j in range(k - 1):
            pos += [i + j + 1 for i in D]
        R = X.shape[0]
        allow = torch.zeros(R, R, dtype=torch.bool)
        allow[:N, :N] = allow0
        for j in range(k - 1):
            base = N + j * len(D)
            for di, i in enumerate(D):
                r = base + di
                allow[r, : i + 1] = True  # the prefix rows 0..i
                for jj in range(j + 1):  # its own chain rows up to this step
                    allow[r, N + jj * len(D) + di] = True
        out = mtp_forward(H, X, pos, allow)
        o_prev = out[N + (k - 2) * len(D) :]
        drafts.append(torch.argmax(o_prev @ H["lm"].T, dim=-1))
    acc = []
    for di, i in enumerate(D):
        n = 0
        for k in range(K):
            if int(drafts[k][di]) != s[i + 2 + k]:
                break
            n += 1
        acc.append(n)
    return acc, agree, len(dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mx1")
    ap.add_argument("ckpt")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--feature", choices=["normed", "raw"], default="normed")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (a smoke run)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("MX_THREADS", "8")))
    with gzip.open(os.path.join(a.mx1, "route-trace.json.gz"), "rt") as f:
        meta = json.load(f)
    H = build(a.ckpt)
    hidden = meta["hidden"]
    rep = {"k": a.k, "feature": a.feature, "prompts": []}
    allacc = []
    t0 = time.time()
    prompts = meta["prompts"][: a.limit or None]
    for n, p in enumerate(prompts):
        raw = np.fromfile(os.path.join(a.mx1, p["feature_file"]), dtype="<f4").reshape(p["feature_rows"], hidden)
        acc, agree, ndec = run_prompt(H, p, raw, a.k, a.feature)
        hist = [acc.count(j) for j in range(a.k + 1)]
        allacc += acc
        rep["prompts"].append({"id": p["id"], "suite": p["suite"], "split": p["split"], "positions": len(acc), "hist": hist,
                               "mean_accepted": sum(acc) / max(1, len(acc)), "trunk_next_token_agree": agree, "trunk_positions": ndec})
        el = time.time() - t0
        log(f"[mx3] prompt {n + 1}/{len(prompts)} ({p['suite']}): {len(acc)} positions, mean accepted {sum(acc) / max(1, len(acc)):.3f}, "
            f"hist {hist}, trunk agree {agree}/{ndec}; elapsed {el:.0f} s, about {el / (n + 1) * (len(prompts) - n - 1):.0f} s left")
    K = a.k
    hist = [allacc.count(j) for j in range(K + 1)]
    tot = len(allacc)
    rep["positions"] = tot
    rep["hist"] = hist
    rep["mean_accepted"] = sum(allacc) / tot
    # Tokens per verify round with K' <= K drafts: 1 + E[min(accepted, K')].
    rep["tokens_per_round"] = {str(k): 1 + sum(min(x, k) for x in allacc) / tot for k in range(1, K + 1)}
    rep["first_draft_acceptance"] = 1 - hist[0] / tot
    for suite in sorted({p["suite"] for p in rep["prompts"]}):
        acc = []
        for p in rep["prompts"]:
            if p["suite"] == suite:
                for j, c in enumerate(p["hist"]):
                    acc += [j] * c
        rep.setdefault("by_suite", {})[suite] = {"positions": len(acc), "tokens_per_round_k": {str(k): 1 + sum(min(x, k) for x in acc) / len(acc) for k in range(1, K + 1)}}
    js = json.dumps(rep, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(js + "\n")
    print(js)


if __name__ == "__main__":
    sys.exit(main())
