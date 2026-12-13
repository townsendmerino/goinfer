#!/usr/bin/env python3
"""Released-weight oracle: transformers float32 against goinfer's CPU f32 forward, per position.

  hf_oracle.py ids <ckpt> <prompt.txt> <ids.json>          tokenize a prompt (adds the tokenizer's special tokens)
  hf_oracle.py ref <ckpt> <ids.json> <prefix>              run transformers f32; write <prefix>.ref.logits.npy and .ref.hidden.npy
  hf_oracle.py cmp <ids.json> <ref prefix> <goinfer prefix> compare with <goinfer prefix>.logits.f32 / .hidden.f32
"""
import json
import sys

import numpy as np


def cos(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def main():
    mode = sys.argv[1]
    if mode == "ids":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(sys.argv[2])
        ids = tok(open(sys.argv[3]).read().rstrip("\n"))["input_ids"]
        json.dump(ids, open(sys.argv[4], "w"))
        print(len(ids), "tokens", ids[:12])
    elif mode == "ref":
        import torch
        import transformers
        from transformers import AutoModelForCausalLM
        torch.manual_seed(0)
        ids = json.load(open(sys.argv[3]))
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(sys.argv[2], trust_remote_code=True)
        released = json.load(open(sys.argv[2] + "/config.json")).get("layer_types")
        if released is not None and list(cfg.layer_types) != released:
            # transformers 5.15.0 to 5.16.1 rewrite a custom-code config's legacy layer-type names ("conv" becomes
            # "linear_attention") after the config's own validation; model code that keys on the released names then
            # fails. Put the released values back; the model code and the weights are untouched.
            print("RESTORING released layer_types; transformers had rewritten them to", sorted(set(cfg.layer_types)))
            object.__setattr__(cfg, "layer_types", list(released))
        model = AutoModelForCausalLM.from_pretrained(sys.argv[2], config=cfg, dtype=torch.float32, trust_remote_code=True).eval()
        if released is not None:
            assert list(model.config.layer_types) == released, model.config.layer_types
        bad = [(n, tuple(b.shape)) for n, b in model.named_buffers() if b.is_floating_point() and not torch.isfinite(b).all()]
        print("transformers", transformers.__version__, "torch", torch.__version__, "class", type(model).__name__,
              "param dtype", next(model.parameters()).dtype, "non-finite buffers", bad)
        for n, b in model.named_buffers():
            if b.is_floating_point():
                print("buffer", n, tuple(b.shape), "absmax %.4g absmin %.4g" % (b.abs().max().item(), b.abs().min().item()))
        with torch.no_grad():
            out = model(torch.tensor([ids]), output_hidden_states=True, use_cache=False)
        np.save(sys.argv[4] + ".ref.logits.npy", out.logits[0].float().numpy())
        np.save(sys.argv[4] + ".ref.hidden.npy", torch.stack([h[0] for h in out.hidden_states]).float().numpy())
        print("logits", tuple(out.logits.shape), "hidden_states", len(out.hidden_states))
    elif mode == "cmp":
        ids = json.load(open(sys.argv[2]))
        ref = np.load(sys.argv[3] + ".ref.logits.npy")
        got = np.fromfile(sys.argv[4] + ".logits.f32", dtype="<f4").reshape(len(ids), -1)
        assert ref.shape == got.shape, (ref.shape, got.shape)
        assert np.isfinite(ref).all() and np.isfinite(got).all()
        c = cos(ref, got)
        agree = (ref.argmax(-1) == got.argmax(-1))
        print("positions %d  cosine_min %.6f (1-cos %.3g, at pos %d)  cosine_mean %.6f  argmax %d/%d (%.1f%%)  max|dlogit| %.3g" % (
            len(ids), c.min(), 1 - c.min(), int(c.argmin()), c.mean(), agree.sum(), len(ids), 100 * agree.mean(),
            np.abs(ref.astype(np.float64) - got).max()))
        if not agree.all():
            print("argmax misses at", np.nonzero(~agree)[0].tolist())
        rh = np.load(sys.argv[3] + ".ref.hidden.npy")  # [L+1][pos][H]; index 0 is the embedding output
        nl = rh.shape[0] - 1
        gh = np.fromfile(sys.argv[4] + ".hidden.f32", dtype="<f4").reshape(len(ids), nl, -1).transpose(1, 0, 2)
        for l in range(nl):
            cl = cos(rh[l + 1], gh[l])
            rel = np.abs(rh[l + 1].astype(np.float64) - gh[l]).max() / np.abs(rh[l + 1]).max()
            print("after layer %2d  worst cosine %.8f (pos %d)  max rel diff %.3g" % (l, cl.min(), int(cl.argmin()), rel))


main()
