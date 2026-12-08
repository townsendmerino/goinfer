"""Re-derive goinfer's committed tiny text goldens from Hugging Face transformers.

For each (fixture dir, golden json) pair, load the committed checkpoint with
AutoModelForCausalLM in float64, run the golden's prompt_ids with no KV cache,
and compare the last-token logits, argmax and greedy continuation with what the
golden stores. It builds nothing and writes nothing: it only proves that a
committed golden is what transformers computes on the committed fixture.

    python3 verify_tiny_goldens.py <goinfer>/decoder/testdata [family ...]

It lists only the families whose goldens still come straight from transformers.
The thirteen dense families it first covered now take their goldens from
refforward v0.22.0; their entries are in this file at commit f93563dc0.
"""

import json
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM

# family -> (fixture dir, golden file), all under decoder/testdata.
PAIRS = {
    "granitemoe": ("granitemoe-tiny", "granitemoe_tiny_text_golden.json"),
    "olmoe": ("olmoe-tiny", "olmoe_tiny_text_golden.json"),
    "dots1": ("dots1-tiny", "dots1_tiny_text_golden.json"),
    "hunyuan_v1_moe": ("hunyuan-moe-tiny", "hunyuan_v1_moe_tiny_text_golden.json"),
}


def check(root, family):
    ckpt, golden_name = PAIRS[family]
    golden = json.load(open(f"{root}/{golden_name}"))
    # experts_implementation="eager": the grouped/batched MoE kernels accept only f32/bf16/f16,
    # and the per-expert loop is also the plainest statement of the routing. Ignored by dense models.
    model = AutoModelForCausalLM.from_pretrained(
        f"{root}/{ckpt}", dtype=torch.float64, experts_implementation="eager"
    ).eval()
    ids = list(golden["prompt_ids"])
    want = torch.tensor(golden["last_logits"], dtype=torch.float64)
    with torch.no_grad():
        got = model(torch.tensor([ids]), use_cache=False).logits[0, -1].double()
        cont, seq = [], list(ids)
        for _ in range(len(golden["continuation_ids"])):
            nxt = int(model(torch.tensor([seq]), use_cache=False).logits[0, -1].argmax())
            cont.append(nxt)
            seq.append(nxt)
    max_abs = float((got - want).abs().max())
    cos = float(torch.nn.functional.cosine_similarity(got, want, dim=0))
    ok = int(got.argmax()) == golden["argmax"] and cont == golden["continuation_ids"] and max_abs < 1e-5
    print(
        f"{'OK  ' if ok else 'FAIL'} {family:18s} {type(model).__name__:28s} maxAbs={max_abs:.3e} cos={cos:.12f} "
        f"argmax={int(got.argmax())}/{golden['argmax']} cont={'match' if cont == golden['continuation_ids'] else cont}"
    )
    return ok


def main():
    root = sys.argv[1]
    families = sys.argv[2:] or list(PAIRS)
    print(f"torch {torch.__version__}, transformers {transformers.__version__}")
    bad = []
    for fam in families:
        try:
            if not check(root, fam):
                bad.append(fam)
        except Exception as e:  # keep going: one unloadable family must not hide the rest
            print(f"ERR  {fam:18s} {type(e).__name__}: {str(e)[:200]}")
            bad.append(fam)
    print(f"{len(families) - len(bad)}/{len(families)} re-derived" + (f"; not re-derived: {', '.join(bad)}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
