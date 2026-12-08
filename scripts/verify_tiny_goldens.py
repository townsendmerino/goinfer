"""Re-derive goinfer's committed tiny text goldens from Hugging Face transformers.

For each (fixture dir, golden json) pair, load the committed checkpoint with
AutoModelForCausalLM in float64, run the golden's prompt_ids with no KV cache,
and compare the last-token logits, argmax and greedy continuation with what the
golden stores. It builds nothing and writes nothing: it only proves that a
committed golden is what transformers computes on the committed fixture.

    python3 verify_tiny_goldens.py <goinfer>/decoder/testdata [family ...]
"""

import json
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM

# family -> (fixture dir, golden file), all under decoder/testdata.
PAIRS = {
    "arcee": ("arcee-tiny", "arcee_tiny_text_golden.json"),
    "seed_oss": ("seed-oss-tiny", "seed_oss_tiny_text_golden.json"),
    "ernie4_5": ("ernie4-5-tiny", "ernie4_5_tiny_text_golden.json"),
    "helium": ("helium-tiny", "helium_tiny_text_golden.json"),
    "glm4": ("glm4-tiny", "glm4_tiny_text_golden.json"),
    "glm": ("glm1-tiny", "glm_tiny_text_golden.json"),
    "stablelm": ("stablelm-tiny", "stablelm_tiny_text_golden.json"),
    "olmo": ("olmo-tiny", "olmo_tiny_text_golden.json"),
    "olmo2": ("olmo2-tiny", "olmo2_tiny_text_golden.json"),
    "exaone4": ("exaone4-tiny", "exaone4_tiny_text_golden.json"),
    "hunyuan_v1_dense": ("hunyuan-dense-tiny", "hunyuan_v1_dense_tiny_text_golden.json"),
    "starcoder2": ("starcoder2-tiny", "starcoder2_tiny_text_golden.json"),
    "gpt_bigcode": ("gpt-bigcode-tiny", "gpt_bigcode_tiny_text_golden.json"),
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
