"""Build the qwen4-moe-tiny fixture and its Hugging Face golden.

This script does both jobs: it writes the seeded tiny-random checkpoint
decoder/testdata/qwen4-moe-tiny (config.json, model.safetensors) and the float32
golden decoder/testdata/qwen4_moe_tiny_text_golden.json computed on it.

qwen4_moe is not in a released transformers, so the model code is read from a
directory of files taken from transformers main, which this script expects under
these names:

    qwen4_modeling.py        models/qwen4_moe/modeling_qwen4_moe.py
    qwen4_configuration.py   models/qwen4_moe/configuration_qwen4_moe.py
    cache_utils.py           cache_utils.py
    masking_utils.py         masking_utils.py

It patches the installed transformers (5.16.1 when the golden was written) with
the pieces of main those files need.

    python3 scripts/pin_qwen4_moe_tiny.py <upstream dir> [<out dir>]

<out dir> defaults to decoder/testdata. The fixture is frozen: run this only to
re-check the golden or when the fixture itself must change.
"""

import importlib.util
import json
import os
import sys
import types

import torch
import transformers
import transformers.cache_utils as cu

if len(sys.argv) not in (2, 3):
    sys.exit(__doc__)
GATE0 = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(
    sys.argv[2] if len(sys.argv) == 3 else os.path.join(os.path.dirname(__file__), "..", "decoder", "testdata")
)

# Replace transformers.cache_utils with upstream cache_utils.py so DynamicCompressedLayer & indexed_attention work
_cu_spec = importlib.util.spec_from_file_location("transformers.cache_utils", os.path.join(GATE0, "cache_utils.py"))
_cu_mod = importlib.util.module_from_spec(_cu_spec)
sys.modules["transformers.cache_utils"] = _cu_mod
_cu_spec.loader.exec_module(_cu_mod)
transformers.cache_utils = _cu_mod

import transformers.masking_utils as mu
from safetensors.torch import save_file

# Patch masking_utils with upstream build_attention_mask_from_topk / create_compression_mask if missing.
if not hasattr(mu, "build_attention_mask_from_topk"):
    import ast
    src = open(os.path.join(GATE0, "masking_utils.py")).read()
    tree = ast.parse(src)
    ns = dict(mu.__dict__)
    ns.setdefault("ALL_COMPRESSED_CACHES", {"full_attention", "indexed_attention"})
    wanted = {"build_selection_mask", "build_attention_mask_from_topk", "_create_varlen_compression_mask", "create_compression_mask"}
    lines = src.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            fn_src = "".join(lines[node.lineno - 1 : node.end_lineno])
            exec(fn_src, ns)
            setattr(mu, node.name, ns[node.name])

import transformers.modeling_outputs as mo
def _wrap_output(cls):
    orig_init = cls.__init__
    def new_init(self, *args, **kwargs):
        if "cache" in kwargs and "past_key_values" not in kwargs:
            kwargs["past_key_values"] = kwargs.pop("cache")
        return orig_init(self, *args, **kwargs)
    cls.__init__ = new_init
    if not hasattr(cls, "cache"):
        cls.cache = property(lambda self: self.past_key_values)
_wrap_output(mo.MoeModelOutputWithPast)
_wrap_output(mo.MoeCausalLMOutputWithPast)
for cls_name, base in [
    ("MultimodalMoeBaseModelOutputWithPast", mo.MoeModelOutputWithPast),
    ("MultimodalMoeCausalLMOutputWithPast", mo.MoeCausalLMOutputWithPast),
]:
    if not hasattr(mo, cls_name):
        setattr(mo, cls_name, base)

import transformers.modeling_utils as mutils
if not hasattr(mutils, "slice_logits_to_keep"):
    def slice_logits_to_keep(hidden_states, logits_to_keep):
        if isinstance(logits_to_keep, int):
            return hidden_states[:, -logits_to_keep:, :] if logits_to_keep > 0 else hidden_states
        return hidden_states[:, logits_to_keep, :]
    setattr(mutils, "slice_logits_to_keep", slice_logits_to_keep)

import transformers.configuration_utils as cutils
if "indexed_attention" not in cutils.ALLOWED_LAYER_TYPES:
    cutils.ALLOWED_LAYER_TYPES = cutils.ALLOWED_LAYER_TYPES + ("indexed_attention",)
    cutils.PreTrainedConfig.validate_layer_type = lambda self: None

# Wire qwen4_moe as a synthetic package under transformers.models.qwen4_moe
pkg_name = "transformers.models.qwen4_moe"
pkg = types.ModuleType(pkg_name)
pkg.__path__ = [GATE0]
sys.modules[pkg_name] = pkg

def load_sub(subname, filename):
    full = f"{pkg_name}.{subname}"
    spec = importlib.util.spec_from_file_location(full, os.path.join(GATE0, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    setattr(pkg, subname, mod)
    return mod

cfg_mod = load_sub("configuration_qwen4_moe", "qwen4_configuration.py")
mod_mod = load_sub("modeling_qwen4_moe", "qwen4_modeling.py")

torch.manual_seed(42)

cfg = cfg_mod.Qwen4MoeTextConfig(
    vocab_size=256,
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    hidden_act="silu",
    max_position_embeddings=256,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    eos_token_id=2,
    bos_token_id=1,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    num_experts_per_tok=2,
    num_experts=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    hc_count=4,
    hc_lowrank=16,
    ple_layer_ids=[2],
    ple_embed_dim=64,
    ple_conv_kernel_size=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=64,
    make_ngram_vocab_size_divisible_by=16,
    seed=1234,
    split_ngram_parts=2,
    indexer_n_heads=4,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=8,
    indexer_compress_ratio=4,
    output_gate_type="sigmoid",
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
    },
)
cfg._attn_implementation = "eager"

model = mod_mod.Qwen4MoeForCausalLM(cfg).eval().float()

# Initialize non-trivial weights so norms / gates / experts aren't degenerate
with torch.no_grad():
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.08)
        elif "A_log" in name:
            torch.nn.init.uniform_(p, -1.0, 1.0)
        elif "dt_bias" in name:
            torch.nn.init.uniform_(p, -0.5, 0.5)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.05)

out_dir = os.path.join(OUT, "qwen4-moe-tiny")
os.makedirs(out_dir, exist_ok=True)
cfg_dict = cfg.to_dict()
cfg_dict.pop("_attn_implementation", None)
with open(os.path.join(out_dir, "config.json"), "w") as f:
    json.dump(cfg_dict, f, indent=2, sort_keys=True)
    f.write("\n")

state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
save_file(state, os.path.join(out_dir, "model.safetensors"))
print(f"Saved {len(state)} tensors to {out_dir}")
for k in sorted(state.keys()):
    if "layers.0." in k or "layers.1." in k or "layers.3." in k or not k.startswith("model.layers."):
        print(f"  {k}: {list(state[k].shape)} {state[k].dtype}")

# Prompt of length 14 (> indexer_budget=8, > compress_ratio=4, includes eos=2 at pos 6)
prompt_ids = [1, 7, 42, 100, 5, 200, 2, 13, 88, 3, 71, 19, 55, 120]
input_ids = torch.tensor([prompt_ids], dtype=torch.long)

with torch.no_grad():
    out = model(input_ids=input_ids, use_cache=True)
    last_logits = out.logits[0, -1].float().tolist()
    argmax = int(out.logits[0, -1].argmax().item())

    # Greedy continuation (6 tokens) using KV cache
    cont = [argmax]
    past = out.past_key_values
    cur = torch.tensor([[argmax]], dtype=torch.long)
    for _ in range(5):
        step = model(input_ids=cur, past_key_values=past, use_cache=True)
        nxt = int(step.logits[0, -1].argmax().item())
        cont.append(nxt)
        past = step.past_key_values
        cur = torch.tensor([[nxt]], dtype=torch.long)

golden = {
    "note": "tiny-random Qwen4MoeForCausalLM (transformers main modeling_qwen4_moe.py, f32)",
    "prompt_ids": prompt_ids,
    "argmax": argmax,
    "last_logits": last_logits,
    "n_new": len(cont),
    "continuation_ids": cont,
}
golden_path = os.path.join(OUT, "qwen4_moe_tiny_text_golden.json")
with open(golden_path, "w") as f:
    json.dump(golden, f)
print(f"Golden saved to {golden_path}: argmax={argmax}, cont={cont}")
