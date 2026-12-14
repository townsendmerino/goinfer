#!/usr/bin/env python3
"""The Hugging Face reference for the Qwen4-35B-A3B four-layer slice (PT9a).

    python ref_slice.py <slice dir> <golden .json.gz> [n_new=8]

Runs transformers' own Qwen4MoeForCausalLM on the slice cut by cut_slice.py, in float32, and writes the golden that
decoder/qwen4_slice_test.go reads: the prompt ids, the last position's logits and argmax, a greedy continuation (each
step a full recompute from the prompt, no cache), and the last position's output of every decoder layer (the four
hyper-connection streams, hc_count x hidden) and of the final mixer, so a disagreement can be placed per layer.

One substitution, of storage only: the PLE n-gram table (layer 1, 128 blocks of bf16 rows, about 41 GB) does not fit
this machine beside the rest in float32, and from_pretrained concatenates it on the CPU (a second copy). Its nn.Embedding
is replaced by a module that gathers the requested rows from the slice's memory-mapped blocks, in the block order
transformers concatenates them (numeric, shard_0 .. shard_127), and widens them to float32 as from_pretrained's float32
load would. Every other tensor is loaded by name from the slice and widened to float32; a missing or unexpected tensor
stops the run. The n-gram buffers stored in the checkpoint are loaded as from_pretrained would load them, and are compared
with the ones the module computes in __init__.
"""
import bisect, gzip, json, sys, time

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
import transformers
import transformers.initialization
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

slice_dir, out_path = sys.argv[1], sys.argv[2]
n_new = int(sys.argv[3]) if len(sys.argv) > 3 else 8
PROMPT = "The river runs past the old mill, and every spring the children of the village gather on its banks to"
TABLE_ROWS = 50_000_000  # an nn.Embedding this large is the n-gram table; embed_tokens has 248,320 rows

torch.set_grad_enabled(False)
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

st = safe_open(f"{slice_dir}/model.safetensors", framework="pt")
names = list(st.keys())


class GatheredRows(torch.nn.Module):
    """nn.Embedding's forward over row blocks read from the memory-mapped checkpoint."""

    def __init__(self, num_embeddings, dim):
        super().__init__()
        self.num_embeddings, self.dim, self.blocks, self.starts = num_embeddings, dim, [], []
        # The n-gram module reads ngram_embedding.weight.device to place its ids; a plain attribute, not a parameter,
        # so it is not in the state dict.
        object.__setattr__(self, "weight", torch.empty(0))

    def bind(self, prefix):
        blocks = sorted((n for n in names if n.startswith(prefix + "shard_")),
                        key=lambda n: int(n[len(prefix + "shard_"):].split(".")[0]))
        start = 0
        for n in blocks:
            sl = st.get_slice(n)
            rows, dim = sl.get_shape()
            if dim != self.dim:
                raise SystemExit(f"{n}: row width {dim}, the module wants {self.dim}")
            self.blocks.append(sl)
            self.starts.append(start)
            start += rows
        if start != self.num_embeddings:
            raise SystemExit(f"{prefix}shard_*: {start} rows in {len(blocks)} blocks, the module wants {self.num_embeddings}")
        return blocks

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        rows = {}
        for i in set(flat):
            b = bisect.bisect_right(self.starts, i) - 1
            r = i - self.starts[b]
            rows[i] = self.blocks[b][r:r + 1].to(torch.float32)
        return torch.cat([rows[i] for i in flat]).reshape(*ids.shape, self.dim)


_Embedding = torch.nn.Embedding
tables = []


class _EmbeddingOrTable:
    def __new__(cls, num_embeddings, dim, *a, **k):
        if num_embeddings >= TABLE_ROWS:
            t = GatheredRows(num_embeddings, dim)
            tables.append(t)
            return t
        return _Embedding(num_embeddings, dim, *a, **k)


cfg = AutoConfig.from_pretrained(slice_dir).text_config
log("config", cfg.model_type, "layers", cfg.num_hidden_layers, cfg.layer_types, "ple_layer_ids", cfg.ple_layer_ids)
torch.nn.Embedding = _EmbeddingOrTable
try:
    with transformers.initialization.no_init_weights():
        model = mq.Qwen4MoeForCausalLM(cfg).to(torch.float32)
finally:
    torch.nn.Embedding = _Embedding
model.eval()
if len(tables) != 1:
    raise SystemExit(f"{len(tables)} n-gram tables built, want 1")

# The checkpoint's names: model.language_model.X -> model.X; lm_head.weight as is.
want = dict(model.state_dict())
table_prefix = None
for mname, mod in model.named_modules():
    if mod is tables[0]:
        table_prefix = mname
ckpt_table_prefix = "model.language_model." + table_prefix[len("model."):] + "."
blocks = tables[0].bind(ckpt_table_prefix)
log("n-gram table", ckpt_table_prefix, len(blocks), "blocks,", tables[0].num_embeddings, "rows")

computed = {k: v.clone() for k, v in want.items() if "ple_embedding" in k and "ngram_embedding" not in k}
loaded, unexpected = set(), []
for n in names:
    if n.startswith(ckpt_table_prefix + "shard_"):
        continue
    k = n.replace("model.language_model.", "model.", 1)
    if k not in want:
        unexpected.append(n)
        continue
    src = st.get_tensor(n)
    dst = want[k]
    if tuple(src.shape) != tuple(dst.shape):
        raise SystemExit(f"{n}: checkpoint shape {tuple(src.shape)}, model {tuple(dst.shape)}")
    dst.copy_(src.to(dst.dtype))
    loaded.add(k)
missing = sorted(set(want) - loaded)
if unexpected or missing:
    raise SystemExit(f"unexpected checkpoint tensors {unexpected[:10]}; model tensors not in the checkpoint {missing[:10]}")
buffers_match = {k: bool(torch.equal(computed[k], want[k])) for k in computed}
log("loaded", len(loaded), "tensors; n-gram buffers stored == computed:", buffers_match)

tok = Tokenizer.from_file(f"{slice_dir}/tokenizer.json")
prompt_ids = tok.encode(PROMPT, add_special_tokens=False).ids
log("prompt", len(prompt_ids), "tokens", prompt_ids)


def run(ids):
    out = model(input_ids=torch.tensor([ids]), use_cache=False, output_hidden_states=True)
    return out


out = run(prompt_ids)
logits = out.logits[0, -1].to(torch.float32)
argmax = int(torch.argmax(logits))
hs = out.hidden_states  # one entry a decoder layer (hc_count x hidden); see Qwen4MoeTextModel._can_record_outputs
per_layer = [h[0, -1].to(torch.float32).tolist() for h in hs]
log("argmax", argmax, repr(tok.decode([argmax])), "hidden states", len(hs), "x", len(per_layer[0]) if per_layer else 0)

cont, cur = [], list(prompt_ids)
for i in range(n_new):
    nxt = int(torch.argmax(run(cur).logits[0, -1]))
    cont.append(nxt)
    cur.append(nxt)
log("continuation", cont, repr(tok.decode(cont)))

g = {
    "source": "Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8, text layers [0,4) (cut_slice.py)",
    "reference": f"transformers {transformers.__version__} Qwen4MoeForCausalLM, torch {torch.__version__}, float32, CPU; "
                 "the n-gram table gathered from the memory-mapped bf16 blocks (ref_slice.py)",
    "prompt": PROMPT, "prompt_ids": prompt_ids, "argmax": argmax, "last_logits": logits.tolist(),
    "n_new": n_new, "continuation_ids": cont, "n_layers": cfg.num_hidden_layers,
    "layer_types": cfg.layer_types, "per_layer_last": per_layer,
    "ngram_buffers_stored_equal_computed": buffers_match,
}
with gzip.open(out_path, "wt") as f:
    json.dump(g, f)
log("wrote", out_path)
