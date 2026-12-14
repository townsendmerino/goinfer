#!/usr/bin/env python3
"""Cut the first N text layers of Qwen/Qwen4-35B-A3B into one model.safetensors, byte for byte.

    python3 cut_slice.py <released checkpoint dir> <out dir> [N=4]

Keeps every model.language_model.* tensor outside the layer stack (embeddings, the hyper-connection mixer, the final
norm), layers 0..N-1 (layer 1 carries the PLE n-gram table, ple_layer_ids [2] being 1-indexed), and lm_head.weight.
Drops the vision tower (model.visual.*) and the MTP head (mtp.*). Tensor bytes are copied from the source shards as
stored (bf16, int64 buffers), never decoded, so nothing is held in memory. config.json is the released one with
text_config.num_hidden_layers = N and layer_types cut to N; the tokenizer files are copied beside it.
"""
import json, os, re, shutil, struct, sys

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
os.makedirs(dst, exist_ok=True)
layer_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.")

def keep(name):
    if name == "lm_head.weight":
        return True
    if not name.startswith("model.language_model."):
        return False
    m = layer_re.match(name)
    return m is None or int(m.group(1)) < n

def header(path):
    with open(path, "rb") as f:
        (hl,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(hl)), 8 + hl

wm = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
picked = sorted(k for k in wm if keep(k))
plan, off, meta = [], 0, {}
heads = {}
for name in picked:
    shard = wm[name]
    if shard not in heads:
        heads[shard] = header(os.path.join(src, shard))
    h, base = heads[shard]
    e = h[name]
    a, b = e["data_offsets"]
    meta[name] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [off, off + (b - a)]}
    plan.append((shard, base + a, b - a))
    off += b - a
meta["__metadata__"] = {"format": "pt", "source": "Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8",
                        "slice": f"text layers [0,{n})"}
hb = json.dumps(meta, separators=(",", ":")).encode()
hb += b" " * ((8 - len(hb) % 8) % 8)
out = os.path.join(dst, "model.safetensors")
with open(out + ".part", "wb") as w:
    w.write(struct.pack("<Q", len(hb)))
    w.write(hb)
    files = {}
    for i, (shard, start, size) in enumerate(plan):
        f = files.get(shard) or files.setdefault(shard, open(os.path.join(src, shard), "rb"))
        f.seek(start)
        left = size
        while left:
            chunk = f.read(min(left, 64 << 20))
            w.write(chunk)
            left -= len(chunk)
        if i % 50 == 0:
            print(f"  {i+1}/{len(plan)} tensors, {w.tell()/1e9:.1f} GB", flush=True)
os.replace(out + ".part", out)

cfg = json.load(open(os.path.join(src, "config.json")))
tc = cfg["text_config"]
tc["num_hidden_layers"] = n
tc["layer_types"] = tc["layer_types"][:n]
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
for f in ["generation_config.json", "tokenizer_config.json", "tiktoken.model"]:
    if os.path.exists(os.path.join(src, f)):
        shutil.copy(os.path.join(src, f), dst)
for f in ["tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja"]:
    p = os.path.join(src, "tokenizer-compat", f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(dst, f))
print(f"wrote {out}: {len(picked)} tensors, {off/1e9:.2f} GB of data; layers [0,{n})")
