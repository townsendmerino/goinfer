"""Build a directory holding only Voxtral Mini's audio tower and projector, by HTTP ranges on the published safetensors shards.

    python3 -I voxtral_tower_fetch.py OUT_DIR

Writes config.json (as published) and model.safetensors (the 489 tensors with their published names, dtypes and bytes,
about 1.33 GB), and prints each file's sha256. The other 8 GB, the language model, is not fetched.
"""
import hashlib
import json
import os
import struct
import sys
import urllib.request

REVISION = "3060fe34b35ba5d44202ce9ff3c097642914f8f3"
BASE = "https://huggingface.co/mistralai/Voxtral-Mini-3B-2507/resolve/" + REVISION + "/"
KEEP = ("audio_tower.", "multi_modal_projector.")
CHUNK = 1 << 20


def get(name, lo=None, hi=None):
    req = urllib.request.Request(BASE + name)
    if lo is not None:
        req.add_header("Range", "bytes=%d-%d" % (lo, hi - 1))
    r = urllib.request.urlopen(req, timeout=60)
    if lo is not None and r.status != 206:
        raise SystemExit("%s: the server ignored the range (status %d)" % (name, r.status))
    return r


def main(out):
    os.makedirs(out)  # a fresh directory only
    cfg = get("config.json").read()
    with open(os.path.join(out, "config.json"), "wb") as f:
        f.write(cfg)
    index = json.loads(get("model.safetensors.index.json").read())["weight_map"]
    plan = []  # (shard, absolute offset, length, name, entry), in file order
    for shard in sorted({s for k, s in index.items() if k.startswith(KEEP)}):
        n = struct.unpack("<Q", get(shard, 0, 8).read())[0]
        header = json.loads(get(shard, 8, 8 + n).read())
        for k, e in header.items():
            if k.startswith(KEEP):
                lo, hi = e["data_offsets"]
                plan.append((shard, 8 + n + lo, hi - lo, k, e))
    plan.sort(key=lambda p: p[:2])
    assert len(plan) == sum(k.startswith(KEEP) for k in index)
    new, pos = {}, 0
    for _, _, size, k, e in plan:
        new[k] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [pos, pos + size]}
        pos += size
    head = json.dumps(new).encode()
    head += b" " * (-len(head) % 8)
    with open(os.path.join(out, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        i = 0
        while i < len(plan):  # one request for each run of adjacent tensors
            j, end = i, plan[i][1] + plan[i][2]
            while j + 1 < len(plan) and plan[j + 1][0] == plan[i][0] and plan[j + 1][1] == end:
                j += 1
                end += plan[j][2]
            left = end - plan[i][1]
            r = get(plan[i][0], plan[i][1], end)
            while left:
                b = r.read(min(CHUNK, left))
                if not b:
                    raise SystemExit("short read in %s" % plan[i][0])
                f.write(b)
                left -= len(b)
            i = j + 1
    print("%d tensors, %d bytes of data" % (len(plan), pos))
    for name in ("config.json", "model.safetensors"):
        h = hashlib.sha256()
        with open(os.path.join(out, name), "rb") as f:
            for b in iter(lambda: f.read(CHUNK), b""):
                h.update(b)
        print(h.hexdigest(), os.path.getsize(os.path.join(out, name)), name)


main(sys.argv[1])
