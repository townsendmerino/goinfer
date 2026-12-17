# Writes a random-weight copy of decoder/testdata/minicpm5-moe-tiny at CUDA-resident-eligible widths
# (hidden 64, moe_intermediate 64, intermediate 128). Same tensor names and layout; weights drawn per tensor
# from a normal at the source tensor's own std (norm weights: 1 + source spread). Wiring parity only.
import json, struct, random, math, sys, os
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
f = open(os.path.join(src, 'model.safetensors'), 'rb')
n = struct.unpack('<Q', f.read(8))[0]
hdr = json.loads(f.read(n)); base = 8 + n
data = f.read()
cfg = json.load(open(os.path.join(src, 'config.json')))
H0, H, MI0, MI, I0, I = cfg['hidden_size'], 64, cfg['moe_intermediate_size'], 64, cfg['intermediate_size'], 128
cfg.update(hidden_size=H, moe_intermediate_size=MI, intermediate_size=I)
json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=2)
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 20261216)
def remap(shape, name):
    # [out, in] by role: only hidden and the FFN widths change; attention head dims stay.
    inter = I if 'layers.0.mlp' in name else MI
    if name.endswith('norm.weight'): return [H]
    if 'e_score_correction_bias' in name: return shape
    o, i = shape
    if 'embed_tokens' in name or 'lm_head' in name: return [o, H]
    if 'mlp.gate.weight' in name: return [o, H]
    if 'down_proj' in name: return [H, inter]
    if 'gate_proj' in name or 'up_proj' in name: return [inter, H]
    if 'o_proj' in name: return [H, i]
    return [o, H]  # q/k/v
tensors = {}
for k, v in hdr.items():
    if k == '__metadata__': continue
    a, b = v['data_offsets']
    vals = struct.unpack('<%df' % ((b - a) // 4), data[a:b])
    mean = sum(vals) / len(vals); std = math.sqrt(sum((x - mean) ** 2 for x in vals) / len(vals)) or 0.02
    shape = remap(v['shape'], k)
    cnt = math.prod(shape)
    if k.endswith('layernorm.weight') or k.endswith('norm.weight'):
        new = [mean + rng.gauss(0, std) for _ in range(cnt)]
    else:
        new = [rng.gauss(mean, std) for _ in range(cnt)]
    tensors[k] = (shape, struct.pack('<%df' % cnt, *new))
h, off, blobs = {}, 0, []
for k in sorted(tensors):
    shape, blob = tensors[k]
    h[k] = {'dtype': 'F32', 'shape': shape, 'data_offsets': [off, off + len(blob)]}
    off += len(blob); blobs.append(blob)
hb = json.dumps(h).encode(); hb += b' ' * ((8 - len(hb) % 8) % 8)
with open(os.path.join(out, 'model.safetensors'), 'wb') as o:
    o.write(struct.pack('<Q', len(hb))); o.write(hb)
    for b in blobs: o.write(b)
print('wrote', out, len(tensors), 'tensors')
