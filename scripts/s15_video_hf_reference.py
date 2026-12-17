#!/usr/bin/env python3
"""S15 (IS-C2) reference: Qwen2.5-VL video through transformers, for the G-S15a/b/c gates.

Run from the repo root with a venv holding transformers 5.15, torch, torchvision and Pillow:

    python3 -I scripts/s15_video_hf_reference.py tiny      # testdata/qwen25vl-video-tiny.tar.gz + the tiny and preprocess goldens
    python3 -I scripts/s15_video_hf_reference.py real      # the 3B golden, under ~/goinfer-logs/is-c2/real (not committed)

The frames are synthesised (synth_frame, mirrored in Go by multimodal's synthVideoFrame) or cropped from a committed test
image, so no third-party clip is involved.
"""
import base64
import gzip
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TD = os.path.join(REPO, "testdata")


def synth_frame(f, h, w):
    """Frame f of the synthetic clip: a diagonal ramp that drifts with f, plus a bright square moving right."""
    y = np.arange(h).reshape(h, 1, 1)
    x = np.arange(w).reshape(1, w, 1)
    c = np.arange(3).reshape(1, 1, 3)
    img = (x * 5 + y * 3 + f * 17 + c * 70) % 256
    x0, y0 = (4 + f * 9) % max(1, w - 12), h // 3
    sq = (x >= x0) & (x < x0 + 12) & (y >= y0) & (y < y0 + 12)
    img = np.where(sq, 255 - 60 * c, img)
    return img.astype(np.uint8)


def b64f32(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def write_gz(path, obj):
    with gzip.open(path, "wt") as fh:
        json.dump(obj, fh)
    print("wrote", path, os.path.getsize(path), "bytes")


def video_processor(src):
    from transformers import AutoVideoProcessor
    return AutoVideoProcessor.from_pretrained(src)


def preprocess(vp, frames):
    out = vp(videos=[np.stack(frames)], return_tensors="pt", do_sample_frames=False)
    return out["pixel_values_videos"].float().numpy(), [int(v) for v in out["video_grid_thw"][0]]


def pack_fixture(src, dst):
    """Writes src's three files as a reproducible .tar.gz (mtime 0, fixed order)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name in ["config.json", "generation_config.json", "model.safetensors"]:
            data = open(os.path.join(src, name), "rb").read()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tf.addfile(ti, io.BytesIO(data))
    with open(dst, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
        g.write(buf.getvalue())


def sharpen_tiny(dst):
    """A copy of testdata/qwen25vl-tiny with every norm weight and bias randomised (seeded), rope theta 10 and
    video_token_id moved inside the vocabulary, so a defect in the tower or the positions cannot hide behind unit norms,
    zero biases or barely-turning rotary pairs."""
    from safetensors.numpy import load_file, save_file
    srcdir = os.path.join(TD, "qwen25vl-tiny")
    os.makedirs(dst, exist_ok=True)
    w = load_file(os.path.join(srcdir, "model.safetensors"))
    rng = np.random.default_rng(1507)
    for k in sorted(w):
        v = w[k]
        if k.endswith(".bias"):
            w[k] = rng.normal(0, 0.05, v.shape).astype(v.dtype)
        elif ("norm" in k or "ln_q" in k) and v.ndim == 1:
            w[k] = (1 + rng.normal(0, 0.3, v.shape)).astype(v.dtype)
        elif ".self_attn.q_proj." in k or ".self_attn.k_proj." in k:
            w[k] = (v * 8).astype(v.dtype)  # attention far from uniform, so a position defect moves the scores
        elif k.startswith("visual.blocks.") and ".attn.qkv.weight" in k:
            w[k] = (v * 16).astype(v.dtype)  # peaked tower attention, so which frames a patch may attend to matters
        elif k.startswith("visual.blocks.") and ".attn.proj.weight" in k:
            w[k] = (v * 6).astype(v.dtype)  # tower attention that carries weight against the residual
        elif k.startswith("visual.patch_embed"):
            w[k] = (v * 4).astype(v.dtype)  # a stronger patch signal: the temporal halves must move the output
    save_file(w, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
    cfg = json.load(open(os.path.join(srcdir, "config.json")))
    cfg["video_token_id"] = 297
    cfg["text_config"]["rope_parameters"]["rope_theta"] = 10.0  # at 10000 a temporal step of 1 against 4 barely turns any pair
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    shutil.copy(os.path.join(srcdir, "generation_config.json"), dst)


def tiny():
    from transformers import Qwen2_5_VLForConditionalGeneration
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

    # G-S15a: the 3B checkpoint's own processor config (a video processor read from preprocessor_config.json).
    vp3b = video_processor(os.path.expanduser("~/models/qwen2.5-vl-3b"))
    cases = []
    for name, n, h, w in [("aligned_odd", 3, 56, 84), ("resize", 4, 50, 70), ("resize_wide", 5, 90, 160)]:
        frames = [synth_frame(f, h, w) for f in range(n)]
        pv, grid = preprocess(vp3b, frames)
        cases.append({"name": name, "frames": n, "height": h, "width": w, "grid": grid, "pixel_values": b64f32(pv)})
    write_gz(os.path.join(TD, "qwen25vl_video_preprocess_golden.json.gz"),
             {"meta": {"note": "S15 G-S15a: Qwen2VLVideoProcessor (do_sample_frames=False) on synthesised frames, the 3B's processor config; transformers 5.15.0"}, "cases": cases})

    # G-S15b/c on the sharpened tiny fixture.
    # The fixture is committed as an archive the tests unpack, not as a model directory: it is qwen25vl-tiny's
    # architecture, which the decision census already covers through qwen25vl-tiny.
    dst = tempfile.mkdtemp(prefix="qwen25vl-video-tiny-")
    sharpen_tiny(dst)
    pack_fixture(dst, os.path.join(TD, "qwen25vl-video-tiny.tar.gz"))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(dst, torch_dtype=torch.float32).eval()
    cfg = model.config
    vp = Qwen2VLVideoProcessor()  # the family defaults: patch 14, merge 2, CLIP normalisation
    frames = [synth_frame(f, 56, 84) for f in range(3)]
    pv, grid = preprocess(vp, frames)
    img_pv, img_grid = preprocess(vp, [synth_frame(7, 56, 56)])  # a still image: t = 1 after the padding to 2
    img_grid[0] = 1
    img_pv = img_pv  # Qwen2VLVideoProcessor pads one frame to two identical halves, exactly the image processor's layout
    with torch.no_grad():
        vfeat = model.model.visual(torch.tensor(pv), grid_thw=torch.tensor([grid])).pooler_output.numpy()
        ifeat = model.model.visual(torch.tensor(img_pv), grid_thw=torch.tensor([img_grid])).pooler_output.numpy()
    nv = grid[0] * grid[1] * grid[2] // 4
    ni = img_grid[0] * img_grid[1] * img_grid[2] // 4
    VS, VE, VID, IMG = 298, 296, cfg.video_token_id, cfg.image_token_id
    layouts = {}
    for fps in [2.0, 1.0, 4.0]:
        for lay in ["video", "image_video"]:
            ids, types, grids_img, grids_vid = [5, 17, 42], [0, 0, 0], [], []
            spans = []
            if lay == "image_video":
                ids += [VS]; types += [0]
                spans.append([len(ids), ni, 0]); ids += [IMG] * ni; types += [1] * ni
                ids += [VE, 9]; types += [0, 0]
                grids_img.append(img_grid)
            ids += [VS]; types += [0]
            spans.append([len(ids), nv, 1]); ids += [VID] * nv; types += [2] * nv
            ids += [VE, 13, 88, 100]; types += [0, 0, 0, 0]
            grids_vid.append(grid)
            spg = 2 / fps  # temporal_patch_size / sampled_fps, as Qwen2_5_VLProcessor._process_videos writes it
            input_ids = torch.tensor([ids])
            pos, delta = model.model.get_rope_index(
                input_ids, mm_token_type_ids=torch.tensor([types]),
                image_grid_thw=torch.tensor(grids_img) if grids_img else None,
                video_grid_thw=torch.tensor(grids_vid), second_per_grid_ts=torch.tensor([spg]))
            kw = dict(input_ids=input_ids, mm_token_type_ids=torch.tensor([types]),
                      pixel_values_videos=torch.tensor(pv), video_grid_thw=torch.tensor(grids_vid),
                      second_per_grid_ts=torch.tensor([spg]))
            if grids_img:
                kw.update(pixel_values=torch.tensor(img_pv), image_grid_thw=torch.tensor(grids_img))
            with torch.no_grad():
                logits = model(**kw).logits[0].numpy()
            layouts[f"{lay}_fps{fps:g}"] = {
                "fps": fps, "input_ids": ids, "spans": spans, "position_ids": pos[:, 0].tolist(),
                "rope_delta": int(delta[0, 0]), "time_interval": int(cfg.vision_config.tokens_per_second * int(spg)),
                "logits": b64f32(logits), "vocab": int(logits.shape[-1]),
            }
    write_gz(os.path.join(TD, "qwen25vl_video_tiny_golden.json.gz"), {
        "meta": {"note": "S15 G-S15b/c: testdata/qwen25vl-video-tiny.tar.gz (norms and biases randomised, seed 1507; rope theta 10) through transformers 5.15.0; frames synth_frame(0..2, 56x84), image synth_frame(7, 56x56)",
                 "video_token_id": VID, "image_token_id": IMG, "tokens_per_second": cfg.vision_config.tokens_per_second},
        "video": {"grid": grid, "pixel_values": b64f32(pv), "features": b64f32(vfeat)},
        "image": {"grid": img_grid, "pixel_values": b64f32(img_pv), "features": b64f32(ifeat)},
        "layouts": layouts,
    })


def real():
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from transformers.video_utils import VideoMetadata

    src = os.path.expanduser("~/models/qwen2.5-vl-3b")
    out = os.path.expanduser("~/goinfer-logs/is-c2/real")
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    photo = np.asarray(Image.open(os.path.join(TD, "gemma3_preprocess_image.png")).convert("RGB"))
    n, fh, fw, fps = 8, 252, 336, 2.0
    frames = []
    for f in range(n):  # a pan left to right across the photo
        x0, y0 = f * 64, 200 + f * 8
        fr = photo[y0:y0 + fh, x0:x0 + fw]
        Image.fromarray(fr).save(os.path.join(out, "frames", f"{f:02d}.png"))
        frames.append(fr)
    proc = AutoProcessor.from_pretrained(src)
    msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Describe what happens in this video."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    meta = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)))
    inp = proc(text=[text], videos=[np.stack(frames)], video_metadata=[meta], return_tensors="pt", do_sample_frames=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(src, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        feat = model.model.visual(inp["pixel_values_videos"], grid_thw=inp["video_grid_thw"]).pooler_output.numpy()
        pos, delta = model.model.get_rope_index(inp["input_ids"], mm_token_type_ids=inp["mm_token_type_ids"],
                                                video_grid_thw=inp["video_grid_thw"], second_per_grid_ts=inp["second_per_grid_ts"])
        logits = model(**inp).logits[0].numpy()
        gen = model.generate(**inp, max_new_tokens=24, do_sample=False)
        # Greedy through the model's own forward with its KV cache. transformers 5.15's generate() leaves this path at
        # token 8 on this clip, where the forward itself prefers the other token by 0.92 nats; both are recorded.
        first = model(**inp, use_cache=True)
        past, lg, fwd = first.past_key_values, first.logits[0, -1], []
        for _ in range(24):
            fwd.append(int(lg.argmax()))
            nxt = torch.tensor([[fwd[-1]]])
            o = model(input_ids=nxt, past_key_values=past, use_cache=True, mm_token_type_ids=torch.zeros_like(nxt))
            past, lg = o.past_key_values, o.logits[0, -1]
    ids = inp["input_ids"][0].tolist()
    write_gz(os.path.join(out, "golden.json.gz"), {
        "meta": {"note": "S15 G-S15b/c real: Qwen2.5-VL-3B, 8 frames panned across testdata/gemma3_preprocess_image.png, fps 2; transformers 5.15.0, float32, CPU",
                 "text": text},
        "fps": fps, "input_ids": ids, "grid": inp["video_grid_thw"][0].tolist(),
        "second_per_grid_ts": [float(v) for v in inp["second_per_grid_ts"]],
        "pixel_values": b64f32(inp["pixel_values_videos"].numpy()), "features": b64f32(feat),
        "position_ids": pos[:, 0].tolist(), "rope_delta": int(delta[0, 0]),
        "logits_last": b64f32(logits[-1]), "argmax": logits.argmax(-1).tolist(),
        "continuation": gen[0, len(ids):].tolist(), "continuation_forward": fwd,
        "reply": proc.decode(gen[0, len(ids):], skip_special_tokens=True),
    })


if __name__ == "__main__":
    {"tiny": tiny, "real": real}[sys.argv[1]]()
