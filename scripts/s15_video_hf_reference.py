#!/usr/bin/env python3
"""S15 (IS-C2) reference: Qwen2.5-VL video through transformers, for the G-S15a/b/c gates.

Run from the repo root with a venv holding transformers 5.15, torch, torchvision and Pillow:

    python3 -I scripts/s15_video_hf_reference.py tiny      # testdata/qwen25vl-video-tiny.tar.gz + the tiny and preprocess goldens
    python3 -I scripts/s15_video_hf_reference.py real      # the 3B golden, under ~/goinfer-logs/is-c2/real (not committed)
    python3 -I scripts/s15_video_hf_reference.py qwen3     # Qwen3-VL / Qwen3.5: the preprocess and tiny goldens
    python3 -I scripts/s15_video_hf_reference.py qwen3real # Qwen3-VL-2B and Qwen3.5-0.8B on real's frames (not committed)
    python3 -I scripts/s15_video_hf_reference.py gemma4    # Gemma 4: the preprocess and block golden
    python3 -I scripts/s15_video_hf_reference.py gemma4real # Gemma 4 E2B on real's frames (not committed)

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


QWEN3_2B = os.path.expanduser("~/models/qwen3-vl-2b-instruct")


def qwen3_block(proc, ids):
    """The video's prompt text: from the first <|vision_start|> to the last <|vision_end|>."""
    text = proc.tokenizer.decode(ids)
    return text[text.index("<|vision_start|>"):text.rindex("<|vision_end|>") + len("<|vision_end|>")]


def qwen3():
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, Qwen3VLVideoProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.video_utils import VideoMetadata
    from safetensors.numpy import load_file

    # G-S15a: Qwen3VLVideoProcessor with Qwen3-VL-2B's video_preprocessor_config.json (Qwen3.5-0.8B ships the same),
    # do_sample_frames=False, the frames at fps 2 (or 3), through the processor and chat template for the block text.
    proc = AutoProcessor.from_pretrained(QWEN3_2B)
    msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Describe."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    cases = []
    for name, n, h, w, fps in [("aligned_odd", 3, 32, 64, 2.0), ("resize", 5, 40, 56, 3.0), ("small", 4, 20, 30, 2.0),
                               ("wide", 4, 36, 100, 2.0)]:
        frames = [synth_frame(f, h, w) for f in range(n)]
        meta = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)))
        out = proc(text=[text], videos=[np.stack(frames)], video_metadata=[meta], return_tensors="pt", do_sample_frames=False)
        times = proc._calculate_timestamps(list(range(n)), fps, proc.video_processor.temporal_patch_size)
        cases.append({"name": name, "frames": n, "height": h, "width": w, "fps": fps,
                      "grid": [int(v) for v in out["video_grid_thw"][0]], "pair_times": [float(t) for t in times],
                      "block": qwen3_block(proc, out["input_ids"][0]),
                      "pixel_values": b64f32(out["pixel_values_videos"].numpy())})
    write_gz(os.path.join(TD, "qwen3vl_video_preprocess_golden.json.gz"),
             {"meta": {"note": "S15 G-S15a: Qwen3VLVideoProcessor (do_sample_frames=False) with Qwen3-VL-2B's video config, and the block Qwen3VLProcessor renders with its chat template; transformers 5.15.0"},
              "cases": cases})

    torch.manual_seed(1507)
    # G-S15b tiny, Qwen3-VL: the DeepStack tower fixture at t = 3 (a seeded pixel input; preprocessing is G-S15a's).
    tdir = os.path.join(REPO, "internal", "vision", "testdata", "qwen3vl-vision-tiny")
    vc = json.load(open(os.path.join(tdir, "config.json")))["vision_config"]
    vis = Qwen3VLVisionModel._from_config(Qwen3VLVisionConfig(**vc)).float().eval()
    sd = {k[len("model.visual."):]: torch.from_numpy(v) for k, v in load_file(os.path.join(tdir, "model.safetensors")).items()}
    missing, unexpected = vis.load_state_dict(sd, strict=False)
    assert not unexpected and all("rotary" in m for m in missing), (missing, unexpected)
    vgrid = [3, 4, 6]
    pd = 3 * vc["temporal_patch_size"] * vc["patch_size"] ** 2
    vpv = torch.randn(vgrid[0] * vgrid[1] * vgrid[2], pd)
    with torch.no_grad():
        o = vis(vpv, grid_thw=torch.tensor([vgrid]))
    tower3vl = {"grid": vgrid, "pixel_values": b64f32(vpv.numpy()), "features": b64f32(o.pooler_output.numpy()),
                "deepstack": [b64f32(d.numpy()) for d in o.deepstack_features]}

    # G-S15b/c tiny, Qwen3.5: testdata/qwen35vl-tiny (patch 4), a 3-frame 16x24 clip, positions and logits.
    mdir = os.path.join(TD, "qwen35vl-tiny")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(mdir, torch_dtype=torch.float32).eval()
    cfg = model.config
    tvp = Qwen3VLVideoProcessor(patch_size=4, temporal_patch_size=2, merge_size=2,
                                size={"shortest_edge": 64, "longest_edge": 1 << 16}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    pv, grid = preprocess(tvp, [synth_frame(f, 16, 24) for f in range(3)])
    per = grid[1] * grid[2] // 4
    VS, VE, VID = cfg.vision_start_token_id, cfg.vision_end_token_id, cfg.video_token_id
    layouts = {}
    for lay, stamps in [("stamped", [[30, 31], [32, 33]]), ("unstamped", [[], []])]:
        ids, types, spans = [5, 17, 42, VS], [0, 0, 0, 0], []
        for st in stamps:
            ids += st + [VS]; types += [0] * (len(st) + 1)
            spans.append([len(ids), per]); ids += [VID] * per; types += [2] * per
            ids += [VE]; types += [0]
        ids += [VE, 13, 88, 100]; types += [0] * 4
        kw = dict(input_ids=torch.tensor([ids]), mm_token_type_ids=torch.tensor([types]),
                  pixel_values_videos=torch.tensor(pv), video_grid_thw=torch.tensor([grid]))
        with torch.no_grad():
            pos, delta = model.model.get_rope_index(kw["input_ids"], mm_token_type_ids=kw["mm_token_type_ids"],
                                                    video_grid_thw=kw["video_grid_thw"])
            logits = model(**kw).logits[0].numpy()
        layouts[lay] = {"input_ids": ids, "spans": spans, "position_ids": pos[:, 0].tolist(), "rope_delta": int(delta[0, 0]),
                        "logits": b64f32(logits), "vocab": int(logits.shape[-1])}
    with torch.no_grad():
        feats = model.model.visual(torch.tensor(pv), grid_thw=torch.tensor([grid])).pooler_output.numpy()
    write_gz(os.path.join(TD, "qwen3_video_tiny_golden.json.gz"), {
        "meta": {"note": "S15 G-S15b/c tiny for Qwen3-VL and Qwen3.5: the qwen3vl-vision-tiny tower at t = 3 on a seeded input (DeepStack sets too), and testdata/qwen35vl-tiny on a 3-frame clip (synth_frame 16x24); transformers 5.15.0",
                 "video_token": VID, "vision_start": VS, "vision_end": VE},
        "tower_qwen3vl": tower3vl,
        "qwen35": {"grid": grid, "pixel_values": b64f32(pv), "features": b64f32(feats), "layouts": layouts}})


def qwen3real():
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.video_utils import VideoMetadata
    import glob

    out = os.path.expanduser("~/goinfer-logs/is-c2/real")
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in sorted(glob.glob(os.path.join(out, "frames", "*.png")))]
    assert len(frames) == 8, "run the real mode first: it writes the frames"
    n, fps = len(frames), 2.0
    for name, src in [("qwen3vl-2b", QWEN3_2B), ("qwen3.5-0.8b", os.path.expanduser("~/models/qwen3.5-0.8b"))]:
        proc = AutoProcessor.from_pretrained(src)
        msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Describe what happens in this video."}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        meta = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)))
        inp = proc(text=[text], videos=[np.stack(frames)], video_metadata=[meta], return_tensors="pt", do_sample_frames=False)
        model = AutoModelForImageTextToText.from_pretrained(src, torch_dtype=torch.float32).eval()
        with torch.no_grad():
            vo = model.model.visual(inp["pixel_values_videos"], grid_thw=inp["video_grid_thw"])
            deep = [b64f32(d.numpy()) for d in (getattr(vo, "deepstack_features", None) or [])]
            pos, delta = model.model.get_rope_index(inp["input_ids"], mm_token_type_ids=inp["mm_token_type_ids"],
                                                    video_grid_thw=inp["video_grid_thw"])
            first = model(**inp, use_cache=True)
            logits = first.logits[0].numpy()
            past, lg, fwd = first.past_key_values, first.logits[0, -1], []
            for _ in range(24):
                fwd.append(int(lg.argmax()))
                nxt = torch.tensor([[fwd[-1]]])
                o = model(input_ids=nxt, past_key_values=past, use_cache=True, mm_token_type_ids=torch.zeros_like(nxt))
                past, lg = o.past_key_values, o.logits[0, -1]
        ids = inp["input_ids"][0].tolist()
        write_gz(os.path.join(out, f"{name}.json.gz"), {
            "meta": {"note": f"S15 G-S15b/c real: {name}, real's 8 frames at fps 2; transformers 5.15.0, float32, CPU", "text": text},
            "fps": fps, "input_ids": ids, "grid": inp["video_grid_thw"][0].tolist(),
            "pixel_values": b64f32(inp["pixel_values_videos"].numpy()), "features": b64f32(vo.pooler_output.numpy()),
            "deepstack": deep, "position_ids": pos[:, 0].tolist(), "rope_delta": int(delta[0, 0]),
            "logits_last": b64f32(logits[-1]), "argmax": logits.argmax(-1).tolist(), "continuation_forward": fwd,
            "reply": proc.decode(fwd, skip_special_tokens=True),
        })
        del model


GEMMA4_PROC = os.path.expanduser("~/models/gemma-4-E4B-it")  # its processor and chat template; E2B ships neither, and shares the tokenizer
GEMMA4_E2B = os.path.expanduser("~/models/gemma-4-E2B-unq")


def gemma4_inputs(proc, frames, fps, text):
    from transformers.video_utils import VideoMetadata
    n = len(frames)
    meta = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)))
    return proc(text=[text], videos=[np.stack(frames)], video_metadata=[meta], return_tensors="pt", do_sample_frames=False)


def gemma4_levels(pv, pos):
    """One frame's unpadded patches as 8-bit levels (the processor rescales a uint8 resize, so each value is k/255)."""
    keep = (pos != -1).all(-1)
    lv = np.rint(pv[keep].numpy() * 255.0)
    assert np.abs(lv / 255.0 - pv[keep].numpy()).max() < 1e-6, "a value that is not k/255"
    return base64.b64encode(lv.astype(np.uint8).tobytes()).decode(), pos[keep].tolist()


def gemma4():
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata

    proc = AutoProcessor.from_pretrained(GEMMA4_PROC)
    cases = []
    for name, n, h, w, fps in [("small", 2, 30, 40, 2.0), ("wide", 3, 36, 100, 1.0), ("square", 2, 64, 64, 4.0)]:
        frames = [synth_frame(f, h, w) for f in range(n)]
        inp = gemma4_inputs(proc, frames, fps, "<|video|>")
        pv, pos = inp["pixel_values_videos"][0], inp["video_position_ids"][0]
        lv = [gemma4_levels(pv[f], pos[f]) for f in range(n)]
        block = proc.tokenizer.decode(inp["input_ids"][0].tolist())
        cases.append({"name": name, "frames": n, "h": h, "w": w, "fps": fps,
                      "levels": [x[0] for x in lv], "positions": [x[1] for x in lv],
                      "block": block[len("<bos>"):] if block.startswith("<bos>") else block})
    # The timestamp format: frame k of a 10 fps clip is at k/10 seconds.
    idx = [0, 5, 599, 600, 615, 35999, 36002]
    meta = VideoMetadata(total_num_frames=max(idx) + 1, fps=10.0, frames_indices=idx)
    stamps = {"times": [k / 10.0 for k in idx], "soft": 2,
              "block": proc.replace_video_token({"num_soft_tokens_per_video": [2], "video_metadata": [meta]}, 0)}
    write_gz(os.path.join(TD, "gemma4_video_preprocess_golden.json.gz"), {
        "meta": {"note": "S15 G-S15a: Gemma4VideoProcessor (do_sample_frames=False, max_soft_tokens 70) and Gemma4Processor's video "
                         "expansion, transformers 5.15.0; scripts/s15_video_hf_reference.py gemma4"},
        "cases": cases, "stamps": stamps})


def gemma4real():
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import glob

    out = os.path.expanduser("~/goinfer-logs/is-c2/real")
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in sorted(glob.glob(os.path.join(out, "frames", "*.png")))]
    assert len(frames) == 8, "run the real mode first: it writes the frames"
    fps = 2.0
    proc = AutoProcessor.from_pretrained(GEMMA4_PROC)
    msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Describe what happens in this video."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = gemma4_inputs(proc, frames, fps, text)
    model = AutoModelForImageTextToText.from_pretrained(GEMMA4_E2B, torch_dtype=torch.float32).eval()
    # transformers 5.15's Gemma4Model.forward calls .to on get_video_features' pooler_output, a tuple of per-video
    # tensors, and fails; its image branch concatenates that tuple first. The patch applies the image branch's cat.
    get_video_features = model.model.get_video_features

    def cat_video_features(*a, **k):
        o = get_video_features(*a, **k)
        o.pooler_output = torch.cat(list(o.pooler_output), 0)
        return o

    model.model.get_video_features = cat_video_features
    with torch.no_grad():
        feats = model.model.get_video_features(inp["pixel_values_videos"], inp["video_position_ids"]).pooler_output.numpy()
        first = model(**inp, use_cache=True)
        logits = first.logits[0].numpy()
        past, lg, fwd = first.past_key_values, first.logits[0, -1], []
        for _ in range(24):
            fwd.append(int(lg.argmax()))
            nxt = torch.tensor([[fwd[-1]]])
            o = model(input_ids=nxt, past_key_values=past, use_cache=True, mm_token_type_ids=torch.zeros_like(nxt))
            past, lg = o.past_key_values, o.logits[0, -1]
    pv, pos = inp["pixel_values_videos"][0], inp["video_position_ids"][0]
    keep = (pos != -1).all(-1)
    write_gz(os.path.join(out, "gemma4-e2b.json.gz"), {
        "meta": {"note": "S15 G-S15b/c real: Gemma 4 E2B, real's 8 frames at fps 2; transformers 5.15.0, float32, CPU", "text": text},
        "fps": fps, "input_ids": inp["input_ids"][0].tolist(),
        "pixel_values": [b64f32(pv[f][keep[f]].numpy()) for f in range(len(frames))],
        "positions": [pos[f][keep[f]].tolist() for f in range(len(frames))],
        "features": b64f32(feats), "logits_last": b64f32(logits[-1]), "argmax": logits.argmax(-1).tolist(),
        "continuation_forward": fwd, "reply": proc.decode(fwd, skip_special_tokens=True),
    })


if __name__ == "__main__":
    {"tiny": tiny, "real": real, "qwen3": qwen3, "qwen3real": qwen3real, "gemma4": gemma4, "gemma4real": gemma4real}[sys.argv[1]]()
