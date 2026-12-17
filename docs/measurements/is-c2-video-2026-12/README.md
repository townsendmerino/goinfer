# IS-C2: Qwen2.5-VL video, the S15 gates (2026-12-17)

The gates G-S15a to G-S15d were registered on 2026-10-07, before any S15 code, in
`docs/completed/task-multimodal-support-2026-10.md` § "S15 — Video". This record holds their readings for Qwen2.5-VL, the
first family built. The S15 desk map (`docs/measurements/multimodal-support-2026-10/s15-video-deskmap-2026-10-07.md`)
describes transformers' video path, and this work matches it.

- **Box:** amd64, Ryzen 7 3700X (16 threads), 62 GB, RTX 2070 SUPER 8 GB, the CUDA driver anchored in `docs/benchmarks.md`.
  The desktop compositor held its CUDA context throughout.
- **Reference:** transformers 5.15.0, torch 2.16.0 CPU, torchvision 0.29.2, float32, in a venv built for this work.
  `scripts/s15_video_hf_reference.py` writes every reference: `tiny` writes the committed goldens, and `real` writes the
  3B artifacts to the working machine's log folder. Those artifacts are not committed (4.7 MB).
- **Checkpoint:** Qwen2.5-VL-3B-Instruct from `~/models` on NVMe (`GOINFER_QWEN25VL_3B`).
- **Clips:**
  - Synthesised frames (`synth_frame`; Go has the same function, `multimodal`'s `synthVideoFrame`): a ramp drifting
    with the frame index and a square moving right.
  - The real clip is 8 crops of 336×252, panned across the committed `testdata/gemma3_preprocess_image.png`, at 2 fps.
  - None is a third-party clip.

## The input shape

Neither vLLM nor SGLang documents a chat part that carries frames: their `video_url` carries an encoded file (a URL
or base64 video), which pure Go cannot decode. Alibaba Model Studio's OpenAI-compatible API for Qwen-VL (DashScope's
compatible mode) documents a clip sent as an image list: `"video": [frame URLs]`, with `fps` (default 2). goinfer takes
that shape, with data-URI frames: `{"type": "video", "video": ["data:image/...;base64,...", ...], "fps": 2}`.

## Readings

| gate | what | reading | bar | verdict |
|---|---|---|---|---|
| G-S15a | `QwenVideoPreprocess`, 3 synthesised frames 84×56 (odd, so padded; no resize), the 3B's processor config | max \|diff\| 2.4e-7, grid [2 4 6] equal | grid equal, within one 8-bit level (0.01501) | PASS |
| G-S15a | 4 frames 70×50 and 5 frames 160×90 (resized) | max \|diff\| 0.01501 (exactly one level), grids equal | the same | PASS |
| G-S15a | the real 8-frame clip | max \|diff\| 1.8e-7, grid [4 18 24] equal | the same | PASS |
| G-S15b | tiny tower (sharpened fixture), 3 frames, t = 2 | worst token cosine 1.0000000 | >= 0.9999 | PASS |
| G-S15b | planted, tiny: (1) temporal halves swapped, (2) segments merged, (3) the odd count zero-padded | 0.897, 0.997, 0.909 | each below 0.9999 | red, as required |
| G-S15b | 3B CPU tower, t = 4 | worst token cosine 0.9999996 | >= 0.9999 | PASS |
| G-S15b | planted, 3B: (1) halves swapped, (2) segments merged | 0.563, 0.456 | each below | red |
| G-S15b | 3B CUDA tower against the CPU tower, t = 4 | worst token cosine 0.999998 | >= 0.9999 | PASS |
| G-S15c | tiny, video alone and after an image, at 1, 2 and 4 fps (steps 8, 4, 0) | positions equal; last cosine 1.0000000; argmax equal at every position after the video | positions equal, >= 0.9999, argmax equal | PASS |
| G-S15c | planted, tiny: the time step ignored (1 per group) | 0.972 to 0.991 (not graded at 4 fps, where the step is 0) | below | red |
| G-S15c | 3B, the real clip, goinfer's own pixels and tower | positions and delta (-420) equal; last cosine 1.0000000, argmax equal; argmax equal at 13 of 13 positions after the video | the same | PASS |
| G-S15c | planted, 3B: the time step ignored | cosine 0.9997071, argmax equal at 12 of 13 positions | below | red |
| G-S15d | served on CUDA, the device tower against `-vision-device cpu`, the `video` part | first difference at token 7: `.` p 0.403, `,` p 0.395 | identical, or a near-tie | PASS |
| G-S15d | the same clip as an animated GIF (50 hundredths a frame) | first difference at token 11: ` pink` p 0.172, ` transition` p 0.149 | the same | PASS |

Registered planted defect 4 (DeepStack not applied to video) and defects 2 and 3 of G-S15c (Qwen3-VL's timestamps,
Gemma 4's `MM:SS`) belong to the families not built here.

### How the tiny fixture was sharpened

`testdata/qwen25vl-video-tiny.tar.gz` (unpacked by the tests; an archive because the decision census already reads this architecture through `qwen25vl-tiny`) is `testdata/qwen25vl-tiny` with every norm and bias randomised, rope theta 10, the text
q/k projections ×8, the tower's qkv ×16 and its output projection ×6. Each step was taken because a planted defect was
blind at the step before it. At rope theta 10000 and the fixture's head dim of 16, a temporal step of 1 against 4
barely turns any rotary pair, so the time-step defect read 0.99999. At init scale, attention was close to uniform, and
merged segments read 1.0000000, then 0.99998. The script records each change.

### transformers' generate() and its own forward

The 3B's greedy continuation in goinfer (24 tokens) equals transformers' greedy decoding through its own forward with
the KV cache, token for token. `generate()` departs from that path at token 8, where the forward prefers goinfer's
token (`.`, log-probability -0.47, against `,` at -1.39). Both are recorded. The test grades against the forward and
reports `generate()`. The same token pair is G-S15d's near-tie at token 7 on the served int4 decoder.

### Speed, exploratory

On the served path, time to first token for the 8-frame clip (432 video tokens, 460 in the prompt) was 7.6 s with the
CPU tower and 1.7 s with the CUDA tower, the decoder on CUDA (int4) in both. That is one request each, not a measured
run. The night speed record against S7's 5 s bar was not run.

## Reproduce

```sh
python3 -I scripts/s15_video_hf_reference.py tiny     # needs transformers 5.15, torch, torchvision, Pillow
python3 -I scripts/s15_video_hf_reference.py real
go test ./multimodal -run 'QwenVideo|GIF' -v
go test ./internal/vision -run TestQwenVideoTower_tiny -v
go test ./decoder -run TestQwen25VLVideo_tiny -v
go test -tags realckpt ./internal/vision -run TestQwenVideoTower_real -v -timeout 30m
GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder -run TestQwen25VLVideoReal -v -timeout 30m
GOINFER_HEAVY_TESTS=1 go test -tags cuda ./backend/cuda/internal/towers -run TestQwen25CUDA_video -v
bash docs/measurements/is-c2-video-2026-12/run-gs15d-served.sh <cuda serve binary> <out> ~/models/qwen2.5-vl-3b <frames dir> <python with Pillow>
```
