# IS-C2: video on Qwen2.5-VL, Qwen3-VL and Qwen3.5, the S15 gates (2026-12-17)

The gates G-S15a to G-S15d were registered on 2026-10-07, before any S15 code, in
`docs/completed/task-multimodal-support-2026-10.md` § "S15 — Video". This record holds their readings for Qwen2.5-VL,
Qwen3-VL and Qwen3.5, in that order. Gemma 4 was not built. The S15 desk map (`docs/measurements/multimodal-support-2026-10/s15-video-deskmap-2026-10-07.md`)
describes transformers' video path, and this work matches it.

- **Box:** amd64, Ryzen 7 3700X (16 threads), 62 GB, RTX 2070 SUPER 8 GB, the CUDA driver anchored in `docs/benchmarks.md`.
  The desktop compositor held its CUDA context throughout.
- **Reference:** transformers 5.15.0, torch 2.16.0 CPU, torchvision 0.29.2, float32, in a venv built for this work.
  `scripts/s15_video_hf_reference.py` writes every reference: `tiny` writes the committed goldens, and `real` writes the
  3B artifacts to the working machine's log folder. Those artifacts are not committed (4.7 MB).
- **Checkpoints:** Qwen2.5-VL-3B-Instruct, Qwen3-VL-2B-Instruct and Qwen3.5-0.8B, from `~/models` on NVMe
  (`GOINFER_QWEN25VL_3B`, `GOINFER_QWEN3VL_2B`, `GOINFER_QWEN35VL_08B`).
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

## Readings: Qwen2.5-VL

Video frames are resized with `imgproc.ResizeBicubicAA`, torchvision's antialiased bicubic, which transformers' video
processors use. The first build used the image path's PIL-style resize: the resized cases then read exactly one 8-bit
level, within the bar, and the Qwen3 processor's wide case read two levels, outside it.

| gate | what | reading | bar | verdict |
|---|---|---|---|---|
| G-S15a | `QwenVideoPreprocess`, 3 synthesised frames 84×56 (odd, so padded; no resize), the 3B's processor config | max \|diff\| 2.4e-7, grid [2 4 6] equal | grid equal, within one 8-bit level (0.01501) | PASS |
| G-S15a | 4 frames 70×50 and 5 frames 160×90 (resized) | max \|diff\| 2.4e-7, grids equal | the same | PASS |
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

Registered planted defect 3 of G-S15c (Gemma 4's `MM:SS`) belongs to the family not built here; defects 2 and 4 are
in the Qwen3 readings below.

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

## Readings: Qwen3-VL and Qwen3.5

Both families share one tower type, a processor that counts the frames in its pixel budget (transformers'
`Qwen3VLVideoProcessor`: the frame count rounded up to the temporal patch, factor 32, `video_preprocessor_config.json`,
and frames smaller than the factor scaled up), and one prompt layout: each frame group is its own
`<t seconds><|vision_start|>…<|vision_end|>` block, t the mean of the group's two frame times to one decimal, inside an
outer start/end pair. For positions each group is a t = 1 grid, so time enters the model through the timestamp text
and the order of the groups. The tower runs once over the whole clip, each frame group its own attention segment.

| gate | what | reading | bar | verdict |
|---|---|---|---|---|
| G-S15a | 4 synthesised clips: 3 frames 64×32 (odd, padded), 5 frames 56×40 at 3 fps (resized), 4 frames 30×20 (scaled up), 4 frames 100×36 | max \|diff\| 0 in all four; grids, pair times and prompt blocks equal | grid equal, within one 8-bit level (0.00784) | PASS |
| G-S15a | the real 8-frame clip, the 2B's and the 0.8B's video config | max \|diff\| 0, grid [4 16 20]; the prompt with goinfer's block tokenizes to transformers' 369 (2B) and 373 (0.8B) ids | the same, ids equal | PASS |
| G-S15b | tiny Qwen3-VL tower (DeepStack), t = 3 | merged tokens and every DeepStack set at cosine 1.0000000 | >= 0.9999 | PASS |
| G-S15b | planted, tiny Qwen3-VL: (1) halves swapped, (2) segments merged | 0.186, 0.99894 | below | red |
| G-S15b | tiny Qwen3.5 tower, t = 2 | 1.0000000; planted (1) 0.605, (2) 0.982 | >= 0.9999; planted below | PASS; red |
| G-S15b | 2B CPU tower, the real clip, t = 4 | worst token cosine 1.0000000 over 320 tokens and 3 DeepStack sets | >= 0.9999 | PASS |
| G-S15b | 0.8B CPU tower, the real clip | 0.9999999 | the same | PASS |
| G-S15b | CUDA tower against the CPU tower, t = 4 | 2B: merged 0.99999998, DeepStack 1.0000000 / 0.99999988 / 0.99999997; 0.8B: 0.99999999 (also through the path serve takes without DeepStack) | G-S10f's 0.9999 | PASS |
| G-S15c | tiny Qwen3.5, the prompt with and without timestamps, each against transformers' run of it | positions equal; last cosine 1.0000000; argmax equal | as above | PASS |
| G-S15c | planted, tiny: timestamps dropped from a stamped prompt | 0.9827 | below | red |
| G-S15c | 2B, the real clip | positions and delta equal; last cosine 1.0000000, argmax equal; argmax equal at 14 of 14 positions after the video; 24-token greedy continuation equal to transformers' forward | as above | PASS |
| G-S15c | planted, 2B: (2) timestamps dropped, (4) DeepStack not added to the video rows | 0.7740, 0.9917 | below | red |
| G-S15c | 0.8B, the real clip | positions and delta equal; last cosine 1.0000000, argmax equal; 18 of 18 after the video; continuation equal | as above | PASS |
| G-S15c | planted, 0.8B: timestamps dropped | 0.5039 | below | red |
| G-S15d | served on CUDA, 2B, the `video` part | first difference at token 17: ` background` p 0.479, ` scene` p 0.303 | identical, or a near-tie (other >= half the top) | PASS |
| G-S15d | 2B, the clip as an animated GIF | first difference at token 9: ` A` p 0.260, ` The` p 0.251 | the same | PASS |
| G-S15d | 0.8B, the `video` part | first difference at token 12: ` color` p 0.167, ` gradient` p 0.114 | the same | PASS |
| G-S15d | 0.8B, the animated GIF | first difference at token 2: ` begins` p 0.224; the device arm's ` presents` is outside the reference arm's top 3 (p at most 0.101) | the same | **FAIL** |

### The 0.8B GIF cell

The rule reads FAIL, and this record keeps it. What was measured about the cause:

- The tower is not it. Serve's own Qwen3.5 tower, set up as serve sets it up with the CUDA tower attached, matches the
  CPU tower at worst token cosine 0.99999999 on this clip (a probe built for the purpose, not committed;
  `TestQwen3CUDA_video` holds the same reading through the tower's no-DeepStack path).
- The two arms already differ for a still image, before any video code: G-S3c's served image check
  (`docs/measurements/multimodal-support-2026-10/run-gs3c-served.sh`) on Qwen3.5-0.8B with a serve built from the main
  branch as it stood before this work gives `This` -0.869 against `Table` -0.800 at token 0, `-vision-device cpu`
  against the device tower; this branch gives the same numbers.
- Two runs of the `-vision-device cpu` arm are identical (`GS15D_ARMS="cpu cpu"`), and a text-only request is identical
  across the arms, so the server is deterministic and the language model's path without media is the same.
- The arms' first-token distributions also sit far from transformers' (2B video: `The` -0.051 and -0.149 against
  transformers' -0.432), which is the int4 served decoder in both arms.

So something on the device-tower arm other than the tower's output moves the int4 decoder's distribution for any image
input on this family. It is an open question for the served vision path, not for video. G-S15d stands as 3 of 4 cells.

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

# Qwen3-VL and Qwen3.5
python3 -I scripts/s15_video_hf_reference.py qwen3      # the committed goldens
python3 -I scripts/s15_video_hf_reference.py qwen3real  # after real: the 2B and 0.8B artifacts beside its frames
go test ./multimodal -run Qwen3Video -v
go test ./internal/vision -run TestQwen3VideoTower_tiny -v
go test ./decoder -run TestQwen35Video_tiny -v
GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder -run TestQwen3VideoReal -v -timeout 60m
GOINFER_HEAVY_TESTS=1 go test -tags cuda ./backend/cuda/internal/towers -run TestQwen3CUDA_video -v
bash docs/measurements/is-c2-video-2026-12/run-gs15d-served.sh <cuda serve binary> <out> ~/models/qwen3-vl-2b-instruct <frames dir> <python with Pillow>
GS15D_ARMS="cpu cpu" bash docs/measurements/is-c2-video-2026-12/run-gs15d-served.sh …   # the run-to-run control
```
