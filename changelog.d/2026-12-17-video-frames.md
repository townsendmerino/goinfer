- **Video input as frames, and animated GIF as video, for Qwen2.5-VL.** `/v1/chat/completions` takes a `video` content
  part, the shape Alibaba's OpenAI-compatible Qwen-VL API documents for a clip sent as frames:
  `{"type": "video", "video": ["data:image/jpeg;base64,...", ...], "fps": 2}` (at most 64 frames of one size; `fps`
  above 0 and at most 60, default 2). On Qwen2.5-VL every frame is used, as transformers' video processor does, and
  the frame groups take the family's m-RoPE time positions; an animated GIF in an `image_url` part becomes a video too,
  sampled to 2 fps by its frame delays. goinfer decodes no video file: a `video_url` part is a 400 naming the frames
  shape. Other families refuse the part and keep a GIF's first frame. Checked against transformers 5.15 on the 3B:
  preprocessing, the tower at four frame groups, and the full model's logits.
