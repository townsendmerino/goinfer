- **Video input as frames, and animated GIF as video, for Qwen2.5-VL, Qwen3-VL, Qwen3.5+ and Gemma 4.**
  `/v1/chat/completions` takes a `video` content part, the shape Alibaba's OpenAI-compatible Qwen-VL API documents for a
  clip sent as frames: `{"type": "video", "video": ["data:image/jpeg;base64,...", ...], "fps": 2}` (at most 64 frames
  of one size; `fps` above 0 and at most 60, default 2). Every frame is used, as transformers' video processors do. On
  Qwen2.5-VL the frame groups take the family's m-RoPE time positions; on Qwen3-VL and Qwen3.5+ each frame pair is its
  own timestamped block; on Gemma 4 each frame is its own `MM:SS` image block at 70 soft tokens. An animated GIF in an
  `image_url` part becomes a video too, sampled to 2 fps by its frame delays. goinfer decodes no video file: a
  `video_url` part is a 400 naming the frames shape. Other families refuse the part and keep a GIF's first frame.
  Checked against transformers 5.15 on Qwen2.5-VL-3B, Qwen3-VL-2B, Qwen3.5-0.8B and Gemma 4 E2B: preprocessing, the
  tower on the clip, and the full model's logits.
