- **Two Qwen2.5-VL reference goldens were wrong and are corrected** (tiny fixture and Qwen2.5-VL-3B). Their Hugging Face
  runs omitted `mm_token_type_ids`, so the reference used text positions for image tokens. goinfer already matched the
  corrected values. The tiny and 3B image tests now require relative L2 1e-5 instead of cosine 0.99.
