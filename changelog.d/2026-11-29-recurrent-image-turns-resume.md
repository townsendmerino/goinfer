- **Image conversations on the Gated-DeltaNet hybrids (Qwen3.5+) resume instead of starting over.** Where the resident keeps a
  recurrent checkpoint (CUDA), an image turn that goes on from the last one restores the state the last one saved, the same
  images in the same places by content hash, and prefills only the new rows. The state is saved where the next turn will part
  from the prompt: the scope's Keep, less the final-pass minimum, so a thinking template's next turn, which does not render the
  generation tail back, still restores it; a cut that would fall inside an image goes to the image's start. A turn with no new image does not
  call the features closure at all, so a text turn later in the conversation no longer re-reads it all or re-runs the tower; a
  turn that adds an image after that point calls it once, before the resident is claimed (the closure returns every image's
  rows, so a caller that caches features per image keeps the held ones cheap), and still resumes.
  `multimodal.QwenVision.SetMaxPixels` caps the area an image is resized to before the tower.
