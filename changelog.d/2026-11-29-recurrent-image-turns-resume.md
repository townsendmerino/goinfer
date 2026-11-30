- **Image conversations on the Gated-DeltaNet hybrids (Qwen3.5+) resume instead of starting over.** Where the resident keeps a
  recurrent checkpoint (CUDA), an image turn that goes on from the last one restores the state saved at the end of the last
  prompt, the same images in the same places by content hash, and prefills only the new rows: the vision tower does not run
  over an image the slot already holds, and a text turn later in the conversation no longer re-reads it all. A new image after
  that point runs the tower over it and still resumes. `multimodal.QwenVision.SetMaxPixels` caps the area an image is resized
  to before the tower.
