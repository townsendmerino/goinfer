- **Gemma 4 image turns reuse their prefix on the CPU.** E2B/E4B and the bidirectional 26B/31B image turns now run on a cached
  session as the other image models do: a resend or a later turn reuses the rows it holds through each image whose content
  matches, and runs the vision tower only for an image past them.
