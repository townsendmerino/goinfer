- **`chunking_strategy` keeps hard-to-hear speech.** Whisper drops a window it thinks is silent, even where voice activity
  detection had found speech in it. With `chunking_strategy` on, a window with more than 1 s of detected speech is now
  decoded again at the next temperature instead. Without `chunking_strategy` nothing changes.
