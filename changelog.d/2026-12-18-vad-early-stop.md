- **`chunking_strategy` goes on when Whisper stops early.** Whisper can end its text while more speech follows in the same
  30 s window, and the rest of the window was then passed over. With voice activity detection on, more than 3 s of speech
  left in the window now starts the next one where the text stopped. Without `chunking_strategy` nothing changes.
