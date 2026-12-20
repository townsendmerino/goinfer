- **On the CPU, a conversation past a model's sliding window is no longer read again from the start each turn.** It affects
  gpt-oss, Gemma 2 and 3, Phi-3-mini-4k, Command R7B, OLMo 3, Mellum 2, Flint and Mistral models with a window. Their windowed layers kept only the last window
  of tokens, so a turn that did not repeat the previous reply word for word (gpt-oss's template drops the reply's reasoning every
  turn) read its whole prompt again. The server now keeps the rows needed to go back to the end of the last prompt, whatever the
  reply's length, and reads only what follows; replies are the same as a full read's. A prompt sent again with a line added
  reuses its first part too. Editing an earlier message past the window still reads the prompt again. Each conversation keeps
  at most one more window for this: up to 6 MiB for gpt-oss 20B, 116 MiB for Gemma 3 4B, and 767 MiB for Phi-3-mini-4k with
  a full context. The rows are kept only when they fit in free memory, and are dropped before a request would be refused
  for memory. The start-up `session reuse` line now says how far back the loaded model can go and what that can take.
