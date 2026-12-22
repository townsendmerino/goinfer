- **CPU decode is faster on sliding-window models with the f16 KV cache, and int4 decode on amd64 recovers; aikit is v2.3.2.**
  A sliding-window layer over an f16 cache is now read at its stored precision instead of being widened to f32 in full on
  every token, with no extra memory. This undoes the CPU slowdown that Phi-3-mini-4k's 2,047-token window brought: on a
  Ryzen 9 5900XT, `q4k` decode goes from 8.77 to 10.69 tok/s on a short prompt at the default thread count, and at 12
  threads from 4.34 to 8.66 tok/s after 1,825 prompt tokens and from 4.01 to 5.80 tok/s past the window. The pin moves to
  `github.com/townsendmerino/aikit/v2 v2.3.2` in every module that requires it, which keeps v2.3.1's CPU thread schedule
  on Apple silicon only: at 12 threads on the same CPU, Qwen2.5-Coder `int4` decode goes from 72.24 to 76.13 tok/s (0.5B)
  and from 25.42 to 26.25 tok/s (1.5B). Outputs are bit-identical.
