- **CPU prefill writes the K/V of a layer on several goroutines.** `Cache.AppendRows` stores a prefill's rows in one call and
  copies the rows of a global f32 or f16 layer through the row fan-out, where each row used to be appended in turn on one
  goroutine. The stored rows, capacities, growths and position count are those of row-by-row `Append`. Phi-3-mini, whose
  K/V row is 3,072 floats (no grouped-query sharing), spent a fifth of its prefill attention on that one goroutine at 512
  tokens; the Qwen2.5-Coder models' rows are 12 times narrower.
