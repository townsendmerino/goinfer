- **`multimodal.QwenVision` loads a Qwen3.5-family vision tower from a llama.cpp mmproj file, for programs outside
  goinfer.** A program that serves Qwen image turns itself through `decoder.Model.GenerateQwenVLDeepstackSpans` could
  not load the tower before: its encoder lives in an internal package. `multimodal.LoadQwenVisionMMProj(path, device)`
  reads a GGUF mmproj (projector type `qwen3vl_merger`) and runs the tower in float32 on the CPU, or on a registered device
  tower (`cuda`, `metal` or `webgpu`, by name; one that will not start is an error, not a CPU fallback). `Preprocess` turns
  an encoded image into the tower's pixels and its m-RoPE grid with the Qwen3.5 family's preprocessing, which an mmproj does
  not carry; `MergeSize` gives the image-token count per grid; `Features` runs the tower and its merger; `Close` releases a
  device tower. A `QwenVision` is not safe for concurrent use. `goinfer-serve` is unchanged: it loads its towers as before.
