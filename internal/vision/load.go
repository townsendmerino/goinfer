package vision

import (
	"os"
	"path/filepath"

	"github.com/townsendmerino/aikit/v2/safetensors"
)

// openWeights mmaps a checkpoint's safetensors: the multi-shard set named by
// model.safetensors.index.json when present (a real HF VL checkpoint like
// gemma-3-4b-it ships its tower inside the model shards), else the single
// model.safetensors (the tiny pinned tower under testdata/). Both yield the same
// SafetensorsFile, read via safetensors.SafetensorsFile.TensorF32 (F32/BF16/F16 dispatch).
func openWeights(dir string) (*safetensors.SafetensorsFile, error) {
	idx := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(idx); err == nil {
		return safetensors.OpenSafetensorsShardedMmap(idx)
	}
	return safetensors.OpenSafetensorsMmap(filepath.Join(dir, "model.safetensors"))
}

// tensorPrefix reports the namespace a real HF VL checkpoint nests a tower under:
// "" when the bare `probe` tensor exists (the tiny pinned layout), else `nested`
// (e.g. "vision_tower.vision_model.") when the prefixed name is present. Lets one
// loader read both the stripped tiny checkpoints and a full HF VL safetensors.
func tensorPrefix(st *safetensors.SafetensorsFile, probe, nested string) string {
	if _, err := st.Tensor(probe); err == nil {
		return ""
	}
	return nested
}
