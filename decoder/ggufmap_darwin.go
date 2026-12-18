//go:build darwin

package decoder

import (
	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
)

// openGGUFForWeights maps a single-file .gguf read-only with MAP_SHARED and VM_INHERIT_NONE on darwin so Metal's
// newBufferWithBytesNoCopy can bind 16-byte-aligned Q4_K projections straight from the file's page cache without
// copy-on-write anonymous pages or fork() copying wired regions. Multi-shard split GGUFs take OpenGGUFSplitMmap.
func openGGUFForWeights(path string) (*gguf.GGUFFile, []byte, error) {
	shards, err := GGUFShards(path)
	if err != nil {
		return nil, nil, err
	}
	if len(shards) != 1 {
		g, err := gguf.OpenGGUFSplitMmap(shards)
		return g, nil, err
	}
	data, err := mapGIW(shards[0])
	if err != nil {
		return nil, nil, err
	}
	if perr := protectGIWMapping(data); perr != nil {
		logs.Warnf("decoder: minherit(VM_INHERIT_NONE) on the .gguf mapping failed (%v) — a fork of this process may copy the whole mapping", perr)
	}
	g, err := gguf.OpenGGUFBytes(data)
	if err != nil {
		_ = unmapGIW(data)
		return nil, nil, err
	}
	return g, data, nil
}
