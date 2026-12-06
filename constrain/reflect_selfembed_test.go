package constrain

import (
	"runtime/debug"
	"testing"
)

type selfEmbedNode struct {
	*selfEmbedNode
	Name string `json:"name"`
}

type selfEmbedOuter struct {
	N selfEmbedNode `json:"n"`
}

// TestSchemaFromStruct_nestedSelfEmbeddingType: a nested struct that embeds a pointer to its own unexported type
// compiles to its exported fields (the embed is skipped: json.Unmarshal cannot allocate it) instead of overflowing the
// stack.
func TestSchemaFromStruct_nestedSelfEmbeddingType(t *testing.T) {
	defer debug.SetMaxStack(debug.SetMaxStack(64 << 20)) // a regression overflows in milliseconds, not at 1 GB
	_, err := SchemaFromStruct(selfEmbedOuter{N: selfEmbedNode{selfEmbedNode: &selfEmbedNode{}}})
	if err != nil {
		t.Errorf("SchemaFromStruct: %v", err)
	}
}
