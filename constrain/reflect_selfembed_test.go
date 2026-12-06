package constrain

import (
	"runtime/debug"
	"strings"
	"testing"
)

type selfEmbedNode struct {
	*selfEmbedNode
	Name string `json:"name"`
}

type selfEmbedOuter struct {
	N selfEmbedNode `json:"n"`
}

// TestSchemaFromStruct_nestedSelfEmbeddingTypeIsAnError: a nested struct that embeds a pointer to its own unexported
// type is refused as recursive, as the same type is at the top level, instead of overflowing the stack.
func TestSchemaFromStruct_nestedSelfEmbeddingTypeIsAnError(t *testing.T) {
	defer debug.SetMaxStack(debug.SetMaxStack(64 << 20)) // a regression overflows in milliseconds, not at 1 GB
	_, err := SchemaFromStruct(selfEmbedOuter{N: selfEmbedNode{selfEmbedNode: &selfEmbedNode{}}})
	if err == nil || !strings.Contains(err.Error(), "recursive") {
		t.Errorf("SchemaFromStruct = %v, want a recursive-type error", err)
	}
}
