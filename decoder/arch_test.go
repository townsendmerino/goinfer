package decoder

import (
	"strings"
	"testing"
)

func TestResolveArchitecture_unknownModelType(t *testing.T) {
	// The model_type lookup runs before any other check, so a config naming nothing else reaches it.
	_, _, err := resolveArchitecture(&Config{ModelType: "mamba"}) // not a registered decoder family
	if err == nil {
		t.Fatal("expected error for unknown model_type")
	}
	if !strings.Contains(err.Error(), "unsupported model_type") || !strings.Contains(err.Error(), "mamba") {
		t.Errorf("error = %q, want it to name the unsupported model_type", err)
	}
}
