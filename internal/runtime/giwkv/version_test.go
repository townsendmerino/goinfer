package giwkv

import (
	"encoding/binary"
	"errors"
	"strings"
	"testing"
)

// A session saved at v3 holds keys computed under the positions before Gemma 3's, Qwen3's and the Llama 4 GGUF's RoPE
// fixes, so this build refuses it with a *SnapshotError, which callers read as "start cold".
func TestReadHeader_refusesTheV3Format(t *testing.T) {
	if Version <= 3 {
		t.Fatalf("Version is %d; this build should write a format after v3", Version)
	}
	data := binary.LittleEndian.AppendUint32([]byte(Magic), 3)
	_, _, err := ReadHeader(data)
	se, ok := errors.AsType[*SnapshotError](err)
	if !ok || !strings.Contains(se.Reason, "format version 3") {
		t.Fatalf("ReadHeader of a v3 snapshot: %v, want a *SnapshotError naming version 3", err)
	}
}
