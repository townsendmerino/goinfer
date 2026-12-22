package residency

import (
	"os"
	"path/filepath"
	"testing"
)

func TestHostDiskFingerprint_distinguishesCheckpointQuantAndPrecision(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	modelA := filepath.Join(dir, "model-a.gguf")
	modelB := filepath.Join(dir, "model-b.gguf")
	if err := os.WriteFile(modelA, []byte("weights-a"), 0o600); err != nil {
		t.Fatalf("WriteFile A: %v", err)
	}
	if err := os.WriteFile(modelB, []byte("weights-b-longer"), 0o600); err != nil {
		t.Fatalf("WriteFile B: %v", err)
	}

	h := &Host{BackendName: "metal", KVPrecision: "f16"}
	fpBase := h.diskFingerprint(modelA, "q4k")
	if got := h.diskFingerprint(modelA, "q4k"); got != fpBase {
		t.Fatalf("fingerprint not deterministic: %q != %q", got, fpBase)
	}
	if got := h.diskFingerprint(modelA, "q8_0"); got == fpBase {
		t.Fatal("different quant produced identical disk fingerprint")
	}
	if got := h.diskFingerprint(modelB, "q4k"); got == fpBase {
		t.Fatal("different checkpoint produced identical disk fingerprint")
	}
	hI8 := &Host{BackendName: "metal", KVPrecision: "i8"}
	if got := hI8.diskFingerprint(modelA, "q4k"); got == fpBase {
		t.Fatal("different KV precision produced identical disk fingerprint")
	}
	hCUDA := &Host{BackendName: "cuda", KVPrecision: "f16"}
	if got := hCUDA.diskFingerprint(modelA, "q4k"); got == fpBase {
		t.Fatal("different backend produced identical disk fingerprint")
	}
}
