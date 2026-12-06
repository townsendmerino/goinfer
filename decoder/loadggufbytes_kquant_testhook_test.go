//go:build goinfer_testhooks

package decoder

import (
	"os"
	"path/filepath"
	"testing"
)

// TestLoadGGUFBytes_keepsNoKQuantRecords: a q4k load from bytes closes its file, so it keeps no K-quant record and no GPU
// lane prices a native upload for it; the same file loaded from its path keeps both (the control, which shows the fixture's
// Q5_K and Q6_K projections are recorded at all). The widen seam stands in for a GPU backend's canonical build, which
// widens those projections to int8 and records them; there is no GPU here.
func TestLoadGGUFBytes_keepsNoKQuantRecords(t *testing.T) {
	src := filepath.Join(t.TempDir(), "phi3-kmix.gguf")
	if err := WritePhi3KMixTinyGGUFForTest(src); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	opts := Options{Backend: "cpu", Quant: "q4k", DirectLoad: true, seams: &loadSeams{Q4KWiden56: true}}

	fromPath, err := Load(src, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer fromPath.Close()
	if len(fromPath.w.KQuant) == 0 || fromPath.kquantSavings("metal") <= 0 {
		t.Fatalf("control: a path load holds %d K-quant records, metal savings %d; want both positive",
			len(fromPath.w.KQuant), fromPath.kquantSavings("metal"))
	}

	fromBytes, err := LoadGGUFBytes(raw, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer fromBytes.Close()
	if n := len(fromBytes.w.KQuant); n != 0 {
		t.Errorf("LoadGGUFBytes kept %d K-quant records for a file it has closed", n)
	}
	for _, be := range []string{"metal", "cuda"} {
		if s := fromBytes.kquantSavings(be); s != 0 {
			t.Errorf("%s: a bytes load prices %d bytes of native savings it cannot realize", be, s)
		}
	}
}
