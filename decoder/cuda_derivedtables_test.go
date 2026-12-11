package decoder

import (
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// TestCUDADerivedTables_matchTheDeviceRead holds the dense line's derived tables (CUDADerivedTableBytes) to what the CUDA build leased
// beyond the tensors on the checkpoints the memory gate builds resident: Flint's six layers (an attention RoPE table each and a zero
// router bias on its MoE layers), a Mamba-2 hybrid's zero RoPE tables, and the zero table of the two Hunyuan builds' post-RoPE
// QK-norm (an RTX 2070 SUPER's read on TestMemGate_cuda).
func TestCUDADerivedTables_matchTheDeviceRead(t *testing.T) {
	for _, c := range []struct {
		dir  string
		want int64
	}{
		{"../testdata/flint-tiny", 320}, {"../testdata/nemotron-tiny", 64},
		{"testdata/hunyuan-dense-tiny", 128}, {"testdata/hunyuan-moe-tiny", 160},
	} {
		m, err := Load(c.dir, Options{Backend: "cpu", Quant: "int4"})
		if err != nil {
			t.Fatalf("%s: %v", c.dir, err)
		}
		if got := memprice.CUDADerivedTableBytes(m.w, m.Program()); got != c.want {
			t.Errorf("%s: CUDADerivedTableBytes %d, the device read leased %d over the tensors", c.dir, got, c.want)
		}
		m.Close()
	}
}
