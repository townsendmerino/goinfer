package whisper

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/goinfer/internal/audio"
)

// storeAsF16 writes the fixture at src to dst with every F32 tensor stored as F16, but for the one named keep.
func storeAsF16(t *testing.T, src, dst, keep string) {
	t.Helper()
	cfg, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dst, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenSafetensorsMmap(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	header, kept := map[string]any{}, keep == ""
	var payload []byte
	for _, name := range st.Names() {
		raw, err := st.Tensor(name)
		if err != nil {
			t.Fatal(err)
		}
		x, err := st.TensorF32(name, raw.Shape...)
		if err != nil {
			t.Fatal(err)
		}
		at, dtype := len(payload), "F16"
		if name == keep {
			kept, dtype = true, "F32"
			for _, v := range x {
				payload = binary.LittleEndian.AppendUint32(payload, math.Float32bits(v))
			}
		} else {
			h := make([]uint16, len(x))
			linalg.F32ToF16Slice(h, x)
			for _, v := range h {
				payload = binary.LittleEndian.AppendUint16(payload, v)
			}
		}
		header[name] = map[string]any{"dtype": dtype, "shape": raw.Shape, "data_offsets": []int{at, len(payload)}}
	}
	if !kept {
		t.Fatalf("the fixture has no tensor %q", keep)
	}
	hb, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	out := append(binary.LittleEndian.AppendUint64(nil, uint64(len(hb))), hb...)
	if err := os.WriteFile(filepath.Join(dst, "model.safetensors"), append(out, payload...), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestStoredF16: a half's weights say they are stored as F16 only when every one of its tensors is, whatever the other half's are.
func TestStoredF16(t *testing.T) {
	const tiny = "../../../testdata/whisper-tiny-rand"
	for _, c := range []struct {
		name, keep string
		rewrite    bool
		enc, dec   bool
	}{
		{"the F32 file", "", false, false, false},
		{"all F16", "", true, true, true},
		{"one encoder tensor F32", "model.encoder.layers.1.fc2.weight", true, false, true},
		{"one decoder tensor F32", "model.decoder.layer_norm.bias", true, true, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			dir := tiny
			if c.rewrite {
				dir = t.TempDir()
				storeAsF16(t, tiny, dir, c.keep)
			}
			enc, err := audio.LoadWhisperEncoder(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer enc.Close()
			dec, err := Load(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			if e, d := enc.Weights().StoredF16, dec.Weights().StoredF16; e != c.enc || d != c.dec {
				t.Errorf("stored as F16: encoder %v, decoder %v; want %v, %v", e, d, c.enc, c.dec)
			}
		})
	}
}
