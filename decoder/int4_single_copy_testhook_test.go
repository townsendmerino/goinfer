//go:build goinfer_testhooks

package decoder

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// forEachWeightMat calls f on every linalg.WeightMat reachable from v, with the field path to it. It reads the types by
// reflection so a weight matrix added to any family's struct is covered without being listed here.
func forEachWeightMat(v reflect.Value, path string, seen map[uintptr]bool, f func(path string, w *linalg.WeightMat)) {
	switch v.Kind() {
	case reflect.Pointer:
		if v.IsNil() || seen[v.Pointer()] {
			return
		}
		seen[v.Pointer()] = true
		forEachWeightMat(v.Elem(), path, seen, f)
	case reflect.Struct:
		if v.Type() == reflect.TypeFor[linalg.WeightMat]() {
			f(path, (*linalg.WeightMat)(v.Addr().UnsafePointer()))
			return
		}
		for i := range v.NumField() {
			forEachWeightMat(v.Field(i), path+"."+v.Type().Field(i).Name, seen, f)
		}
	case reflect.Slice:
		switch v.Type().Elem().Kind() {
		case reflect.Pointer, reflect.Struct, reflect.Slice:
			for i := range v.Len() {
				forEachWeightMat(v.Index(i), path, seen, f)
			}
		}
	}
}

// int4Copies counts m's int4 matrices by what is resident: the row4 layout alone, and canonical nibbles beside it (by
// field path).
func int4Copies(m *Model) (row4Only int, both []string) {
	forEachWeightMat(reflect.ValueOf(m.w), "", map[uintptr]bool{}, func(path string, w *linalg.WeightMat) {
		_, _, _, canonical := w.Int4F16()
		_, _, row4 := w.Int4Row4F16()
		switch {
		case canonical && row4:
			if !slices.Contains(both, path) {
				both = append(both, path)
			}
		case row4:
			row4Only++
		}
	})
	return row4Only, both
}

// TestLoad_cpuInt4KeepsOneCopy loads every committed decoder fixture, and a Phi-3 GGUF with its fused attn_qkv and ffn_up,
// at int4 for the CPU: no matrix may hold its canonical nibbles beside the row4 layout the kernels read. The same Phi-3
// loaded for no named backend keeps both, and gives the same logits bit for bit.
func TestLoad_cpuInt4KeepsOneCopy(t *testing.T) {
	if linalg.PreferredInt4Layout(8, int4GroupSize, int4GroupSize) != linalg.LayoutRow4 {
		t.Skip("this core has no row4 layout")
	}
	opts := func(backend string) Options {
		return Options{Quant: "int4", EmbedInt4: true, Backend: backend, DirectLoad: true, Knobs: &Knobs{"GOINFER_AMD64_ROW4": "1"}}
	}
	phi3 := filepath.Join(t.TempDir(), "phi3.gguf")
	if err := WritePhi3Q4KTinyGGUFForTest(phi3); err != nil {
		t.Fatal(err)
	}
	fixtures := []string{phi3, "testdata/gptoss_tiny.gguf", "testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf"}
	for _, pattern := range []string{"../testdata/*tiny*/model.safetensors", "../testdata/*tiny*.gguf"} {
		found, err := filepath.Glob(pattern)
		if err != nil {
			t.Fatal(err)
		}
		for _, p := range found {
			if filepath.Ext(p) != ".gguf" {
				p = filepath.Dir(p)
			}
			fixtures = append(fixtures, p)
		}
	}
	loaded := 0
	for _, p := range fixtures {
		if _, err := os.Stat(p); err != nil {
			t.Fatal(err)
		}
		m, err := Load(p, opts("cpu"))
		if err != nil {
			continue // a vision or audio tower, or another package's model
		}
		loaded++
		row4Only, both := int4Copies(m)
		if len(both) > 0 {
			t.Errorf("%s: canonical nibbles kept beside row4 in %v (%d matrices hold row4 alone)", filepath.Base(p), both, row4Only)
		}
		m.Close()
	}
	if loaded < 30 {
		t.Errorf("only %d fixtures loaded, want at least 30: the walk covers too little", loaded)
	}

	one, err := Load(phi3, opts("cpu"))
	if err != nil {
		t.Fatal(err)
	}
	defer one.Close()
	two, err := Load(phi3, opts(""))
	if err != nil {
		t.Fatal(err)
	}
	defer two.Close()
	if n, _ := int4Copies(one); n == 0 {
		t.Error("the Phi-3 GGUF loaded no row4 matrix, so it checks nothing")
	}
	if _, both := int4Copies(two); len(both) == 0 {
		t.Error("a load for no named backend keeps no canonical copy beside row4: the comparison is vacuous")
	}
	if a, b := one.ResidentWeightBytes(), two.ResidentWeightBytes(); a*10 > b*7 {
		t.Errorf("one copy is %d bytes against %d with both, want at most 0.7 of it", a, b)
	}
	if !slices.Equal(d8bLogits(t, one), d8bLogits(t, two)) {
		t.Error("the single-copy load's logits differ from the two-copy load's")
	}
}
