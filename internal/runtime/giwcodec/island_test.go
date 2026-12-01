package giwcodec

import (
	"math"
	"slices"
	"testing"
)

// TestMEM11_islandMatRule pins islandMat's rule: bf16 when every value is exactly a bf16 value, f32 when one is not, and f32
// for a NaN whose payload bf16 would not keep.
func TestMEM11_islandMatRule(t *testing.T) {
	exact := []float32{1, -2.5, 0, 3.140625, float32(math.Inf(1)), -0}
	if k := IslandMat(slices.Clone(exact), 2, 3); k.Kind() != "bf16" {
		t.Errorf("bf16-exact values held as %s", k.Kind())
	}
	notExact := slices.Clone(exact)
	notExact[3] = 3.14159
	if k := IslandMat(notExact, 2, 3); k.Kind() != "f32" {
		t.Errorf("a value bf16 cannot hold, held as %s", k.Kind())
	}
	nan := slices.Clone(exact)
	nan[0] = math.Float32frombits(0x7fc00001) // a payload in the low 16 bits
	if k := IslandMat(nan, 2, 3); k.Kind() != "f32" {
		t.Errorf("a NaN with a low payload, held as %s", k.Kind())
	}
}
