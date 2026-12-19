package arch

import (
	"os"
	"slices"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// TestMapEmbed_movesTheTableUnchanged: the codes, scales and shape are the loader's, the codes start a page and lie in the returned
// pages, a second call gives the same mapping, and a table of another kind is left alone.
func TestMapEmbed_movesTheTableUnchanged(t *testing.T) {
	const rows, cols = 301, 64 // not a whole number of pages
	q8, scales := make([]int8, rows*cols), make([]float32, rows)
	for i := range q8 {
		q8[i] = int8(i*7 + i/251)
	}
	for i := range scales {
		scales[i] = float32(i) / 3
	}
	want := slices.Clone(q8)
	w := &Weights{Embed: linalg.WrapInt8(q8, scales, rows, cols, true)}
	pages, ok, err := w.MapEmbed()
	if err != nil || !ok {
		t.Fatalf("MapEmbed: %v, %v", ok, err)
	}
	defer w.UnmapEmbed()
	got, sc, w8a8, ok := w.Embed.Int8()
	if !ok || !w8a8 || !slices.Equal(got, want) || !slices.Equal(sc, scales) || w.Embed.Rows() != rows || w.Embed.Cols() != cols {
		t.Error("the mapped table is not the loader's")
	}
	if p := os.Getpagesize(); unsafe.Pointer(&got[0]) != unsafe.Pointer(&pages[0]) || uintptr(unsafe.Pointer(&pages[0]))%uintptr(p) != 0 || len(pages)%p != 0 {
		t.Errorf("the codes do not start whole pages: %p in %p + %d", &got[0], &pages[0], len(pages))
	}
	if again, ok, err := w.MapEmbed(); err != nil || !ok || &again[0] != &pages[0] {
		t.Error("a second call made another mapping")
	}

	f32 := &Weights{Embed: linalg.WrapF32(make([]float32, 8), 2, 4)}
	if _, ok, err := f32.MapEmbed(); ok || err != nil {
		t.Errorf("an f32 table was mapped: %v, %v", ok, err)
	}
	f32.UnmapEmbed()
}
