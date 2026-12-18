package wbuild

import (
	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/safetensors"
)

// GGUFParamCount is the number of elements in g's tensors, from its directory alone.
func GGUFParamCount(g *gguf.GGUFFile) int64 {
	var n int64
	for _, name := range g.Names() {
		d, ok := g.Dims(name)
		if !ok {
			continue
		}
		e := int64(1)
		for _, x := range d {
			e *= int64(x)
		}
		n += e
	}
	return n
}

// TensorShapes looks a tensor's shape up in st by name, with false for one st does not hold.
func TensorShapes(st *safetensors.SafetensorsFile) func(name string) ([]int, bool) {
	return func(name string) ([]int, bool) {
		t, err := st.Tensor(name)
		if err != nil {
			return nil, false
		}
		return t.Shape, true
	}
}
