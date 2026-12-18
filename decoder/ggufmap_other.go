//go:build !darwin

package decoder

import "github.com/townsendmerino/aikit/v2/gguf"

// openGGUFForWeights delegates to OpenGGUFMmap on platforms where Metal no-copy buffer aliasing does not apply.
func openGGUFForWeights(path string) (*gguf.GGUFFile, []byte, error) {
	g, err := OpenGGUFMmap(path)
	return g, nil, err
}
