package giwcodec

import (
	"encoding/binary"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// TestSerialize_unpopulatedLayersOmitsLabel is the dangerous half of B11, gated directly and without a heavy asset.
// writeHeadGlobals decides whether to write the v5 quant-label field with hasPopulatedLayers() (data availability), not
// writer identity (`wr.sink == nil`): the GGUF streaming transcode writes the header on a freshly make()'d, all-zero
// Layers slice BEFORE any layer has streamed in, where quantLabel()'s "nothing matched" case returns "native" (a REAL
// quant mode), so an unconditional call would bake a FALSE "native" label into every streamed bundle. This asserts the
// label is withheld when the data is not there.
//
// It walks the header by hand (only json.Marshal(w.Cfg) must succeed, and a zero Config does) rather than
// round-tripping through LoadSerializedWeights, which would also require a resolvable arch.
func TestSerialize_unpopulatedLayersOmitsLabel(t *testing.T) {
	w := &darch.Weights{Layers: make([]darch.LayerWeights, 4)}
	if w.HasPopulatedLayers() {
		t.Fatal("hasPopulatedLayers() = true on an all-zero Layers slice")
	}
	if got := w.QuantLabel(); got != "native" {
		t.Fatalf("quantLabel() on unpopulated Layers = %q — the guard's rationale assumes this is "+
			"the dangerous default \"native\"; if that changed, re-read why hasPopulatedLayers exists", got)
	}

	blob, err := SerializeWeights(w, "", false, false)
	if err != nil {
		t.Fatalf("serialize: %v", err)
	}
	off := len(Magic) + 4 // magic, version(u32)
	readStr := func() string {
		n := binary.LittleEndian.Uint32(blob[off:])
		off += 4
		s := string(blob[off : off+int(n)])
		off += int(n)
		return s
	}
	_ = readStr() // id
	_ = readStr() // config json
	if label := readStr(); label != "" {
		t.Fatalf("label field = %q on an UNPOPULATED w — must be absent, not a guessed quant that "+
			"was never actually resolved from real weight data", label)
	}
}

func asSerializeError(err error, target **SerializeError) bool {
	if se, ok := err.(*SerializeError); ok {
		*target = se
		return true
	}
	return false
}
