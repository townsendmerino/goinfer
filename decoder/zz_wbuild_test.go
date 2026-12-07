package decoder

import (
	"context"
	"encoding/json"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/quant"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

type (
	rowReader       = wbuild.RowReader
	streamTestHooks = wbuild.StreamTestHooks
)

func withStreamTestHooks(ctx context.Context, h streamTestHooks) context.Context {
	return wbuild.WithStreamTestHooks(ctx, h)
}

func wmBytes(w *linalg.WeightMat) int64 { return wbuild.WMBytes(w) }

func matmulQuant(base quantMode, name string) quantMode { return wbuild.MatmulQuant(base, name) }

func parseQuantConfig(raw json.RawMessage) (*quant.Config, error) { return quant.ParseConfig(raw) }

func loadFusedExperts(st *safetensors.SafetensorsFile, gateUpName, downName string, nExpert, inter, hidden int, quant quantMode, needCanonical, skipRow4 bool, sink *giwWriter) ([]archparts.ExpertWeights, error) {
	var sw *wbuild.StreamWriter
	if sink != nil {
		sw = &sink.StreamWriter
	}
	h := wbuildHooks(nil)
	return wbuild.LoadFusedExperts(st, gateUpName, downName, nExpert, inter, hidden, quant, needCanonical, skipRow4, sw, &h)
}

func fusedLayout(name string, shape []int, nExpert, a, b int) (bool, error) {
	h := wbuildHooks(nil)
	return wbuild.FusedLayout(name, shape, nExpert, a, b, &h)
}

func forExperts(n int, sink *giwWriter, one func(e int) error) error {
	var sw *wbuild.StreamWriter
	if sink != nil {
		sw = &sink.StreamWriter
	}
	return wbuild.ForExperts(n, sw, one)
}

func streamLayers(w *darch.Weights, arch *darch.Architecture, sink *giwWriter, load func(i int) error) error {
	return wbuild.StreamLayers(w, arch, &sink.StreamWriter, load)
}

func repackForDecode(sink *giwWriter) bool {
	if sink == nil {
		return true
	}
	return wbuild.RepackForDecode(&sink.StreamWriter)
}

func quantizeWM(w linalg.WeightMat, mode quantMode) linalg.WeightMat {
	h := wbuildHooks(nil)
	return h.QuantizeWM(w, mode)
}

func quantizeEmbedWM(w linalg.WeightMat, mode quantMode, needCanonical bool) linalg.WeightMat {
	h := wbuildHooks(nil)
	return h.QuantizeEmbedWM(w, mode, needCanonical)
}

func quantizeBatchedProjWM(w linalg.WeightMat, mode quantMode, needCanonical, skipRow4 bool) linalg.WeightMat {
	h := wbuildHooks(nil)
	return h.QuantizeBatchedProjWM(w, mode, needCanonical, skipRow4)
}

func quantizeLayerWM(w linalg.WeightMat, mode quantMode, needCanonical, skipRow4 bool) linalg.WeightMat {
	h := wbuildHooks(nil)
	return h.QuantizeLayerWM(w, mode, needCanonical, skipRow4)
}

func streamQuantized(rows, cols int, mode quantMode, rowInto func(r int, dst []float32) error) (linalg.WeightMat, error) {
	h := wbuildHooks(nil)
	return h.StreamQuantized(rows, cols, mode, rowInto)
}

func streamQuantizedEmbed(rows, cols int, mode quantMode, needCanonical, skipRow4 bool, stride, workers int, newReader func() rowReader) (linalg.WeightMat, error) {
	h := wbuildHooks(nil)
	return h.StreamQuantizedEmbed(rows, cols, mode, needCanonical, skipRow4, stride, workers, newReader)
}

func fakeQuantInt4(scheme string, w []float32, rows, cols, group int) []float32 {
	return wbuild.FakeQuantInt4(scheme, w, rows, cols, group)
}

func buildWeightsFromGGUF(cfg *Config, arch *darch.Architecture, g *gguf.GGUFFile, quant quantMode, embedInt4, needCanonical, skipRow4 bool, sink *giwWriter, id string, abort <-chan struct{}) (*darch.Weights, error) {
	var sw *wbuild.StreamWriter
	if sink != nil {
		sw = &sink.StreamWriter
	}
	return wbuild.BuildWeightsFromGGUF(cfg, arch, g, quant, embedInt4, needCanonical, skipRow4, false, sw, id, abort, wbuildHooks(nil))
}

func tensorName(layer int, suffix string) string { return wbuild.TensorName(layer, suffix) }
