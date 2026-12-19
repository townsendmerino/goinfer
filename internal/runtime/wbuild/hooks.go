package wbuild

import (
	"context"
	"errors"
	"fmt"
	"io"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

// LoRAMerger is the narrow subset of a LoRA adapter that safetensors weight loading queries and merges into base tensors.
type LoRAMerger interface {
	CheckAllMerged() error
	ValidateTargets(numLayers int, s *archparts.TensorSchema, name func(layer int, suffix string) string) error
	Has(name string) bool
	Merge(name string, data []float32, out, in int) error
}

// ErrDirNoStream is BuildWeightsFromSafetensorsTo's answer, given a sink, for a family whose dedicated builder does not
// stream yet; StreamTranscodeDir's caller then takes the resident transcode instead.
type ErrDirNoStream struct{ Family string }

func (e ErrDirNoStream) Error() string {
	return fmt.Sprintf("decoder: the %s safetensors loader does not stream layer by layer", e.Family)
}

// LoadSeams are one weight build's test seams. decoder takes them from a load's Options or a streamed transcode's context
// (WithLoadSeams), so two builds running at once can differ. The zero value is the production build.
type LoadSeams struct {
	// Q4KWiden56 widens a q4k load's Q5_K and Q6_K tensors to int8, as before the native kinds.
	Q4KWiden56 bool
	// FusedExpertsTransp reads every fused expert tensor in the row layout whatever its shape.
	FusedExpertsTransp bool
	// MambaKeepF32 keeps a quantized load's Mamba-2 projections f32.
	MambaKeepF32 bool
	// MLAKeepF32 keeps a quantized load's MLA projections f32; MLAProjF32, when non-nil, replaces the set of single
	// projections ("q", "kva", "o") kept f32 while the rest go int8 (empty: all three int8).
	MLAKeepF32 bool
	MLAProjF32 map[string]bool
	// Row4RepackCalls, when set, counts the tensors offered to the in-RAM row4 repack.
	Row4RepackCalls *atomic.Int64
	// StreamDirSwap writes layers 0 and 1 of a streamed directory transcode in each other's place: the planted defect
	// TestDirStream_plantedLayerSwapIsCaught must catch.
	StreamDirSwap bool
	// GIWIslandsF32 writes bf16 island matrices as standalone f32 arrays, the form before kind 9.
	GIWIslandsF32 bool
	// GIWF32Kind1 writes f32 weight matrices as kind 1 (copied f32), and a .giw load accepts a bundle that opens with one.
	GIWF32Kind1 bool
}

type loadSeamsKey struct{}

// WithLoadSeams attaches s to a streamed transcode's context.
func WithLoadSeams(ctx context.Context, s *LoadSeams) context.Context {
	return context.WithValue(ctx, loadSeamsKey{}, s)
}

// LoadSeamsOf is the seams WithLoadSeams attached to ctx, nil for none.
func LoadSeamsOf(ctx context.Context) *LoadSeams {
	s, _ := ctx.Value(loadSeamsKey{}).(*LoadSeams)
	return s
}

// Hooks carries optional diagnostic and test seams injected by decoder so internal/runtime/wbuild holds zero mutable globals.
// Its zero value is the production default.
type Hooks struct {
	LoadSeams
	FakeQuantScheme       string
	FakeQuantF32Act       bool
	FakeQuantExpertsOnly  bool
	FakeQuantPerRow       bool
	DisableStreamTables   bool
	StreamTableBlockBytes int
	DisableRow4Repack     bool
	EnableAMD64Row4       bool
	// AliasGGUF lets a heap build keep a GGUF's contiguous K-quant tensors as slices of its mapping (q4kMat) instead of
	// copying them; the caller keeps the mapping open while the weights live (Weights.GGUF). Only for a mapping that
	// outlives the build: not for a byte slice the caller frees or an image the binary embeds.
	AliasGGUF bool
	// NativeDense keeps the dense projections a GGUF stores in a native low-bit kind as the file's blocks (nativeDenseMat).
	NativeDense bool
	// WidenQ8_0 builds a q4k load's Q8_0 projections at int8, as a .giw holds them: for a load that stands in for one.
	WidenQ8_0              bool
	GGUFRowFilter          func(name string, row []float32)
	SplitHalfRepackEnabled bool
	SplitHalfRepacked      *atomic.Int64
	SplitHalfSkipped       *atomic.Int64
	SplitHalfBytes         *atomic.Int64
}

func (h *Hooks) streamTableBlockBytes() int {
	if h != nil && h.StreamTableBlockBytes > 0 {
		return h.StreamTableBlockBytes
	}
	return 32 << 20
}

func (h Hooks) WithAMD64Row4(on bool) Hooks { h.EnableAMD64Row4 = on; return h }

// WithAliasGGUF returns h with AliasGGUF set to on.
func (h Hooks) WithAliasGGUF(on bool) Hooks { h.AliasGGUF = on; return h }

// WithNativeDense returns h with NativeDense set to on.
func (h Hooks) WithNativeDense(on bool) Hooks { h.NativeDense = on; return h }

// WithWidenQ8_0 returns h with WidenQ8_0 set to on.
func (h Hooks) WithWidenQ8_0(on bool) Hooks { h.WidenQ8_0 = on; return h }

func (h *Hooks) row4Allowed() bool {
	if h != nil && h.DisableRow4Repack {
		return false
	}
	if runtime.GOARCH == "amd64" {
		return h != nil && h.EnableAMD64Row4
	}
	return true
}

func (h *Hooks) streamTablesOn() bool {
	return h == nil || !h.DisableStreamTables
}

// MambaProjInt8 reports whether Mamba-2 projections quantize to int8 under q.
func (h *Hooks) MambaProjInt8(q QuantMode) bool {
	switch q {
	case QuantInt8, QuantInt8I8, QuantInt4, QuantInt4Mix, QuantQ4K:
		return h == nil || !h.MambaKeepF32
	}
	return false
}

// MLAProjInt8 reports whether a load at q holds MLA projections as per-row int8: q (or the q-LoRA pair) and o do. kv-A
// stays f32 (mlaProjF32), and so does kv-B, which the backends slice. Evidence: docs/measurements/mla-int8-2026-12-04.
func (h *Hooks) MLAProjInt8(q QuantMode) bool {
	switch q {
	case QuantInt8, QuantInt8I8, QuantInt4, QuantInt4Mix, QuantQ4K:
		return h == nil || !h.MLAKeepF32
	}
	return false
}

// mlaProjF32 names the projections an int8 MLA load keeps f32: kv-A in production. With it int8, or q f32 instead, a
// DeepSeek model misses the bar of docs/measurements/mla-int8-2026-12-04/results.md.
func (h *Hooks) mlaProjF32() map[string]bool {
	if h == nil || h.MLAProjF32 == nil {
		return map[string]bool{"kva": true}
	}
	return h.MLAProjF32
}

func (h *Hooks) fakeQuantScheme() string {
	if h == nil {
		return ""
	}
	return h.FakeQuantScheme
}

func (h *Hooks) fakeQuantExpertsOnly() bool {
	return h != nil && h.FakeQuantExpertsOnly
}

func (h *Hooks) fakeQuantPerRow() bool {
	return h != nil && h.FakeQuantPerRow
}

func (h *Hooks) fakeQuantF32Act() bool {
	return h != nil && h.FakeQuantF32Act
}

func (h *Hooks) row4RepackCalls() *atomic.Int64 {
	if h == nil {
		return nil
	}
	return h.Row4RepackCalls
}

func (h *Hooks) q4kWiden56() bool {
	return h != nil && h.Q4KWiden56
}

func (h *Hooks) fusedExpertsTransposed() bool {
	return h != nil && h.FusedExpertsTransp
}

func (h *Hooks) ggufRowFilter() func(name string, row []float32) {
	if h == nil {
		return nil
	}
	return h.GGUFRowFilter
}

func (h *Hooks) streamDirSwap() bool {
	return h != nil && h.StreamDirSwap
}

type streamHooksKey struct{}

// StreamTestHooks holds optional test seams attached to a streaming transcode context and copied onto StreamWriter.
type StreamTestHooks struct {
	LayerWindow    int
	ExpertsInOrder bool
	ExpertFanouts  *atomic.Int64
	EmbedWorkers   int
}

// WithStreamTestHooks attaches streaming test hooks to ctx.
func WithStreamTestHooks(ctx context.Context, h StreamTestHooks) context.Context {
	return context.WithValue(ctx, streamHooksKey{}, h)
}

// StreamTestHooksOf reads any streaming test hooks attached to ctx.
func StreamTestHooksOf(ctx context.Context) StreamTestHooks {
	if ctx == nil {
		return StreamTestHooks{}
	}
	h, _ := ctx.Value(streamHooksKey{}).(StreamTestHooks)
	return h
}

// StreamWriter wraps giwcodec.Writer with layer-streaming and streamed-table state.
type StreamWriter struct {
	giwcodec.Writer
	Tables      map[*linalg.WeightMat]*StreamedTable
	LayerBudget int64
	TestHooks   StreamTestHooks
	Hooks       Hooks
}

// NewStreamWriter constructs a StreamWriter targeting sink.
func NewStreamWriter(sink io.Writer, target giwcodec.Target, layerBudget int64, th StreamTestHooks, h Hooks) *StreamWriter {
	w := &StreamWriter{
		Writer:      giwcodec.Writer{Sink: sink, Target: target, F32Kind1: h.GIWF32Kind1, IslandsF32: h.GIWIslandsF32},
		LayerBudget: layerBudget,
		TestHooks:   th,
		Hooks:       h,
	}
	w.InitHeadTable()
	return w
}

// InitHeadTable binds Writer.HeadTableFn to w so embedded copies route streamed tables through w.
func (w *StreamWriter) InitHeadTable() {
	w.Writer.HeadTableFn = func(_ *giwcodec.Writer, dst *linalg.WeightMat) bool {
		if t := w.Tables[dst]; t != nil {
			w.StreamTable(t)
			return true
		}
		return false
	}
}

// ErrLoadAborted is parallelLayers' sentinel when abort closes mid-build, the swap tripwire's load-time consumer.
// decoder.Load does not know why abort closed (a swap watch it neither owns nor
// imports); the caller that armed the watch checks errors.Is(err, ErrLoadAborted) and wraps it with its own reason and
// pricing detail (see Options.LoadAbort).
var ErrLoadAborted = errors.New("decoder: load aborted")

// ParallelLayers runs fn over the n layer indices across a worker pool, so the per-tensor dequant and re-quant
// (independent per layer: distinct WeightMat slots, read-only source) fans out across cores. The first error stops
// further work and is returned. Transient memory scales with the worker count (each in-flight layer briefly holds its
// dequantized f32); GOMAXPROCS workers is the right trade on a machine that can hold the model.
//
// abort, if non-nil, is checked between layers (at grab, never inside a layer in flight): once closed, no new fn(i)
// starts, in-flight ones finish, and the call returns ErrLoadAborted, unless an fn(i) returned a real build error, which
// always wins over a concurrent abort. A nil abort blocks forever in a select, so it is a zero-cost no-op for callers
// that pass none.
func ParallelLayers(n int, abort <-chan struct{}, fn func(i int) error) error {
	if n <= 1 {
		if n == 1 {
			select {
			case <-abort:
				return ErrLoadAborted
			default:
			}
			return fn(0)
		}
		return nil
	}
	workers := min(runtime.GOMAXPROCS(0), n)
	var (
		next     int
		mu       sync.Mutex
		firstErr error
		aborted  bool
		wg       sync.WaitGroup
	)
	grab := func() (int, bool) {
		mu.Lock()
		defer mu.Unlock()
		if next >= n || firstErr != nil {
			return 0, false
		}
		select {
		case <-abort:
			aborted = true
			return 0, false
		default:
		}
		i := next
		next++
		return i, true
	}
	for range workers {
		wg.Go(func() {
			for {
				i, ok := grab()
				if !ok {
					return
				}
				if err := fn(i); err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
					return
				}
			}
		})
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr // a real build error always wins over a concurrent abort
	}
	if aborted {
		return ErrLoadAborted
	}
	return nil
}
