package interp

import (
	"errors"
	"slices"
)

// Sentinel errors returned when an architecture or cache state cannot support a trace or replay mode.
var (
	ErrSublayersUnsupported      = errors.New("interp: sublayer decomposition is not supported for this architecture")
	ErrCounterfactualUnsupported = errors.New("interp: counterfactual replay cannot clone this cache state")
)

// ExpertDense and ExpertShared identify non-routed MLP sources in LayerNeurons.Expert
// and NeuronClamp.Expert. Non-negative values identify a 0-based routed MoE expert index.
const (
	ExpertDense  = -1
	ExpertShared = -2
)

// TraceSpec configures read-only intermediate capture for a forward pass.
// A zero TraceSpec captures nothing.
type TraceSpec struct {
	// TopNeurons, when > 0, records up to TopNeurons post-activation intermediate
	// entries of highest magnitude before DownProj on each tapped layer.
	TopNeurons int
	// TopAttn, when > 0, records up to TopAttn highest post-softmax attention
	// weights and Shannon entropy (in nats) per query head on each tapped layer.
	TopAttn int
	// Router, when true, records each tapped MoE layer's selected experts,
	// normalized routing weights, and top-k selection boundary margin.
	Router bool
	// Sublayers, when true, records per-layer sublayer contributions (pre-OProj
	// attention context, attention, MLP, PLE, post-layer residual, and layer scalar)
	// across all layers so additive attribution closes across the full stack.
	Sublayers bool
	// Layers restricts TopNeurons, TopAttn, and Router to the listed 0-based layer
	// indices. When empty, every layer in [0, NumLayers) is tapped.
	Layers []int
}

// Active reports whether s requests any capture.
func (s TraceSpec) Active() bool {
	return s.TopNeurons > 0 || s.TopAttn > 0 || s.Router || s.Sublayers
}

// WantsLayer reports whether layer l is selected by s.Layers (empty selects all).
func (s TraceSpec) WantsLayer(l int) bool {
	return len(s.Layers) == 0 || slices.Contains(s.Layers, l)
}

// NeuronClamp overrides one post-activation MLP intermediate coordinate before DownProj.
type NeuronClamp struct {
	Layer  int     `json:"layer"`
	Expert int     `json:"expert"`
	Index  int     `json:"index"`
	Value  float32 `json:"value"`
}

// AblationSpec describes surgical causal interventions applied during a single-step
// forward or counterfactual replay. A zero AblationSpec changes nothing.
type AblationSpec struct {
	// MaskKeySpans masks absolute key positions [lo, hi) out of softmax attention
	// across full-attention layers. If every attended key of a head falls inside
	// MaskKeySpans (with no attention sink), that head's context is zeroed cleanly.
	MaskKeySpans [][2]int `json:"mask_key_spans,omitempty"`
	// ZeroHeads zeroes the pre-OProj context slice of each listed (layer, queryHead) pair.
	ZeroHeads [][2]int `json:"zero_heads,omitempty"`
	// ClampNeurons sets specific post-activation MLP coordinates to fixed values before DownProj.
	ClampNeurons []NeuronClamp `json:"clamp_neurons,omitempty"`
	// SuppressExperts masks listed (layer, expert) router logits/scores to -Inf before top-k selection.
	SuppressExperts [][2]int `json:"suppress_experts,omitempty"`
}

// Active reports whether a requests any intervention.
func (a AblationSpec) Active() bool {
	return len(a.MaskKeySpans) > 0 || len(a.ZeroHeads) > 0 || len(a.ClampNeurons) > 0 || len(a.SuppressExperts) > 0
}

// KeyMasked reports whether absolute position pos falls inside any [lo, hi) interval of MaskKeySpans.
func (a AblationSpec) KeyMasked(pos int) bool {
	for _, sp := range a.MaskKeySpans {
		if pos >= sp[0] && pos < sp[1] {
			return true
		}
	}
	return false
}

// NeuronSpike is one post-activation intermediate element of an MLP sublayer.
type NeuronSpike struct {
	Index int     `json:"index"`
	Value float32 `json:"value"`
}

// LayerNeurons holds the top-magnitude post-activation spikes for one MLP source
// at Layer. Expert is ExpertDense (-1) for a dense FFN (including Gemma 4's parallel
// dense branch), ExpertShared (-2) for an MoE shared expert, or >= 0 for a routed expert.
type LayerNeurons struct {
	Layer  int           `json:"layer"`
	Expert int           `json:"expert"`
	Spikes []NeuronSpike `json:"spikes"`
}

// AttnWeight is one attended absolute sequence position and its post-softmax weight.
type AttnWeight struct {
	Pos    int     `json:"pos"`
	Weight float32 `json:"weight"`
}

// HeadAttn summarizes one query head's post-softmax distribution over attended keys.
// Entropy is Shannon entropy (-sum p * ln p) in nats over the active key range.
type HeadAttn struct {
	Head    int          `json:"head"`
	Entropy float32      `json:"entropy"`
	Top     []AttnWeight `json:"top,omitempty"`
}

// RouterDecision records one MoE layer's top-k expert choice.
// Margin is the smallest selected expert's selection score minus the largest
// rejected expert's score (0 when all experts are selected or none are rejected).
type RouterDecision struct {
	Layer   int       `json:"layer"`
	Experts []int     `json:"experts"`
	Weights []float32 `json:"weights"`
	Margin  float32   `json:"margin"`
}

// LayerSublayers holds one layer's decomposed residual contributions for a single position.
// Slices are nil when the layer has no corresponding operation. When Scalar != 0,
// Out equals (In + Attn + MLP + PLE) * Scalar; otherwise Out equals In + Attn + MLP + PLE.
type LayerSublayers struct {
	Layer  int       `json:"layer"`
	Scalar float32   `json:"scalar,omitempty"`
	Ctx    []float32 `json:"ctx,omitempty"`
	Attn   []float32 `json:"attn,omitempty"`
	MLP    []float32 `json:"mlp,omitempty"`
	PLE    []float32 `json:"ple,omitempty"`
	Out    []float32 `json:"out,omitempty"`
}

// StepTrace holds the intermediates captured during one token's forward pass at Pos.
// AttnLayersCovered reports how many of TotalLayers are softmax-attention layers (as
// opposed to recurrent linear-attention / SSM layers such as Gated DeltaNet).
type StepTrace struct {
	Pos               int              `json:"pos"`
	AttnLayersCovered int              `json:"attn_layers_covered"`
	TotalLayers       int              `json:"total_layers"`
	Neurons           []LayerNeurons   `json:"neurons,omitempty"`
	Attention         [][]HeadAttn     `json:"attention,omitempty"`
	Router            []RouterDecision `json:"router,omitempty"`
	Sublayers         []LayerSublayers `json:"sublayers,omitempty"`
}

// LayerLensPoint records candidate token logits projected from the normalized residual
// after Layer (the Logit Lens trajectory).
type LayerLensPoint struct {
	Layer  int             `json:"layer"`
	Logits map[int]float32 `json:"logits"`
	Margin float32         `json:"margin,omitempty"`
}

// ComponentScore is one residual writer's first-order linear contribution (Delta) to the
// pre-softcap logit contrast logit[Winner] - logit[RunnerUp]. Kind is "embed", "attn",
// "mlp", "ple", "bias", or "head".
type ComponentScore struct {
	Layer   int          `json:"layer"`
	Kind    string       `json:"kind"`
	Head    int          `json:"head,omitempty"`
	Delta   float32      `json:"delta"`
	TopAttn []AttnWeight `json:"top_attn,omitempty"`
}

// AttributeOptions configures AttributeStep.
type AttributeOptions struct {
	TopAttn        int
	TopNeurons     int
	DecomposeHeads bool
	IncludeLens    bool
}

// AttributionResult holds first-order Direct Logit Attribution and optional Logit Lens
// scores comparing Winner against RunnerUp at sequence position Pos.
type AttributionResult struct {
	Pos               int              `json:"pos"`
	Winner            int              `json:"winner"`
	RunnerUp          int              `json:"runner_up"`
	PreSoftcapMargin  float32          `json:"pre_softcap_margin"`
	PostSoftcapMargin float32          `json:"post_softcap_margin"`
	ComponentSum      float32          `json:"component_sum"`
	AttnLayersCovered int              `json:"attn_layers_covered"`
	TotalLayers       int              `json:"total_layers"`
	Components        []ComponentScore `json:"components"`
	Heads             []ComponentScore `json:"heads,omitempty"`
	Lens              []LayerLensPoint `json:"lens,omitempty"`
}
