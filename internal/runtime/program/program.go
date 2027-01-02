// Package program is a model's forward written as data, shared by decoder (which builds it from an Architecture and walks it
// on the CPU) and the GPU backends (which read it at build time). A model's Program is built once and shared by every walker and
// backend, so nothing modifies one after decoder builds it, including its slices (Layers, a rotation's InvFreq).
package program

// Program is a model's forward written as data: an embedding stage, one list of operations per layer, and a head stage, built
// once at load by decoder from the resolved Architecture and the loaded weights. Decoder's CPU walkers run it, and the GPU
// backends read it at build time.
//
// Every implementation reads its parameters from the operation, never from the Architecture, so a parameter changed in the program
// changes the forward (gate L). Shapes (head counts, head and hidden widths) are not parameters: the weights fix them, and the
// implementations read them from the Architecture. The fp tags are the field names decoder's program fingerprint hashes.
type Program struct {
	Embed           EmbedParams            `fp:"embed"`
	Layers          [][]Op                 `fp:"layers"`
	Head            HeadParams             `fp:"head"`
	SenseNovaMHC    bool                   `fp:"senseNovaMHC,omitzero"`
	SenseNovaVisits []SenseNovaVisitParams `fp:"senseNovaVisits,omitzero"`
}

// OpKind is one kind of operation. The set is closed: a walker returns an error for a kind it does not implement.
type OpKind uint8

// Reg names a per-stream buffer an operation reads or writes.
type Reg uint8

// Op is one operation: its kind, its operands, and the parameters of its kind (the other kinds' fields are zero).
type Op struct {
	Kind   OpKind           `fp:"kind"`
	In     Reg              `fp:"in"`
	Out    Reg              `fp:"out"`
	Norm   NormParams       `fp:"norm"`
	Proj   ProjParams       `fp:"proj"` // opProjQKV and opProjO
	QKNorm QKNormParams     `fp:"qkNorm"`
	Rope   RopeParams       `fp:"rope"`
	Temp   AttnTempParams   `fp:"temp"`
	Attn   AttentionParams  `fp:"attn"`
	Gate   OutGateParams    `fp:"gate"`
	FFN    FFNParams        `fp:"ffn"`
	Res    ResidualParams   `fp:"res"`
	MLA    MLAOpParams      `fp:"mla"`
	KDA    KDAOpParams      `fp:"kda"`
	Mamba  Mamba2OpParams   `fp:"mamba"`
	Delta  DeltaNetOpParams `fp:"delta"`
	Gated  GatedAttnParams  `fp:"gated"`
	G4     Gemma4AttnParams `fp:"g4"`
	Norms  NormEpsParams    `fp:"norms"` // opGemma4MoE and opPLE
	Ink    Inkling2Params   `fp:"ink,omitzero"`
	NSA    NSAOpParams      `fp:"nsa,omitzero"`
}

// NormSlot selects which of a layer's norm weights an opNorm applies.
type NormSlot uint8

// NormForm is the normalisation an opNorm computes. normCopy is post-only placement's input: the raw residual, unnormed.
type NormForm uint8

// NormParams are a norm operation's parameters. The parameter structs' fields are exported so gate L can set each one by
// reflection.
type NormParams struct {
	Slot   NormSlot
	Form   NormForm
	Eps    float64
	AddOne bool // RMSNorm's (1+w)
	Bias   bool // LayerNorm's bias; RMSNorm has none
}

type ProjParams struct {
	Bias bool
	// SubNormEps, when not 0, is the epsilon of an RMSNorm on an opProjO's input (LayerWeights.PostAttnNorm).
	SubNormEps float64 `fp:"SubNormEps,omitzero"`
}

// QKNormForm is the QK-norm an opQKNorm computes.
type QKNormForm uint8

type QKNormParams struct {
	Form   QKNormForm
	Whole  bool // one statistic over all heads, not one per head (qkRMS)
	Eps    float64
	AddOne bool
}

// RopeKernel is the rotation an opRope computes.
type RopeKernel uint8

type RopeParams struct {
	Kernel           RopeKernel
	InvFreq          []float64 // its length is the rotated half-width
	Mscale           float64
	Interleave       bool
	MRopeSection     []int
	MRopeInterleaved bool
}

// AttnTempParams scales the query by 1 + Beta·log1p(floor((pos+PosOffset)/OrigMaxPos)).
type AttnTempParams struct {
	Beta, OrigMaxPos float64
	PosOffset        int
}

// AttnOrder is the CPU's reduction order for attention. Families compute attention in different orders today and the layer program moves no
// number, so each keeps its own; a GPU backend ignores it.
type AttnOrder uint8

type AttentionParams struct {
	Window  int // 0 attends every stored key; else the most recent Window positions
	Chunk   int // 0 none; else a query attends only within its own block of Chunk positions (Llama 4's RoPE layers)
	Scale   float64
	Softcap float64 // 0 = none
	Order   AttnOrder
	// Sinks is the layer's learned per-head sink logit (gpt-oss, LayerWeights.AttnSinks): it joins every softmax's max-shift and
	// denominator and carries no value. The walker sets it at the call from the layer's weights; nil for every other family.
	Sinks []float32
}

type OutGateParams struct{ Sigmoid bool } // sigmoid, else softplus

// MLAOpParams are an opMLA's: the rotation of the rope-carrying dims, the latent and q-LoRA norms' epsilon, the score scale, and
// whether the optional sigmoid output gate is per head. The ranks and head widths are shapes, read from the Architecture.
type MLAOpParams struct {
	InvFreq    []float64
	Mscale     float64
	Interleave bool
	Eps        float64
	Scale      float64
	HeadWise   bool
}

// KDAOpParams are an opKDA's: the gated output norm's epsilon and the decay gate's lower bound. The head and conv sizes, and
// whether the gates carry a LoRA, are shapes, read from the Architecture; the CPU implements the safe (bounded) decay gate only,
// and the adapter refuses a checkpoint without it.
type KDAOpParams struct {
	Eps        float64
	LowerBound float64
}

type FFNForm uint8

type FFNParams struct {
	Form         FFNForm
	Act          ActKind
	MoE          MoEConfig // ffnMoE and ffnGptOss
	Alpha, Limit float64   // ffnGptOss: the gate's sigmoid gain and the clamp bound
	// SubNormEps, when not 0, is the epsilon of an RMSNorm on the gated product before DownProj (LayerWeights.PostMLPNorm);
	// ffnGated only.
	SubNormEps float64 `fp:"SubNormEps,omitzero"`
}

// ResidualParams are a residual operation's parameters: Two adds regA and regB, the parallel block's single residual; Scale, when not 0, multiplies what is added
// (Granite's residual_multiplier).
type ResidualParams struct {
	Two   bool
	Scale float64
}

// DeltaNetOpParams are an opDeltaNet's: the norm epsilon, the output gated norm's own epsilon (0 = Eps), and whether the
// write gate's range is widened to [0, 2). The head counts and widths, and the checkpoint's tensor layout, are shapes.
type DeltaNetOpParams struct {
	Eps, ONormEps float64
	NegEigval     bool
}

// GatedAttnParams are an opGatedAttn's: its QK-norm, rotation and attention, each as the generic operation's parameters.
type GatedAttnParams struct {
	QKNorm QKNormParams
	Rope   RopeParams
	Attn   AttentionParams
}

// Gemma4AttnParams are an opGemma4Attn's: the q/k norms' and the scale-less v-norm's epsilon and the q/k norms' (1+w), the
// layer's rope table and scale (the local full-rotary table, or the global proportional one), the window (0 on a global layer),
// the score scale, and the layer whose K/V it attends with whether it stores its own (a KV-shared tail layer reads an earlier
// layer's). The head width and KV-head count are per-layer shapes, read from the Architecture.
type Gemma4AttnParams struct {
	Eps     float64
	AddOne  bool
	InvFreq []float64
	Mscale  float64
	Window  int
	Scale   float64
	KVSrc   int
	OwnsKV  bool
}

// Inkling2Params are an opInkling2's: the visit's physical layer (whose weights it reads) and pass through the loop core,
// whether it starts an attention-residual block, and the numerics of the visit. The head counts, widths and the expert
// geometry are shapes, read from the Architecture; the MoE routing is FFN.MoE on the same operation.
type Inkling2Params struct {
	Phys, Pass       int
	Boundary, SWA    bool
	Eps              float64
	QKClip, RelClip  float64
	LogFloor         int
	LogAlpha         float64
	ConvK            int
	Window, Extent   int // the attention window (0 on a full layer) and the relative-bias extent
	SituBeta, SituUp float64
}

// NormEpsParams are the norm epsilon and (1+w) of an operation with norms inside it (opGemma4MoE, opPLE).
type NormEpsParams struct {
	Eps    float64
	AddOne bool
}

// Mamba2OpParams are an opMamba2's: the gated norm's epsilon and its group count (1 normalises the whole inner width). The
// heads, state and conv sizes are shapes, read from the Architecture.
type Mamba2OpParams struct {
	Eps        float64
	NormGroups int
}

type EmbedParams struct {
	PreScaleNormEps float64 `fp:"preScaleNormEps,omitzero"` // 0 = none; >0 RMS-normalises a token's embedding before scaling (Inkling 2)
	Scale           float64 // 0 or 1 = none
	NormEps         float64 `fp:"normEps,omitzero"` // 0 = none; >0 RMS-normalises a token's embedding after scaling (olmicro, Muse Glimmer)
	LearnedPos      bool
	PLE             bool // Gemma 4: per-layer embedding inputs from the token id (gemma4PLEInputs), read by the layers' opPLE
	PLEPadID        int  `fp:"plePadID,omitzero"` // Gemma 4 PLE pad token id for a pre-embedded row with no token id
}

// NSAOpParams are Native Sparse Attention / MoBA's block-compression, top-K block-selection and optional sliding-window
// parameters on an opAttention (BlockSize == 0 on every non-NSA attention).
type NSAOpParams struct {
	BlockSize   int
	BlockCounts int
	WindowSize  int
}

// SenseNovaVisitParams are one SenseNova-Loop visit's Manifold-Constrained Hyper-Connection (mHC) parameters; Streams == 0 on
// a visit outside the mHC physical layer range.
type SenseNovaVisitParams struct {
	Streams       int
	Iterations    int
	PreScale      float64
	FixedIdentity bool
	Start, End    bool
}

type HeadParams struct {
	Norm       NormParams
	Tied       bool    // the embedding doubles as the head
	Softcap    float64 // 0 = none
	LogitScale float64 // logits are divided by it; 0 or 1 = none
}

// MoEConfig describes a sparse mixture-of-experts FFN.
// A router scores all experts, the top-k run as gated MLPs, and their outputs
// combine weighted by the (renormalized) router probabilities. Mixtral:
// NumExperts=8, TopK=2, NormTopKProb=true.
type MoEConfig struct {
	NumExperts   int  // experts per layer (E)
	TopK         int  // experts evaluated per token (k)
	NormTopKProb bool // renormalize the top-k router weights to sum to 1 (Mixtral)
	// IntermediateDim is the per-expert FFN width. Mixtral's experts use the model's intermediate_size; Mellum gives them a
	// narrower moe_intermediate_size, so the expert width is tracked here, not read from arch.IntermediateDim.
	IntermediateDim int

	// SharedIntermediateDim is the FFN width of the always-on shared expert
	// (Qwen-MoE / Qwen2-MoE: shared_expert_intermediate_size). 0 means no shared
	// expert (Mixtral/Mellum). When set, every token additionally runs a gated
	// SwiGLU shared expert scaled by sigmoid(shared_gate·h), added to the routed
	// sum — unless SharedUngated (GLM/DeepSeek add it with no gate).
	SharedIntermediateDim int

	// DeepSeek-style routing (GLM-4.5/4.6). Defaults (false / 0) reproduce the
	// Mixtral/Qwen2-MoE softmax-topk path exactly.
	RouterSigmoid bool    // score experts with per-expert sigmoid(logit) instead of softmax; top-k weights are the chosen sigmoid scores (then NormTopKProb). e_score_correction_bias (LayerWeights.RouterBias) shifts the top-k SELECTION only.
	RoutedScale   float64 // routed_scaling_factor applied to the top-k weights (0 or 1 = no-op).
	SharedUngated bool    // GLM/DeepSeek add the shared expert with NO sigmoid gate (out += shared(h)); else the Qwen2-MoE sigmoid(SharedGate·h) gate.

	// Group-limited routing. Experts are partitioned into NGroup contiguous groups; each group is scored, the top TopkGroup
	// groups are kept, and the per-token top-k is taken only among experts in those groups. NGroup ≤ 1 (GLM, V2-Lite) ⇒ no
	// grouping, the plain global top-k. A group's score is the sum of its two best selection scores (DeepSeek-V3 noaux_tc),
	// or with GroupMaxScore its single best (DeepSeek-V2 group_limited_greedy).
	NGroup        int
	TopkGroup     int
	GroupMaxScore bool `fp:"group_max_score,omitzero"`

	// Gemma 4 26B-A4B router extras (Gemma4TextRouter; false for every other MoE family). Selection is still softmax over all
	// experts, top-k, renorm (NormTopKProb is unconditionally true), so routeExperts applies; these two flags add the parts it
	// lacks.
	RouterPreNorm  bool // before the router projection, the hidden state passes a WEIGHTLESS RMSNorm, a learned [hidden] scale (LayerWeights.RouterScale), and a hidden^-0.5 constant — not a bare Linear on the raw hidden state.
	PerExpertScale bool // the renormalized top-k weights are multiplied by a learned per-expert scale (LayerWeights.PerExpertScale), indexed by the chosen experts.
}

// ActKind selects the MLP activation. GeluTanh = Gemma's GeGLU; SiLU = the
// SwiGLU used by Llama/Mistral/Qwen. Gelu/ReLU2/non-gated MLPs are later G's.
type ActKind int
