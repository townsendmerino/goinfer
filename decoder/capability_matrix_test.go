package decoder

// Generated capability matrix.
//
// This in-package test resolves every registry model_type against a minimal
// representative Config, reads the FAMILY-CONSTANT traits off the resulting
// Architecture, and renders two artifacts:
//
//   - docs/capability-matrix.md   — a human table grouped by coverage axis
//   - docs/capability-matrix.json — the machine-readable view
//
// The registry is the single source of truth: the columns are DERIVED from the
// resolved descriptor (drift-proof) plus a tiny presentation-only annotation map
// (familyDoc) for facts with no Architecture equivalent — display name, one-line
// description, loaders, and modality (the last two are loader-code facts, NOT
// descriptor fields, so they are hand-annotated and clearly marked as such).
//
// Run `go test ./decoder -run CapabilityMatrix -update` to regenerate; the plain
// run is a freshness gate that fails if the committed files are stale.

import (
	"bytes"
	"cmp"
	"encoding/json"
	"flag"
	"fmt"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	dconfig "github.com/townsendmerino/goinfer/decoder/config"
	"os"
	"slices"
	"strings"
	"testing"
)

// updateMatrix, when set, makes the test WRITE the generated artifacts instead
// of comparing against them. No -update flag pre-exists in this package.
var updateMatrix = flag.Bool("update", false, "rewrite the generated capability-matrix artifacts instead of asserting they are fresh")

// representativeConfig returns a minimal, canned *Config for a registered
// model_type such that resolveArchitecture succeeds. Field values are harvested
// from the per-family _test.go fixtures (kept tiny). Aliases that share an
// adapter return a tailored config where the descriptor diverges (e.g.
// deepseek_v2 vs deepseek_v3 routing flavor). Returns nil for an unknown key.
func representativeConfig(modelType string) *Config {
	switch modelType {
	case "gemma":
		return &Config{
			ModelType: "gemma", VocabSize: 100, HiddenDim: 8, NumLayers: 2, NumHeads: 2, NumKVHeads: 1, HeadDim: 4,
			IntermediateDim: 16, RMSNormEps: 1e-6, RoPEGlobalBase: 10000, HiddenActivation: "gelu_pytorch_tanh",
		}
	case "gemma2":
		// Explicit LayerTypes (one sliding, one full) so the per-layer probe sees the interleave; both softcaps set.
		return &Config{
			ModelType: "gemma2", VocabSize: 100, HiddenDim: 8, NumLayers: 2, NumHeads: 2, NumKVHeads: 1, HeadDim: 4,
			IntermediateDim: 16, RMSNormEps: 1e-6, RoPEGlobalBase: 10000, HiddenActivation: "gelu_pytorch_tanh",
			SlidingWindow: 4096, QueryPreAttnScalar: 4, AttnLogitSoftcap: 50, FinalLogitSoftcap: 30,
			LayerTypes: []string{"sliding_attention", "full_attention"},
		}
	case "gemma3", "gemma3_text":
		// Explicit LayerTypes (one sliding + one global) so slidingWindowColumn's
		// per-layer probe sees the interleave; SlidingWindowPattern alone yields 0
		// globals within NumLayers=2 and would misread as all-layer.
		return &Config{
			ModelType: "gemma3_text", VocabSize: 100, HiddenDim: 8, NumLayers: 2,
			NumHeads: 2, NumKVHeads: 1, HeadDim: 4, IntermediateDim: 16, RMSNormEps: 1e-6,
			RoPELocalBase: 10000, RoPEGlobalBase: 1000000, SlidingWindow: 512,
			SlidingWindowPattern: 6, QueryPreAttnScalar: 4, HiddenActivation: "gelu_pytorch_tanh",
			LayerTypes: []string{"sliding_attention", "full_attention"},
		}
	case "gemma4":
		// Explicit LayerTypes (see gemma3 note) so the interleave probe sees a global.
		return &Config{
			ModelType: "gemma4", HiddenDim: 64, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, IntermediateDim: 128, VocabSize: 256, RMSNormEps: 1e-6,
			RoPELocalBase: 10000, RoPEGlobalBase: 1000000, SlidingWindow: 1024,
			SlidingWindowPattern: 6, QueryPreAttnScalar: 16, GlobalHeadDim: 32,
			NumGlobalKVHeads: 1, AttentionKEqV: true, PartialRotaryFactor: 0.25,
			FinalLogitSoftcap: 30, // real Gemma-4 softcaps (gemma4_load_test); derives FeatFinalLogitSoftcap
			LayerTypes:        []string{"sliding_attention", "full_attention"},
		}
	case "gemma4_text":
		// The 26B-A4B MoE variant (enable_moe_block): the parallel dense+MoE FFN on
		// every layer, proportional global RoPE via the nested rope_parameters
		// (partial_rotary_factor 0.25 lives there, NOT top-level). Matches the tiny
		// checkpoint (testdata/gemma4-moe-tiny): v_proj on every layer (no K=V),
		// global_head_dim 512, PLE-free.
		return &Config{
			ModelType: "gemma4_text", HiddenDim: 64, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, IntermediateDim: 48, VocabSize: 256, RMSNormEps: 1e-6,
			RoPELocalBase: 10000, RoPEGlobalBase: 1000000, SlidingWindow: 4,
			GlobalHeadDim: 512, FinalLogitSoftcap: 30,
			EnableMoeBlock: true, NumExperts: 8, TopKExperts: 2, MoeIntermediateSize: 16,
			RopeParameters:   json.RawMessage(`{"full_attention":{"rope_type":"proportional","partial_rotary_factor":0.25,"rope_theta":1000000.0},"sliding_attention":{"rope_type":"default","rope_theta":10000.0}}`),
			HiddenActivation: "gelu_pytorch_tanh",
			LayerTypes:       []string{"sliding_attention", "full_attention"},
		}
	case "gemma4_unified_text":
		// The real unified checkpoints' text_config model_type (E2B/E4B/12B dense +
		// 26B-A4B MoE). Same as gemma4_text but with the K=V global layers the real
		// models use: attention_k_eq_v + num_global_key_value_heads=1 (global layers
		// drop v_proj; V = v_norm(k)). Canned as the MoE variant (widest feature set).
		return &Config{
			ModelType: "gemma4_unified_text", HiddenDim: 64, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, IntermediateDim: 48, VocabSize: 256, RMSNormEps: 1e-6,
			RoPELocalBase: 10000, RoPEGlobalBase: 1000000, SlidingWindow: 4,
			GlobalHeadDim: 512, NumGlobalKVHeads: 1, AttentionKEqV: true, FinalLogitSoftcap: 30,
			EnableMoeBlock: true, NumExperts: 8, TopKExperts: 2, MoeIntermediateSize: 16,
			RopeParameters:   json.RawMessage(`{"full_attention":{"rope_type":"proportional","partial_rotary_factor":0.25,"rope_theta":1000000.0},"sliding_attention":{"rope_type":"default","rope_theta":10000.0}}`),
			HiddenActivation: "gelu_pytorch_tanh",
			LayerTypes:       []string{"sliding_attention", "full_attention"},
		}
	case "qwen3":
		return &Config{
			ModelType: "qwen3", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5,
			RoPEGlobalBase: 1000000, HiddenAct: "silu",
		}
	case "qwen2":
		return &Config{
			ModelType: "qwen2", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 500000,
			HiddenAct: "silu",
		}
	case "qwen2_5_vl":
		// The qwen2_5_vl adapter degenerates to qwen2 for the text path. It carries an m-RoPE section (head_dim/2 = 2
		// split [1, 1, 0]): a Qwen-VL without one is refused (a .giw would drop it silently).
		return &Config{
			ModelType: "qwen2_5_vl", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 1000000,
			HiddenAct: "silu", MRopeSection: []int{1, 1, 0},
		}
	case "qwen3_vl":
		// The qwen3_vl adapter degenerates to qwen3 for the text path (P8 Phase 0, no vision), with an m-RoPE section as
		// qwen2_5_vl above. HeadDim set explicitly, mirroring qwen3's own case (qwen3Architecture requires it — unlike
		// qwen2, which derives it).
		return &Config{
			ModelType: "qwen3_vl", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 1000000,
			HiddenAct: "silu", MRopeSection: []int{1, 1, 0},
		}
	case "qwen3_asr":
		// Qwen3-ASR's text decoder is plain Qwen3 (the checkpoint's interleaved m-RoPE section is dropped: audio positions are sequential); the audio encoder is aikit's.
		return &Config{
			ModelType: "qwen3_asr", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-6, RoPEGlobalBase: 1000000,
			HiddenAct: "silu",
		}
	case "voxtral":
		// Voxtral's text decoder is plain Llama (nested text_config, tensors under language_model.*); the audio tower and projector are aikit's. head_dim differs from hidden/heads on purpose.
		return &Config{
			ModelType: "voxtral", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 8, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 100000000,
			HiddenAct: "silu",
		}
	case "qwen2_moe":
		return &Config{
			ModelType: "qwen2_moe", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 1000000,
			HiddenAct: "silu", NumExperts: 8, NumExpertsPerTok: 2, MoeIntermediateSize: 16,
			SharedExpertIntermediateSize: 16,
		}
	case "qwen3_moe":
		// No SharedExpertIntermediateSize on purpose: qwen3_moe has no shared
		// expert (confirmed against the real Qwen3-30B-A3B config.json), unlike
		// its qwen2_moe sibling above — the matrix should show that difference.
		return &Config{
			ModelType: "qwen3_moe", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 1000000,
			HiddenAct: "silu", NumExperts: 8, NumExpertsPerTok: 2, MoeIntermediateSize: 16,
		}
	case "qwen3_vl_moe":
		// Qwen3-VL MoE: qwen3_moe's experts and router with qwen3_vl's m-RoPE section.
		return &Config{
			ModelType: "qwen3_vl_moe", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-6, RoPEGlobalBase: 5000000,
			HiddenAct: "silu", NumExperts: 8, NumExpertsPerTok: 2, MoeIntermediateSize: 16, MRopeSection: []int{1, 1, 0},
		}
	case "llama":
		return &Config{
			ModelType: "llama", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 500000,
			HiddenAct: "silu",
		}
	case "olmo2":
		return &Config{
			ModelType: "olmo2", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 10000,
			HiddenAct: "silu",
		}
	case "exaone4":
		return &Config{
			ModelType: "exaone4", VocabSize: 128, HiddenDim: 16, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 10000,
			HiddenAct: "silu", SlidingWindow: 8, SlidingWindowPattern: 4,
			LayerTypes: []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
		}
	case "glm4":
		return &Config{
			ModelType: "glm4", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1.5e-5, RoPEGlobalBase: 500000,
			HiddenAct: "silu", AttentionBias: true, PartialRotaryFactor: 0.5,
		}
	case "starcoder2":
		return &Config{
			ModelType: "starcoder2", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, LayerNormEpsilon: 1e-5, RoPEGlobalBase: 100000,
			HiddenAct: "gelu_pytorch_tanh", AttentionBias: true, SlidingWindow: 8,
		}
	case "granitemoe":
		return &Config{
			ModelType: "granitemoe", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-6, RoPEGlobalBase: 10000,
			NumLocalExperts: 4, NumExpertsPerTok: 2, EmbeddingMultiplier: 2.0,
			ResidualMultiplier: 0.22, AttentionMultiplier: 0.25, LogitsScaling: 2.0,
		}
	case "gpt_bigcode":
		return &Config{
			ModelType: "gpt_bigcode", VocabSize: 128, NEmbd: 16, NLayer: 2, NHead: 4,
			NumKVHeads: 1, NPositions: 32, NInner: 32, LayerNormEpsilon: 1e-5,
			ActivationFunction: "gelu_pytorch_tanh",
		}
	case "qwen":
		return &Config{
			ModelType: "qwen", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			IntermediateDim: 64, LayerNormEpsilon: 1e-6, RoPEGlobalBase: 10000, MaxPositions: 64,
		}
	case "bitnet":
		return &Config{
			ModelType: "bitnet", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 500000,
			HiddenAct: "relu2",
		}
	case "arcee":
		return &Config{
			ModelType: "arcee", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 10000,
			HiddenAct: "relu2",
		}
	case "seed_oss":
		return &Config{
			ModelType: "seed_oss", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-6, RoPEGlobalBase: 10000,
			HiddenAct: "silu", AttentionBias: true,
		}
	case "ernie4_5":
		return &Config{
			ModelType: "ernie4_5", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 500000,
			HiddenAct: "silu",
		}
	case "helium":
		return &Config{
			ModelType: "helium", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-8, RoPEGlobalBase: 100000,
			HiddenAct: "silu",
		}
	case "stablelm":
		return &Config{
			ModelType: "stablelm", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, LayerNormEpsilon: 1e-5, RoPEGlobalBase: 10000,
			HiddenAct: "silu", PartialRotaryFactor: 0.5, AttentionBias: true,
		}
	case "olmo":
		return &Config{
			ModelType: "olmo", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 4, HeadDim: 4, IntermediateDim: 32, RoPEGlobalBase: 10000, HiddenAct: "silu",
		}
	case "hunyuan_v1_dense":
		return &Config{
			ModelType: "hunyuan_v1_dense", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 10000,
			HiddenAct: "silu",
		}
	case "hunyuan_v1_moe":
		return &Config{
			ModelType: "hunyuan_v1_moe", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, NumExperts: 4, NumExpertsPerTok: 2,
			NSharedExperts: 1, RMSNormEps: 1e-5, RoPEGlobalBase: 10000, HiddenAct: "silu",
		}
	case "olmoe":
		return &Config{
			ModelType: "olmoe", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 4, HeadDim: 4, IntermediateDim: 32, NumExperts: 4, NumExpertsPerTok: 2,
			RMSNormEps: 1e-5, RoPEGlobalBase: 10000, HiddenAct: "silu",
		}
	case "dots1":
		return &Config{
			ModelType: "dots1", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, MoeIntermediateSize: 16,
			NRoutedExperts: 4, NumExpertsPerTok: 2, NSharedExperts: 1, FirstKDenseReplace: 1,
			NGroup: 2, TopkGroup: 1, RoutedScalingFactor: 1.5, RMSNormEps: 1e-6, RoPEGlobalBase: 10000,
			HiddenAct: "silu",
		}
	case "glm":
		return &Config{
			ModelType: "glm", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, PartialRotaryFactor: 0.5,
			AttentionBias: true, RMSNormEps: 1e-5, RoPEGlobalBase: 10000, HiddenAct: "silu",
		}
	case "olmo3":
		// Olmo 3: NormPostOnly + QKNormWhole + sliding/full 3:1 + YaRN-on-full-only. Explicit
		// LayerTypes (one full among four) so the interleave AND the YaRN-only-on-full split are
		// both actually exercised, matching the real release's own pattern.
		return &Config{
			ModelType: "olmo3", VocabSize: 128, HiddenDim: 16, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 500000,
			HiddenAct: "silu", SlidingWindow: 8,
			LayerTypes: []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
			RopeScaling: json.RawMessage(`{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":8,` +
				`"beta_fast":32.0,"beta_slow":1.0,"attention_factor":1.1}`),
		}
	case "olmo_hybrid":
		// Olmo Hybrid: qwen3_5's Gated DeltaNet (3-of-4 layers) + olmo3's own full-attention shape (1-of-4), with MIXED
		// NormPlacement per layer kind and NO RoPE at all (rope_theta: null, the real release's own value), so this config
		// exercises NoPositionEncoding for real, not the trivial "never checked" case. MHA (NumKVHeads == NumHeads),
		// matching the one released size fetched.
		return &Config{
			ModelType: "olmo_hybrid", VocabSize: 128, HiddenDim: 64, NumLayers: 4, NumHeads: 8,
			NumKVHeads: 8, IntermediateDim: 128, RMSNormEps: 1e-6, HiddenAct: "silu",
			LayerTypes:          []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
			LinearConvKernelDim: 4, LinearKeyHeadDim: 8, LinearValueHeadDim: 16,
			LinearNumKeyHeads: 4, LinearNumValueHeads: 4, LinearAllowNegEigval: true,
			RopeParameters: json.RawMessage(`{"rope_theta":null}`),
		}
	case "muse_glimmer", "muse_glimmer_text":
		return &Config{
			ModelType: modelType, VocabSize: 128, HiddenDim: 32, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 16, IntermediateDim: 64, RMSNormEps: 1e-5, NormEps: 1e-8,
			RoPEGlobalBase: 500000, RoPELocalBase: 500000, SlidingWindow: 4,
			LayerTypes:          []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
			NoRopeLayers:        []int{1, 1, 1, 0},
			AttentionMultiplier: 3.87,
			LogitScale:          0.19611613513818404,
			FinalLogitSoftcap:   20,
			HiddenActivation:    "silu",
		}
	case "nanbeige":
		return &Config{
			ModelType: "nanbeige", VocabSize: 128, HiddenDim: 32, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 16, IntermediateDim: 64, RMSNormEps: 1e-5,
			RoPEGlobalBase: 120000000, LoopConfig: dconfig.LoopConfig{NumLoops: 2}, HiddenAct: "silu",
		}
	case "sensenova_loop":
		return &Config{
			ModelType: "sensenova_loop", VocabSize: 128, HiddenDim: 32, NumLayers: 6, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 32, IntermediateDim: 64, RMSNormEps: 1e-6, HiddenAct: "silu",
			LayerTypes:          []string{"linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"},
			LinearConvKernelDim: 4, LinearKeyHeadDim: 16, LinearValueHeadDim: 16, LinearNumKeyHeads: 2, LinearNumValueHeads: 4,
			RopeParameters: json.RawMessage(`{"rope_theta":10000000,"partial_rotary_factor":0.25,"rope_type":"default","mrope_interleaved":true,"mrope_section":[2,1,1]}`),
			SenseNovaLoop: &dconfig.SenseNovaLoopConfig{
				LoopStart: 1, LoopEnd: 5, LoopPasses: 2,
				MHCEnabled: true, MHCStart: 1, MHCEnd: 5, MHCStreams: 2, MHCIterations: 20, MHCPreScale: 1.0,
			},
		}
	case "olmicro":
		return &Config{
			ModelType: "olmicro", VocabSize: 128, HiddenDim: 64, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 4, HeadDim: 16, IntermediateDim: 128, RMSNormEps: 1e-6, EmbeddingNormEps: 1e-6,
			EmbedScale: 8, HiddenAct: "silu", UseAttentionGate: true, UseHeadQKNorm: true,
			LayerTypes:          []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
			LinearConvKernelDim: 4, LinearKeyHeadDim: 8, LinearValueHeadDim: 16,
			LinearNumKeyHeads: 4, LinearNumValueHeads: 4, LinearAllowNegEigval: true,
		}
	case "smollm3":
		// SmolLM3-3B: llama dense + per-layer NoPE (no_rope_layers). NumLayers=4 with the
		// interval default (4) gives no_rope_layers=[1,1,1,0] -- exactly the real release's own
		// pattern (every 4th layer), so this exercises the derivation for real rather than a
		// config that never triggers it.
		return &Config{
			ModelType: "smollm3", VocabSize: 128, HiddenDim: 16, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 5000000,
			HiddenAct: "silu",
		}
	case "internlm2":
		// groups = NumHeads/NumKVHeads = 2 (>1) on purpose: at groups == 1 the grouped wqkv
		// layout and a plain concat coincide, and the matrix would stop describing the thing
		// that makes this family its own adapter rather than an alias.
		return &Config{
			ModelType: "internlm2", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 1000000,
			HiddenAct:   "silu",
			RopeScaling: json.RawMessage(`{"type":"dynamic","factor":2.0}`),
		}
	case "internlm3":
		// llama-shaped, plus the one thing that makes it its own model_type here: a
		// rope_scaling of type "dynamic". Included in the representative config precisely so
		// the matrix exercises the accept-as-in-window-identity path rather than only the
		// tensor shape.
		return &Config{
			ModelType: "internlm3", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 50000000,
			HiddenAct:   "silu",
			RopeScaling: json.RawMessage(`{"rope_type":"dynamic","factor":6.0}`),
		}
	case "mistral":
		return &Config{
			ModelType: "mistral", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 1000000,
			HiddenAct: "silu", SlidingWindow: 4096,
		}
	case "mistral3", "ministral3":
		// Ministral 3: no sliding window on the real releases (SlidingWindow left 0). mscale ==
		// mscale_all_dim == 1.0 here on purpose, matching EVERY released size (3b/8b/14b) exactly
		// — the YaRN override's ratio is then exactly 1.0, so FeatRopeMscale correctly does NOT
		// fire (archFeatureProfile's "mistral3": {FeatAttnTemp} depends on this; the T1 fixture
		// deliberately uses DISTINCT mscale/mscale_all_dim instead, to exercise the override
		// arithmetic for real — see the ministral3_tiny pin script (refforward's docs/anchors.md)).
		return &Config{
			ModelType: "mistral3", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 4, IntermediateDim: 32, RMSNormEps: 1e-5, HiddenAct: "silu",
			RopeParameters: json.RawMessage(`{"rope_type":"yarn","rope_theta":1000000.0,"factor":4.0,` +
				`"original_max_position_embeddings":8,"beta_fast":32.0,"beta_slow":1.0,` +
				`"llama_4_scaling_beta":0.2,"mscale":1.0,"mscale_all_dim":1.0}`),
		}
	case "gpt2":
		return &Config{
			ModelType: "gpt2", VocabSize: 64, NEmbd: 16, NHead: 4, NLayer: 2,
			NPositions: 32, LayerNormEpsilon: 1e-5, ActivationFunction: "gelu_new",
		}
	case "cohere":
		// Command-R / Aya: bias-free LayerNorm, parallel attn+MLP block, gated SiLU,
		// GPT-J interleaved RoPE, tied embeddings, logit_scale. head_dim*heads == hidden.
		return &Config{
			ModelType: "cohere", VocabSize: 256, HiddenDim: 64, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 16, IntermediateDim: 128, LayerNormEps: 1e-5,
			RoPEGlobalBase: 10000, LogitScale: 0.125, HiddenAct: "silu",
		}
	case "cohere2":
		// Command-R7B: cohere1 stack + interleaved sliding/global attention where the
		// global layers are NoPE. pattern=4 over 4 layers → layers 0-2 sliding+RoPE,
		// layer 3 global+NoPE. head_dim*heads == hidden.
		return &Config{
			ModelType: "cohere2", VocabSize: 256, HiddenDim: 64, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 16, IntermediateDim: 128, LayerNormEps: 1e-5,
			RoPEGlobalBase: 10000, LogitScale: 0.25, HiddenAct: "silu",
			SlidingWindow: 8, SlidingWindowPattern: 4,
		}
	case "mixtral":
		return &Config{
			ModelType: "mixtral", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 1000000,
			HiddenAct: "silu", NumLocalExperts: 8, NumExpertsPerTok: 2,
		}
	case "mellum":
		cfg := &Config{
			ModelType: "mellum", VocabSize: 256, HiddenDim: 64, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 16, IntermediateDim: 128, RMSNormEps: 1e-6, HiddenAct: "silu",
			NumExperts: 8, NumExpertsPerTok: 2, MoeIntermediateSize: 32, SlidingWindow: 1024,
			RopeParameters: json.RawMessage(`{"full_attention":{"rope_type":"yarn","rope_theta":500000.0,"factor":16.0,"original_max_position_embeddings":8192,"beta_fast":32.0,"beta_slow":1.0,"attention_factor":1.2772588722239782},"sliding_attention":{"rope_type":"default","rope_theta":500000.0}}`),
		}
		// 3:1 sliding/full interleave over NumLayers.
		for i := 0; i < cfg.NumLayers; i++ {
			if (i+1)%4 == 0 {
				cfg.LayerTypes = append(cfg.LayerTypes, "full_attention")
			} else {
				cfg.LayerTypes = append(cfg.LayerTypes, "sliding_attention")
			}
		}
		return cfg
	case "qwen4_moe", "qwen4_moe_text":
		return &Config{
			ModelType: modelType, VocabSize: 256, HiddenDim: 64, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 16, HiddenAct: "silu", RMSNormEps: 1e-6,
			LayerTypes:          []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
			LinearConvKernelDim: 4, LinearKeyHeadDim: 16, LinearValueHeadDim: 16,
			LinearNumKeyHeads: 2, LinearNumValueHeads: 4,
			NumExperts: 4, NumExpertsPerTok: 2, MoeIntermediateSize: 32, SharedExpertIntermediateSize: 32,
			RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.25}`),
			Qwen4: &dconfig.Qwen4Config{
				HCCount: 4, HCLowrank: 16,
				PLELayerIDs: []int{2}, PLEEmbedDim: 32, PLEConvKernelSize: 3,
				NgramSize: 2, HeadsPerNgram: 2, NgramVocabSizeBase: 64, MakeNgramVocabSizeDivisibleBy: 1, Seed: 42,
				IndexerNHeads: 4, IndexerKVHeads: 1, IndexerHeadDim: 16, IndexerBudget: 2, IndexerCompressRatio: 2,
				OutputGateType: "sigmoid",
			},
		}
	case "qwen3_5_moe", "qwen3_5_moe_text":
		return &Config{
			ModelType: modelType, VocabSize: 256, HiddenDim: 64, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 16, HiddenAct: "silu", RMSNormEps: 1e-6,
			LayerTypes:          []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
			LinearConvKernelDim: 4, LinearKeyHeadDim: 16, LinearValueHeadDim: 16,
			LinearNumKeyHeads: 2, LinearNumValueHeads: 4,
			NumExperts: 4, NumExpertsPerTok: 2, MoeIntermediateSize: 32, SharedExpertIntermediateSize: 32,
			RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.25}`),
		}
	case "qwen3_5", "qwen3_5_text":
		// Qwen3.8 dense: the qwen3_5_moe geometry with the router replaced by a plain
		// SwiGLU. head_dim is deliberately NOT hidden/num_heads (the released 27B is
		// hd 256 at hidden 5120 with 24 heads), and mrope_section is carried because the
		// released config carries it — the text path must still reduce to partial RoPE.
		return &Config{
			ModelType: modelType, VocabSize: 256, HiddenDim: 64, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 32, IntermediateDim: 128, HiddenAct: "silu", RMSNormEps: 1e-6,
			LayerTypes:          []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
			LinearConvKernelDim: 4, LinearKeyHeadDim: 16, LinearValueHeadDim: 16,
			LinearNumKeyHeads: 2, LinearNumValueHeads: 4,
			RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":10000000.0,"partial_rotary_factor":0.25,"mrope_interleaved":true,"mrope_section":[3,3,2]}`),
		}
	case "qwen3_next":
		// Deliberately exercises the flat (non-nested) rope path and the
		// computed layer-types delta — the real released config never carries
		// rope_parameters or layer_types at all, only full_attention_interval
		// plus top-level rope_theta/partial_rotary_factor.
		return &Config{
			ModelType: "qwen3_next", VocabSize: 256, HiddenDim: 64, NumLayers: 4, NumHeads: 4,
			NumKVHeads: 2, HeadDim: 16, IntermediateDim: 32, HiddenAct: "silu", RMSNormEps: 1e-6,
			RoPEGlobalBase: 10000000, PartialRotaryFactor: 0.25, FullAttentionInterval: 4,
			LinearConvKernelDim: 4, LinearKeyHeadDim: 16, LinearValueHeadDim: 16,
			LinearNumKeyHeads: 2, LinearNumValueHeads: 4,
			NumExperts: 4, NumExpertsPerTok: 2, MoeIntermediateSize: 32, SharedExpertIntermediateSize: 32,
		}
	case "glm4_moe":
		return &Config{
			ModelType: "glm4_moe", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-6,
			NRoutedExperts: 8, NumExpertsPerTok: 2, NSharedExperts: 1, MoeIntermediateSize: 32,
			FirstKDenseReplace: 1, RoutedScalingFactor: 1.0, UseQKNorm: true, PartialRotaryFactor: 0.5,
			RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5}`),
		}
	case "minicpm5_moe":
		return &Config{
			ModelType: "minicpm5_moe", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-6,
			NRoutedExperts: 8, NumExpertsPerTok: 2, NSharedExperts: 1, MoeIntermediateSize: 32,
			FirstKDenseReplace: 1, RoutedScalingFactor: 3.66, RoPEGlobalBase: 5_000_000,
		}
	case "laguna":
		// Mirrors the real XS shape in miniature: a 4-layer full/sliding interleave with
		// PER-LAYER query heads (4 on full, 8 on sliding), sigmoid routing + an ungated
		// shared expert, and rope_parameters keyed BY LAYER TYPE (YaRN + partial rotary
		// on full, plain full-width on sliding) — the combination the adapter resolves.
		return &Config{
			ModelType: "laguna", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-6,
			NumExperts: 8, NumExpertsPerTok: 2, MoeIntermediateSize: 32,
			SharedExpertIntermediateSize: 32, MoeRoutedScalingFactor: 2.5,
			SlidingWindow: 16, MlpOnlyLayers: []int{0},
			LayerTypes:                []string{"full_attention", "sliding_attention", "sliding_attention", "sliding_attention"},
			NumAttentionHeadsPerLayer: []int{4, 8, 8, 8},
			Gating:                    json.RawMessage(`"per-head"`),
			RopeParameters: json.RawMessage(`{"full_attention":{"rope_type":"yarn","rope_theta":500000.0,"factor":32.0,` +
				`"original_max_position_embeddings":8192,"beta_fast":64.0,"beta_slow":1.0,"partial_rotary_factor":0.5},` +
				`"sliding_attention":{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":1.0}}`),
		}
	case "flint":
		// Mirrors the released Cognichip/Flint shape: 256 routed experts (top 8, sigmoid),
		// ungated shared expert, dense prefix on layers [0, 1], and the default full/sliding
		// schedule (layers 0, 1, 3 full_attention+NoPE; layer 2 sliding_attention+RoPE).
		return &Config{
			ModelType: "flint", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-6, HiddenAct: "silu",
			NumExperts: 256, NumExpertsPerTok: 8, MoeIntermediateSize: 32,
			SharedExpertIntermediateSize: 32, RoutedScalingFactor: 1.0,
			SlidingWindow:  16,
			RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":10000.0}`),
		}
	case "inkling2_loop", "inkling2_loop_text":
		// Mirrors decoder/testdata/inkling2-loop-tiny: 6 physical layers, the core [2, 4) run three passes, blocks of 2,
		// sliding and full layers in both the prelude and the core.
		return &Config{
			ModelType: modelType, HiddenDim: 64, NumLayers: 6, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 90, RMSNormEps: 1e-6, NumExperts: 8, NumExpertsPerTok: 2, MoeIntermediateSize: 16,
			MoeRoutedScalingFactor: 8, SlidingWindow: 4, FinalLogitSoftcap: 5,
			Inkling2: &dconfig.Inkling2Config{SWA: []bool{true, false, true, false, true, false}, DRel: 4, RelExtent: 8, ConvK: 4,
				BlockSize: 2, QKClip: 6, RelClip: 3, LogFloor: 4, LogAlpha: 0.5, SituBeta: 2, SituLinearBeta: 3, PaddedVocab: 96,
				LoopStart: 2, LoopEnd: 4, LoopPasses: 3, GateRank: 8},
		}
	case "aion_instruct":
		return &Config{
			ModelType: "aion_instruct", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 32, VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-6,
			SlidingWindow: 4,
			LayerTypes:    []string{"sliding_attention", "full_attention", "sliding_attention", "sliding_attention"},
			RopeParameters: json.RawMessage(`{"full_attention":{"rope_type":"yarn","rope_theta":32000,"factor":16,"original_max_position_embeddings":4,"beta_fast":32,"beta_slow":1},` +
				`"sliding_attention":{"rope_type":"default","rope_theta":32000}}`),
		}
	case "llama-nsa", "llama_nsa":
		return &Config{
			ModelType: "llama-nsa", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-5, RoPEGlobalBase: 500000,
			BlockSize: 16, BlockCounts: 16, WindowSize: 128,
		}
	case "spark2_5":
		// Mirrors testdata/spark2-5-tiny (the spark2_5_tiny pin script (refforward's docs/anchors.md)): decoupled head_dim
		// (32, not hidden/heads=16), 1:3 sliding:full interleave with a window smaller than a
		// real prompt, and rope_parameters keyed by layer type (partial 0.25/theta 5e6 on full,
		// full-width/theta 1e4 on sliding) — the combination spark25Architecture resolves.
		return &Config{
			ModelType: "spark2_5", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 32, VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-6,
			HeadwiseAttnOutputGate: true, GateAttnActMode: "sigmoid",
			SlidingWindow: 8,
			LayerTypes:    []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
			RopeParameters: json.RawMessage(`{"full_attention":{"rope_theta":5000000,"partial_rotary_factor":0.25},` +
				`"sliding_attention":{"rope_theta":10000,"partial_rotary_factor":1.0}}`),
		}
	case "granitemoehybrid":
		return &Config{
			ModelType: "granitemoehybrid", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
			VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-6,
			MambaNHeads: 8, MambaDHead: 16, MambaDState: 16, MambaDConv: 4, MambaNGroups: 1,
			NumLocalExperts: 8, NumExpertsPerTok: 2, SharedIntermediateSize: 128,
			LayerTypes:          []string{"mamba", "attention", "mamba", "mamba"},
			EmbeddingMultiplier: 12.0, AttentionMultiplier: 0.5, ResidualMultiplier: 0.22, LogitsScaling: 6.0,
			RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":10000.0}`),
		}
	case "granite":
		// Dense Granite 4.2: a plain llama skeleton plus Granite's four scalar multipliers.
		// Matches every released 4.2 size (3b/8b/30b), not a config chosen to maximize
		// feature coverage: embedding_multiplier/residual_multiplier/logits_scaling are all
		// 1.0 on every real checkpoint (archFeatureProfile's "granite": {} depends on this),
		// and only attention_multiplier deviates from its 1/√head_dim default — which isn't
		// gated by any ResidentFeature at all, so a non-default value here is safe and still
		// exercises the real per-size variation (the granite-dense-tiny T1 fixture is where
		// non-trivial embedding_multiplier/logits_scaling actually get forward-path coverage).
		return &Config{
			ModelType: "granite", VocabSize: 128, HiddenDim: 16, NumLayers: 2, NumHeads: 4,
			NumKVHeads: 2, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 10000000,
			HiddenAct:           "silu",
			AttentionMultiplier: 0.5,
		}
	case "lfm3", "lfm3_vl":
		return &Config{
			ModelType: "lfm3", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 256, IntermediateDim: 128, NormEps: 1e-5,
			ConvLCache: 7, ConvDim: 64, ConvBias: false, UseSandwichNorm: true,
			SlidingWindow: 4,
			LayerTypes:    []string{"conv", "full_attention", "conv", "sliding_attention"},
			RopeParameters: json.RawMessage(`{"full_attention":{"rope_type":"default","rope_theta":1000000,"partial_rotary_factor":0.5},` +
				`"sliding_attention":{"rope_type":"default","rope_theta":10000}}`),
		}
	case "lfm2", "lfm2_vl":
		// LFM2/LFM2.5 (and LFM2-VL's text_config, S10): a conv/attention hybrid whose per-layer kind rides on LayerTypes.
		// 4 layers with both kinds present so the conv path and the attention path are each
		// exercised. NormEps (NOT RMSNormEps) is the eps this family reads -- see
		// Config.NormEps; a representative config that set rms_norm_eps here would resolve to
		// eps 0 and reproduce the exact bug validateResolved now rejects.
		return &Config{
			ModelType: "lfm2", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 256, IntermediateDim: 128, NormEps: 1e-5,
			ConvLCache: 3, ConvDim: 64, ConvBias: false,
			LayerTypes:     []string{"conv", "conv", "full_attention", "conv"},
			RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":10000000.0}`),
		}
	case "nemotron_h":
		return &Config{
			ModelType: "nemotron_h", HiddenDim: 64, NumLayers: 5, NumHeads: 4, NumKVHeads: 2,
			HeadDim: 16, VocabSize: 256, IntermediateDim: 128, LayerNormEpsilon: 1e-5,
			MambaNumHeads: 8, MambaHeadDim: 8, SSMStateSize: 16, NGroups: 1, ConvKernel: 4,
			LayersBlockType: []string{"mamba", "attention", "mlp", "mamba", "attention"},
		}
	case "deepseek_v2":
		// V2-Lite: no q-LoRA (QLoRARank 0), softmax routing (no ScoringFunc), no grouping.
		return &Config{
			ModelType: "deepseek_v2", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 4,
			VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
			QLoRARank: 0, KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
			NRoutedExperts: 8, NSharedExperts: 2, NumExpertsPerTok: 2, FirstKDenseReplace: 1,
			RoPEGlobalBase: 10000.0,
		}
	case "deepseek_v3":
		// V3: q-LoRA, sigmoid + group-limited routing (n_group/topk_group).
		return &Config{
			ModelType: "deepseek_v3", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 4,
			VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
			QLoRARank: 24, KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
			NRoutedExperts: 8, NSharedExperts: 1, NumExpertsPerTok: 2, NGroup: 2, TopkGroup: 1,
			FirstKDenseReplace: 1, RoutedScalingFactor: 2.5,
			RopeParameters: json.RawMessage(`{"rope_theta":10000.0,"rope_type":"default"}`),
		}
	case "kimi_k2":
		return &Config{
			ModelType: "kimi_k2", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 8,
			VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
			QLoRARank: 24, KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
			// Real Kimi K2 has 384 routed experts (the registry's kimi_k2 entry). The representative must carry the real count,
			// not a tiny 16, or the generated hardware matrix shows Kimi WebGPU-resident although the real model exceeds the
			// router-kernel cap and declines (residentBackendMoECap in features.go).
			NRoutedExperts: 384, NSharedExperts: 1, NumExpertsPerTok: 4, NGroup: 1, TopkGroup: 1,
			FirstKDenseReplace: 1, RoutedScalingFactor: 2.827, ScoringFunc: "sigmoid",
			RopeParameters: json.RawMessage(`{"rope_theta":50000.0,"rope_type":"default"}`),
		}
	case "bailing_hybrid":
		// Ling 3.0: MLA (DeepSeek-shaped, reused) alternating with KDA every layer_group_size-th
		// layer being MLA (3 KDA + 1 MLA at group=4, matching the real release's own ratio) — no
		// layer_types field at all (computed, unlike every other hybrid here), num_experts/
		// num_shared_experts (not DeepSeek's n_routed_experts/n_shared_experts, a real naming
		// departure this family's own config uses).
		return &Config{
			ModelType: "bailing_hybrid", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 8,
			VocabSize: 128, IntermediateDim: 128, RMSNormEps: 1e-6,
			LayerGroupSize: 4,
			QLoRARank:      24, KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
			NumExperts: 8, NumSharedExperts: 1, NumExpertsPerTok: 2, MoeIntermediateSize: 32,
			MoeSharedExpertIntermediateSize: 32, NGroup: 2, TopkGroup: 1,
			FirstKDenseReplace: 1, RoutedScalingFactor: 2.5,
			HeadDim: 8, ShortConvKernelSize: 4, NoKDALora: true, KDASafeGate: true, KDALowerBound: -5,
			GatedAttentionProjGranularity: "head_wise",
			RoPEGlobalBase:                10000.0,
		}
	case "phi3":
		return &Config{
			ModelType: "phi3", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2,
			VocabSize: 128, IntermediateDim: 128, RMSNormEps: 1e-5, RoPEGlobalBase: 10000,
		}
	case "glm_ocr", "glm_ocr_text":
		// Mirrors testdata/glm-ocr-tiny (the glm_ocr_tiny pin script (refforward's docs/anchors.md)): head_dim 32 EXPLICIT and
		// != hidden/heads (16), GQA, full-width pairwise rotary with the real [16,24,24] m-RoPE
		// sections scaled to the tiny half-width ([4,6,6] over 16 frequencies). The matrix shows
		// rope_style "interleave" only if the descriptor really sets ropeInterleave.
		return &Config{
			ModelType: modelType, HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2, HeadDim: 32,
			VocabSize: 128, IntermediateDim: 192, RMSNormEps: 1e-5, HiddenAct: "silu",
			RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":1.0,"mrope_section":[4,6,6]}`),
		}
	case "llama4_text":
		return &Config{
			ModelType: "llama4_text", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 4, HeadDim: 8,
			VocabSize: 128, IntermediateDim: 128, IntermediateSizeMLP: 192, RMSNormEps: 1e-5,
			NumLocalExperts: 4, NumExpertsPerTok: 1, MoeLayers: []int{1, 3}, NoRopeLayers: []int{1, 1, 0, 1},
			UseQKNorm: true, AttnTemperatureTuning: true, FloorScale: 4, AttnScaleL4: 0.1,
			RopeParameters: json.RawMessage(`{"rope_theta":10000.0,"rope_type":"default"}`),
		}
	case "gpt_oss":
		return &Config{
			ModelType: "gpt_oss", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 2, HeadDim: 8,
			VocabSize: 128, MoeIntermediateSize: 32, NumLocalExperts: 4, NumExpertsPerTok: 2,
			SlidingWindow: 4, RMSNormEps: 1e-5, RoPEGlobalBase: 150000,
			RopeScaling: json.RawMessage(`{"rope_type":"yarn","factor":32,"beta_fast":32,"beta_slow":1,"original_max_position_embeddings":4096,"truncate":false}`),
		}
	}
	return nil
}

// coverageAxis classifies a resolved Architecture by its sequence mixer — the
// primary organizing axis of the matrix.
func coverageAxis(a *darch.Architecture) string {
	switch {
	case a.MLA != nil:
		return "latent-KV (MLA)"
	case a.Granite != nil:
		return "state-space hybrid (Mamba-2)"
	case a.Nemotron != nil:
		return "state-space hybrid (Mamba-2, single-op)"
	case a.Qwen35 != nil:
		return "gated-linear hybrid (Gated DeltaNet)"
	default:
		return "softmax-GQA"
	}
}

// familyDoc carries PRESENTATION-ONLY facts with no Architecture equivalent.
// DisplayName + OneLineDesc are descriptive; Loaders + Modality are LOADER-CODE
// facts (which on-disk formats / tensor schemas a family supports, and whether a
// vision tower exists), hand-annotated here because they are NOT descriptor
// fields. Keyed by the canonical model_type (one key per registry alias).
type familyDoc struct {
	DisplayName string
	OneLineDesc string
	Loaders     string // hand-annotated loader-code fact (not from Architecture)
	Modality    string // hand-annotated loader-code fact (not from Architecture)
}

var familyDocs = map[string]familyDoc{
	"gemma":               {"Gemma", "Google Gemma 1 (2B/7B) and CodeGemma: pre-norm, (1+w) RMSNorm, GeGLU, tied head", "safetensors, GGUF", "text"},
	"gemma2":              {"Gemma 2", "Google Gemma 2 (2B/9B/27B): sandwich norms, sliding/full alternating, attention + final-logit softcaps", "safetensors, GGUF", "text"},
	"gemma3":              {"Gemma 3", "Google Gemma 3 dense (270M/1B/4B/12B/27B)", "safetensors, GGUF", "text (+ vision via VL text_config)"},
	"gemma3_text":         {"Gemma 3", "Google Gemma 3 dense (270M/1B/4B/12B/27B)", "safetensors, GGUF", "text (+ vision via VL text_config)"},
	"gemma4":              {"Gemma 4", "Google Gemma 4 dense + E-models (per-layer attention deltas, PLE)", "safetensors, GGUF", "text (+ vision tower)"},
	"gemma4_text":         {"Gemma 4", "Google Gemma 4 text (incl. 26B-A4B parallel dense+MoE FFN, enable_moe_block)", "safetensors, GGUF", "text"},
	"gemma4_unified_text": {"Gemma 4", "Google Gemma 4 unified checkpoints' text decoder (K=V globals, model.language_model.* prefix)", "safetensors, GGUF", "text"},
	"qwen3":               {"Qwen3", "Alibaba Qwen3 dense (QK-norm, no bias)", "safetensors, GGUF", "text"},
	"qwen2":               {"Qwen2 / Qwen2.5", "Alibaba Qwen2/2.5 dense (q/k/v bias)", "safetensors, GGUF", "text"},
	"qwen2_5_vl":          {"Qwen2.5-VL", "Qwen2.5-VL text decoder (qwen2 + m-RoPE)", "safetensors", "text (+ vision tower)"},
	"qwen3_vl":            {"Qwen3-VL", "Qwen3-VL (qwen3 + interleaved m-RoPE; the vision tower, with DeepStack injection into the first decoder layers)", "safetensors", "text (+ vision tower)"},
	"qwen3_asr":           {"Qwen3-ASR", "Qwen3-ASR speech to text: a Qwen3 decoder (tensors under thinker.*) fed by an audio encoder (three strided Conv2d, windowed attention, a projector)", "safetensors", "text (+ audio encoder)"},
	"voxtral":             {"Voxtral", "Mistral Voxtral Mini 3B: a Llama decoder (tensors under language_model.*, head_dim 128) fed by a Whisper-style audio tower, four-frame stacking and a two-linear projector", "safetensors", "text (+ audio encoder)"},
	"qwen2_moe":           {"Qwen2-MoE", "Qwen1.5/2 MoE (sparse + always-on shared expert)", "safetensors, GGUF", "text"},
	"qwen3_moe":           {"Qwen3-MoE", "Qwen3-30B-A3B / Qwen3-Coder-30B-A3B: qwen3 attention (QK-norm) + sparse MoE, no shared expert", "safetensors, GGUF", "text"},
	"qwen3_vl_moe":        {"Qwen3-VL MoE", "Qwen3-VL-30B-A3B: qwen3_moe (QK-norm, 128 experts top 8, no shared expert) + interleaved m-RoPE; the Qwen3-VL vision tower with DeepStack", "safetensors", "text (+ vision tower)"},
	"llama":               {"Llama", "Meta Llama 2/3 dense (single-base RoPE)", "safetensors, GGUF, GPTQ, AWQ", "text"},
	"smollm3":             {"SmolLM3", "HuggingFaceTB SmolLM3-3B: llama dense + per-layer NoPE on every 4th layer, tied embeddings", "safetensors", "text"},
	"olmo2":               {"Olmo 2", "Ai2 Olmo 2 (1B/7B/13B/32B): post-only RMSNorm, whole-vector QK-norm, full attention with standard RoPE", "safetensors, GGUF", "text"},
	"olmo3":               {"Olmo 3", "Ai2 Olmo 3 (7B/32B): no pre-norm at all (post-only), whole-vector QK-norm, sliding/full 3:1 + YaRN on full layers only", "safetensors", "text"},
	"exaone4":             {"EXAONE 4.0", "LG AI Research EXAONE 4.0 (1.2B/32B): post-only RMSNorm, per-head QK-norm, optional 3:1 sliding/NoPE-full hybrid", "safetensors, GGUF", "text"},
	"glm4":                {"GLM-4", "Zhipu GLM-4 dense (9B/32B-0414): 4-norm sandwich RMSNorm, fused gate_up, QKV bias, 50% partial pairwise RoPE", "safetensors, GGUF", "text"},
	"starcoder2":          {"StarCoder2", "BigCode StarCoder2 (3B/7B/15B): LayerNorm, GQA, sliding window, QKV/O/MLP biases, non-gated GELU-tanh MLP", "safetensors, GGUF", "text"},
	"granitemoe":          {"Granite-MoE", "IBM Granite 3.0/3.1 MoE (1B/3B): GQA + routed SwiGLU MoE + Granite scalar multipliers (no Mamba, no shared expert)", "safetensors, GGUF", "text"},
	"gpt_bigcode":         {"StarCoder / GPTBigCode", "BigCode StarCoder 1 / SantaCoder / SQLCoder: LayerNorm, learned pos, MQA fused c_attn, non-gated GELU-tanh MLP", "safetensors", "text"},
	"qwen":                {"Qwen 1", "Alibaba Qwen 1 (1.8B-72B): RMSNorm, MHA fused c_attn with bias, NeoX RoPE, SwiGLU (w2 gate, w1 up)", "safetensors", "text"},
	"bitnet":              {"BitNet b1.58", "BitNet b1.58 2B: packed ternary weights with int8 inputs, RMSNorm with a norm before each output projection, GQA, NeoX RoPE, ReLU²-gated MLP; one weight precision, no --quant", "safetensors", "text"},
	"arcee":               {"Arcee AFM", "Arcee AFM (4.5B): RMSNorm, GQA, NeoX RoPE, non-gated ReLU² MLP", "safetensors, GGUF", "text"},
	"seed_oss":            {"Seed-OSS", "ByteDance Seed-OSS (36B): RMSNorm, GQA with QKV biases, NeoX RoPE, SwiGLU MLP", "safetensors, GGUF", "text"},
	"ernie4_5":            {"ERNIE 4.5", "Baidu ERNIE-4.5 dense (0.3B): RMSNorm, GQA, pairwise RoPE, SwiGLU MLP", "safetensors, GGUF", "text"},
	"helium":              {"Helium 1", "Kyutai Helium-1 (2B): RMSNorm (1e-8), GQA, pairwise RoPE, SwiGLU MLP", "safetensors", "text"},
	"stablelm":            {"StableLM-2", "Stability AI StableLM-2 (1.6B/12B): LayerNorm with biases, GQA, QKV bias, partial NeoX RoPE, SwiGLU MLP", "safetensors, GGUF", "text"},
	"olmo":                {"OLMo 1", "Ai2 OLMo 1 (1B/7B): parameter-free LayerNorm, MHA/GQA, NeoX RoPE, SwiGLU MLP", "safetensors, GGUF", "text"},
	"hunyuan_v1_dense":    {"Hunyuan-V1 Dense", "Tencent Hunyuan-V1 dense (0.5B-7B): RMSNorm, GQA, post-RoPE per-head QK-norm, SwiGLU MLP", "safetensors, GGUF", "text"},
	"hunyuan_v1_moe":      {"Hunyuan-V1 MoE", "Tencent Hunyuan-A13B MoE: RMSNorm, GQA, post-RoPE per-head QK-norm, top-k SwiGLU MoE + ungated shared MLP", "safetensors", "text"},
	"olmoe":               {"OLMoE", "Ai2 OLMoE (1B-7B): Pre2 RMSNorm, GQA, whole-vector QK-norm, top-k SwiGLU MoE", "safetensors", "text"},
	"dots1":               {"dots.llm1", "RedNote dots.llm1 (142B-A14B): Pre2 RMSNorm, GQA, per-head QK-norm, dense prefix, sigmoid/bias/group MoE + ungated shared expert", "safetensors", "text"},
	"glm":                 {"GLM-4 Chat", "THUDM GLM-4-9B-Chat: Pre2 RMSNorm, GQA with QKV biases, 50% partial pairwise RoPE, fused gate_up SwiGLU", "safetensors", "text"},
	"aion_instruct":       {"Aion 1.0 Instruct", "Microsoft Aion 1.0 Instruct (2.3B): pre-norm GQA with per-head QK-norm, tied head, irregular sliding/full schedule, YaRN on full layers only", "safetensors", "text"},
	"olmo_hybrid":         {"Olmo Hybrid", "Ai2 Olmo Hybrid (7B): qwen3.5's Gated DeltaNet (3:1) + olmo3's own full-attention shape, MIXED norm placement per layer kind, no RoPE at all", "safetensors", "text"},
	"olmicro":             {"Olmicro", "Ai2 Olmicro (275M-2.7B): Gated DeltaNet + NoPE full attention with per-head QK-norm, elementwise sigmoid attention gate, peri-norm on both layer kinds, and post-scale embedding RMSNorm", "safetensors", "text"},
	"muse_glimmer":        {"Muse Glimmer", "Meta Muse-Glimmer-30B text decoder: weightless embed & QK RMSNorm, 4-norm centered sandwich with post_norm_eps, 3:1 sliding/full NoPE hybrid, sigmoid attention output gate, output_multiplier + final softcap", "safetensors, GGUF", "text"},
	"muse_glimmer_text":   {"Muse Glimmer", "Meta Muse-Glimmer-30B text decoder: weightless embed & QK RMSNorm, 4-norm centered sandwich with post_norm_eps, 3:1 sliding/full NoPE hybrid, sigmoid attention output gate, output_multiplier + final softcap", "safetensors, GGUF", "text"},
	"nanbeige":            {"Nanbeige", "Nanbeige4.3-3B: looped Llama (Pre2 RMSNorm + GQA + NeoX RoPE + SwiGLU) repeated num_loops times with FinalNorm between loops", "safetensors, GGUF", "text"},
	"sensenova_loop":      {"SenseNova Loop", "SenseNova-Loop-9B: qwen3_5 3:1 Gated DeltaNet / full-attention hybrid with looped core layers (per-visit cache state) and 2/4-stream Sinkhorn mHC residual mixing", "safetensors", "text"},
	// InternLM3 shares Llama's ROW deliberately. It is not a family riding llama's code with
	// its own shape — it IS a llama, down to the tensor names, so the matrix should say
	// "Llama: llama, internlm3" rather than open a second row that competes for the same
	// description. Giving it its own doc name renamed llama's row to "InternLM3" and handed
	// internlm3 llama's full-oracle status, which it had not earned.
	"internlm2":          {"InternLM2", "InternLM2 dense — llama math, renamed tensors + grouped fused wqkv", "safetensors", "text"},
	"internlm3":          {"Llama", "Meta Llama 2/3 dense (single-base RoPE)", "safetensors, GGUF, GPTQ, AWQ", "text"},
	"mistral":            {"Mistral", "Mistral dense (all-layer sliding window)", "safetensors, GGUF", "text"},
	"mistral3":           {"Ministral 3", "Ministral 3 (3B/8B/14B): Mistral GQA + YaRN + Llama4-style attention-temperature tuning, no sliding window", "safetensors", "text (+ vision tower)"},
	"ministral3":         {"Ministral 3", "Ministral 3 (3B/8B/14B): Mistral GQA + YaRN + Llama4-style attention-temperature tuning, no sliding window", "safetensors", "text (+ vision tower)"},
	"gpt2":               {"GPT-2", "GPT-2/NeoX (LayerNorm, learned positions, non-gated GELU)", "safetensors, GGUF", "text"},
	"cohere":             {"Command-R", "Cohere Command-R / Aya (bias-free LayerNorm + parallel attn/MLP block + logit-scale + GPT-J RoPE)", "safetensors", "text"},
	"cohere2":            {"Command-R7B", "Cohere2 Command-R7B / Command-A (cohere1 stack + interleaved sliding-window + NoPE on the global layers, no QK-norm)", "safetensors", "text"},
	"mixtral":            {"Mixtral", "Mistral + sparse MoE FFN (router + top-k experts)", "safetensors, GGUF", "text"},
	"mellum":             {"Mellum2", "JetBrains Mellum2 code model (MoE + sliding/full interleave + YaRN)", "safetensors, GGUF", "text"},
	"qwen4_moe":          {"Qwen4-MoE", "Alibaba Qwen4-MoE (35B-A3B): 4-stream gated residual hyper-connections, Gated DeltaNet + QSA block-sparse attention, disk-paged PLE n-gram embedding, sparse MoE + gated shared expert", "safetensors, GGUF", "text (+ vision tower)"},
	"qwen4_moe_text":     {"Qwen4-MoE", "Alibaba Qwen4-MoE (35B-A3B): 4-stream gated residual hyper-connections, Gated DeltaNet + QSA block-sparse attention, disk-paged PLE n-gram embedding, sparse MoE + gated shared expert", "safetensors, GGUF", "text"},
	"qwen3_5_moe":        {"Qwen3.5-MoE", "Qwen3.5/3.6 hybrid: Gated DeltaNet + softmax + MoE", "safetensors, GGUF", "text"},
	"qwen3_5_moe_text":   {"Qwen3.5-MoE", "Qwen3.5/3.6 hybrid: Gated DeltaNet + softmax + MoE", "safetensors, GGUF", "text"},
	"qwen3_5":            {"Qwen3.8", "Qwen3.8 dense: the same Gated DeltaNet + softmax 3:1 hybrid as Qwen3.5-MoE, with a plain SwiGLU in place of the router", "safetensors, GGUF", "text (+ vision tower)"},
	"qwen3_5_text":       {"Qwen3.8", "Qwen3.8 dense: the same Gated DeltaNet + softmax 3:1 hybrid as Qwen3.5-MoE, with a plain SwiGLU in place of the router", "safetensors, GGUF", "text"},
	"qwen3_next":         {"Qwen3-Next", "Qwen3-Next 80B-A3B: same DeltaNet/softmax/MoE hybrid shape as Qwen3.5, computed (not stated) layer pattern", "safetensors", "text"},
	"glm4_moe":           {"GLM-4.5/4.6", "Zhipu GLM-4.5/4.6 DeepSeek-style MoE (sigmoid routing + dense prefix)", "safetensors, GGUF", "text"},
	"minicpm5_moe":       {"MiniCPM5-MoE", "OpenBMB MiniCPM5-15B-A2.5B: gated GQA (sigmoid output gate) + DeepSeek-style MoE (sigmoid routing + dense prefix)", "safetensors, GGUF", "text"},
	"laguna":             {"Laguna", "poolside Laguna XS-2.1 / XS.2 / M.1: sigmoid-routed MoE + softplus attention output gating + per-layer query heads", "safetensors, GGUF", "text"},
	"flint":              {"Flint", "Cognichip Flint (36B-A3B): hybrid sliding-window + NoPE full attention with per-head attention sinks, dense prefix + sigmoid-routed MoE + ungated shared expert", "safetensors, GGUF", "text"},
	"inkling2_loop":      {"Inkling 2 Mini", "thinkingmachines Inkling-2-Mini (26B-A1.8B): attention-residual blocks, relative-bias attention with per-token sinks and short convolutions, sigmoid-routed SITU MoE, a core of layers run three passes; resident on CUDA and Metal", "safetensors, GGUF", "text"},
	"inkling2_loop_text": {"Inkling 2 Mini", "thinkingmachines Inkling-2-Mini (26B-A1.8B): attention-residual blocks, relative-bias attention with per-token sinks and short convolutions, sigmoid-routed SITU MoE, a core of layers run three passes; resident on CUDA and Metal", "safetensors, GGUF", "text"},
	"spark2_5":           {"Spark-X2.5", "XHToken Spark-X2.5 (1.7B/4B): fused QKV, sigmoid head-wise attention output gate, 1:3 sliding:full interleave with layer-dependent partial RoPE, gated exact-GELU MLP", "safetensors", "text"},
	"llama-nsa":          {"Llama-NSA / MoBA", "Native Sparse Attention / MoBA over Llama (zen-E/NSA-1B, zen-E/MoBA-1B): mean-pooled block compression, top-K block selection, optional sliding window, 3-way sigmoid gate", "safetensors", "text"},
	"llama_nsa":          {"Llama-NSA / MoBA", "Native Sparse Attention / MoBA over Llama (zen-E/NSA-1B, zen-E/MoBA-1B): mean-pooled block compression, top-K block selection, optional sliding window, 3-way sigmoid gate", "safetensors", "text"},
	"granitemoehybrid":   {"Granite-4.0-H", "IBM Granite-4.0-H: Mamba-2 + attention hybrid + MoE-on-every-layer", "safetensors, GGUF", "text"},
	"granite":            {"Granite 4.2", "IBM Granite 4.2 dense (3B/8B/30B): llama skeleton + Granite's scalar multipliers", "safetensors, GGUF", "text"},
	"nemotron_h":         {"Nemotron-H", "NVIDIA Nemotron-H/Nemotron 3 Nano single-op-per-block hybrid (mamba | attention | relu² MLP | MoE-FFN)", "safetensors, GGUF", "text"},
	"deepseek_v2":        {"DeepSeek-V2", "DeepSeek-V2/V2-Lite: MLA + DeepSeekMoE (softmax routing)", "safetensors, GGUF", "text"},
	"deepseek_v3":        {"DeepSeek-V3", "DeepSeek-V3: MLA + DeepSeekMoE (sigmoid + group-limited routing)", "safetensors, GGUF", "text"},
	"kimi_k2":            {"Kimi K2", "Moonshot Kimi K2 / K2.5 / K2.6 / K2.7-Code (DeepseekV3 arch: MLA + DeepSeekMoE — same arch across the K2.x line)", "safetensors, GGUF", "text"},
	"bailing_hybrid":     {"Ling 3.0", "inclusionAI Ling 3.0 (tiny/flash): DeepSeek-style MLA alternating with Kimi Delta Attention (per-channel-decay delta rule) every layer_group_size-th layer, over a DeepSeekMoE FFN", "safetensors", "text"},
	"phi3":               {"Phi-3 / Phi-4", "Microsoft Phi-3/Phi-4 dense (fused qkv/gate-up, partial rotary)", "safetensors, GGUF", "text"},
	"glm_ocr":            {"GLM-OCR", "Zhipu GLM-OCR (0.9B document OCR): GLM-4V's 4-norm sandwich with GLM's own tensor names, fused gate_up, explicit head_dim, pairwise m-RoPE with contiguous sections; MTP layer skipped; its own vision tower (aikit, CPU) feeds merged rows through the Qwen-shaped image path", "safetensors", "text (+ vision tower, CPU)"},
	"glm_ocr_text":       {"GLM-OCR", "Zhipu GLM-OCR (0.9B document OCR): GLM-4V's 4-norm sandwich with GLM's own tensor names, fused gate_up, explicit head_dim, pairwise m-RoPE with contiguous sections; MTP layer skipped; its own vision tower (aikit, CPU) feeds merged rows through the Qwen-shaped image path", "safetensors", "text"},
	"llama4_text":        {"Llama 4", "Meta Llama 4 (Scout/Maverick) text decoder: iRoPE (RoPE/NoPE interleave) + L2 QK-norm + attn-temp + dense/MoE interleave (top-1 sigmoid + shared)", "safetensors, GGUF", "text"},
	"gpt_oss":            {"gpt-oss", "OpenAI gpt-oss 20b/120b sparse MoE: per-head attention sinks + clamped interleaved-SwiGLU + alternating sliding/full + YaRN (MXFP4 experts; GPU-resident on BOTH Metal and CUDA since 2026-08-31 — the CUDA half validated on the real 20B, resident on an 8 GB card via --moe-cache-experts)", "safetensors, GGUF", "text"},
	"lfm2":               {"LFM2.5", "Liquid AI LFM2/LFM2.5 hybrid: a gated short convolution on most layers, GQA + QK-norm on the rest (CPU-only — no backend implements FeatShortConv)", "safetensors", "text (+ vision tower)"},
	"lfm2_vl":            {"LFM2.5", "Liquid AI LFM2/LFM2.5 hybrid: a gated short convolution on most layers, GQA + QK-norm on the rest (CPU-only — no backend implements FeatShortConv)", "safetensors", "text (+ vision tower)"},
	"lfm3":               {"LFM3", "Liquid AI LFM3 tri-hybrid: gated short convolution + sliding/full GQA with head-wise sigmoid gate, zero-tail partial RoPE, and sandwich norms (CPU-only)", "safetensors", "text"},
	"lfm3_vl":            {"LFM3", "Liquid AI LFM3 tri-hybrid: gated short convolution + sliding/full GQA with head-wise sigmoid gate, zero-tail partial RoPE, and sandwich norms (CPU-only)", "safetensors", "text"},
}

// siteDoc is what goinfer.dev's model pages say about a family in plain words. Keyed by
// the resolved Architecture.Name, the same key as the row, not by model_type alias: a summary describes the family, and
// one row covers every alias. Summary is one sentence for someone choosing a model, not an engineer; Tasks tags what the
// family is for (chat, code, vision). Written by hand, reviewed by the owner; the matrix carries them so the site never
// hand-edits generated JSON.
type siteDoc struct {
	Summary string
	Tasks   []string
}

// siteTasks is the closed set a family's Tasks may draw from; the site's filters are built from it.
var siteTasks = map[string]bool{"chat": true, "code": true, "vision": true, "audio": true}

var siteDocs = map[string]siteDoc{
	"olmo_hybrid":      {"Ai2's 7B hybrid: mostly linear-attention layers, a few full-attention ones, no position encoding at all.", []string{"chat"}},
	"olmicro":          {"Ai2's compact hybrid (275M-2.7B): Gated DeltaNet with NoPE gated full attention and embedding RMSNorm.", []string{"chat"}},
	"muse_glimmer":     {"Meta's Muse-Glimmer-30B text decoder: 52-layer dense hybrid sliding/NoPE attention with gated attention and logit softcapping.", []string{"chat", "code"}},
	"nanbeige":         {"Nanbeige4.3-3B: a compact 3B looped transformer that reuses its 22 layers across two passes.", []string{"chat", "code"}},
	"sensenova_loop":   {"SenseNova-Loop-9B: a 9B hybrid looped model reusing its 24 core layers across two passes with 2-stream Sinkhorn mHC residual mixing.", []string{"chat", "code"}},
	"qwen3_next":       {"Qwen's 80B mixture-of-experts with about 3B active per token, on hybrid attention.", []string{"chat"}},
	"qwen4_moe":        {"Alibaba's Qwen4 mixture-of-experts (35B-A3B): 4-stream gated residual, Gated DeltaNet + QSA block-sparse attention, and PLE n-gram embedding.", []string{"chat", "code"}},
	"qwen3_5_moe":      {"Qwen3.5 and 3.6 mixture-of-experts on hybrid attention.", []string{"chat"}},
	"qwen3_5":          {"Qwen3.8 dense: the same hybrid attention, without the experts. Reads images (verified on Qwen3.5-0.8B).", []string{"chat", "vision"}},
	"deepseek_v2":      {"DeepSeek-V2 and V2-Lite: a compressed attention cache plus experts.", []string{"chat"}},
	"deepseek_v3":      {"DeepSeek-V3: the same design at frontier scale. Far larger than any machine on this site.", []string{"chat"}},
	"kimi_k2":          {"Moonshot's Kimi K2 line, K2.7-Code included. Runs on DeepSeek-V3's code path.", []string{"chat", "code"}},
	"bailing_hybrid":   {"inclusionAI's Ling 3.0, tiny and flash.", []string{"chat"}},
	"cohere":           {"Cohere's Command-R and Aya.", []string{"chat"}},
	"cohere2":          {"Cohere's Command-R7B and Command-A.", []string{"chat"}},
	"glm4_moe":         {"Zhipu's GLM-4.5 and 4.6 mixture-of-experts.", []string{"chat"}},
	"minicpm5_moe":     {"OpenBMB's MiniCPM5-15B-A2.5B mixture-of-experts with gated attention.", []string{"chat"}},
	"gpt2":             {"GPT-2 and GPT-NeoX. Old and small, kept as a reference.", []string{"chat"}},
	"gemma":            {"Google's first Gemma, 2B and 7B, and CodeGemma.", []string{"chat", "code"}},
	"gemma2":           {"Google's Gemma 2, 2B to 27B.", []string{"chat"}},
	"gemma3":           {"Google's Gemma 3, from 270M to 27B. The 4B and larger read images (verified on the 4B).", []string{"chat", "vision"}},
	"gemma4":           {"Google's Gemma 4: dense models, the small E-models, and the 26B-A4B mixture-of-experts. Reads images; the E-models also take an audio clip (verified on E2B).", []string{"chat", "vision", "audio"}},
	"granite":          {"IBM's Granite 4.2 dense, 3B to 30B.", []string{"chat"}},
	"internlm2":        {"Shanghai AI Lab's InternLM2.", []string{"chat"}},
	"lfm2":             {"Liquid AI's LFM2 and LFM2.5: short convolutions mixed with attention. LFM2.5-VL reads images (SigLIP2 tower).", []string{"chat", "vision"}},
	"lfm3":             {"Liquid AI's LFM3 (1.7B): short convolutions mixed with sliding and full attention, text only on the CPU.", []string{"chat"}},
	"laguna":           {"poolside's Laguna coding models.", []string{"code"}},
	"flint":            {"Cognichip's Flint 36B mixture-of-experts (about 3B active per token), built for chip design and RTL/Verilog.", []string{"chat", "code"}},
	"inkling2_loop":    {"Thinking Machines' Inkling-2-Mini, a looped mixture-of-experts (24 layers, 48 layer visits a token), text only, on the CPU.", []string{"chat", "code"}},
	"llama":            {"Meta's Llama 2 and 3, plus InternLM3. The one family that also loads GPTQ and AWQ.", []string{"chat"}},
	"llama4_text":      {"Meta's Llama 4 Scout and Maverick, text only.", []string{"chat"}},
	"mellum":           {"JetBrains' Mellum2, built for code completion.", []string{"code"}},
	"mistral3":         {"Ministral 3, 3B to 14B. Reads images (Pixtral tower).", []string{"chat", "vision"}},
	"mistral":          {"Mistral-style dense models with a sliding attention window.", []string{"chat"}},
	"mixtral":          {"Mistral's mixture-of-experts.", []string{"chat"}},
	"olmo2":            {"Ai2's Olmo 2, 1B through 32B.", []string{"chat"}},
	"olmo3":            {"Ai2's Olmo 3, 7B and 32B.", []string{"chat"}},
	"exaone4":          {"LG AI Research's EXAONE 4.0, 1.2B and 32B.", []string{"chat"}},
	"glm4":             {"Zhipu's GLM-4 dense, 9B and 32B (0414).", []string{"chat"}},
	"starcoder2":       {"BigCode's StarCoder2 code models, 3B through 15B.", []string{"code"}},
	"granitemoe":       {"IBM's Granite 3.0 and 3.1 mixture-of-experts, 1B and 3B.", []string{"chat"}},
	"gpt_bigcode":      {"BigCode's StarCoder 1, SantaCoder, and SQLCoder.", []string{"code"}},
	"qwen":             {"Alibaba's Qwen 1 dense models, 1.8B through 72B.", []string{"chat"}},
	"bitnet":           {"Microsoft's BitNet b1.58 ternary-weight model, 2B.", []string{"chat"}},
	"arcee":            {"Arcee's AFM dense models (AFM-4.5B) with non-gated ReLU² MLP.", []string{"chat"}},
	"seed_oss":         {"ByteDance's Seed-OSS dense models (36B).", []string{"chat"}},
	"ernie4_5":         {"Baidu's ERNIE 4.5 dense models (0.3B).", []string{"chat"}},
	"helium":           {"Kyutai's Helium-1 dense models (2B).", []string{"chat"}},
	"stablelm":         {"Stability AI's StableLM-2 dense models (1.6B and 12B).", []string{"chat"}},
	"olmo":             {"Ai2's OLMo 1 open dense models (1B and 7B).", []string{"chat"}},
	"hunyuan_v1_dense": {"Tencent's Hunyuan-V1 dense models (0.5B through 7B).", []string{"chat"}},
	"hunyuan_v1_moe":   {"Tencent's Hunyuan-A13B sparse MoE model.", []string{"chat"}},
	"olmoe":            {"Ai2's OLMoE-1B-7B open mixture-of-experts model.", []string{"chat"}},
	"dots1":            {"RedNote's dots.llm1 142B-A14B sparse MoE model.", []string{"chat"}},
	"glm":              {"THUDM's GLM-4-9B-Chat dense model.", []string{"chat"}},
	"aion_instruct":    {"Microsoft's Aion 1.0 Instruct, 2.3B.", []string{"chat"}},
	"phi3":             {"Microsoft's Phi-3 and Phi-4.", []string{"chat"}},
	"glm_ocr":          {"Zhipu's GLM-OCR document model. Reads an image of a page: text, a table or a formula out, or, given a schema, JSON that matches it (goinfer-chat --image invoice.png --schema invoice.schema.json). Verified on the real checkpoint, token-identical to transformers at f32. Images up to 6,144 image tokens, about 4.8 megapixels (the default); --vision-max-pixels lowers the cap, and the CPU vision tower's cost falls with it.", []string{"chat", "vision"}},
	"qwen2":            {"Qwen2 and Qwen2.5, including the Coder models most of goinfer's numbers are measured on.", []string{"chat", "code"}},
	"qwen2_moe":        {"Qwen1.5 and Qwen2 mixture-of-experts.", []string{"chat"}},
	"qwen2_5_vl":       {"Qwen2.5-VL. Reads images.", []string{"chat", "vision"}},
	"qwen3":            {"Alibaba's Qwen3 dense models.", []string{"chat"}},
	"qwen3_moe":        {"Qwen3-30B-A3B and Qwen3-Coder-30B-A3B.", []string{"chat", "code"}},
	"qwen3_vl":         {"Qwen3-VL. Reads images (verified on Qwen3-VL-2B).", []string{"chat", "vision"}},
	"qwen3_vl_moe":     {"Qwen3-VL-30B-A3B, the mixture-of-experts Qwen3-VL. Reads images.", []string{"chat", "vision"}},
	"qwen3_asr":        {"Qwen3-ASR, speech to text in 30 languages (0.6B and 1.7B). Takes an audio clip in a chat message (verified on Qwen3-ASR-0.6B, English clips only).", []string{"audio"}},
	"voxtral":          {"Mistral's Voxtral Mini 3B, speech understanding and transcription. Takes an audio clip in a chat message (verified on Voxtral Mini 3B: two English clips transcribed token for token against transformers).", []string{"audio"}},
	"smollm3":          {"Hugging Face's SmolLM3, 3B.", []string{"chat"}},
	"spark2_5":         {"XHToken's Spark-X2.5, 1.7B and 4B.", []string{"chat"}},
	"llama-nsa":        {"Native Sparse Attention and MoBA over Llama (zen-E/NSA-1B, zen-E/MoBA-1B).", []string{"chat"}},
	"gpt-oss":          {"OpenAI's open-weight gpt-oss, 20B and 120B.", []string{"chat"}},
	"granitemoehybrid": {"IBM's Granite 4.0-H: Mamba-2 layers plus attention and experts.", []string{"chat"}},
	"nemotron_h":       {"NVIDIA's Nemotron-H and Nemotron 3 Nano: a Mamba-2 hybrid.", []string{"chat"}},
}

// capabilityRow is one family's row in the matrix (alias group → one row). All
// columns except Loaders/Modality/DisplayName/OneLineDesc are DERIVED from the
// resolved Architecture.
type capabilityRow struct {
	Name          string   `json:"name"` // resolved Architecture.Name (the group key)
	Aliases       []string `json:"model_types"`
	DisplayName   string   `json:"display_name"`
	OneLineDesc   string   `json:"description"`
	Summary       string   `json:"summary"`
	Tasks         []string `json:"tasks"`
	CoverageAxis  string   `json:"coverage_axis"`
	MoE           string   `json:"moe"`
	SlidingWindow string   `json:"sliding_window"`
	QKNorm        bool     `json:"qk_norm"`
	RoPEStyle     string   `json:"rope_style"`
	Norm          string   `json:"norm"`
	Activation    string   `json:"activation"`
	TiedLMHead    bool     `json:"tied_lm_head"`
	Loaders       string   `json:"loaders"`
	Modality      string   `json:"modality"`
	GPUResident   bool     `json:"gpu_residency_eligible"`
	Parity        string   `json:"parity"` // joined from the parity records (testdata/parity) by Name

	// Checkpoint is the recommended checkpoint for this family, if there is one: the row pull/registry.go reads to turn a
	// short name into a repo + file + digest. It lives in the GENERATOR because docs/capability-matrix.json is generated
	// and freshness-gated by this test: a hand edit to the JSON is silently undone by the next `-update`. Data meant to
	// survive belongs beside the family definition. Omitted for a family with no recommendation, so the JSON has no null
	// keys.
	Checkpoint *recommendedCheckpoint `json:"checkpoint,omitempty"`
}

// recommendedCheckpoint is one checkpoint this project has actually run. See pull/registry.go for
// what consumes it and why nothing is listed that the parity gates do not back.
type recommendedCheckpoint struct {
	Name    string `json:"name"`           // the short name `pull` accepts
	Label   string `json:"label"`          // what a page titles it: the model in words, not the short name
	Repo    string `json:"repo"`           // Hugging Face repo
	File    string `json:"file"`           // exact filename in that repo ("" for a directory entry)
	Quant   string `json:"quant"`          // on-disk quantization
	Bytes   int64  `json:"bytes"`          // download size
	SHA256  string `json:"sha256"`         // verified on fetch; goinfer hosts no weights (a directory entry: the plan's tree digest, pull.Plan.TreeDigest)
	Kind    string `json:"kind,omitempty"` // "directory" for a safetensors checkpoint fetched as a set (a vision-language checkpoint: the tower is in the directory); "" for a single GGUF file
	GoodFor string `json:"good_for"`       // what it is worth using for
	Needs   string `json:"needs"`          // what it costs to run
	// Tools records what internal/servecheck's two tools rows measured for this checkpoint (R11,
	// docs/measurements/cold-user-2026-09-06-nobara-pc.md) — from a RECORDED `serve check` run
	// against the real checkpoint, never guessed. See pull.Checkpoint.Tools for the consumer.
	Tools string `json:"tools"`
}

// recommendedCheckpoints maps a family name to its recommended checkpoint. Deliberately short: an
// entry exists because someone RAN that checkpoint and recorded its digest, not because the family
// is supported. Growing it is a download and a sha256, not a decision.
//
// Only families whose parity is a T3 method may appear — pull's TestRegistry_noEntryOutrunsItsParity
// enforces that, so a family still at tiny-golden cannot be recommended to a first-time user.
var recommendedCheckpoints = map[string]recommendedCheckpoint{
	// P9(d): one vision-language checkpoint per box class, each a single safetensors directory (the GGUF loader reads no
	// image projector). S (CPU only, 16 GB RAM or less): Qwen3.5-0.8B. M (an 8 GB GPU, or 16-32 GB Apple Silicon):
	// Qwen3-VL-2B. L (24 GB GPU or 64 GB and up): none yet, because nothing at that size is validated, Apache-licensed and
	// a single directory; the explicit owner/repo:safetensors form works. The digest is Plan.TreeDigest at authoring time
	// (pull prints it); pull refuses a repo that no longer matches.
	"qwen3_5": {
		Name: "qwen3.5-0.8b", Label: "Qwen3.5 0.8B (reads images)", Repo: "Qwen/Qwen3.5-0.8B", Kind: "directory", Quant: "bf16",
		Bytes: 1769905646, SHA256: "1a91f39bee94362e2daefc14d18bbfa2e8c90890b4a7f0d1f43cf2a4603593e5",
		GoodFor: "box class S: reading a screenshot or a simple picture with no GPU; a 0.8B model, so expect the gist, not fine detail. Apache-2.0",
		Needs: "1.8 GB download (bf16, quantized to int4 on load: about 1 GB resident, an estimate) plus the vision tower: about 0.35 GB of float32 weights on the CPU, " +
			"about 0.7 GB reserved on a CUDA card. The family is checked against Hugging Face on a real checkpoint, and the image path was verified on this 0.8B",
		Tools: "not yet measured",
	},
	"qwen3_vl": {
		Name: "qwen3-vl-2b", Label: "Qwen3-VL 2B (reads images)", Repo: "Qwen/Qwen3-VL-2B-Instruct", Kind: "directory", Quant: "bf16",
		Bytes: 4266640306, SHA256: "63addcbf5897c00f3e11df9a9fe64d90bdb4d3114c2fe25b9039aff09bbd56cc",
		GoodFor: "box class M: reading screenshots, tables and documents on an 8 GB GPU box or a 16-32 GB Mac. Apache-2.0",
		Needs: "4.3 GB download (bf16, quantized to int4 on load: about 1.2 GB resident, an estimate) plus the vision tower: about 1.2 GB of float32 weights on the CPU, " +
			"about 1.6 GB reserved on a CUDA card. Measured on an RTX 2070 SUPER (2026-10-09, serve's defaults, the median of three timed requests): a new 896-pixel image's first token took " +
			"2.2 s with the DeepStack prefill on the GPU (it was 10.8 s on 2026-10-08, when that prefill ran on the CPU); on the CPU the tower alone takes 12-18 s. The family is checked against " +
			"Hugging Face on the real 2B, text and one image prompt; the GPU image prefill reads within a small margin of the CPU one overall and slightly farther in logits cosine on that 896-pixel image",
		Tools: "not yet measured",
	},
	"qwen2": {
		Name: "qwen2.5-coder-0.5b", Label: "Qwen2.5-Coder 0.5B", Repo: "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
		File: "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", Quant: "q4_k_m",
		Bytes: 491400064, SHA256: "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32",
		GoodFor: "code completion and small edits; the smallest checkpoint here that writes usable Go",
		Needs:   "~1 GB resident at --quant int4; runs on any laptop",
		// R11 (docs/measurements/cold-user-2026-09-06-nobara-pc.md): measured via `serve check` against this exact
		// checkpoint: "tools, OpenAI" passed (call get_weather({"city":"Paris"}) → result → answer in 2 turns), "tools,
		// harness-scale" (12-tool schema) SKIPPED ("model answered without calling the tool").
		Tools: "minimal schema: ok; harness-scale (12 tools): skip — too small (measured 2026-09-07 on an RTX 2070 SUPER, 8 GB)",
	},
	"phi3": {
		Name: "phi3-mini-4k", Label: "Phi-3 mini 4k", Repo: "microsoft/Phi-3-mini-4k-instruct-gguf",
		File: "Phi-3-mini-4k-instruct-q4.gguf", Quant: "q4",
		Bytes: 2393231072, SHA256: "8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef",
		GoodFor: "general instruction following at a size that still loads in seconds",
		Needs:   "~3 GB resident at --quant int4",
		// Not yet measured (R11 gate: never guessed). Run `serve check` against this checkpoint
		// and fill this in from that output, the way qwen2.5-coder-0.5b's line was.
		Tools: "not yet measured",
	},
	"granitemoehybrid": {
		Name: "granite-4.0-h-tiny", Label: "Granite 4.0-H Tiny", Repo: "ibm-granite/granite-4.0-h-tiny-GGUF",
		File: "granite-4.0-h-tiny-Q8_0.gguf", Quant: "q8_0",
		Bytes: 7390331328, SHA256: "3528ba7c7ece5cb9ea8b981f57577bae41d280c5753e1de8f3df4b03ac46d5b8",
		GoodFor: "a Mamba-2/attention hybrid MoE, if you want to exercise that path",
		// A registry-recommended entry cannot ship with a tokenizer decline (R8,
		// docs/measurements/cold-user-2026-09-06-nobara-pc.md): the tokenizer tier is stated here as well as in the runtime
		// banner, since this is the line a `pull`-before-you-load reader sees.
		Needs: "~8 GB resident at --quant int4; see docs/quantization.md on MoE and low-bit. " +
			"Tokenizer: pre=\"dbrx\", measured cl100k-shaped (tokenizer/gguf.go) — no PreTokenizerDecline",
		// Not yet measured (R11 gate: never guessed rather than extrapolated from a faster model's result): a full `serve
		// check` run was attempted and did not finish in a reasonable time on the box that tried, then a CPU-only staged
		// decode with sequential prefill.
		Tools: "not yet measured",
	},
	// R7 (docs/measurements/cold-user-2026-09-06-nobara-pc.md): Gemma-4-26B-A4B, the §B4/§B4.1 host↔VRAM C′-streaming
	// anchor, has a real official download: `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (Google's own QAT q4_0 GGUF).
	// sha256/bytes: HF API blobs=true on the real repo, cross-verified against a local copy
	// (~/models/gemma4-26b-gguf/gemma-4-26B_q4_0-it.gguf, byte count matches) via TestRegistry_digestsMatchLocalFiles,
	// as for gpt-oss-20b.
	"gemma4": {
		Name: "gemma-4-26b-a4b", Label: "Gemma 4 26B-A4B", Repo: "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
		File: "gemma-4-26B_q4_0-it.gguf", Quant: "q4_0",
		Bytes: 14439363584, SHA256: "3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d",
		GoodFor: "the 20-35B-class MoE this project has the most measurements on (docs/benchmarks.md): a 26B-A4B that does not fit an 8 GB card, kept fully GPU-resident via host↔VRAM expert streaming (the expert cache, -moe-cache-experts) rather than CPU-offloaded",
		Needs:   "~11.4 GB of int4 experts; does not fit an 8 GB card resident. Measured on an RTX 2070 SUPER (driver 595.91.07): 39.3 tok/s at ctx 2048 (median of three runs, 37.3–39.4), every expert kept on the GPU through host→VRAM streaming with the DMA overlap (docs/measurements/peer-sweep-2026-09-29.md cell c), at ~20.0 GiB peak host RSS — capacity-bound (PCIe host→VRAM streaming), not a kernel or MoE deficiency",
		// Not yet measured against `serve check`'s tools rows (R11 gate: never guessed). The checkpoint is multimodal and its
		// tool template is complete (chat/gemma4_tools.go), so the reason to run it is only that it is unmeasured.
		Tools: "not yet measured",
	},
	// R7 (docs/measurements/cold-user-2026-09-06-nobara-pc.md): gpt-oss-20b is the real 20B this family's description
	// claims validated (resident on an 8 GB card via -moe-cache-experts), so it is the large checkpoint the README's
	// "bigger than your GPU/RAM" examples can name. sha256/bytes are the repo's own git-lfs-recorded digest (HF API
	// blobs=true on ggml-org/gpt-oss-20b-GGUF), the same kind of source release-assets.yml's pinned model URLs use, not
	// re-hashed from a local 12 GB download.
	"gpt-oss": {
		Name: "gpt-oss-20b", Label: "gpt-oss 20B", Repo: "ggml-org/gpt-oss-20b-GGUF",
		File: "gpt-oss-20b-MXFP4.gguf", Quant: "mxfp4",
		Bytes: 12109566624, SHA256: "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
		GoodFor: "the 20-35B-class MoE this project actually validates and measures: too big to hold fully resident on an 8 GB GPU, which is the point — bring -moe-cache-experts or -stream-weights",
		Needs:   "~12 GB if loaded fully resident (native MXFP4); on an 8 GB card use -moe-cache-experts (CUDA resident-core + cached-experts, measured working, not just eligible — see this family's description above)",
		// Not yet measured against `serve check`'s tools rows (R11 gate: never guessed). The nearest evidence is
		// docs/integrations/claude-code.md's Qwen2.5-7B-Instruct measurement on a 25-tool schema, a different checkpoint:
		// a same-class result does not transfer across families.
		Tools: "not yet measured",
	},
}

// parityColumn renders a family's parity cell from its manifest entry: a short
// method label + argmax%/cosine_min for validated families with a numeric oracle,
// just the method label for purely qualitative gates (coherent-generation on a real
// model with no feasible oracle), and "pending" otherwise. Method labels:
//
//   - full-oracle / real-oracle / weight-diff: cosine vs a RELEASED model.
//   - tiny-oracle: cosine vs the family's tiny HF-seeded golden (every family's first
//     gate) — the strongest NUMERIC oracle when no released model is small enough to
//     diff (e.g. Llama 4 Scout is 109B / Q2_K-only). "tiny-golden+coherent" additionally
//     ran a real model qualitatively, rendered with a " +coherent" suffix so the cell
//     shows BOTH the tiny numeric proof and that real weights were exercised.
//   - shared-path (via X): an alias family riding X's already-validated forward AND
//     deps_hash. It carries NO metrics of its own — the numbers belong to X's run — so
//     the cell names the source family instead of printing a measurement this family
//     never took. Rendering it with X's numbers would read as a second oracle run.
func parityColumn(fam familyParity) string {
	if fam.Status != "validated" && fam.Status != "experimental" {
		return "pending"
	}
	// A sub-T3 row is rendered with an explicit marker so the matrix never reads as if a
	// tiny-golden gate were a released-checkpoint oracle. These are EXCLUDED from the
	// "supported" count the README cites (docs/parity-coverage-policy.md, TestParityManifest_methodTier).
	expPrefix := ""
	if fam.Status == "experimental" {
		expPrefix = "experimental: "
	}
	method := methodString(fam.Method)
	suffix := ""
	switch method {
	case "full-forward-oracle":
		method = "full-oracle"
	case "weightDiff":
		method = "weight-diff"
	case "real-model-oracle":
		method = "real-oracle"
	case "tiny-golden":
		method = "tiny-oracle"
	case "tiny-golden+coherent":
		method, suffix = "tiny-oracle", " +coherent"
	case "coherent-generation":
		return expPrefix + "coherent-gen" // qualitative real-model gate, no numeric oracle at all
	}
	if src, ok := strings.CutPrefix(method, "shared-path (via "); ok {
		return expPrefix + "shared-path: " + strings.TrimSuffix(src, ")") // metrics belong to the source family
	}
	var metrics struct {
		ArgmaxPct float64 `json:"argmax_pct"`
		CosineMin float64 `json:"cosine_min"`
	}
	_ = json.Unmarshal(fam.Metrics, &metrics)
	return fmt.Sprintf("%s%s %.1f%%/%.5f%s", expPrefix, method, metrics.ArgmaxPct, metrics.CosineMin, suffix)
}

// loadParityManifest reads the parity records (testdata/parity) for the matrix join.
func loadParityManifest() (*parityManifest, error) {
	raw, err := parityManifestJSON()
	if err != nil {
		return nil, err
	}
	var m parityManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

// moeColumn renders the MoE column from the resolved descriptor. Expert/top-k
// counts vary by checkpoint, so only the family-constant structure is printed.
// mergeColumn unions a derived column value into a group's cell when a family's
// aliases differ on it, joining distinct values with " ‖ " in first-seen
// (sorted-key) order. Used for the MoE column of a family that ships both a dense
// and a sparse variant under one Architecture.Name.
func mergeColumn(existing, add string) string {
	if slices.Contains(strings.Split(existing, " ‖ "), add) {
		return existing
	}
	return existing + " ‖ " + add
}

func moeColumn(a *darch.Architecture) string {
	if a.MoE == nil {
		return "dense"
	}
	if a.MoE.SharedIntermediateDim > 0 {
		return "sparse +shared"
	}
	return "sparse, no-shared"
}

// slidingWindowColumn renders the sliding-window column. all-layer vs interleave
// is distinguished by probing the resolved descriptor's per-layer global/local
// classification across [0, NumLayers): all-local = all-layer sliding (mistral),
// a global/local mix = interleave (gemma/gemma4/mellum/qwen3_5).
func slidingWindowColumn(a *darch.Architecture) string {
	if a.SlidingWindow == 0 {
		return "none"
	}
	nGlobal := 0
	for i := 0; i < a.NumLayers; i++ {
		if a.IsGlobalLayer(i) {
			nGlobal++
		}
	}
	switch {
	case nGlobal == 0:
		return "all-layer" // mistral
	case nGlobal == a.NumLayers:
		return "none" // degenerate
	default:
		return "interleave" // gemma/gemma4/mellum
	}
}

// ropeStyleColumn derives the RoPE style from the descriptor.
func ropeStyleColumn(a *darch.Architecture) string {
	switch {
	case a.LearnedPosEmbed:
		return "learned/none"
	case a.RoPEGlobalBase <= 0:
		return "none"
	case a.MRopeSection != nil:
		return "m-RoPE"
	case a.RotaryDim > 0 && a.RotaryDim < a.HeadDim:
		// The partial-ness is family-constant; the absolute dim is per-checkpoint.
		return "partial"
	case a.RoPELocalBase != a.RoPEGlobalBase:
		return "dual-base"
	default:
		return "full"
	}
}

// activationColumn renders the activation, marking the gated vs non-gated split.
func activationColumn(a *darch.Architecture) string {
	if a.NonGatedMLP {
		return a.Act.String() + " (non-gated)"
	}
	// Gated: SiLU→SwiGLU, GELU-tanh→GeGLU (the conventional names).
	switch a.Act {
	case darch.ActSiLU:
		return "SwiGLU"
	case darch.ActGeluTanh:
		return "GeGLU"
	default:
		return a.Act.String() + " (gated)"
	}
}

// normColumn renders norm kind + placement.
func normColumn(a *darch.Architecture) string {
	return a.Norm.String() + ", " + a.NormPlacement.String()
}

// gpuResidentEligible is the full truth the "GPU-resident" column claims: at least one real backend actually admits
// this arch (features.go's ResidentEligible, the same gate hardware_matrix_test.go's rows use, so the two generated
// docs cannot disagree about a family). decodeRunnerEligible() alone only answers "is the shape representable" and
// would let a family that no backend can run (through undeclared features, not shape) read "GPU-resident: yes".
func gpuResidentEligible(arch *darch.Architecture) bool {
	for _, be := range residentBackends {
		if ResidentEligible(arch, be) {
			return true
		}
	}
	return false
}

// buildMatrix resolves every registry key, groups aliases by resolved
// Architecture.Name, and returns the rows sorted deterministically (by coverage
// axis, then display name, then name). The second return is the list of any keys
// that failed to resolve.
func buildMatrix(t *testing.T) ([]capabilityRow, error) {
	t.Helper()
	// GPUResident derives from decodeRunnerEligible(arch). Pin EVERY residency env var it could read, so the generated
	// matrix is a property of the code alone: otherwise a dev/CI job with one exported fails the freshness check for an
	// unrelated reason, and `-update` bakes an env-on answer into the doc.
	//
	// Keep GOINFER_GEMMA4_RESIDENT pinned even though decodeRunnerEligible no longer reads it. The pin is what makes the
	// generator's independence CHECKED rather than assumed: if someone reintroduces the read, the matrix stays honest and
	// TestGemma4Admission_unconditional fails loudly, instead of the doc quietly acquiring an env-dependent answer.
	t.Setenv("GOINFER_GEMMA4_RESIDENT", "")
	t.Setenv("GOINFER_SSM_RESIDENT", "")
	keys := make([]string, 0, len(registry))
	for k := range registry {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	manifest, err := loadParityManifest()
	if err != nil {
		return nil, fmt.Errorf("load parity manifest: %w", err)
	}

	rows := map[string]*capabilityRow{} // by Architecture.Name
	for _, mt := range keys {
		cfg := representativeConfig(mt)
		if cfg == nil {
			return nil, fmt.Errorf("model_type %q has no representativeConfig", mt)
		}
		doc, ok := familyDocs[mt]
		if !ok {
			return nil, fmt.Errorf("model_type %q has no familyDoc", mt)
		}
		arch, _, err := resolveArchitecture(cfg)
		if err != nil {
			return nil, fmt.Errorf("model_type %q failed to resolve: %w", mt, err)
		}
		r, exists := rows[arch.Name]
		if !exists {
			parity := "pending"
			if fam, ok := manifest.Families[arch.Name]; ok {
				parity = parityColumn(fam)
			}
			sd, ok := siteDocs[arch.Name]
			if !ok {
				return nil, fmt.Errorf("family %q has no siteDoc (summary and tasks for goinfer.dev)", arch.Name)
			}
			r = &capabilityRow{
				Name:          arch.Name,
				DisplayName:   doc.DisplayName,
				OneLineDesc:   doc.OneLineDesc,
				Summary:       sd.Summary,
				Tasks:         sd.Tasks,
				CoverageAxis:  coverageAxis(arch),
				MoE:           moeColumn(arch),
				SlidingWindow: slidingWindowColumn(arch),
				QKNorm:        arch.QKNorm,
				RoPEStyle:     ropeStyleColumn(arch),
				Norm:          normColumn(arch),
				Activation:    activationColumn(arch),
				TiedLMHead:    arch.TiedLMHead,
				Loaders:       doc.Loaders,
				Modality:      doc.Modality,
				GPUResident:   gpuResidentEligible(arch),
				Parity:        parity,
				Checkpoint:    checkpointFor(arch.Name),
			}
			rows[arch.Name] = r
		} else {
			// A family whose aliases resolve to one Architecture.Name but differ in a
			// derived column (Gemma 4: the dense E-models + the 26B-A4B sparse MoE, both
			// arch.Name "gemma4") must report the union, not just the first alias's value
			// — else the row reads plain "dense" and hides the MoE variant. MoE is the
			// only column that varies within such a group (attention/norm/rope/residency
			// are identical dense vs MoE); merge it.
			r.MoE = mergeColumn(r.MoE, moeColumn(arch))
		}
		r.Aliases = append(r.Aliases, mt)
	}

	out := make([]capabilityRow, 0, len(rows))
	for _, r := range rows {
		slices.Sort(r.Aliases)
		out = append(out, *r)
	}
	slices.SortFunc(out, func(a, b capabilityRow) int {
		return cmp.Or(
			cmp.Compare(a.CoverageAxis, b.CoverageAxis),
			cmp.Compare(a.DisplayName, b.DisplayName),
			cmp.Compare(a.Name, b.Name),
		)
	})
	return out, nil
}

const matrixHeader = "<!-- GENERATED by go test ./decoder -run CapabilityMatrix -update — DO NOT EDIT -->"

func yn(b bool) string {
	if b {
		return "yes"
	}
	return "no"
}

// renderMarkdown renders the matrix as a Markdown doc grouped by coverage axis.
func renderMarkdown(rows []capabilityRow) []byte {
	var b strings.Builder
	b.WriteString(matrixHeader + "\n\n")
	b.WriteString("# goinfer capability matrix\n\n")
	b.WriteString("Generated from the `decoder` registry — the Go adapters are the single\n")
	b.WriteString("source of truth. Each row is one model family (model_type aliases that share\n")
	b.WriteString("an adapter are grouped). Per-checkpoint dims (hidden size, layer/expert\n")
	b.WriteString("counts) are intentionally excluded — they vary by checkpoint. Regenerate\n")
	b.WriteString("with `go test ./decoder -run CapabilityMatrix -update`.\n\n")
	b.WriteString("**Parity** shows each family's strongest validation as `method argmax%/cosine_min`: ")
	b.WriteString("`full-oracle`/`real-oracle`/`weight-diff` diff against a RELEASED model; ")
	b.WriteString("`tiny-oracle` against the family's tiny HF-seeded golden (used when no released ")
	b.WriteString("model is small enough to diff); a `+coherent` suffix means a real model also ran ")
	b.WriteString("qualitatively; `coherent-gen` is a real-model coherence check with no numeric ")
	b.WriteString("oracle; `shared-path: X` is an alias family riding X's oracle on the same forward ")
	b.WriteString("file and the same `deps_hash` (so it carries no metrics of its own — X's are the ")
	b.WriteString("measurement); `pending` is not yet recorded. Source: `testdata/parity/` (one record per family).\n\n")
	// Rendered from the constant the CLI and the server load with, so the matrix cannot disagree with them.
	b.WriteString("**Decision models.** A model with a trained decision head (`goinfer-chat decide --head`, ")
	b.WriteString("`goinfer-serve`'s `head=`) loads at `" + DecisionHeadQuant + "` unless a quant is chosen. ")
	b.WriteString("That is the default for decision models, from D6b's parity grading against the f32 reference ")
	b.WriteString("([record](measurements/decisions-d6b-2026-09/results.md)).\n\n")

	// Group by coverage axis, preserving the sorted order.
	axes := []string{}
	byAxis := map[string][]capabilityRow{}
	for _, r := range rows {
		if _, ok := byAxis[r.CoverageAxis]; !ok {
			axes = append(axes, r.CoverageAxis)
		}
		byAxis[r.CoverageAxis] = append(byAxis[r.CoverageAxis], r)
	}

	cols := "| Family | model_type(s) | MoE | Sliding window | QK-norm | RoPE | Norm | Activation | Tied head | Loaders | Modality | GPU-resident | Parity |\n"
	sep := "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"

	for _, axis := range axes {
		b.WriteString("## " + axis + "\n\n")
		for _, r := range byAxis[axis] {
			b.WriteString("> **" + r.DisplayName + "** — " + r.OneLineDesc + "\n\n")
		}
		b.WriteString(cols)
		b.WriteString(sep)
		for _, r := range byAxis[axis] {
			b.WriteString(fmt.Sprintf("| %s | `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n",
				r.DisplayName,
				strings.Join(r.Aliases, "`, `"),
				r.MoE,
				r.SlidingWindow,
				yn(r.QKNorm),
				r.RoPEStyle,
				r.Norm,
				r.Activation,
				yn(r.TiedLMHead),
				r.Loaders,
				r.Modality,
				yn(r.GPUResident),
				r.Parity,
			))
		}
		b.WriteString("\n")
	}
	return []byte(b.String())
}

// renderJSON renders the matrix as deterministic JSON (one object per family).
func renderJSON(rows []capabilityRow) ([]byte, error) {
	out, err := json.MarshalIndent(rows, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(out, '\n'), nil
}

func TestCapabilityMatrix(t *testing.T) {
	rows, err := buildMatrix(t)
	if err != nil {
		t.Fatalf("build matrix: %v", err)
	}

	md := renderMarkdown(rows)
	js, err := renderJSON(rows)
	if err != nil {
		t.Fatalf("render json: %v", err)
	}

	const mdPath = "../docs/capability-matrix.md"
	const jsPath = "../docs/capability-matrix.json"
	// pull/ embeds a BYTE COPY of the json (pull/registry.go's go:embed cannot reach ../docs), which
	// TestRegistry_embeddedMatrixMatchesTheDoc keeps in lockstep. -update writes it too: a regeneration that leaves the
	// copy behind goes red in CI.
	const pullJSPath = "../pull/capability-matrix.json"

	if *updateMatrix {
		if err := os.WriteFile(mdPath, md, 0o644); err != nil {
			t.Fatalf("write %s: %v", mdPath, err)
		}
		if err := os.WriteFile(jsPath, js, 0o644); err != nil {
			t.Fatalf("write %s: %v", jsPath, err)
		}
		if err := os.WriteFile(pullJSPath, js, 0o644); err != nil {
			t.Fatalf("write %s: %v", pullJSPath, err)
		}
		t.Logf("wrote %s, %s and its copy %s", mdPath, jsPath, pullJSPath)
		return
	}

	checkFresh := func(path string, want []byte) {
		got, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v (capability matrix stale — regenerate: go test ./decoder -run CapabilityMatrix -update)", path, err)
		}
		// stripCR so the comparison is EOL-agnostic — a Windows checkout stores the committed doc
		// as CRLF while `want` is always LF-generated. Applies to the .json as much as the .md: it
		// is generated text under the same gate, so it has the same exposure. (See stripCR in
		// hardware_matrix_test.go; .gitattributes pins both docs to eol=lf as the other half.)
		if !bytes.Equal(stripCR(got), want) {
			t.Fatalf("%s out of date — capability matrix stale — regenerate: go test ./decoder -run CapabilityMatrix -update", path)
		}
	}
	checkFresh(mdPath, md)
	checkFresh(jsPath, js)
}

// TestCapabilityMatrix_checkpointLabels: a checkpoint's page is titled by its label, so a checkpoint without one (or a
// label that is only its short name again) would title the page with an identifier.
func TestCapabilityMatrix_checkpointLabels(t *testing.T) {
	for fam, c := range recommendedCheckpoints {
		if strings.TrimSpace(c.Label) == "" {
			t.Errorf("%s: checkpoint %q has no label", fam, c.Name)
		}
		if c.Label == c.Name {
			t.Errorf("%s: label %q is the short name verbatim; write it as a person would", fam, c.Label)
		}
	}
}

// TestCapabilityMatrix_siteDocsAreUsable: the site builds its filters and its "what hasn't been shown" text from these,
// so an empty summary, an unknown task tag, or a table entry that names no family must fail here, not on the site.
func TestCapabilityMatrix_siteDocsAreUsable(t *testing.T) {
	rows, err := buildMatrix(t)
	if err != nil {
		t.Fatalf("build matrix: %v", err)
	}
	have := map[string]bool{}
	for _, r := range rows {
		have[r.Name] = true
		if len(strings.TrimSpace(r.Summary)) < 20 {
			t.Errorf("family %q: summary %q is missing or too short to say anything", r.Name, r.Summary)
		}
		if strings.HasSuffix(strings.TrimSpace(r.Summary), "  ") || strings.Contains(r.Summary, "\n") {
			t.Errorf("family %q: summary must be one clean line", r.Name)
		}
		if len(r.Tasks) == 0 {
			t.Errorf("family %q: no tasks", r.Name)
		}
		for _, tk := range r.Tasks {
			if !siteTasks[tk] {
				t.Errorf("family %q: task %q is not one of chat, code, vision", r.Name, tk)
			}
		}
	}
	for name := range siteDocs {
		if !have[name] {
			t.Errorf("siteDocs has an entry for %q, which is no family in the matrix", name)
		}
	}
}

// TestCapabilityMatrix_CoverageComplete asserts every registry key has both a representativeConfig and a familyDoc,
// so adding a family without these fails CI.
func TestCapabilityMatrix_CoverageComplete(t *testing.T) {
	for mt := range registry {
		if representativeConfig(mt) == nil {
			t.Errorf("model_type %q has no representativeConfig", mt)
		}
		if _, ok := familyDocs[mt]; !ok {
			t.Errorf("model_type %q has no familyDoc", mt)
		}
	}
}

// checkpointFor returns the recommended checkpoint for a family, or nil. Split out so the row
// builder reads as data and the map stays the single place an entry is added.
func checkpointFor(family string) *recommendedCheckpoint {
	if c, ok := recommendedCheckpoints[family]; ok {
		return &c
	}
	return nil
}
