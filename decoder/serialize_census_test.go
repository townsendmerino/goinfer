package decoder

// THE SILENT-DROP CENSUS: does a .giw round-trip preserve every per-layer field the loader populated? Generic over the
// struct, not over a remembered list.
//
// WHY THIS EXISTS. `canSerialize` is a hand-maintained blocklist of families the writer cannot express, and it drifts:
// gpt_oss was once accepted while AttnSinks went 8 -> 0 and the bundle LOADED CLEAN (silent wrong answers), and laguna
// was accepted and then rejected by the reader at load. Adding a field to LayerWeights and forgetting serialize.go
// produces no error anywhere, and the gate meant to catch that (TestCanSerialize_refusesUnrepresentable) asks only "is
// this family on the list?", which is the same memory that failed.
//
// So this test asks the struct: populate a model, serialize, load, and compare every field of LayerWeights by reflection
// (populated reads slice, pointer and WeightMat fields; a scalar, bool or map field is not compared). A field that was
// non-empty and comes back empty is a silent drop, whatever family introduced it. Refused families are skipped: refusing
// is a correct answer, silently dropping is not. It runs on committed tiny fixtures only: no assets, no GPU, no network.

import (
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

// populated reports whether a LayerWeights field holds anything, for the kinds this struct uses.
// Exported WeightMat fields are measured by Rows(); unexported sub-struct pointers (delta, qattn,
// mla, mamba) only by nil-ness, since reflect forbids Interface() on values reached through an
// unexported field — nil-ness is exactly the check that matters for them anyway.
func populated(v reflect.Value) (bool, int) {
	switch v.Kind() {
	case reflect.Slice:
		return v.Len() > 0, v.Len()
	case reflect.Pointer:
		return !v.IsNil(), 1
	case reflect.Struct:
		if v.CanInterface() && v.CanAddr() {
			if m, ok := v.Addr().Interface().(*linalg.WeightMat); ok {
				return m.Rows() > 0, m.Rows()
			}
		}
		return false, 0
	}
	return false, 0
}

// censusList is the fixture set this census round-trips. See the completeness gate below.
var censusList = []string{
	"testdata/laguna-xs2-tiny", "testdata/qwen3_5-tiny", "testdata/internlm2-tiny",
	"testdata/internlm3-tiny", "testdata/laguna-m1-tiny", "testdata/laguna-xs21-tiny",
	"testdata/gptoss_tiny.gguf",
	"../testdata/deepseek-tiny", // MLA (q-LoRA + latent KV)
	"../testdata/kimi-tiny",     // MLA, the 384-expert shape
	"../testdata/granite-tiny",  // Mamba-2 + attention hybrid
	"../testdata/nemotron-tiny", // Mamba-2, single-op-per-block
	"../testdata/nemotron3nano-tiny",
	"../testdata/llama4-tiny", // iRoPE + dense/MoE interleave
	"../testdata/glm-tiny", "../testdata/mixtral-tiny", "../testdata/phi3-tiny",
	"../testdata/cohere-tiny", "../testdata/qwen35-tiny", "../testdata/qwen3next-tiny",
	"../testdata/gemma4-moe-tiny", "../testdata/tiny-qwen2-moe",
	// lfm2-tiny covers the conv mixer (shortConv) that serialize.go once dropped entirely (TestLFM2_serializeRoundTripsTheConvMixer).
	"../testdata/lfm2-tiny", "../testdata/cohere2-tiny", "../testdata/gemma3-vl-tiny",
	"../testdata/gemma4-dense-twogeom-tiny", "../testdata/gemma4-moe-kv-tiny", "../testdata/gemma4-moe-kv-tiny32",
	"../testdata/gemma4-moe-unified-tiny", "../testdata/glm-tiny-bias",
	"../testdata/glm-tiny.gguf", "../testdata/qwen25vl-tiny", "testdata/qwen3_5_moe-tiny",
	"../testdata/qwen3asr-tiny", // S14.3: Qwen3-ASR's decoder in the real checkpoint layout (thinker.*, nested config)
	"../testdata/voxtral-tiny",  // S14.4b: Voxtral's text decoder in the real checkpoint layout (language_model.*, nested text_config, untied head, head_dim != hidden/heads)
	// llama-tiny: the plain `llama` arch has no other tiny fixture (only goldens and the gitignored llama3.2-1b /
	// tinyllama-awq / tinyllama-gptq, none tiny). the llama_tiny pin script (refforward's docs/anchors.md) regenerates it.
	"../testdata/llama-tiny",
	// qwen3moe-tiny / granite-dense-tiny: QK-norm + MoE with no shared expert, and llama + scalar multipliers; no other
	// censused fixture exercises either combination.
	"../testdata/qwen3moe-tiny", "../testdata/granite-dense-tiny",
	// ministral3-tiny: AttnTempBeta/AttnTempOrigMaxPos are per-Architecture scalars, not per-layer state, so this repeats the
	// llama field set every dense fixture covers; listed per the census's own default.
	"../testdata/ministral3-tiny",
	// qwen3vlmoe-tiny: qwen3_moe's fused experts, loaded from the 4.57 layout, plus the m-RoPE section.
	"../testdata/qwen3vlmoe-tiny",
	// smollm3-tiny: layerNoPE is a per-layer function, not per-layer state, so this is the generic dense field set; listed
	// per the census's own default.
	"../testdata/smollm3-tiny",
	// glm-ocr-tiny: the pairwise rotation flag (ropeInterleave) and the m-RoPE sections are the per-Architecture fields a
	// GIW round trip could drop.
	"../testdata/glm-ocr-tiny",
	// mistral-tiny-window: SlidingWindow is the per-Architecture field a GIW round trip could drop. Its weights are
	// committed despite the *.safetensors ignore, so Load can open it on a fresh checkout.
	"../testdata/mistral-tiny-window",
	// olmo3-tiny: NormPostOnly (no pre-norm) and QKNormWhole (whole-vector QK-norm) are per-Architecture scalars that change
	// layer structure, not per-layer state; listed per the census's own default.
	"../testdata/olmo3-tiny",
	// olmo_hybrid-tiny: mixed NormPlacement per layer kind on top of the DeltaNet state qwen35-tiny already round-trips;
	// listed per the census's own default.
	"../testdata/olmo_hybrid-tiny",
	"testdata/olmicro-tiny",
	// bailing_hybrid-tiny: a third hybrid-cache shape (KDA's per-head conv-window triple + matrix state, alongside MLA's
	// latent cache on the same family's other layers); listed per the census's own default.
	"../testdata/bailing_hybrid-tiny",
	// spark2-5-tiny: the fused q_k_v_proj split (buildSpark25Weights) and the generic
	// (non-MLA) sigmoid attention-output gate (GProj under Architecture.AttnGate/GateSigmoid, not the MLA-only
	// GatedAttentionProjGranularity path laguna/bailing_hybrid exercise) are real per-layer state no other censused
	// fixture covers.
	"testdata/spark2-5-tiny",
	// gemma1-tiny / gemma2-tiny: Gemma 1's Pre2 + (1+w) RMSNorm + MQA and Gemma 2's Sandwich4 without QK-norm, sliding/full
	// alternating, both softcaps; and their GGUF copies, whose loader derives what the file omits.
	"../testdata/gemma1-tiny", "../testdata/gemma2-tiny", "../testdata/gemma1-tiny.gguf", "../testdata/gemma2-hd-tiny.gguf",
	// flint-tiny: generic-path AttnSinks (LayerWeights.AttnSinks on a non-gptoss family) +
	// per-layer NoPE + dense prefix + sigmoid-routed MoE + ungated shared expert.
	"../testdata/flint-tiny",
	// inkling2-loop-tiny: Inkling2Head, Inkling2LayerWeights (clips, rel bias, convs, depth-mix queries, loop controllers),
	// and physical-layer deduplication across loop visits.
	"testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf",
	// qwen4-moe-tiny: Qwen4Head (4-stream gated residual hyper-connections, QSA indexer, PLE n-gram embedding).
	"testdata/qwen4-moe-tiny",
	// aion-instruct-tiny: pre-norm GQA with per-head QK-norm, irregular sliding/full layer_types, per-layer-type YaRN RoPE.
	"testdata/aion-instruct-tiny",
	// lfm3-tiny: tri-hybrid conv + sliding/full GQA, head-wise sigmoid gate, zero-tail partial RoPE, sandwich norms.
	"testdata/lfm3-tiny",
	// minicpm5-moe-tiny: GLM-4-MoE-style sparse MoE + first_k_dense_replace + sigmoid attention output gate fused in q_proj.
	"testdata/minicpm5-moe-tiny",
	// muse-glimmer-tiny: weightless embed & QK RMSNorm, 4-norm centered sandwich with post_norm_eps, 3:1 sliding/NoPE full, sigmoid attn gate, output_multiplier + final softcap.
	"testdata/muse-glimmer-tiny",
	// nanbeige-tiny: looped Llama (2 physical layers x 2 loops = 4 visits, FinalNorm between loops).
	"testdata/nanbeige-tiny",
	// glm4-tiny: Sandwich4 RMSNorm, fused gate_up, QKV bias, 50% partial pairwise RoPE.
	"testdata/glm4-tiny",
	// exaone4-tiny: NormPostOnly, per-head QK-norm, 3:1 sliding + NoPE full attention.
	"testdata/exaone4-tiny",
	// olmo2-tiny: NormPostOnly, whole-vector QK-norm, full attention with standard RoPE.
	"testdata/olmo2-tiny",
	// starcoder2-tiny: LayerNorm with biases, GQA, sliding window, QKV/O/MLP biases, non-gated GELU-tanh MLP.
	"testdata/starcoder2-tiny",
	// granitemoe-tiny: pure GQA + routed SwiGLU MoE + Granite multipliers (no Mamba, no shared expert).
	"testdata/granitemoe-tiny",
	// gpt-bigcode-tiny: LayerNorm, learned pos, MQA fused c_attn, non-gated GELU-tanh MLP.
	"testdata/gpt-bigcode-tiny",
	// qwen1-tiny: RMSNorm, MHA fused c_attn with bias, NeoX RoPE, SwiGLU (w2 gate, w1 up).
	"testdata/qwen1-tiny",
	// Wave 4 modern dense families: arcee (non-gated ReLU²), seed_oss (QKV bias), ernie4_5 & helium (pairwise RoPE).
	"testdata/arcee-tiny",
	"testdata/seed-oss-tiny",
	"testdata/ernie4-5-tiny",
	"testdata/helium-tiny",
	// Wave 7 dense families: stablelm (LayerNorm+bias+partial RoPE), olmo (parameter-free LayerNorm), hunyuan_v1_dense (post-RoPE QK-norm).
	"testdata/stablelm-tiny",
	"testdata/olmo-tiny",
	"testdata/hunyuan-dense-tiny",
	// Wave 9 MoE + dense families: olmoe, dots1, glm, hunyuan_v1_moe.
	"testdata/olmoe-tiny",
	"testdata/dots1-tiny",
	"testdata/glm1-tiny",
	"testdata/hunyuan-moe-tiny",
}

// censusExcluded names a committed model fixture the census deliberately does NOT round-trip, with the reason. Every
// fixture must be in censusList or here (TestSerializeCensus_everyFixtureIsListedOrExcluded).
//
// A list nobody checks is the defect this test was built to replace: the census's first fixture list was hand-maintained
// too and missed lfm2-tiny, so the census reported green over a family whose conv mixer serialize.go dropped entirely.
// Discovery plus an explicit exclusion is what makes the list a decision instead of a memory. The reasons here are COST,
// not judgement: the census loads, serializes and greedy-decodes every fixture, and the listed ones together take well
// under a second.
var censusExcluded = map[string]string{
	"gpt2":                   "529 MB — the real GPT-2, not a tiny fixture. Its per-layer fields are the generic dense set every *-tiny fixture here covers, and its distinctive state (learned PosEmbed) is MODEL-level, which this per-layer census does not reflect over at all.",
	"gemma4-dense-scaled":    "449 MB. gemma4's per-layer state (PLE, the dense‖MoE sub-block, two-geometry head dims) is covered by four other gemma4 fixtures on the list.",
	"mellum-mellum2-slice":   "4.0 GB — a real-weight 4-layer slice. Measured: still running after 90s while all 29 listed fixtures together take 0.27s. mellum's per-layer fields are the generic set.",
	"mellum21-config":        "a config.json and generation_config.json ONLY (the real Mellum2.1 files, no weights) — decoder.Load cannot build LayerWeights from it, so there is nothing to census. Its test is TestMellum21_configResolves; the weights-bearing mellum coverage is the real-checkpoint gates.",
	"siglip-tiny":            "a vision encoder, not a decoder — Load refuses it, so there are no LayerWeights to census.",
	"glm-ocr-vision-tiny":    "a GLM-OCR vision encoder (the S2 tower fixture), not a decoder — decoder.Load never builds LayerWeights from it, same as siglip-tiny and gemma4-vision-tiny. Its gates are multimodal/grid_towers and the Metal and CUDA tower tests.",
	"gemma4-vision-tiny":     "a vision encoder (Gemma4VisionModel), not a decoder — same as siglip-tiny: no LayerWeights to census.",
	"pixtral-projector-tiny": "a Mistral 3 multimodal projector alone (the S10 Pixtral fixture: RMSNorm, patch merger, two linears; no text model, no tower), not a decoder — no LayerWeights to census, same as qwen3vl-vision-tiny. Its gate is multimodal/pixtral_test.go, which reads the weights from its golden.",
	"qwen3vl-vision-tiny":    "a Qwen3-VL vision tower with DeepStack (the S10 fixture: vision_config only, no text model), not a decoder — no LayerWeights to census, same as glm-ocr-vision-tiny. Its gates are metal/grid_vision_deepstack_test.go and the serve Qwen3-VL tests.",
	"whisper-tiny-rand":      "a Whisper encoder (WhisperForConditionalGeneration weights, random-init; the G-S14d fixture), loaded by aikit's audio package (audio.LoadWhisperEncoder), never by decoder.Load — no LayerWeights to census, same as gemma4-audio-tiny. Its gate is multimodal/whisper_encoder_test.go.",
	"whisper-tiny-ts":        "a Whisper encoder-decoder with the real vocabulary layout in miniature (3,110 ids; the G-S14g/h fixture for timestamps, long-form and the decode policy), loaded by internal/runtime/whisper (whisper.Load, audio.LoadWhisperEncoder), never by decoder.Load — no LayerWeights to census, same as whisper-tiny-rand. Its gates are internal/runtime/whisper/timestamps_test.go and policy_test.go.",
	"gemma4-audio-tiny":      "an audio encoder (Gemma4AudioModel, gemma4_audio), loaded by aikit's audio package, never by decoder.Load — no LayerWeights to census, same as gemma4-vision-tiny. Its gate is embeddinggemma2/audio_tiny_test.go.",
	"embeddinggemma2-tiny":   "a bidirectional text encoder (EmbeddingGemma 2), loaded by the embeddinggemma2 package, never by decoder.Load — so no LayerWeights to census and no .giw to round-trip. Its own gates are embeddinggemma2/model_test.go.",
	"llama-attnfa-tiny":      "plain llama arch, same per-layer field set llama-tiny already covers (GQA, SwiGLU, RMSNorm) — it differs only in geometry (hidden_size 512, head_dim 128, vs llama-tiny's 64/16), chosen to clear Metal's canUseAttnFA hd==128 dispatch guard. Its job is metal/snapshot_golden_test.go's attention_fa coverage, not this census.",
	"llama-fastprefill-tiny": "plain llama arch, the per-layer field set llama-tiny already covers; it differs only in geometry (hidden_size 128, head_dim 64, a 1024-position window), chosen so the GPU self-test's long probe takes CUDA's fast prefill levers. Its job is decoder/selftest_gpu.go's probe, not this census.",
	"qwen35vl-tiny":          "a Qwen3_5ForConditionalGeneration fixture (P8a): a 4-layer qwen3_5_text decoder (3 linear_attention + 1 full_attention, hidden 64) plus a `visual.*` vision tower. The decoder half has exactly the per-layer field set qwen3_5-tiny already covers (Gated DeltaNet + gated attention), and the tower is an encoder — no LayerWeights to census, same as siglip-tiny and gemma4-vision-tiny. Its job is the P8a image-seam and tower tests, not this census.",
	"gemma2-hd-tiny":         "gemma2-tiny with query_pre_attn_scalar == head_dim, the rule a GGUF can express (its .gguf copy is on the list); the same per-layer fields as gemma2-tiny, which is on the list.",
	"qwen3_5-tiny-normw":     "qwen3_5-tiny with a random final-norm weight and every other tensor identical (a frozen fixture, D2). The final norm is MODEL-level state, which this per-layer census does not reflect over; its per-layer fields are exactly qwen3_5-tiny's, which is on the list.",
	"qwen3moe-tiny-k3":       "same qwen3_moe field set qwen3moe-tiny already covers — it differs only in num_experts_per_tok (3 vs 2), needed because float addition of exactly 2 terms is exactly commutative, so a k=2 fixture cannot catch an accumulation-order regression. Its job is cuda/moe_expert_major_test.go's bit-identity gate, not this census.",

	// The Linux box's nine local drops (549 MB to 17 GB), recorded as decisions rather than re-reported every run. Two
	// reasons apply to all of them:
	//
	//  1. COST. The census's design point is that every listed fixture together runs cheaply enough for every CI; the
	//     smallest of these is 549 MB.
	//  2. NO NEW FIELDS. Eight of the nine are an architecture the census already round-trips, and the field set it
	//     compares is a function of the ARCHITECTURE. A second gemma4 or a third laguna adds bytes, not coverage.
	//
	// The ninth is different: llama3.2-1b, tinyllama-awq and tinyllama-gptq are the only fixtures for the
	// plain `llama` arch besides llama-tiny, and none is tiny.
	"gptoss120-slice":        "8.7 GB; gpt_oss is round-tripped by decoder/testdata/gptoss_tiny.gguf, same arch, same field set.",
	"laguna-xs2-slice":       "5.7 GB; laguna is round-tripped by laguna-xs2-tiny, laguna-xs21-tiny and laguna-m1-tiny.",
	"laguna-xs21-slice":      "5.7 GB; same arch as the three laguna tiny fixtures already censused.",
	"qwen3next-q3next-slice": "17 GB, the largest fixture on any machine here; qwen3_next is round-tripped by qwen3next-tiny.",
	"gemma4-moe-scaled":      "1.9 GB; gemma4_text is round-tripped by four gemma4 tiny fixtures already.",
	"gemma-3-270m":           "549 MB; gemma3 is round-tripped by gemma3-vl-tiny.",
	"llama3.2-1b":            "2.4 GB. It is a REAL llama checkpoint, not a tiny fixture — the census gets the llama arch from llama-tiny instead.",
	"tinyllama-awq":          "731 MB. The AWQ loader has no tiny fixture and no census coverage; not paid for at this size.",
	"tinyllama-gptq":         "733 MB. The GPTQ loader has no tiny fixture and no census coverage; not paid for at this size.",
}

func TestSerializeCensus_noSilentFieldDrop(t *testing.T) {
	// Both fixture roots: decoder/testdata holds the families brought up in this package, and the
	// repo-root testdata holds the older ones. The MLA and Mamba-2 families live in the latter, and
	// they are the whole point of the v6 tail — a census that could not reach them would have
	// "passed" while the new code went unexercised.
	fixtures := censusList
	checked := 0
	for _, fx := range fixtures {
		path := fx
		if _, err := os.Stat(path); err != nil {
			continue
		}
		t.Run(filepath.Base(fx), func(t *testing.T) {
			m, err := Load(path, Options{})
			if err != nil {
				t.Skipf("load: %v", err)
			}
			defer m.Close()
			if e := giwcodec.CanSerialize(m.w.Arch); e != nil {
				t.Skipf("refused (a correct answer): %v", e)
			}
			blob, err := SerializeWeights(m.w, "census")
			if err != nil {
				t.Fatalf("serialize: %v", err)
			}
			w2, err := LoadSerializedWeights(blob)
			if err != nil {
				// A family the writer accepts but the reader cannot load is also a defect — it
				// hands the user an artifact that fails only later.
				t.Fatalf("canSerialize ACCEPTED this family but the bundle does not load: %v", err)
			}
			checked++
			// DECODE IDENTITY, not just field presence: a field can survive a round trip and still be wrong (restored at the wrong
			// offset, or without a sibling it depends on). Greedy-decoding both models and requiring the SAME tokens is what turns
			// "the tail is written" into "the model that comes back is the model that went in".
			m2, err := NewModel(w2, "cpu")
			if err != nil {
				t.Fatalf("new model from round-tripped weights: %v", err)
			}
			prompt := []int{1, 2, 3, 4, 5, 6, 7, 8}
			a, b := greedyN(t, m, prompt, 6), greedyN(t, m2, prompt, 6)
			if !slicesEqualInt(a, b) {
				t.Errorf(".giw round-trip CHANGED THE DECODE:\n direct:     %v\n round-trip: %v", a, b)
			}
			lt := reflect.TypeOf(m.w.Layers[0])
			for li := range m.w.Layers {
				if li >= len(w2.Layers) {
					t.Fatalf("round-trip lost layer %d", li)
				}
				before := reflect.ValueOf(&m.w.Layers[li]).Elem()
				after := reflect.ValueOf(&w2.Layers[li]).Elem()
				for f := range lt.NumField() {
					name := lt.Field(f).Name
					hadIt, n := populated(before.Field(f))
					hasIt, _ := populated(after.Field(f))
					if hadIt && !hasIt {
						t.Errorf("SILENT DROP: layer %d field %s was populated (%d) and is empty "+
							"after a .giw round-trip — serialize.go does not write it, and nothing "+
							"else would have told you", li, name, n)
					}
				}
			}
		})
	}
	if checked == 0 {
		t.Skip("no representable fixture available")
	}
	t.Logf("censused %d representable fixture(s) field-by-field", checked)
}

// EVERY TRACKED FIXTURE IS LISTED OR EXPLICITLY EXCLUDED. The census is only as complete as its hand-maintained fixture
// list. This walks both testdata roots, treats an entry with a config.json (or a .gguf/.giw file) as a model fixture,
// and requires each to be censused or excluded with a written reason. It is a stat plus one `git ls-files`, not a load,
// so it costs nothing and cannot be the reason someone trims the list.
//
// TRACKED, not "present" and not "committed": most fixture checkpoints are GITIGNORED local drops, so a rule over what is
// present fails on any machine with extras (an override habit rather than a gate), and exclusions naming large untracked
// fixtures read as STALE on CI. Tracked is the scope that is the same everywhere, and a real one: a new family's tiny
// fixture gets committed (as lfm2-tiny was), so the defect this gate exists for is inside the blocking set.
//
// An untracked fixture that is present and unlisted is REPORTED, never asserted on: it may be worth adding or it may be
// somebody's scratch copy, and this test cannot tell.
func TestSerializeCensus_everyFixtureIsListedOrExcluded(t *testing.T) {
	tracked, gitOK := trackedFixtureNames()
	if !gitOK {
		// NOT a skip that hides: without git the scope cannot be established, and asserting over
		// "whatever is on this disk" is the rule that just failed on two machines.
		t.Skip("git ls-files unavailable — the tracked set cannot be established")
	}
	listed := map[string]bool{}
	for _, p := range censusList {
		listed[filepath.Base(p)] = true
	}
	found, untrackedExtra := map[string]bool{}, []string{}
	for _, root := range []string{"testdata", "../testdata"} {
		ents, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, e := range ents {
			name := e.Name()
			if strings.HasPrefix(name, ".") {
				continue // scratch by convention; the box carries three
			}
			switch {
			case e.IsDir():
				if _, err := os.Stat(filepath.Join(root, name, "config.json")); err != nil {
					continue // a golden dir, a tokenizer fixture: not a model
				}
			case strings.HasSuffix(name, ".gguf"), strings.HasSuffix(name, ".giw"):
			default:
				continue
			}
			found[name] = true
			reason, excluded := censusExcluded[name]
			switch {
			case listed[name] && excluded:
				t.Errorf("%s is both censused and in censusExcluded — the two disagree about "+
					"whether this fixture is covered", name)
			case listed[name]:
			case excluded && strings.TrimSpace(reason) == "":
				t.Errorf("%s is in censusExcluded with an EMPTY reason", name)
			case excluded:
			case !tracked[name]:
				untrackedExtra = append(untrackedExtra, name)
			default:
				t.Errorf("TRACKED model fixture %s is in neither censusList nor censusExcluded. "+
					"An unlisted fixture is a family this census does not speak for, and that is "+
					"exactly how serialize.go came to drop LFM2's entire conv mixer while this "+
					"test reported green over 21 other families (audit-2026-09-02 C-03).", name)
			}
		}
	}
	if len(found) == 0 {
		t.Fatal("no model fixture found under either testdata root — the scan is broken, and a " +
			"broken scan makes this gate pass over nothing")
	}
	nTracked := 0
	for name := range found {
		if tracked[name] {
			nTracked++
		}
	}
	if nTracked == 0 {
		t.Fatal("no TRACKED fixture found — this gate asserted over nothing")
	}
	unverifiable := 0
	for name := range censusExcluded {
		switch {
		case found[name]:
		case tracked[name]:
			t.Errorf("censusExcluded names %q, which is TRACKED and absent — a stale exemption "+
				"reads as a fixture somebody considered", name)
		default:
			// Gitignored and not on this machine. Absence is not evidence: a fresh clone has
			// almost none of these. Counted, not asserted on.
			unverifiable++
		}
	}
	slices.Sort(untrackedExtra)
	t.Logf("%d fixture(s) present here, %d of them tracked (the asserted scope); %d exclusion(s), "+
		"%d naming gitignored fixtures absent here", len(found), nTracked, len(censusExcluded), unverifiable)
	if len(untrackedExtra) > 0 {
		t.Logf("untracked and unlisted, reported only — add them to censusList if they are real "+
			"fixtures rather than local scratch: %s", strings.Join(untrackedExtra, " "))
	}
}

// trackedFixtureNames returns the basenames git tracks under either testdata root, and whether the
// question could be answered at all. Fixture checkpoints are mostly gitignored, so "absent" and
// "deleted" are only distinguishable for a tracked path.
func trackedFixtureNames() (map[string]bool, bool) {
	out, err := exec.Command("git", "ls-files", "testdata", "../testdata").Output()
	if err != nil {
		return nil, false
	}
	names := map[string]bool{}
	for line := range strings.SplitSeq(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		// testdata/<name>/config.json -> <name>; testdata/<name>.gguf -> <name>.gguf
		parts := strings.Split(line, "/")
		for i, p := range parts {
			if p == "testdata" && i+1 < len(parts) {
				names[parts[i+1]] = true
				break
			}
		}
	}
	return names, len(names) > 0
}
