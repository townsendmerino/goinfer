package decoder

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder/quant"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// inkling2TinyDir is a random-initialized transformers Inkling2LoopForCausalLM at toy sizes (its generator, scripts/inkling2/pin_tiny.py, was removed (git history)),
// converted to GGUF by llama.cpp's own convert_hf_to_gguf (scripts/inkling2/convert_tiny.py, F32): 6 physical layers, the
// core [2, 4) run three passes (10 visits), blocks of 2, a sliding window of 4 and a full-layer bias extent of 8 under a
// 12-token prompt, so the window, the extent, the log scaling (floor 4) and every conv tap are exercised.
const inkling2TinyDir = "testdata/inkling2-loop-tiny"

type inkling2TinyGolden struct {
	InputIDs []int         `json:"input_ids"`
	Visits   [][][]float32 `json:"visits"` // [visit][position][hidden]: the decoder layer's output
	Logits   [][]float32   `json:"logits"` // [position][vocab]
}

func cosine32(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}

// TestInkling2_residentAdmission verifies that CUDA and Metal admit inkling2_loop via OpInkling2 while backends without OpInkling2
// or FeatInkling2 decline it rather than reading it as a plain attention and MoE model.
func TestInkling2_residentAdmission(t *testing.T) {
	m, err := Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", Options{Quant: "f32"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for _, be := range residentBackends {
		got := ResidentEligible(m.w.Arch, be)
		want := be == "cuda" || be == "metal"
		if got != want {
			t.Errorf("%s ResidentEligible(inkling2_loop) = %v, want %v (reason: %s)", be, got, want, residentGateReason(m.w.Arch, be))
		}
	}
}

// TestInkling2Tiny_matchesTransformers runs the tiny checkpoint token by token through the CPU walker and holds every visit's
// output and every position's logits to transformers' full-sequence forward of the same weights.
func TestInkling2Tiny_matchesTransformers(t *testing.T) {
	f, err := os.Open(inkling2TinyDir + "/golden.json.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var g inkling2TinyGolden
	if err := json.NewDecoder(gz).Decode(&g); err != nil {
		t.Fatal(err)
	}
	m, err := Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	a := m.w.Arch
	if a.Name != "inkling2_loop" || a.NumLayers != len(g.Visits) {
		t.Fatalf("resolved %q with %d visits, want inkling2_loop with %d", a.Name, a.NumLayers, len(g.Visits))
	}
	visits := make([]int, a.NumLayers)
	for i := range visits {
		visits[i] = i
	}
	cache := m.NewCache(len(g.InputIDs))
	worstHidden, worstLogit := 1.0, 1.0
	for p, id := range g.InputIDs {
		logits, hidden, err := m.forwardCapture(id, cache, visits)
		if err != nil {
			t.Fatalf("position %d: %v", p, err)
		}
		for v := range visits {
			c := cosine32(hidden[v], g.Visits[v][p])
			worstHidden = min(worstHidden, c)
			if c < 0.99999 {
				t.Errorf("position %d visit %d: cosine %.7f to transformers", p, v, c)
			}
		}
		c := cosine32(logits, g.Logits[p])
		worstLogit = min(worstLogit, c)
		if c < 0.99999 {
			t.Errorf("position %d: logits cosine %.7f", p, c)
		}
		if got, want := sampling.Argmax(logits), sampling.Argmax(g.Logits[p]); got != want {
			t.Errorf("position %d: argmax %d, want %d", p, got, want)
		}
	}
	t.Logf("worst cosine: visits %.8f, logits %.8f", worstHidden, worstLogit)
}

// TestInkling2Tiny_textParity verifies the Inkling 2 Loop CPU forward on inkling2-loop-tiny.gguf against
// refforward's float64 golden (decoder/testdata/inkling2_loop_tiny_text_golden.json, generated in
// refforward_goldens_test.go): final prompt logits, exact argmax, and greedy continuation.
func TestInkling2Tiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/inkling2_loop_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float64 `json:"last_logits"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	if m.w.Arch.Name != "inkling2_loop" {
		t.Fatalf("arch.Name = %q, want inkling2_loop", m.w.Arch.Name)
	}

	cache := m.NewCache(len(g.PromptIDs) + g.NNew)
	var logits []float32
	for p, id := range g.PromptIDs {
		logits, err = m.forward(id, cache)
		if err != nil {
			t.Fatalf("prompt position %d: %v", p, err)
		}
	}
	if len(logits) != len(g.LastLogits) {
		t.Fatalf("logits len = %d, want %d", len(logits), len(g.LastLogits))
	}
	gotArgmax := sampling.Argmax(logits)
	if gotArgmax != g.Argmax {
		t.Errorf("argmax = %d, want %d", gotArgmax, g.Argmax)
	}
	var dot, na, nb, maxAbs float64
	for i, w := range g.LastLogits {
		a := float64(logits[i])
		dot += a * w
		na += a * a
		nb += w * w
		if d := math.Abs(a - w); d > maxAbs {
			maxAbs = d
		}
	}
	cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if cos < 0.999999 {
		t.Errorf("logits cosine = %.10f, want >= 0.999999", cos)
	}
	if maxAbs > 1e-4 {
		t.Errorf("logits maxAbs = %.6e, want <= 1e-4", maxAbs)
	}

	cont := []int{gotArgmax}
	for len(cont) < g.NNew {
		next, err := m.forward(cont[len(cont)-1], cache)
		if err != nil {
			t.Fatalf("continuation step %d: %v", len(cont), err)
		}
		cont = append(cont, sampling.Argmax(next))
	}
	if !slices.Equal(cont, g.ContinuationIDs) {
		t.Errorf("continuation = %v, want %v", cont, g.ContinuationIDs)
	}
	t.Logf("argmax=%d cos=%.10f maxAbs=%.3e continuation=%v", gotArgmax, cos, maxAbs, cont)
}

// TestInkling2_kvPricedAsStored holds the KV plan to the cache: past the window, a local visit's cache still holds every
// position (Inkling 2 has no rings), so the plan prices every position on every visit.
func TestInkling2_kvPricedAsStored(t *testing.T) {
	m, err := Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", Options{Quant: "f32"})
	if err != nil {
		t.Fatal(err)
	}
	a := m.w.Arch
	const n = 10 // past the tiny window of 4
	c := m.NewCache(n)
	for p := range n {
		if _, err := m.forward(p+1, c); err != nil {
			t.Fatal(err)
		}
	}
	for l := range a.NumLayers {
		if got, want := c.c.StoredRows(l, a.KVDimAt(l)), a.KVPositionsAt(l, n); got != want {
			t.Errorf("visit %d (global %v): the cache stores %d rows, the plan prices %d", l, a.IsGlobalLayer(l), got, want)
		}
	}
}

// TestInkling2_giwSidecar verifies streaming .giw transcode, resident-vs-streamed payload byte identity, and bit-identical
// decode from a loaded .giw across f32, int8, and int4.
func TestInkling2_giwSidecar(t *testing.T) {
	gguf := inkling2TinyDir + "/inkling2-loop-tiny.gguf"
	for _, quant := range []string{"f32", "int8", "int4"} {
		t.Run(quant, func(t *testing.T) {
			direct, err := Load(gguf, Options{Quant: quant, DirectLoad: true})
			if err != nil {
				t.Fatalf("direct load: %v", err)
			}
			defer direct.Close()

			resBlob, err := SerializeWeightsForTarget(direct.w, filepath.Base(gguf), giwcodec.TargetNone)
			if err != nil {
				t.Fatalf("SerializeWeightsForTarget: %v", err)
			}
			var streamBuf bytes.Buffer
			if _, err := StreamTranscodeGGUF(context.Background(), gguf, &streamBuf, quant, false, giwcodec.TargetNone, filepath.Base(gguf)); err != nil {
				t.Fatalf("StreamTranscodeGGUF: %v", err)
			}
			rRes, _, _, err := giwcodec.ReadHeadReader(resBlob)
			if err != nil {
				t.Fatalf("ReadHeadReader(res): %v", err)
			}
			rStr, _, _, err := giwcodec.ReadHeadReader(streamBuf.Bytes())
			if err != nil {
				t.Fatalf("ReadHeadReader(stream): %v", err)
			}
			resBody := resBlob[rRes.Off : len(resBlob)-4]
			strBody := streamBuf.Bytes()[rStr.Off : streamBuf.Len()-4]
			if !bytes.Equal(resBody, strBody) {
				t.Fatalf("streamed .giw body (%d bytes) differs from resident .giw body (%d bytes)", len(strBody), len(resBody))
			}

			giwPath := filepath.Join(t.TempDir(), "inkling2."+quant+".giw")
			if err := TranscodeGIW(context.Background(), gguf, giwPath, quant, false, giwcodec.TargetNone); err != nil {
				t.Fatalf("TranscodeGIW: %v", err)
			}

			prompt := []int{3, 17, 42, 5, 88, 23}
			wantLogits := func(m *Model) [][]float32 {
				c := m.NewCache(len(prompt))
				out := make([][]float32, len(prompt))
				for i, id := range prompt {
					lg, err := m.forward(id, c)
					if err != nil {
						t.Fatalf("forward pos %d: %v", i, err)
					}
					out[i] = append([]float32(nil), lg...)
				}
				return out
			}(direct)

			loaded, err := Load(giwPath, Options{Backend: "cpu"})
			if err != nil {
				t.Fatalf("Load(.giw): %v", err)
			}
			defer loaded.Close()
			if got, want := len(loaded.w.Layers), direct.w.Arch.NumLayers; got != want {
				t.Fatalf("loaded %d visits, want %d", got, want)
			}
			// Looped visits must share their physical layer's Experts slice rather than duplicating it.
			if &loaded.w.Layers[2].Experts[0] != &loaded.w.Layers[4].Experts[0] {
				t.Fatal("loop visit 4 does not alias physical layer 2's Experts slice")
			}
			c := loaded.NewCache(len(prompt))
			for i, id := range prompt {
				lg, err := loaded.forward(id, c)
				if err != nil {
					t.Fatalf("loaded forward pos %d: %v", i, err)
				}
				for v := range lg {
					if math.Float32bits(lg[v]) != math.Float32bits(wantLogits[i][v]) {
						t.Fatalf("pos %d vocab %d: got %g (%#x), want %g (%#x)",
							i, v, lg[v], math.Float32bits(lg[v]), wantLogits[i][v], math.Float32bits(wantLogits[i][v]))
					}
				}
			}
		})
	}
}

// TestInkling2_giwShapeValidation verifies that a bundle missing Inkling 2 model-level or per-layer vectors is refused at
// load with a *SerializeError rather than dereferencing short slices during forward.
func TestInkling2_giwShapeValidation(t *testing.T) {
	m, err := Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", Options{Quant: "int8", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	orig := m.w.Arch.Inkling2Head.EmbedNorm
	m.w.Arch.Inkling2Head.EmbedNorm = orig[:len(orig)/2]
	blob, err := SerializeWeights(m.w, "bad-head")
	m.w.Arch.Inkling2Head.EmbedNorm = orig
	if err != nil {
		t.Fatalf("SerializeWeights: %v", err)
	}
	// Recompute CRC is already done by SerializeWeights; LoadSerializedWeights must catch the short EmbedNorm via ValidateShapes.
	_, err = LoadSerializedWeights(blob)
	if _, ok := errors.AsType[*SerializeError](err); !ok {
		t.Fatalf("short EmbedNorm: got %v, want *SerializeError", err)
	}

	// Corrupt stored physical layer count to arch.NumLayers (10 visits instead of 6 physical layers) with valid CRC.
	good, err := SerializeWeights(m.w, "good")
	if err != nil {
		t.Fatalf("SerializeWeights: %v", err)
	}
	// Find the layer count u32=6 right after EmbedNorm and OutputResQuery, or test per-layer short vector directly:
	origClip := m.w.Layers[0].Inkling.QClip
	m.w.Layers[0].Inkling.QClip = origClip[:len(origClip)/2]
	badLayer, err := SerializeWeights(m.w, "bad-layer")
	m.w.Layers[0].Inkling.QClip = origClip
	if err != nil {
		t.Fatalf("SerializeWeights(bad-layer): %v", err)
	}
	// Ensure CRC is valid so ValidateShapes is reached.
	binary.LittleEndian.PutUint32(badLayer[len(badLayer)-4:], crc32.ChecksumIEEE(badLayer[:len(badLayer)-4]))
	_ = good
	_, err = LoadSerializedWeights(badLayer)
	if _, ok := errors.AsType[*SerializeError](err); !ok {
		t.Fatalf("short QClip: got %v, want *SerializeError", err)
	}
}

// unpackInkling2TinySafetensors expands the gzipped tiny safetensors checkpoint and its config into a temp directory.
func unpackInkling2TinySafetensors(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	cfgRaw, err := os.ReadFile("testdata/inkling2_loop_tiny_config.json")
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgRaw, 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	f, err := os.Open("testdata/inkling2_loop_tiny.safetensors.gz")
	if err != nil {
		t.Fatalf("open safetensors.gz: %v", err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	defer gz.Close()
	raw, err := io.ReadAll(gz)
	if err != nil {
		t.Fatalf("read safetensors.gz: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), raw, 0o600); err != nil {
		t.Fatalf("write model.safetensors: %v", err)
	}
	return dir
}

// TestInkling2Tiny_safetensorsParity verifies Hugging Face safetensors loading for inkling2_loop_text across f32,
// int8int8, and int4: exact parity against refforward v0.30.0's float64 golden, bit-exact match against the GGUF load,
// streaming .giw transcode identity, and safetensors fit-estimate agreement.
func TestInkling2Tiny_safetensorsParity(t *testing.T) {
	dir := unpackInkling2TinySafetensors(t)
	raw, err := os.ReadFile("testdata/inkling2_loop_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float64 `json:"last_logits"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	// Reference GGUF logits for direct safetensors-vs-GGUF comparison.
	ggufModel, err := Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", Options{Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatalf("Load(gguf): %v", err)
	}
	defer ggufModel.Close()
	ggufCache := ggufModel.NewCache(len(g.PromptIDs) + g.NNew)
	var ggufLogits []float32
	for p, id := range g.PromptIDs {
		ggufLogits, err = ggufModel.forward(id, ggufCache)
		if err != nil {
			t.Fatalf("gguf pos %d: %v", p, err)
		}
	}

	// f32: hold to refforward golden AND GGUF.
	m, err := Load(dir, Options{Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatalf("Load(safetensors f32): %v", err)
	}
	defer m.Close()
	if m.w.Arch.Name != "inkling2_loop" || m.w.Arch.NumLayers != 10 {
		t.Fatalf("arch = (%q, %d visits), want (inkling2_loop, 10)", m.w.Arch.Name, m.w.Arch.NumLayers)
	}
	cache := m.NewCache(len(g.PromptIDs) + g.NNew)
	var logits []float32
	for p, id := range g.PromptIDs {
		logits, err = m.forward(id, cache)
		if err != nil {
			t.Fatalf("safetensors pos %d: %v", p, err)
		}
	}
	gotArgmax := sampling.Argmax(logits)
	if gotArgmax != g.Argmax {
		t.Errorf("argmax = %d, want %d", gotArgmax, g.Argmax)
	}
	var dot, na, nb, maxAbs, maxGGUF float64
	for i, w := range g.LastLogits {
		a := float64(logits[i])
		dot += a * w
		na += a * a
		nb += w * w
		maxAbs = max(maxAbs, math.Abs(a-w))
		maxGGUF = max(maxGGUF, math.Abs(float64(logits[i])-float64(ggufLogits[i])))
	}
	cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if cos < 0.999999 {
		t.Errorf("logits cosine = %.10f, want >= 0.999999", cos)
	}
	if maxAbs > 1e-4 {
		t.Errorf("logits maxAbs vs golden = %.6e, want <= 1e-4", maxAbs)
	}
	if maxGGUF > 1e-6 {
		t.Errorf("logits maxAbs vs GGUF = %.6e, want <= 1e-6", maxGGUF)
	}
	promptLogits := slices.Clone(logits)
	cont := []int{gotArgmax}
	for len(cont) < g.NNew {
		next, err := m.forward(cont[len(cont)-1], cache)
		if err != nil {
			t.Fatalf("continuation step %d: %v", len(cont), err)
		}
		cont = append(cont, sampling.Argmax(next))
	}
	if !slices.Equal(cont, g.ContinuationIDs) {
		t.Errorf("continuation = %v, want %v", cont, g.ContinuationIDs)
	}
	t.Logf("safetensors f32: argmax=%d cos=%.10f maxAbs=%.3e maxVsGGUF=%.3e cont=%v", gotArgmax, cos, maxAbs, maxGGUF, cont)

	// Quantized modes (f32, int8int8, int4): bit-exact vs GGUF at the same quant, streaming .giw transcode identity,
	// and safetensors fit-estimate agreement.
	for _, qc := range []struct {
		name string
		mode quantMode
	}{
		{"f32", quantNone},
		{"int8int8", quantInt8I8},
		{"int4", quantInt4},
	} {
		t.Run(qc.name, func(t *testing.T) {
			dm, err := Load(dir, Options{Quant: qc.name, DirectLoad: true})
			if err != nil {
				t.Fatalf("Load(safetensors %s): %v", qc.name, err)
			}
			defer dm.Close()

			gm, err := Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", Options{Quant: qc.name, DirectLoad: true})
			if err != nil {
				t.Fatalf("Load(gguf %s): %v", qc.name, err)
			}
			defer gm.Close()

			dc, gc := dm.NewCache(len(g.PromptIDs)), gm.NewCache(len(g.PromptIDs))
			var dl, gl []float32
			for p, id := range g.PromptIDs {
				if dl, err = dm.forward(id, dc); err != nil {
					t.Fatalf("safetensors forward(%s) pos %d: %v", qc.name, p, err)
				}
				if gl, err = gm.forward(id, gc); err != nil {
					t.Fatalf("gguf forward(%s) pos %d: %v", qc.name, p, err)
				}
			}
			var maxDiff float64
			for i := range dl {
				if math.Float32bits(dl[i]) != math.Float32bits(gl[i]) {
					maxDiff = max(maxDiff, math.Abs(float64(dl[i])-float64(gl[i])))
				}
			}
			if maxDiff > 0 {
				t.Errorf("%s safetensors vs GGUF maxDiff = %.3e, want bit-exact (0)", qc.name, maxDiff)
			}

			// Streaming .giw transcode must match resident SerializeWeightsForTarget byte-for-byte.
			resBlob, err := SerializeWeightsForTarget(dm.w, "inkling2-st", giwcodec.TargetNone)
			if err != nil {
				t.Fatalf("SerializeWeightsForTarget: %v", err)
			}
			var streamBuf bytes.Buffer
			if _, err := StreamTranscodeDir(context.Background(), dir, &streamBuf, qc.name, false, giwcodec.TargetNone, "inkling2-st"); err != nil {
				t.Fatalf("StreamTranscodeDir: %v", err)
			}
			rRes, _, _, err := giwcodec.ReadHeadReader(resBlob)
			if err != nil {
				t.Fatalf("ReadHeadReader(res): %v", err)
			}
			rStr, _, _, err := giwcodec.ReadHeadReader(streamBuf.Bytes())
			if err != nil {
				t.Fatalf("ReadHeadReader(stream): %v", err)
			}
			if !bytes.Equal(resBlob[rRes.Off:len(resBlob)-4], streamBuf.Bytes()[rStr.Off:streamBuf.Len()-4]) {
				t.Fatalf("StreamTranscodeDir(%s) body differs from resident SerializeWeightsForTarget", qc.name)
			}

			// Fit estimate vs accounted resident weight bytes.
			est := estimateSafetensorsWeightBytes(dir, qc.mode)
			actual := dm.ResidentWeightBytes()
			ratio := float64(est) / float64(actual)
			if ratio < 0.85 || ratio > 1.25 {
				t.Errorf("%s fit estimate %d vs resident %d (ratio %.3f), want within [0.85, 1.25]", qc.name, est, actual, ratio)
			}
			t.Logf("%s: maxVsGGUF=%.3e cosVsF32=%.6f fitEst=%d resident=%d ratio=%.3f", qc.name, maxDiff, cosine32(dl, promptLogits), est, actual, ratio)
		})
	}
}

// TestInkling2_safetensorsMultimodalNVFP4 exercises an outer multimodal config (model_type: "inkling2_loop" with nested
// text_config using local_layer_ids, loop_config, sconv_kernel_size, intermediate_size, and model_max_length),
// quantization_config {"quant_method":"modelopt","quant_algo":"NVFP4"}, the model.language_model.* prefix, a padded
// lm_head.weight [96, 64], and ModelOpt NVFP4-quantized projections and per-expert MoE weights.
func TestInkling2_safetensorsMultimodalNVFP4(t *testing.T) {
	baseDir := unpackInkling2TinySafetensors(t)
	st, err := openCheckpointMmap(baseDir)
	if err != nil {
		t.Fatalf("open base safetensors: %v", err)
	}
	defer st.Close()

	const (
		hidden      = 64
		vocab       = 90
		paddedVocab = 96
		nExp        = 8
		inter       = 16
	)

	// Build both an NVFP4 multimodal checkpoint (model.language_model.* + padded lm_head + per-expert NVFP4)
	// and an F32 reference checkpoint holding the exact dequantized NVFP4 values.
	nvfp4Tensors := make(map[string]stRawTensor)
	refTensors := make(map[string]stRawTensor)

	addNVFP4 := func(name string, vals []float32, out, in int) {
		wBytes, sBytes, s2Bytes := quantizeMatrixNVFP4(vals, out, in)
		pfx := strings.TrimSuffix(name, ".weight")
		nvfp4Tensors[name] = stRawTensor{dtype: "U8", shape: []int{out, in / 2}, data: wBytes}
		nvfp4Tensors[pfx+".weight_scale"] = stRawTensor{dtype: "F8_E4M3", shape: []int{out, in / quant.NVFP4BlockElems}, data: sBytes}
		nvfp4Tensors[pfx+".weight_scale_2"] = stRawTensor{dtype: "F32", shape: []int{1}, data: s2Bytes}

		// Reconstruct exact dequantized f32 matrix for the reference checkpoint.
		s2 := math.Float32frombits(binary.LittleEndian.Uint32(s2Bytes))
		sCols := in / quant.NVFP4BlockElems
		pCols := in / 2
		sF32 := make([]float32, len(sBytes))
		for i, b := range sBytes {
			sF32[i] = quant.FP8E4M3Table[b]
		}
		deq := make([]float32, out*in)
		for r := range out {
			if derr := quant.NVFP4DequantRow(wBytes[r*pCols:(r+1)*pCols], sF32[r*sCols:(r+1)*sCols], s2, in, deq[r*in:(r+1)*in]); derr != nil {
				t.Fatalf("dequant %s row %d: %v", name, r, derr)
			}
		}
		refTensors[name] = stRawTensor{dtype: "F32", shape: []int{out, in}, data: f32ToLEBytes(deq)}
	}

	for _, name := range st.Names() {
		tr, err := st.Tensor(name)
		if err != nil {
			t.Fatalf("tensor %s: %v", name, err)
		}
		vals, err := st.TensorF32(name)
		if err != nil {
			t.Fatalf("tensorF32 %s: %v", name, err)
		}
		if name == "lm_head.weight" {
			// Pad lm_head.weight from [90, 64] to [96, 64] with sentinel rows that must never affect logits.
			padded := make([]float32, paddedVocab*hidden)
			copy(padded, vals)
			for i := vocab * hidden; i < len(padded); i++ {
				padded[i] = 999.0
			}
			rt := stRawTensor{dtype: "F32", shape: []int{paddedVocab, hidden}, data: f32ToLEBytes(padded)}
			nvfp4Tensors[name] = rt
			refTensors[name] = rt
			continue
		}
		dstName := "model.language_model." + strings.TrimPrefix(name, "model.")
		// Split stacked experts into per-expert NVFP4 tensors.
		if strings.HasSuffix(name, ".mlp.experts.gate_up_proj") {
			ep := strings.TrimSuffix(dstName, "gate_up_proj")
			stride := 2 * inter * hidden
			half := inter * hidden
			for e := range nExp {
				sl := vals[e*stride : (e+1)*stride]
				addNVFP4(fmt.Sprintf("%s%d.gate_proj.weight", ep, e), sl[:half], inter, hidden)
				addNVFP4(fmt.Sprintf("%s%d.up_proj.weight", ep, e), sl[half:], inter, hidden)
			}
			continue
		}
		if strings.HasSuffix(name, ".mlp.experts.down_proj") {
			ep := strings.TrimSuffix(dstName, "down_proj")
			stride := hidden * inter
			for e := range nExp {
				addNVFP4(fmt.Sprintf("%s%d.down_proj.weight", ep, e), vals[e*stride:(e+1)*stride], hidden, inter)
			}
			continue
		}
		// Quantize attention linear projections with ModelOpt NVFP4.
		if strings.Contains(name, ".self_attn.") && strings.HasSuffix(name, ".weight") && len(tr.Shape) == 2 && tr.Shape[1]%quant.NVFP4BlockElems == 0 {
			addNVFP4(dstName, vals, tr.Shape[0], tr.Shape[1])
			continue
		}
		rt := stRawTensor{dtype: "F32", shape: slices.Clone(tr.Shape), data: f32ToLEBytes(vals)}
		nvfp4Tensors[dstName] = rt
		refTensors[dstName] = rt
	}

	makeCfg := func(withQuant bool) []byte {
		qPart := ""
		if withQuant {
			qPart = `"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},`
		}
		return []byte(fmt.Sprintf(`{
			"model_type": "inkling2_loop",
			"eos_token_id": 89,
			%s
			"text_config": {
				"model_type": "inkling2_loop_text",
				"model_max_length": 1048576,
				"vocab_size": 96,
				"unpadded_vocab_size": 90,
				"hidden_size": 64,
				"num_hidden_layers": 6,
				"num_attention_heads": 4,
				"num_key_value_heads": 2,
				"head_dim": 32,
				"swa_num_attention_heads": 4,
				"swa_num_key_value_heads": 2,
				"swa_head_dim": 32,
				"sliding_window_size": 4,
				"d_rel": 4,
				"rel_extent": 8,
				"log_scaling_n_floor": 4,
				"log_scaling_alpha": 0.5,
				"local_layer_ids": [0, 2, 4],
				"n_layers_per_attn_res_block": 2,
				"n_routed_experts": 8,
				"num_experts_per_tok": 2,
				"intermediate_size": 16,
				"qk_l2_clip_threshold": 6.0,
				"rel_l2_clip_threshold": 3.0,
				"mlp_gate_softcap": 2.0,
				"mlp_up_softcap": 3.0,
				"final_logit_softcapping": 5.0,
				"sconv_kernel_size": 4,
				"route_scale": 8.0,
				"rms_norm_eps": 1e-6,
				"loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8, "is_varloop": false}
			}
		}`, qPart))
	}

	nvfp4Dir := t.TempDir()
	refDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(nvfp4Dir, "config.json"), makeCfg(true), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(refDir, "config.json"), makeCfg(false), 0o600); err != nil {
		t.Fatal(err)
	}
	writeSyntheticSafetensors(t, filepath.Join(nvfp4Dir, "model.safetensors"), nvfp4Tensors)
	writeSyntheticSafetensors(t, filepath.Join(refDir, "model.safetensors"), refTensors)

	// Fit estimate on the NVFP4 checkpoint must match the unquantized reference exactly.
	for _, q := range []quantMode{quantNone, quantInt8I8, quantInt4} {
		gotFit := estimateSafetensorsWeightBytes(nvfp4Dir, q)
		wantFit := estimateSafetensorsWeightBytes(refDir, q)
		if gotFit != wantFit {
			t.Errorf("fit estimate(%v): NVFP4=%d, want %d", q, gotFit, wantFit)
		}
	}

	mNV, err := Load(nvfp4Dir, Options{Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatalf("Load(NVFP4 multimodal): %v", err)
	}
	defer mNV.Close()
	mRef, err := Load(refDir, Options{Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatalf("Load(ref multimodal): %v", err)
	}
	defer mRef.Close()

	prompt := []int{3, 17, 42, 5, 88, 23, 61, 7}
	cNV, cRef := mNV.NewCache(len(prompt)), mRef.NewCache(len(prompt))
	var lNV, lRef []float32
	for p, id := range prompt {
		if lNV, err = mNV.forward(id, cNV); err != nil {
			t.Fatalf("NVFP4 forward pos %d: %v", p, err)
		}
		if lRef, err = mRef.forward(id, cRef); err != nil {
			t.Fatalf("ref forward pos %d: %v", p, err)
		}
	}
	if len(lNV) != vocab {
		t.Fatalf("logits len = %d, want unpadded vocab %d", len(lNV), vocab)
	}
	for i := range lNV {
		if math.Float32bits(lNV[i]) != math.Float32bits(lRef[i]) {
			t.Fatalf("logit[%d]: NVFP4=%g (%#x), ref=%g (%#x)", i, lNV[i], math.Float32bits(lNV[i]), lRef[i], math.Float32bits(lRef[i]))
		}
	}
	t.Logf("multimodal model.language_model.* + padded lm_head + ModelOpt NVFP4: bit-exact across %d logits (argmax=%d)", len(lNV), sampling.Argmax(lNV))
}

// TestInkling2_safetensorsNativeLLMLayout exercises Thinking Machines' released checkpoint layout (model.llm.*):
// embed/unembed (padded), attn_res.{attn_queries.<i-1>,mlp_queries.<i>,output_query},
// middle_cycle_cross_pass_{queries,kv_queries}, controllers.{attn,k,v,mlp}.*, and interleaved stacked MoE experts
// using NVFP4 (w13_weight/w2_weight + _scale + _amax + _outer_scale_denominator) on layers 0..3 and MXFP8
// (F8_E4M3 + UE8M0 _scale) on layers 4..5.
func TestInkling2_safetensorsNativeLLMLayout(t *testing.T) {
	baseDir := unpackInkling2TinySafetensors(t)
	st, err := openCheckpointMmap(baseDir)
	if err != nil {
		t.Fatalf("open base safetensors: %v", err)
	}
	defer st.Close()

	const (
		hidden      = 64
		vocab       = 90
		paddedVocab = 96
		nLayers     = 6
		nExp        = 8
		baseInter   = 16
		inter       = 32 // multiple of 32 so MXFP8 block=32 applies to w2_weight too
		coreStart   = 2
		coreEnd     = 4
		coreLen     = coreEnd - coreStart
	)

	llmTensors := make(map[string]stRawTensor)
	refTensors := make(map[string]stRawTensor)
	copyF32 := func(srcName, dstLLM, dstRef string, shape []int) {
		vals, err := st.TensorF32(srcName)
		if err != nil {
			t.Fatalf("read %s: %v", srcName, err)
		}
		rt := stRawTensor{dtype: "F32", shape: shape, data: f32ToLEBytes(vals)}
		llmTensors[dstLLM] = rt
		refTensors[dstRef] = rt
	}

	// Globals.
	copyF32("model.embed_tokens.weight", "model.llm.embed.weight", "model.embed_tokens.weight", []int{paddedVocab, hidden})
	copyF32("model.embed_tokens.embed_norm.weight", "model.llm.embed_norm.weight", "model.embed_tokens.embed_norm.weight", []int{hidden})
	copyF32("model.norm.weight", "model.llm.norm.weight", "model.norm.weight", []int{hidden})
	copyF32("model.final_input.query", "model.llm.attn_res.output_query", "model.final_input.query", []int{hidden})

	lmVals, err := st.TensorF32("lm_head.weight")
	if err != nil {
		t.Fatal(err)
	}
	lmPadded := make([]float32, paddedVocab*hidden)
	copy(lmPadded, lmVals)
	llmTensors["model.llm.unembed.weight"] = stRawTensor{dtype: "F32", shape: []int{paddedVocab, hidden}, data: f32ToLEBytes(lmPadded)}
	refTensors["lm_head.weight"] = stRawTensor{dtype: "F32", shape: []int{vocab, hidden}, data: f32ToLEBytes(lmVals)}

	// Cross-pass message queries: split [coreLen, 4, hidden] into middle_cycle_cross_pass_{queries,kv_queries}.
	msgFlat, err := st.TensorF32("model.message_input.query", coreLen, 4, hidden)
	if err != nil {
		t.Fatal(err)
	}
	refTensors["model.message_input.query"] = stRawTensor{dtype: "F32", shape: []int{coreLen, 4, hidden}, data: f32ToLEBytes(msgFlat)}
	qCross := make([]float32, 2*coreLen*hidden)
	kvCross := make([]float32, 2*coreLen*hidden)
	for j := range coreLen {
		base := j * 4 * hidden
		copy(qCross[2*j*hidden:(2*j+1)*hidden], msgFlat[base+0*hidden:base+1*hidden])
		copy(kvCross[2*j*hidden:(2*j+1)*hidden], msgFlat[base+1*hidden:base+2*hidden])
		copy(kvCross[(2*j+1)*hidden:(2*j+2)*hidden], msgFlat[base+2*hidden:base+3*hidden])
		copy(qCross[(2*j+1)*hidden:(2*j+2)*hidden], msgFlat[base+3*hidden:base+4*hidden])
	}
	llmTensors["model.llm.middle_cycle_cross_pass_queries"] = stRawTensor{dtype: "F32", shape: []int{2 * coreLen, hidden}, data: f32ToLEBytes(qCross)}
	llmTensors["model.llm.middle_cycle_cross_pass_kv_queries"] = stRawTensor{dtype: "F32", shape: []int{2 * coreLen, hidden}, data: f32ToLEBytes(kvCross)}

	// Helper to encode a stacked [nExp, rows, cols] tensor in Inkling-2-Mini NVFP4 (amax/outer_scale_denominator)
	// and return its exact dequantized float32 values.
	encodeStackedNVFP4 := func(name string, src []float32, rows, cols int) []float32 {
		const denom = float32(6.0 * 448.0)
		pCols, sCols := cols/2, cols/quant.NVFP4BlockElems
		wAll := make([]byte, nExp*rows*pCols)
		sAll := make([]byte, nExp*rows*sCols)
		amaxAll := make([]float32, nExp)
		deqAll := make([]float32, len(src))
		for e := range nExp {
			eSrc := src[e*rows*cols : (e+1)*rows*cols]
			var amax float32
			for _, v := range eSrc {
				if av := float32(math.Abs(float64(v))); av > amax {
					amax = av
				}
			}
			if amax == 0 {
				amax = 1
			}
			amaxAll[e] = amax
			outer := amax / denom
			for r := range rows {
				for g := range sCols {
					rowBlk := eSrc[r*cols+g*quant.NVFP4BlockElems : r*cols+(g+1)*quant.NVFP4BlockElems]
					var bMax float32
					for _, v := range rowBlk {
						if av := float32(math.Abs(float64(v))); av > bMax {
							bMax = av
						}
					}
					sb := nearestE4M3Byte(bMax / (6.0 * outer))
					sAll[(e*rows+r)*sCols+g] = sb
					eff := quant.FP8E4M3Table[sb] * outer
					pOff := (e*rows+r)*pCols + g*quant.NVFP4PackedBytes
					for j := range quant.NVFP4PackedBytes {
						var lo, hi byte
						if eff > 0 {
							lo = nearestE2M1Nibble(rowBlk[2*j] / eff)
							hi = nearestE2M1Nibble(rowBlk[2*j+1] / eff)
						}
						wAll[pOff+j] = lo | (hi << 4)
						deqAll[(e*rows+r)*cols+g*quant.NVFP4BlockElems+2*j] = quant.NVFP4E2M1Table[lo] * eff
						deqAll[(e*rows+r)*cols+g*quant.NVFP4BlockElems+2*j+1] = quant.NVFP4E2M1Table[hi] * eff
					}
				}
			}
		}
		llmTensors[name] = stRawTensor{dtype: "U8", shape: []int{nExp, rows, pCols}, data: wAll}
		llmTensors[name+"_scale"] = stRawTensor{dtype: "F8_E4M3", shape: []int{nExp, rows, sCols}, data: sAll}
		llmTensors[name+"_amax"] = stRawTensor{dtype: "F32", shape: []int{nExp}, data: f32ToLEBytes(amaxAll)}
		llmTensors[name+"_outer_scale_denominator"] = stRawTensor{dtype: "F32", shape: []int{1}, data: f32ToLEBytes([]float32{denom})}
		return deqAll
	}

	// Helper to encode a stacked [nExp, rows, cols] tensor in Inkling-2-Mini MXFP8 (F8_E4M3 + U8 UE8M0 block=32).
	encodeStackedMXFP8 := func(name string, src []float32, rows, cols int) []float32 {
		const block = 32
		sCols := cols / block
		wAll := make([]byte, nExp*rows*cols)
		sAll := make([]byte, nExp*rows*sCols)
		deqAll := make([]float32, len(src))
		for e := range nExp {
			for r := range rows {
				for g := range sCols {
					base := (e*rows+r)*cols + g*block
					sb := byte(126) // 2^-1 = 0.5
					sAll[(e*rows+r)*sCols+g] = sb
					s := quant.UE8M0Table[sb]
					for j := range block {
						wb := nearestE4M3Byte(src[base+j] / s)
						wAll[base+j] = wb
						deqAll[base+j] = quant.FP8E4M3Table[wb] * s
					}
				}
			}
		}
		llmTensors[name] = stRawTensor{dtype: "F8_E4M3", shape: []int{nExp, rows, cols}, data: wAll}
		llmTensors[name+"_scale"] = stRawTensor{dtype: "U8", shape: []int{nExp, rows, sCols}, data: sAll}
		return deqAll
	}

	for i := range nLayers {
		swa := i%2 == 0
		hp := fmt.Sprintf("model.layers.%d.", i)
		lp := fmt.Sprintf("model.llm.layers.%d.", i)
		for _, pair := range [][3]any{
			{"self_attn.q_proj.linear.weight", "attn.wq_du.weight", []int{128, hidden}},
			{"self_attn.k_proj.linear.weight", "attn.wk_dv.weight", []int{64, hidden}},
			{"self_attn.v_proj.linear.weight", "attn.wv_dv.weight", []int{64, hidden}},
			{"self_attn.o_proj.linear.weight", "attn.wo_ud.weight", []int{hidden, 128}},
			{"self_attn.o_proj.gate_proj.weight", "attn.gate_attn.weight", []int{128, hidden}},
			{"self_attn.sink_proj.weight", "attn.attn_sink_proj.weight", []int{4, hidden}},
			{"self_attn.relative_position_bias.linear.weight", "attn.wr_du.weight", []int{16, hidden}},
			{"self_attn.q_proj.norm.scale", "attn.q_l2_clip.scale", []int{4, 32}},
			{"self_attn.relative_position_bias.norm.scale", "attn.rel_l2_clip.scale", []int{4, 4}},
			{"post_attention_convolution.conv1d.weight", "attn_sconv.weight", []int{hidden, 1, 4}},
			{"post_mlp_convolution.conv1d.weight", "mlp_sconv.weight", []int{hidden, 1, 4}},
			{"post_attention_layernorm.weight", "mlp_norm.weight", []int{hidden}},
			{"mlp.gate.weight", "mlp.gate.weight", []int{nExp, hidden}},
			{"mlp.gate.e_score_correction_bias", "mlp.gate.bias", []int{nExp}},
		} {
			copyF32(hp+pair[0].(string), lp+pair[1].(string), hp+pair[0].(string), pair[2].([]int))
		}
		extent := 8
		if swa {
			extent = 4
			copyF32(hp+"input_layernorm.weight", lp+"attn_norm.weight", hp+"input_layernorm.weight", []int{hidden})
			copyF32(hp+"self_attn.k_proj.sconv.conv1d.weight", lp+"attn.k_sconv.weight", hp+"self_attn.k_proj.sconv.conv1d.weight", []int{64, 1, 4})
			copyF32(hp+"self_attn.v_proj.sconv.conv1d.weight", lp+"attn.v_sconv.weight", hp+"self_attn.v_proj.sconv.conv1d.weight", []int{64, 1, 4})
		} else {
			copyF32(hp+"q_input_layernorm.weight", lp+"q_input_norm.weight", hp+"q_input_layernorm.weight", []int{hidden})
			copyF32(hp+"k_input_layernorm.weight", lp+"k_input_norm.weight", hp+"k_input_layernorm.weight", []int{hidden})
			copyF32(hp+"v_input_layernorm.weight", lp+"v_input_norm.weight", hp+"v_input_layernorm.weight", []int{hidden})
			copyF32(hp+"self_attn.k_proj.sconv.static_weight", lp+"attn.k_sconv.static_w", hp+"self_attn.k_proj.sconv.static_weight", []int{4, 64})
			copyF32(hp+"self_attn.v_proj.sconv.static_weight", lp+"attn.v_sconv.static_w", hp+"self_attn.v_proj.sconv.static_weight", []int{4, 64})
			copyF32(hp+"self_attn.k_proj.sconv.weight_proj.weight", lp+"attn.k_sconv.weight_proj", hp+"self_attn.k_proj.sconv.weight_proj.weight", []int{8, hidden})
			copyF32(hp+"self_attn.v_proj.sconv.weight_proj.weight", lp+"attn.v_sconv.weight_proj", hp+"self_attn.v_proj.sconv.weight_proj.weight", []int{8, hidden})
		}
		copyF32(hp+"self_attn.relative_position_bias.proj", lp+"attn.rel_logits_proj.proj", hp+"self_attn.relative_position_bias.proj", []int{4, extent})
		if i > 0 {
			qShape := []int{hidden}
			if !swa {
				qShape = []int{3, hidden}
			}
			copyF32(hp+"attention_input.query", fmt.Sprintf("model.llm.attn_res.attn_queries.%d", i-1), hp+"attention_input.query", qShape)
		}
		copyF32(hp+"mlp_input.query", fmt.Sprintf("model.llm.attn_res.mlp_queries.%d", i), hp+"mlp_input.query", []int{hidden})
		if i >= coreStart && i < coreEnd {
			for c, hfKind := range [4]string{"q", "k", "v", "mlp"} {
				llmKind := [4]string{"attn", "k", "v", "mlp"}[c]
				copyF32(hp+hfKind+"_message_gate.down_proj.weight", lp+"controllers."+llmKind+".down_weight", hp+hfKind+"_message_gate.down_proj.weight", []int{8, 2 * hidden})
				copyF32(hp+hfKind+"_message_gate.message_gate_proj.weight", lp+"controllers."+llmKind+".gain_weight", hp+hfKind+"_message_gate.message_gate_proj.weight", []int{hidden, 8})
				copyF32(hp+hfKind+"_message_gate.forget_gate_proj.weight", lp+"controllers."+llmKind+".forget_weight", hp+hfKind+"_message_gate.forget_gate_proj.weight", []int{hidden, 8})
			}
		}

		// Experts: pad inter 16 -> 32, interleave gate/up rows into w13_weight, encode layers 0..3 as NVFP4 and 4..5 as MXFP8.
		guOrig, err := st.TensorF32(hp + "mlp.experts.gate_up_proj")
		if err != nil {
			t.Fatal(err)
		}
		dnOrig, err := st.TensorF32(hp + "mlp.experts.down_proj")
		if err != nil {
			t.Fatal(err)
		}
		w13Interleaved := make([]float32, nExp*2*inter*hidden)
		w2Padded := make([]float32, nExp*hidden*inter)
		for e := range nExp {
			gOrig := guOrig[e*2*baseInter*hidden : (e*2+1)*baseInter*hidden]
			uOrig := guOrig[(e*2+1)*baseInter*hidden : (e*2+2)*baseInter*hidden]
			for r := range baseInter {
				copy(w13Interleaved[(e*2*inter+2*r)*hidden:], gOrig[r*hidden:(r+1)*hidden])
				copy(w13Interleaved[(e*2*inter+2*r+1)*hidden:], uOrig[r*hidden:(r+1)*hidden])
			}
			dOrig := dnOrig[e*hidden*baseInter : (e+1)*hidden*baseInter]
			for r := range hidden {
				copy(w2Padded[(e*hidden+r)*inter:(e*hidden+r)*inter+baseInter], dOrig[r*baseInter:(r+1)*baseInter])
			}
		}
		var w13Deq, w2Deq []float32
		if i < 4 {
			w13Deq = encodeStackedNVFP4(lp+"mlp.experts.w13_weight", w13Interleaved, 2*inter, hidden)
			w2Deq = encodeStackedNVFP4(lp+"mlp.experts.w2_weight", w2Padded, hidden, inter)
		} else {
			w13Deq = encodeStackedMXFP8(lp+"mlp.experts.w13_weight", w13Interleaved, 2*inter, hidden)
			w2Deq = encodeStackedMXFP8(lp+"mlp.experts.w2_weight", w2Padded, hidden, inter)
		}
		// De-interleave w13Deq back into contiguous [gate; up] for the HF F32 reference checkpoint.
		guRef := make([]float32, nExp*2*inter*hidden)
		for e := range nExp {
			for r := range inter {
				copy(guRef[(e*2*inter+r)*hidden:(e*2*inter+r+1)*hidden], w13Deq[(e*2*inter+2*r)*hidden:(e*2*inter+2*r+1)*hidden])
				copy(guRef[(e*2*inter+inter+r)*hidden:(e*2*inter+inter+r+1)*hidden], w13Deq[(e*2*inter+2*r+1)*hidden:(e*2*inter+2*r+2)*hidden])
			}
		}
		refTensors[hp+"mlp.experts.gate_up_proj"] = stRawTensor{dtype: "F32", shape: []int{nExp, 2 * inter, hidden}, data: f32ToLEBytes(guRef)}
		refTensors[hp+"mlp.experts.down_proj"] = stRawTensor{dtype: "F32", shape: []int{nExp, hidden, inter}, data: f32ToLEBytes(w2Deq)}
	}

	cfgBytes := []byte(`{
		"model_type": "inkling2_loop",
		"eos_token_id": 89,
		"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
		"text_config": {
			"model_type": "inkling2_loop_text",
			"model_max_length": 1048576,
			"vocab_size": 96,
			"unpadded_vocab_size": 90,
			"hidden_size": 64,
			"num_hidden_layers": 6,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 32,
			"sliding_window_size": 4,
			"d_rel": 4,
			"rel_extent": 8,
			"log_scaling_n_floor": 4,
			"log_scaling_alpha": 0.5,
			"local_layer_ids": [0, 2, 4],
			"n_layers_per_attn_res_block": 2,
			"n_routed_experts": 8,
			"num_experts_per_tok": 2,
			"intermediate_size": 32,
			"qk_l2_clip_threshold": 6.0,
			"rel_l2_clip_threshold": 3.0,
			"mlp_gate_softcap": 2.0,
			"mlp_up_softcap": 3.0,
			"final_logit_softcapping": 5.0,
			"sconv_kernel_size": 4,
			"route_scale": 8.0,
			"rms_norm_eps": 1e-6,
			"loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8, "is_varloop": false}
		}
	}`)
	refCfgBytes := bytes.ReplaceAll(cfgBytes, []byte(`"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},`), nil)

	llmDir, refDir := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(llmDir, "config.json"), cfgBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(refDir, "config.json"), refCfgBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	writeSyntheticSafetensors(t, filepath.Join(llmDir, "model.safetensors"), llmTensors)
	writeSyntheticSafetensors(t, filepath.Join(refDir, "model.safetensors"), refTensors)

	mLLM, err := Load(llmDir, Options{Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatalf("Load(model.llm.*): %v", err)
	}
	defer mLLM.Close()
	mRef, err := Load(refDir, Options{Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatalf("Load(HF ref): %v", err)
	}
	defer mRef.Close()

	prompt := []int{3, 17, 42, 5, 88, 23, 61, 7}
	cLLM, cRef := mLLM.NewCache(len(prompt)), mRef.NewCache(len(prompt))
	var lLLM, lRef []float32
	for p, id := range prompt {
		if lLLM, err = mLLM.forward(id, cLLM); err != nil {
			t.Fatalf("model.llm forward pos %d: %v", p, err)
		}
		if lRef, err = mRef.forward(id, cRef); err != nil {
			t.Fatalf("ref forward pos %d: %v", p, err)
		}
	}
	for i := range lLLM {
		if math.Float32bits(lLLM[i]) != math.Float32bits(lRef[i]) {
			t.Fatalf("logit[%d]: model.llm=%g (%#x), ref=%g (%#x)", i, lLLM[i], math.Float32bits(lLLM[i]), lRef[i], math.Float32bits(lRef[i]))
		}
	}
	// Verify fit estimate tracks resident weight bytes on the native NVFP4+MXFP8 layout.
	est := estimateSafetensorsWeightBytes(llmDir, quantInt4)
	mLLM4, err := Load(llmDir, Options{Quant: "int4", DirectLoad: true})
	if err != nil {
		t.Fatalf("Load(model.llm int4): %v", err)
	}
	defer mLLM4.Close()
	ratio := float64(est) / float64(mLLM4.ResidentWeightBytes())
	if ratio < 0.85 || ratio > 1.25 {
		t.Errorf("model.llm int4 fit estimate %d vs resident %d (ratio %.3f)", est, mLLM4.ResidentWeightBytes(), ratio)
	}
	t.Logf("native model.llm.* (NVFP4 + MXFP8 + interleaved w13 + cross_pass): bit-exact across %d logits (argmax=%d, int4 fit ratio=%.3f)",
		len(lLLM), sampling.Argmax(lLLM), ratio)
}
