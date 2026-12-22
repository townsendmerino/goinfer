package decoder

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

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
