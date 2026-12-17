package decoder

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

//go:generate go run github.com/townsendmerino/refforward/cmd/refforward@v0.28.0 decode -ckpt testdata/nanbeige-tiny -inputs testdata/nanbeige_tiny_text_inputs.json -out testdata/nanbeige_tiny_text_golden.json -emit argmax=argmax,last_logits=last_logits,n_new=n_new,continuation_ids=continuation_ids -n-new 6

func TestNanbeigeTiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/nanbeige_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load("testdata/nanbeige-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	if m.w.Arch.Name != "nanbeige" {
		t.Fatalf("arch.Name = %q, want nanbeige", m.w.Arch.Name)
	}
	if a := m.w.Arch; a.Loop == nil || a.Loop.PhysLayers != 2 || a.NumLayers != 4 {
		t.Fatalf("Loop=%+v NumLayers=%d, want 2 physical layers and 4", a.Loop, a.NumLayers)
	}

	c := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, c)
		if err != nil {
			t.Fatalf("Forward(%d): %v", id, err)
		}
	}
	gotArgmax := argmaxF32(logits)
	cos := cosine(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - g.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("nanbeige tiny (safetensors): argmax=%d cosine=%.8f maxAbs=%.3e", gotArgmax, cos, maxAbs)
	if gotArgmax != g.Argmax || nanbeigeBelow(cos, 0.99999) || nanbeigeAbove(maxAbs, 1e-4) {
		t.Fatalf("parity miss: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, g.Argmax, cos, maxAbs)
	}

	// Verify 6-token greedy continuation matches golden exactly.
	next := gotArgmax
	for i, want := range g.ContinuationIDs {
		if next != want {
			t.Fatalf("continuation[%d] = %d, want %d", i, next, want)
		}
		if i+1 < len(g.ContinuationIDs) {
			logits, err = m.forward(next, c)
			if err != nil {
				t.Fatalf("Forward(cont[%d]=%d): %v", i, next, err)
			}
			next = argmaxF32(logits)
		}
	}

	// Verify batched ForwardN matches sequential Forward.
	cBatch := m.NewCache(0)
	rows, err := m.forwardN(context.Background(), g.PromptIDs, cBatch)
	if err != nil {
		t.Fatalf("ForwardN: %v", err)
	}
	bLast := rows[len(rows)-1]
	bArgmax := argmaxF32(bLast)
	bCos := cosine(bLast, g.LastLogits)
	if bArgmax != g.Argmax || nanbeigeBelow(bCos, 0.99999) {
		t.Fatalf("ForwardN parity miss: argmax=%d (want %d) cosine=%.8f", bArgmax, g.Argmax, bCos)
	}
}

// TestNanbeigeGGUF_tinyParity writes the tiny checkpoint as llama.cpp's converter does (NanbeigeModel inherits
// LlamaModel's undo_permute, so q/k rows are stored in interleaved-pair order) and checks the GGUF load against the
// safetensors load of the same weights at every position. The checkpoint's rope_theta (1.2e8) leaves all but the first
// rotary pairs near the identity, and q and k share one row permutation, so a missing un-permutation barely moves the
// logits there; the "rotating" case reruns at theta 1e4 over 32 positions, where it cannot hide. "linear_scaling" adds a
// linear rope_scaling, which the GGUF carries as rope.scaling.type and rope.scaling.factor.
func TestNanbeigeGGUF_tinyParity(t *testing.T) {
	for _, tc := range []struct {
		name string
		cfg  map[string]any // config.json values replaced; nil keeps the checkpoint
	}{
		{"checkpoint_theta", nil},
		{"rotating", map[string]any{"rope_theta": 10000.0}},
		{"linear_scaling", map[string]any{"rope_theta": 10000.0, "rope_scaling": map[string]any{"type": "linear", "factor": 4.0}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := "testdata/nanbeige-tiny"
			if tc.cfg != nil {
				dir = nanbeigeTinyWith(t, tc.cfg)
			}
			ref, err := Load(dir, Options{Backend: "cpu"})
			if err != nil {
				t.Fatalf("Load safetensors ref: %v", err)
			}
			defer ref.Close()

			m, err := Load(writeNanbeigeTinyGGUF(t, ref), Options{Backend: "cpu"})
			if err != nil {
				t.Fatalf("Load GGUF: %v", err)
			}
			defer m.Close()

			ids := make([]int, 32)
			for i := range ids {
				ids[i] = (i*37 + 5) % ref.w.Arch.VocabSize
			}
			rc, gc := ref.NewCache(0), m.NewCache(0)
			for pos, id := range ids {
				want, err := ref.forward(id, rc)
				if err != nil {
					t.Fatalf("ref forward(%d): %v", id, err)
				}
				got, err := m.forward(id, gc)
				if err != nil {
					t.Fatalf("GGUF forward(%d): %v", id, err)
				}
				cos := cosine(got, want)
				var maxAbs float64
				for i := range got {
					maxAbs = max(maxAbs, math.Abs(float64(got[i]-want[i])))
				}
				if argmaxF32(got) != argmaxF32(want) || nanbeigeBelow(cos, 0.99999) || nanbeigeAbove(maxAbs, 1e-4) {
					t.Fatalf("GGUF parity miss at position %d: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e",
						pos, argmaxF32(got), argmaxF32(want), cos, maxAbs)
				}
			}
		})
	}
}

// nanbeigeTinyWith copies the tiny checkpoint into a temporary directory with config.json values replaced.
func nanbeigeTinyWith(t *testing.T, set map[string]any) string {
	t.Helper()
	dir := t.TempDir()
	raw, err := os.ReadFile("testdata/nanbeige-tiny/config.json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	maps.Copy(cfg, set)
	if raw, err = json.Marshal(cfg); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	st, err := os.ReadFile("testdata/nanbeige-tiny/model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), st, 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

// With skip_loop_final_norm true, model.norm runs only before the LM head, not between loops. The golden is refforward's
// decode of the tiny checkpoint with that one config value changed (nanbeige_tiny_skipnorm_inputs.json says how it was
// anchored); regenerate it by running the //go:generate line above with -ckpt set to such a copy and the skipnorm inputs
// and golden paths.
func TestNanbeigeTiny_skipLoopFinalNormParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/nanbeige_tiny_skipnorm_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load(nanbeigeTinyWith(t, map[string]any{"skip_loop_final_norm": true}), Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	if a := m.w.Arch; a.Loop == nil || !a.Loop.SkipFinalNorm || a.Loop.PhysLayers != 2 || a.NumLayers != 4 {
		t.Fatalf("Loop=%+v NumLayers=%d, want 2 physical layers, 4 visits and SkipFinalNorm", a.Loop, a.NumLayers)
	}

	c := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		if logits, err = m.forward(id, c); err != nil {
			t.Fatalf("Forward(%d): %v", id, err)
		}
	}
	cos := cosine(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		maxAbs = max(maxAbs, math.Abs(float64(logits[i]-g.LastLogits[i])))
	}
	if argmaxF32(logits) != g.Argmax || nanbeigeBelow(cos, 0.99999) || nanbeigeAbove(maxAbs, 1e-4) {
		t.Fatalf("parity miss: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", argmaxF32(logits), g.Argmax, cos, maxAbs)
	}
	next := g.Argmax
	for i, want := range g.ContinuationIDs {
		if next != want {
			t.Fatalf("continuation[%d] = %d, want %d", i, next, want)
		}
		if i+1 < len(g.ContinuationIDs) {
			if logits, err = m.forward(next, c); err != nil {
				t.Fatalf("Forward(cont[%d]=%d): %v", i, next, err)
			}
			next = argmaxF32(logits)
		}
	}
}

// writeNanbeigeTinyGGUF writes ref's weights as a nanbeige GGUF, with q/k permuted (llamaCppPermute) the way llama.cpp's
// converter writes them, and returns its path.
func writeNanbeigeTinyGGUF(t *testing.T, ref *Model) string {
	t.Helper()
	a := ref.w.Arch
	hidden, inter, physLayers := a.HiddenDim, a.IntermediateDim, a.Loop.PhysLayers
	heads, kvH, hd, vocab := a.NumHeads, a.NumKVHeads, a.HeadDim, a.VocabSize

	kvs := []ggufKV{
		kvStr("general.architecture", "nanbeige"),
		kvU32("nanbeige.block_count", uint32(physLayers)),
		kvU32("nanbeige.context_length", 256),
		kvU32("nanbeige.embedding_length", uint32(hidden)),
		kvU32("nanbeige.feed_forward_length", uint32(inter)),
		kvU32("nanbeige.attention.head_count", uint32(heads)),
		kvU32("nanbeige.attention.head_count_kv", uint32(kvH)),
		kvU32("nanbeige.attention.key_length", uint32(hd)),
		kvU32("nanbeige.attention.value_length", uint32(hd)),
		kvF32("nanbeige.rope.freq_base", float32(a.RoPEGlobalBase)),
		kvF32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5),
		kvU32("nanbeige.num_loops", uint32(a.NumLayers/physLayers)),
	}
	if sc := a.RoPEScaling; sc != nil {
		kvs = append(kvs, kvStr("nanbeige.rope.scaling.type", "linear"), kvF32("nanbeige.rope.scaling.factor", float32(sc.Factor)))
	}

	u := func(ds ...int) []uint64 {
		out := make([]uint64, len(ds))
		for i, d := range ds {
			out[i] = uint64(d)
		}
		return out
	}

	var ts []ggufDataTensor
	ts = append(ts,
		ggufDataTensor{"token_embd.weight", u(hidden, vocab), wmF32(ref.w.Embed)},
		ggufDataTensor{"output.weight", u(hidden, vocab), wmF32(ref.w.LMHead)},
		ggufDataTensor{"output_norm.weight", u(hidden), ref.w.FinalNorm},
	)
	for i := range physLayers {
		l := &ref.w.Layers[i]
		gp := fmt.Sprintf("blk.%d.", i)
		ts = append(ts,
			ggufDataTensor{gp + "attn_norm.weight", u(hidden), l.PreAttnNorm},
			ggufDataTensor{gp + "ffn_norm.weight", u(hidden), l.PreMLPNorm},
			ggufDataTensor{gp + "attn_q.weight", u(hidden, heads*hd), llamaCppPermute(wmF32(l.QProj), heads*hd, hidden, heads)},
			ggufDataTensor{gp + "attn_k.weight", u(hidden, kvH*hd), llamaCppPermute(wmF32(l.KProj), kvH*hd, hidden, kvH)},
			ggufDataTensor{gp + "attn_v.weight", u(hidden, kvH*hd), wmF32(l.VProj)},
			ggufDataTensor{gp + "attn_output.weight", u(heads*hd, hidden), wmF32(l.OProj)},
			ggufDataTensor{gp + "ffn_gate.weight", u(hidden, inter), wmF32(l.GateProj)},
			ggufDataTensor{gp + "ffn_up.weight", u(hidden, inter), wmF32(l.UpProj)},
			ggufDataTensor{gp + "ffn_down.weight", u(inter, hidden), wmF32(l.DownProj)},
		)
	}

	path := filepath.Join(t.TempDir(), "nanbeige-tiny.gguf")
	if err := os.WriteFile(path, buildGGUFData(kvs, ts), 0o600); err != nil {
		t.Fatalf("write gguf: %v", err)
	}
	return path
}

// A looped decoder's .giw stores each physical layer once: a streamed transcode (GGUF and safetensors directory) writes the
// same body as serializing the resident load, the loaded weights' later visits alias their physical layer's tensors, and a
// bundle from the directory decodes bit-identically to the direct load.
func TestNanbeige_giwStoresPhysicalLayers(t *testing.T) {
	ref, err := Load("testdata/nanbeige-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load safetensors ref: %v", err)
	}
	ggufPath := writeNanbeigeTinyGGUF(t, ref)
	ref.Close()

	for _, src := range []string{ggufPath, "testdata/nanbeige-tiny"} {
		for _, quant := range []string{"f32", "int8", "int4"} {
			t.Run(filepath.Base(src)+"/"+quant, func(t *testing.T) {
				direct, err := Load(src, Options{Quant: quant, DirectLoad: true})
				if err != nil {
					t.Fatalf("direct load: %v", err)
				}
				defer direct.Close()

				resBlob, err := SerializeWeightsForTarget(direct.w, "nanbeige", giwcodec.TargetNone)
				if err != nil {
					t.Fatalf("SerializeWeightsForTarget: %v", err)
				}
				var streamBuf bytes.Buffer
				if filepath.Ext(src) == ".gguf" {
					_, err = StreamTranscodeGGUF(context.Background(), src, &streamBuf, quant, false, giwcodec.TargetNone, "nanbeige")
				} else {
					_, err = StreamTranscodeDir(context.Background(), src, &streamBuf, quant, false, giwcodec.TargetNone, "nanbeige")
				}
				if err != nil {
					t.Fatalf("stream transcode: %v", err)
				}
				rRes, _, _, err := giwcodec.ReadHeadReader(resBlob)
				if err != nil {
					t.Fatalf("ReadHeadReader(res): %v", err)
				}
				rStr, _, _, err := giwcodec.ReadHeadReader(streamBuf.Bytes())
				if err != nil {
					t.Fatalf("ReadHeadReader(stream): %v", err)
				}
				if res, str := resBlob[rRes.Off:len(resBlob)-4], streamBuf.Bytes()[rStr.Off:streamBuf.Len()-4]; !bytes.Equal(res, str) {
					t.Fatalf("streamed .giw body (%d bytes) differs from resident .giw body (%d bytes)", len(str), len(res))
				}

				w, err := LoadSerializedWeights(resBlob)
				if err != nil {
					t.Fatalf("LoadSerializedWeights: %v", err)
				}
				if len(w.Layers) != 4 {
					t.Fatalf("loaded %d visits, want 4", len(w.Layers))
				}
				for i := 2; i < 4; i++ {
					if &w.Layers[i].PreAttnNorm[0] != &w.Layers[i-2].PreAttnNorm[0] {
						t.Fatalf("visit %d does not alias physical layer %d's tensors", i, i-2)
					}
				}

				if filepath.Ext(src) == ".gguf" {
					return // a .giw bundle from a GGUF carries its tokenizer, which the synthetic file has none of
				}
				giwPath := filepath.Join(t.TempDir(), "nanbeige."+quant+".giw")
				if err := TranscodeGIW(context.Background(), src, giwPath, quant, false, giwcodec.TargetNone); err != nil {
					t.Fatalf("TranscodeGIW: %v", err)
				}
				loaded, err := Load(giwPath, Options{Backend: "cpu"})
				if err != nil {
					t.Fatalf("Load(.giw): %v", err)
				}
				defer loaded.Close()
				dc, lc := direct.NewCache(0), loaded.NewCache(0)
				for pos, id := range []int{3, 17, 42, 5, 88, 23} {
					want, err := direct.forward(id, dc)
					if err != nil {
						t.Fatalf("direct forward: %v", err)
					}
					got, err := loaded.forward(id, lc)
					if err != nil {
						t.Fatalf(".giw forward: %v", err)
					}
					for v := range got {
						if math.Float32bits(got[v]) != math.Float32bits(want[v]) {
							t.Fatalf("pos %d vocab %d: .giw %g, direct %g", pos, v, got[v], want[v])
						}
					}
				}
			})
		}
	}
}

// nanbeigeBelow reports whether v misses the floor: a NaN misses every bar, where v < floor would let it pass.
func nanbeigeBelow(v, floor float64) bool { return !(v >= floor) }

// nanbeigeAbove reports whether v exceeds the ceiling, a NaN included.
func nanbeigeAbove(v, ceil float64) bool { return !(v <= ceil) }

// nanbeigeRealBarMiss is the real-weight check's bar (nanbeige_real_test.go): top-1 agreement and mean cosine over every
// teacher-forced position, each at its floor.
func nanbeigeRealBarMiss(top1, meanCos float64) bool {
	return nanbeigeBelow(top1, nanbeigeRealMinTop1) || nanbeigeBelow(meanCos, nanbeigeRealMinMeanCos)
}

// The bar's floors, here rather than in the realckpt file so the bar's own test runs untagged.
const (
	nanbeigeRealMinTop1    = 0.95
	nanbeigeRealMinMeanCos = 0.99
)

// nanbeigeRealPaths reads the real-weight check's checkpoint paths from the environment. It skips (skip true) only when a
// required variable is unset; a variable that is set to a path that does not exist is an error, so a typo fails the run
// instead of passing it as a skip. An optional variable that is unset comes back "".
func nanbeigeRealPaths(getenv func(string) string, required, optional []string) (paths map[string]string, skip bool, err error) {
	paths = map[string]string{}
	for _, k := range required {
		if getenv(k) == "" {
			return nil, true, nil
		}
	}
	for _, k := range append(slices.Clone(required), optional...) {
		p := getenv(k)
		if p == "" {
			continue
		}
		if _, err := os.Stat(p); err != nil {
			return nil, false, fmt.Errorf("%s=%s: %w", k, p, err)
		}
		paths[k] = p
	}
	return paths, false, nil
}

// A NaN cosine or agreement fails the real-weight bar and the tiny gates; it must not compare its way past them.
func TestNanbeigeBar_nanFails(t *testing.T) {
	nan := math.NaN()
	if !nanbeigeRealBarMiss(nan, 1) || !nanbeigeRealBarMiss(1, nan) {
		t.Error("a NaN top-1 or mean cosine passed the real-weight bar")
	}
	if nanbeigeRealBarMiss(nanbeigeRealMinTop1, nanbeigeRealMinMeanCos) {
		t.Error("values at the floors missed the bar")
	}
	if !nanbeigeBelow(nan, 0.99999) || !nanbeigeAbove(nan, 1e-4) {
		t.Error("a NaN cosine or max difference passed a tiny gate")
	}
	row := []float32{1, 2, 3}
	_, meanCos, _ := nanbeigeAgreement([][]float32{{float32(nan), 2, 3}, row}, [][]float32{row, row})
	if !nanbeigeRealBarMiss(1, meanCos) {
		t.Errorf("a NaN logit row gave mean cosine %v, which passed the bar", meanCos)
	}
}

// Unset required variables skip the real-weight check; a set variable naming a missing path fails it.
func TestNanbeigeRealPaths_missingPathFails(t *testing.T) {
	dir := t.TempDir()
	env := func(m map[string]string) func(string) string { return func(k string) string { return m[k] } }
	req, opt := []string{"A", "B"}, []string{"C"}
	if _, skip, err := nanbeigeRealPaths(env(map[string]string{"A": dir}), req, opt); !skip || err != nil {
		t.Errorf("one required variable unset: skip=%v err=%v, want a skip", skip, err)
	}
	for _, m := range []map[string]string{
		{"A": dir, "B": filepath.Join(dir, "absent")},
		{"A": dir, "B": dir, "C": filepath.Join(dir, "absent")},
	} {
		if _, skip, err := nanbeigeRealPaths(env(m), req, opt); skip || err == nil {
			t.Errorf("%v: skip=%v err=%v, want an error", m, skip, err)
		}
	}
	paths, skip, err := nanbeigeRealPaths(env(map[string]string{"A": dir, "B": dir}), req, opt)
	if skip || err != nil || paths["A"] != dir || paths["C"] != "" {
		t.Errorf("all present: paths=%v skip=%v err=%v", paths, skip, err)
	}
}

// Linear rope_scaling (positions divided by the factor) against a refforward golden for the tiny checkpoint at rope_theta 1e4
// and factor 4 (nanbeige_tiny_linear_inputs.json says how it was anchored). The same checkpoint unscaled misses the golden, so
// the test sees the scaling, not just a load that accepts it.
func TestNanbeigeTiny_linearRopeScalingParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/nanbeige_tiny_linear_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	last := func(cfg map[string]any) []float32 {
		m, err := Load(nanbeigeTinyWith(t, cfg), Options{Backend: "cpu"})
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		defer m.Close()
		c := m.NewCache(0)
		var logits []float32
		for _, id := range g.PromptIDs {
			if logits, err = m.forward(id, c); err != nil {
				t.Fatalf("Forward(%d): %v", id, err)
			}
		}
		return logits
	}
	diff := func(a, b []float32) (cos, maxAbs float64) {
		for i := range a {
			maxAbs = max(maxAbs, math.Abs(float64(a[i]-b[i])))
		}
		return cosine(a, b), maxAbs
	}

	got := last(map[string]any{"rope_theta": 10000.0, "rope_scaling": map[string]any{"type": "linear", "factor": 4.0}})
	if cos, maxAbs := diff(got, g.LastLogits); argmaxF32(got) != g.Argmax || nanbeigeBelow(cos, 0.99999) || nanbeigeAbove(maxAbs, 1e-4) {
		t.Fatalf("parity miss: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", argmaxF32(got), g.Argmax, cos, maxAbs)
	}
	if _, maxAbs := diff(last(map[string]any{"rope_theta": 10000.0}), g.LastLogits); maxAbs < 1e-2 {
		t.Fatalf("the unscaled checkpoint is within %.3e of the scaled golden: the scaling is not visible at this length", maxAbs)
	}
}

// nanbeigeAgreement is the fraction of positions whose argmax agrees, and the mean and minimum cosine, of got against want.
func nanbeigeAgreement(got, want [][]float32) (top1, meanCos, minCos float64) {
	minCos = math.Inf(1)
	for i := range want {
		if argmaxF32(got[i]) == argmaxF32(want[i]) {
			top1++
		}
		c := cosine(got[i], want[i])
		meanCos += c
		minCos = min(minCos, c)
	}
	n := float64(len(want))
	return top1 / n, meanCos / n, minCos
}
