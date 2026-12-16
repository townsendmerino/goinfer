//go:build gpu && goinfer_testhooks

package webgpu

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestNonGatedGeluResidentParityWebGPU verifies StarCoder2 (starcoder2-tiny), StarCoder / GPTBigCode (gpt-bigcode-tiny),
// and GPT-2 (synthetic tiny fixture with Conv1D weights, LayerNorm biases, learned positional embeddings, and QKV/O/MLP
// biases) load resident on WebGPU and match the CPU reference at the same quant across multiple positions (including
// pos > 0 and past StarCoder2's sliding window) and multi-token ForwardN prompts.
func TestNonGatedGeluResidentParityWebGPU(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}

	gpt2Dir := writeTinyGPT2Fixture(t)
	cases := []struct {
		name           string
		dir            string
		wantLearnedPos bool
	}{
		{"starcoder2-tiny", filepath.Join("../../decoder/testdata/starcoder2-tiny"), false},
		{"gpt-bigcode-tiny", filepath.Join("../../decoder/testdata/gpt-bigcode-tiny"), true},
		{"gpt2-tiny", gpt2Dir, true},
	}

	const nPos = 24
	const cosBar, relBar = 0.995, 0.15

	for _, tc := range cases {
		for _, quant := range []string{"int8int8", "int4"} {
			t.Run(tc.name+"/"+quant, func(t *testing.T) {
				cpu, err := decoder.Load(tc.dir, decoder.Options{Backend: "cpu", Quant: quant})
				if err != nil {
					t.Fatal(err)
				}
				defer cpu.Close()
				_, _, _, _, _, _, vocab := cpu.Dims()
				toks := make([]int, nPos)
				for i := range toks {
					toks[i] = (i*17 + 3) % vocab
				}
				cache := cpu.NewCache(nPos)
				want := make([][]float32, nPos)
				for i, tok := range toks {
					l, err := cpu.ForwardForTest(tok, cache)
					if err != nil {
						t.Fatal(err)
					}
					want[i] = append([]float32(nil), l...)
				}

				m, err := decoder.Load(tc.dir, decoder.Options{Backend: "webgpu", Quant: quant})
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				if !strings.Contains(m.DecodePath(), "resident") {
					t.Fatalf("%s (%s) did not load resident: decode path=%q decline=%q", tc.name, quant, m.DecodePath(), m.ResidentDecline())
				}
				rd, ok := m.ResidentForwardForTest().(*residentDecoder)
				if !ok || !rd.rm.LayerNorm || !rd.rm.NonGatedMLP || !rd.rm.NonGatedGELUTanh {
					t.Fatalf("%s (%s) missing expected resident flags (LayerNorm=%v NonGatedMLP=%v NonGatedGELUTanh=%v): decline=%q",
						tc.name, quant, ok && rd.rm.LayerNorm, ok && rd.rm.NonGatedMLP, ok && rd.rm.NonGatedGELUTanh, m.ResidentDecline())
				}
				if rd.learnedPos != tc.wantLearnedPos {
					t.Fatalf("%s (%s): learnedPos=%v, want %v", tc.name, quant, rd.learnedPos, tc.wantLearnedPos)
				}

				// Sequential decode over nPos positions (including pos > 0 and past StarCoder2's window=16).
				rd.Reset()
				cosW, relW := 1.0, 0.0
				embs := make([][]float32, nPos)
				for i, tok := range toks {
					embs[i] = m.EmbedResidentForTest(tok)
					got, err := rd.Forward(embs[i], i)
					if err != nil {
						t.Fatal(err)
					}
					c, r := logitCosRel(got, want[i])
					cosW, relW = math.Min(cosW, c), math.Max(relW, r)
				}
				t.Logf("%s (%s) seq(%d): worst cos=%.6f relL2=%.4g", tc.name, quant, nPos, cosW, relW)
				if !(cosW >= cosBar && relW <= relBar) {
					t.Errorf("%s (%s) seq diverges from CPU: worst cos=%.6f (want >= %g), relL2=%.4g (want <= %g)",
						tc.name, quant, cosW, cosBar, relW, relBar)
				}

				// Multi-token ForwardN prompt (prompt length > 1, exercising learnedPos batching and multi-token KV).
				const nBatch = 6
				rd.Reset()
				batchOut, err := rd.ForwardN(embs[:nBatch], 0)
				if err != nil {
					t.Fatalf("ForwardN: %v", err)
				}
				cosB, relB := 1.0, 0.0
				for i := range nBatch {
					c, r := logitCosRel(batchOut[i], want[i])
					cosB, relB = math.Min(cosB, c), math.Max(relB, r)
				}
				t.Logf("%s (%s) ForwardN(%d): worst cos=%.6f relL2=%.4g", tc.name, quant, nBatch, cosB, relB)
				if !(cosB >= cosBar && relB <= relBar) {
					t.Errorf("%s (%s) ForwardN diverges from CPU: worst cos=%.6f (want >= %g), relL2=%.4g (want <= %g)",
						tc.name, quant, cosB, cosBar, relB, relBar)
				}

				// Batched prefill must decline LayerNorm / non-gated MLP models.
				rd.Reset()
				if _, err := rd.PrefillLast(context.Background(), embs[:4], 0); err == nil {
					t.Errorf("%s (%s): PrefillLast admitted a LayerNorm/non-gated-MLP model", tc.name, quant)
				}
			})
		}
	}
}

// TestGPT2RealCheckpointWebGPU runs the local ~/models/gpt2 checkpoint (when present) resident on WebGPU against CPU at
// int8int8: it logs both greedy continuations and gates teacher-forced logits across the prompt + CPU continuation
// (mean cosine >= 0.99, worst >= 0.95, every argmax diff a near-tie within 3% of the CPU logit range) plus Reset replay.
func TestGPT2RealCheckpointWebGPU(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("no home dir: %v", err)
	}
	dir := filepath.Join(home, "models", "gpt2")
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("no local gpt2 checkpoint at %s", dir)
	}

	const quant = "int8int8"
	const nGen = 16
	prompt := []int{15496, 11, 616, 1438, 318} // "Hello, my name is"

	mCPU, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: quant})
	if err != nil {
		t.Fatal(err)
	}
	defer mCPU.Close()
	c := mCPU.NewCache(len(prompt) + nGen)
	var cpuLogits [][]float32
	var seq []int
	seq = append(seq, prompt...)
	for _, tok := range prompt {
		l, err := mCPU.ForwardForTest(tok, c)
		if err != nil {
			t.Fatal(err)
		}
		cpuLogits = append(cpuLogits, append([]float32(nil), l...))
	}
	cpuCont := make([]int, 0, nGen)
	for range nGen {
		next := argmaxF32(cpuLogits[len(cpuLogits)-1])
		cpuCont = append(cpuCont, next)
		seq = append(seq, next)
		l, err := mCPU.ForwardForTest(next, c)
		if err != nil {
			t.Fatal(err)
		}
		cpuLogits = append(cpuLogits, append([]float32(nil), l...))
	}

	mGPU, err := decoder.Load(dir, decoder.Options{Backend: "webgpu", Quant: quant})
	if err != nil {
		t.Fatal(err)
	}
	defer mGPU.Close()
	if !strings.Contains(mGPU.DecodePath(), "resident") {
		t.Fatalf("gpt2 did not load resident on webgpu: path=%q decline=%q", mGPU.DecodePath(), mGPU.ResidentDecline())
	}
	rd := mGPU.ResidentForwardForTest().(*residentDecoder)

	// Free-running greedy continuation for comparison.
	rd.Reset()
	var last []float32
	for i, tok := range prompt {
		last, err = rd.Forward(mGPU.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatal(err)
		}
	}
	gpuCont := make([]int, 0, nGen)
	for step := range nGen {
		next := argmaxF32(last)
		gpuCont = append(gpuCont, next)
		last, err = rd.Forward(mGPU.EmbedResidentForTest(next), len(prompt)+step)
		if err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("gpt2 real (%s, path=%s): greedy cpu=%v gpu=%v", quant, mGPU.DecodePath(), cpuCont, gpuCont)

	// Teacher-forced parity on the CPU's sequence (prompt + continuation).
	rd.Reset()
	cosSum, cosW := 0.0, 1.0
	var firstRun [][]float32
	for i, tok := range seq {
		got, err := rd.Forward(mGPU.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatal(err)
		}
		if i < 8 {
			firstRun = append(firstRun, append([]float32(nil), got...))
		}
		want := cpuLogits[i]
		cos, _ := logitCosRel(got, want)
		cosSum += cos
		cosW = math.Min(cosW, cos)
		ga, wa := argmaxF32(got), argmaxF32(want)
		if ga != wa {
			lo, hi := want[0], want[0]
			for _, v := range want {
				if v < lo {
					lo = v
				}
				if v > hi {
					hi = v
				}
			}
			gap := float64(want[wa]-want[ga]) / float64(hi-lo)
			t.Logf("  pos %d argmax diff: cpu=%d gpu=%d (cpu gap=%.4f of range)", i, wa, ga, gap)
			if gap > 0.03 {
				t.Errorf("pos %d argmax diff not a near-tie: cpu=%d gpu=%d (gap=%.4f > 0.03)", i, wa, ga, gap)
			}
		}
	}
	meanCos := cosSum / float64(len(seq))
	t.Logf("gpt2 real teacher-forced (%d pos): mean cos=%.6f worst cos=%.6f", len(seq), meanCos, cosW)
	if meanCos < 0.99 || cosW < 0.95 {
		t.Errorf("gpt2 real teacher-forced parity below bar: mean=%.6f (want >= 0.99) worst=%.6f (want >= 0.95)", meanCos, cosW)
	}

	// Replay after Reset must reproduce identical logits.
	rd.Reset()
	worstReplay := 1.0
	for i := range firstRun {
		got, err := rd.Forward(mGPU.EmbedResidentForTest(seq[i]), i)
		if err != nil {
			t.Fatal(err)
		}
		cos, _ := logitCosRel(got, firstRun[i])
		worstReplay = math.Min(worstReplay, cos)
	}
	if worstReplay < 0.9999999 {
		t.Errorf("replay after Reset drifted: worst self-cos=%.9f", worstReplay)
	}
}

func logitCosRel(got, want []float32) (float64, float64) {
	var ab, aa, bb, dd float64
	for j := range got {
		g, r := float64(got[j]), float64(want[j])
		ab, aa, bb, dd = ab+g*r, aa+g*g, bb+r*r, dd+(g-r)*(g-r)
	}
	c, r := ab/math.Sqrt(aa*bb), math.Sqrt(dd/bb)
	if math.IsNaN(c) || math.IsNaN(r) {
		return -2, math.Inf(1)
	}
	return c, r
}

func argmaxF32(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// writeTinyGPT2Fixture writes a minimal deterministic GPT-2 safetensors checkpoint (2 layers, n_embd=64, n_head=4,
// n_inner=128, vocab_size=256, n_positions=64) with non-zero LayerNorm biases, learned position embeddings, Conv1D
// weights, and QKV/O/MLP biases.
func writeTinyGPT2Fixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	const (
		vocab = 256
		nPos  = 64
		h     = 64
		inter = 128
		nL    = 2
		nH    = 4
	)
	cfg := map[string]any{
		"model_type":          "gpt2",
		"vocab_size":          vocab,
		"n_positions":         nPos,
		"n_embd":              h,
		"n_layer":             nL,
		"n_head":              nH,
		"n_inner":             inter,
		"activation_function": "gelu_new",
		"layer_norm_epsilon":  1e-5,
	}
	cfgBytes, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	rng := rand.New(rand.NewPCG(42, 99))
	fill := func(n int, scale, bias float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64()*scale + bias)
		}
		return out
	}

	type tensor struct {
		name  string
		shape []int
		data  []float32
	}
	var ts []tensor
	add := func(name string, shape []int, data []float32) {
		ts = append(ts, tensor{name: name, shape: shape, data: data})
	}
	add("wte.weight", []int{vocab, h}, fill(vocab*h, 0.4, 0))
	add("wpe.weight", []int{nPos, h}, fill(nPos*h, 0.35, 0))
	add("ln_f.weight", []int{h}, fill(h, 0.1, 1.0))
	add("ln_f.bias", []int{h}, fill(h, 0.25, 0.1))
	for i := range nL {
		p := fmt.Sprintf("h.%d.", i)
		add(p+"ln_1.weight", []int{h}, fill(h, 0.1, 1.0))
		add(p+"ln_1.bias", []int{h}, fill(h, 0.25, -0.05))
		add(p+"attn.c_attn.weight", []int{h, 3 * h}, fill(h*3*h, 0.25, 0))
		add(p+"attn.c_attn.bias", []int{3 * h}, fill(3*h, 0.2, 0))
		add(p+"attn.c_proj.weight", []int{h, h}, fill(h*h, 0.2, 0))
		add(p+"attn.c_proj.bias", []int{h}, fill(h, 0.2, 0.05))
		add(p+"ln_2.weight", []int{h}, fill(h, 0.1, 1.0))
		add(p+"ln_2.bias", []int{h}, fill(h, 0.25, 0.05))
		add(p+"mlp.c_fc.weight", []int{h, inter}, fill(h*inter, 0.25, 0))
		add(p+"mlp.c_fc.bias", []int{inter}, fill(inter, 0.25, -0.1))
		add(p+"mlp.c_proj.weight", []int{inter, h}, fill(inter*h, 0.2, 0))
		add(p+"mlp.c_proj.bias", []int{h}, fill(h, 0.25, 0.1))
	}

	header := make(map[string]any, len(ts))
	var off uint64
	for _, x := range ts {
		sz := uint64(len(x.data) * 4)
		header[x.name] = map[string]any{
			"dtype":        "F32",
			"shape":        x.shape,
			"data_offsets": []uint64{off, off + sz},
		}
		off += sz
	}
	hb, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := binary.Write(f, binary.LittleEndian, uint64(len(hb))); err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write(hb); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 4)
	for _, x := range ts {
		for _, v := range x.data {
			binary.LittleEndian.PutUint32(buf, math.Float32bits(v))
			if _, err := f.Write(buf); err != nil {
				t.Fatal(err)
			}
		}
	}
	return dir
}
