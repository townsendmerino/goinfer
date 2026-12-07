package decoder

import (
	"context"
	"math"
	"os"
	"runtime"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// TestW4A8Pre_decodeBitIdenticalAndTaken is R-13's goinfer gate: decoding with
// each layer's normed row quantized once for the projections that share it (q/k/v, gate/up, every MoE expert) gives the
// logits bits of decoding with every matmul quantizing its own input (w4a8PreOff), on dense and MoE tiny fixtures at
// int4, with one activation scale per row and per 32. The shared path must have run: at least two matmuls a layer a
// token (a DeltaNet layer's in_proj_qkv and in_proj_z), and none with it off.
func TestW4A8Pre_decodeBitIdenticalAndTaken(t *testing.T) {
	defer func() { w4a8PreOff = false }()
	for _, fx := range []string{"../testdata/llama-attnfa-tiny", "../testdata/mixtral-tiny", "../testdata/llama4-tiny", "../testdata/deepseek-tiny",
		"../testdata/qwen35-tiny", "../testdata/qwen3next-tiny", "../testdata/kimi-tiny", "../testdata/gemma4-dense-twogeom-tiny", "../testdata/gemma4-moe-tiny"} {
		if _, err := os.Stat(fx + "/config.json"); err != nil {
			t.Logf("%s: no fixture", fx)
			continue
		}
		for _, group := range []int{0, 32} {
			const steps = 32
			run := func(off bool) ([][]float32, int64, int) {
				w4a8PreOff = off
				m, err := Load(fx, Options{Quant: "int4", ActQuantGroup: group})
				if err != nil {
					t.Fatalf("%s: load: %v", fx, err)
				}
				defer m.Close()
				cache := m.NewCache(steps + 4)
				c0 := w4a8PreCalls.Load()
				var out [][]float32
				for i := range steps {
					lg, err := m.forward((i*7919+3)%m.w.Arch.VocabSize, cache)
					if err != nil {
						t.Fatalf("%s step %d: %v", fx, i, err)
					}
					out = append(out, slices.Clone(lg))
				}
				return out, w4a8PreCalls.Load() - c0, m.w.Arch.NumLayers
			}
			off, offCalls, _ := run(true)
			on, onCalls, layers := run(false)
			if offCalls != 0 || onCalls < int64(2*layers*steps) {
				t.Fatalf("%s group %d: shared-block matmuls %d with the path off, %d on (want 0 and at least %d)", fx, group, offCalls, onCalls, 2*layers*steps)
			}
			for s := range on {
				for j := range on[s] {
					if math.Float32bits(on[s][j]) != math.Float32bits(off[s][j]) {
						t.Fatalf("%s group %d step %d logit %d: shared %v, per-matmul %v", fx, group, s, j, on[s][j], off[s][j])
					}
				}
			}
			t.Logf("%s group %d: %d steps bit-identical; %d matmuls on a shared block (%.1f a layer a token)", fx, group, steps, onCalls, float64(onCalls)/float64(layers*steps))
		}
	}
}

// TestW4A8Pre_prefillBitIdenticalAndTaken extends R-13's gate to the batched prefill (forwardN): a 40-token prompt's
// logits, every row, are bit-identical with the K-row block quantized once per projection group and with a
// quantization per matmul, on a dense, a Qwen3.5 hybrid and a Gemma 4 fixture, and the shared path ran.
func TestW4A8Pre_prefillBitIdenticalAndTaken(t *testing.T) {
	defer func() { w4a8PreOff = false }()
	const n = 40
	ids := make([]int, n)
	for i := range ids {
		ids[i] = (i*7919 + 3) % 200
	}
	for _, fx := range []string{"../testdata/llama-attnfa-tiny", "../testdata/qwen35-tiny", "../testdata/gemma4-dense-twogeom-tiny"} {
		if _, err := os.Stat(fx + "/config.json"); err != nil {
			t.Logf("no fixture %s", fx)
			continue
		}
		for _, group := range []int{0, 32} {
			run := func(off bool) ([][]float32, int64, int) {
				w4a8PreOff = off
				m, err := Load(fx, Options{Quant: "int4", ActQuantGroup: group})
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				c0 := w4a8PreCalls.Load()
				out, err := m.forwardN(context.Background(), ids, m.NewCache(n+4))
				if err != nil {
					t.Fatal(err)
				}
				return out, w4a8PreCalls.Load() - c0, m.w.Arch.NumLayers
			}
			off, offCalls, _ := run(true)
			on, onCalls, layers := run(false)
			if offCalls != 0 || onCalls < int64(2*layers) {
				t.Fatalf("%s group %d: shared-block matmuls %d off, %d on (want 0 and at least %d)", fx, group, offCalls, onCalls, 2*layers)
			}
			for r := range on {
				for j := range on[r] {
					if math.Float32bits(on[r][j]) != math.Float32bits(off[r][j]) {
						t.Fatalf("%s group %d row %d logit %d: shared %v, per-matmul %v", fx, group, r, j, on[r][j], off[r][j])
					}
				}
			}
			t.Logf("%s group %d: %d rows bit-identical; %d matmuls on a shared block", fx, group, len(on), onCalls)
		}
	}
}

// TestAMD64Row4_optInLayout verifies Options.AMD64Row4: on amd64, library loads
// default to canonical (uniform across VNNI and non-VNNI CPUs), while AMD64Row4:
// true opts an explicit CPU load into LayoutRow4 where the CPU supports it,
// bit-identical to canonical on both decode and batched prefill.
func TestAMD64Row4_optInLayout(t *testing.T) {
	const fx = "../testdata/llama-attnfa-tiny"
	mOff, err := Load(fx, Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load default: %v", err)
	}
	defer mOff.Close()
	mOn, err := Load(fx, Options{Backend: "cpu", Quant: "int4", Knobs: &Knobs{"GOINFER_AMD64_ROW4": "1"}})
	if err != nil {
		t.Fatalf("load AMD64Row4: %v", err)
	}
	defer mOn.Close()

	if runtime.GOARCH == "amd64" {
		if got := mOff.w.Layers[0].QProj.Int4Layout(); got != "canonical" {
			t.Errorf("amd64 default QProj layout = %q, want canonical", got)
		}
		if linalg.PreferredInt4Layout(mOn.w.Layers[0].QProj.Rows(), mOn.w.Layers[0].QProj.Cols(), 32) == linalg.LayoutRow4 {
			if got := mOn.w.Layers[0].QProj.Int4Layout(); got != "row4" {
				t.Errorf("amd64 AMD64Row4=true QProj layout = %q, want row4", got)
			}
		}
	}

	cOff, cOn := mOff.NewCache(16), mOn.NewCache(16)
	tokens := []int{1, 2, 3, 4, 5, 6}
	lgOff, err := mOff.forwardN(context.Background(), tokens, cOff)
	if err != nil {
		t.Fatalf("forwardN off: %v", err)
	}
	lgOn, err := mOn.forwardN(context.Background(), tokens, cOn)
	if err != nil {
		t.Fatalf("forwardN on: %v", err)
	}
	for s := range lgOff {
		for i := range lgOff[s] {
			if math.Float32bits(lgOff[s][i]) != math.Float32bits(lgOn[s][i]) {
				t.Fatalf("prefill step %d logit[%d]: off=%v on=%v", s, i, lgOff[s][i], lgOn[s][i])
			}
		}
	}
	for step := range 4 {
		dOff, err := mOff.forward(step+7, cOff)
		if err != nil {
			t.Fatalf("decode off step %d: %v", step, err)
		}
		dOn, err := mOn.forward(step+7, cOn)
		if err != nil {
			t.Fatalf("decode on step %d: %v", step, err)
		}
		for i := range dOff {
			if math.Float32bits(dOff[i]) != math.Float32bits(dOn[i]) {
				t.Fatalf("decode step %d logit[%d]: off=%v on=%v", step, i, dOff[i], dOn[i])
			}
		}
	}
}
