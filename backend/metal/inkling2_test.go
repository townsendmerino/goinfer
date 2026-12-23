//go:build darwin && goinfer_testhooks

package metal

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/guard/memgate"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

const inkling2TinyDir = "../../decoder/testdata/inkling2-loop-tiny"

type inkling2TinyGolden struct {
	InputIDs []int         `json:"input_ids"`
	Visits   [][][]float32 `json:"visits"`
	Logits   [][]float32   `json:"logits"`
}

func loadInkling2Golden(t *testing.T) inkling2TinyGolden {
	t.Helper()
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
	return g
}

func ink2Cosine32(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}

func ink2CPUSeqLogits(t *testing.T, m *decoder.Model, ids []int) [][]float32 {
	t.Helper()
	c := m.NewCache(len(ids) + 4)
	out := make([][]float32, len(ids))
	for i, id := range ids {
		lg, _, err := m.ForwardCapture(id, c, nil)
		if err != nil {
			t.Fatalf("CPU ForwardCapture pos %d: %v", i, err)
		}
		out[i] = slices.Clone(lg)
	}
	return out
}

func ink2EmbedRow(m *decoder.Model, id int) []float32 {
	w := m.Weights()
	h := make([]float32, w.Arch.HiddenDim)
	w.Embed.Row(id, h)
	return h
}

func TestInkling2ResidentParityMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	g := loadInkling2Golden(t)
	gguf := inkling2TinyDir + "/inkling2-loop-tiny.gguf"

	// The label is int8int8, not int8: a .giw loads on the CPU at the quant it was written with, and int8 is weight-only there
	// (float activations), while Metal runs both labels with int8 activations.
	giwInt8 := filepath.Join(t.TempDir(), "inkling2.int8int8.giw")
	if err := decoder.TranscodeGIW(context.Background(), gguf, giwInt8, "int8int8", false, giwcodec.TargetMetal); err != nil {
		t.Fatalf("TranscodeGIW(int8int8): %v", err)
	}
	giwInt4 := filepath.Join(t.TempDir(), "inkling2.int4.giw")
	if err := decoder.TranscodeGIW(context.Background(), gguf, giwInt4, "int4", false, giwcodec.TargetMetal); err != nil {
		t.Fatalf("TranscodeGIW(int4): %v", err)
	}

	cases := []struct {
		name    string
		path    string
		quant   string
		direct  bool
		kvPrec  string
		wantW8  bool
		pos0Cos float64
	}{
		{"gguf_int8int8_f16kv", gguf, "int8int8", true, "f16", true, 0.99},
		{"gguf_int4_f16kv", gguf, "int4", true, "f16", false, 0.9},
		{"giw_int8int8_f16kv", giwInt8, "int8int8", false, "f16", true, 0.99},
		{"giw_int4_f16kv", giwInt4, "int4", false, "f16", false, 0.9},
		{"giw_int8int8_f32kv", giwInt8, "int8int8", false, "f32", true, 0.99},
		{"giw_int8int8_i8kv", giwInt8, "int8int8", false, "i8", true, 0.9},
	}

	var ggufInt8 [][]float32 // the .gguf int8int8 logits at f16 KV, which the .giw case must reproduce bit for bit
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cpuM, err := decoder.Load(tc.path, decoder.Options{Backend: "cpu", Quant: tc.quant, DirectLoad: tc.direct})
			if err != nil {
				t.Fatalf("CPU Load: %v", err)
			}
			defer cpuM.Close()
			if got := cpuM.Quant(); got != tc.quant {
				t.Fatalf("the CPU reference loaded at %q, want %q: it would not run the arithmetic the resident runs", got, tc.quant)
			}
			wantCPU := ink2CPUSeqLogits(t, cpuM, g.InputIDs)
			// The int8 KV case logs its cosines, and keeps the position 0 bound and the mean-to-golden bound: it is exempt from
			// the every-position bound and the hidden-state bounds. This fixture's int8-activation outputs are unstable under KV rounding (an f16 KV
			// cache in place of f32 moves them on the CPU alone), and the CPU has no int8 KV run of this family to compare with.
			// TestInkling2AttendI8_equalsF32OnTheSameKV holds the int8 KV attention kernel.
			kvUnstable := tc.name == "giw_int8int8_i8kv"

			e2e, mr := loadInkling2Metal(t, tc.path, decoder.Options{
				Quant: tc.quant, DirectLoad: tc.direct, KVPrecision: tc.kvPrec, ResidentContext: 256,
			})
			r := mr.r

			if r.ink == nil {
				t.Fatal("r.ink is nil on an Inkling 2 resident build")
			}
			if got, want := len(r.ink.phys), 6; got != want {
				t.Fatalf("len(r.ink.phys) = %d, want %d physical layers", got, want)
			}
			if got, want := len(r.layers), 10; got != want {
				t.Fatalf("len(r.layers) = %d, want %d visits", got, want)
			}
			if r.ink.w8 != tc.wantW8 {
				t.Fatalf("r.ink.w8 = %v, want %v", r.ink.w8, tc.wantW8)
			}
			// Looped core visits [2,3], [4,5], [6,7] share physical layers 2 and 3 while keeping distinct conv windows.
			if r.layers[2].ink.phys != r.layers[4].ink.phys || r.layers[4].ink.phys != r.layers[6].ink.phys {
				t.Fatal("loop visits 2, 4, 6 do not alias physical layer 2")
			}
			if r.layers[2].ink.win == r.layers[4].ink.win {
				t.Fatal("loop visits 2 and 4 share a short-convolution window buffer")
			}

			// Verify scratch pricing and stepInputs agreement.
			checkInkling2LedgerAndScratch(t, tc.path, decoder.Options{
				Quant: tc.quant, DirectLoad: tc.direct, KVPrecision: tc.kvPrec, ResidentContext: 256,
			})

			pass1 := make([][]float32, len(g.InputIDs))
			worstCPU, worstGold, sumMetalGold, sumCPUGold := 1.0, 1.0, 0.0, 0.0
			for p, id := range g.InputIDs {
				emb := ink2EmbedRow(cpuM, id)
				lg, err := mr.Forward(emb, p)
				if err != nil {
					t.Fatalf("Forward pos %d: %v", p, err)
				}
				pass1[p] = slices.Clone(lg)
				t.Logf("pos %d: cpu-vs-golden %.5f metal-vs-cpu %.5f metal-vs-golden %.5f", p, ink2Cosine32(wantCPU[p], g.Logits[p]), ink2Cosine32(lg, wantCPU[p]), ink2Cosine32(lg, g.Logits[p]))
				cCPU := ink2Cosine32(lg, wantCPU[p])
				cGold := ink2Cosine32(lg, g.Logits[p])
				sumMetalGold += cGold
				sumCPUGold += ink2Cosine32(wantCPU[p], g.Logits[p])
				worstCPU = min(worstCPU, cCPU)
				worstGold = min(worstGold, cGold)
				if p == 0 && cCPU < tc.pos0Cos {
					t.Errorf("pos 0: cosine vs CPU %.6f < %.6f", cCPU, tc.pos0Cos)
				}
				if cCPU < 0.5 && !kvUnstable {
					t.Errorf("pos %d: cosine vs CPU %.6f: the resident has diverged", p, cCPU)
				}
			}
			// The tiny random model's logits are near-degenerate, so quantization alone moves them (the CPU's own cosine to the
			// f32 golden is the baseline): the resident must not be materially further from the golden than the CPU is.
			n := float64(len(g.InputIDs))
			if sumMetalGold/n < sumCPUGold/n-0.1 {
				t.Errorf("mean cosine to golden: resident %.4f, CPU %.4f", sumMetalGold/n, sumCPUGold/n)
			}
			t.Logf("worst cosine: vs CPU %.7f, vs golden %.7f", worstCPU, worstGold)
			switch tc.name {
			case "gguf_int8int8_f16kv":
				ggufInt8 = pass1
			case "giw_int8int8_f16kv":
				for p := range ggufInt8 {
					if !slices.Equal(pass1[p], ggufInt8[p]) {
						t.Fatalf("pos %d: the .giw's logits differ from the .gguf's at the same quant and KV precision", p)
					}
				}
			}

			// Reset + second pass through Forward(id, pos) must be bit-identical to Forward(emb, pos), verifying both
			// resetInkling2 (conv windows zeroed) and applyInkling2EmbedNorm in loadEmbedRow.
			r.stopExec()
			mr.Reset()
			for p, id := range g.InputIDs {
				lg := r.Forward(id, p)
				for v := range lg {
					if math.Float32bits(lg[v]) != math.Float32bits(pass1[p][v]) {
						t.Fatalf("Reset+Forward(id) pos %d vocab %d: got %#x, want %#x",
							p, v, math.Float32bits(lg[v]), math.Float32bits(pass1[p][v]))
					}
				}
			}

			// ForwardN must route sequentially (preserving cross-visit depth-mix states) and match pass1 bit-identically.
			embs := make([][]float32, len(g.InputIDs))
			for p, id := range g.InputIDs {
				embs[p] = ink2EmbedRow(cpuM, id)
			}
			batchOut, err := mr.ForwardN(embs, 0)
			if err != nil {
				t.Fatalf("ForwardN: %v", err)
			}
			for p := range batchOut {
				for v := range batchOut[p] {
					if math.Float32bits(batchOut[p][v]) != math.Float32bits(pass1[p][v]) {
						t.Fatalf("ForwardN pos %d vocab %d: got %#x, want %#x",
							p, v, math.Float32bits(batchOut[p][v]), math.Float32bits(pass1[p][v]))
					}
				}
			}

			// Generate, PromptHidden and PromptHiddenAll on the same metal model.
			ch, gen := e2e.Generate(context.Background(), g.InputIDs, 4, decoder.SamplingParams{})
			var genIDs []int
			for tok := range ch {
				genIDs = append(genIDs, tok)
			}
			if err := gen.Err(); err != nil {
				t.Fatalf("Generate: %v", err)
			}
			if len(genIDs) != 4 {
				t.Fatalf("generated %d tokens, want 4", len(genIDs))
			}

			hlMetal, err := e2e.PromptHidden(context.Background(), g.InputIDs[:6])
			if err != nil {
				t.Fatalf("PromptHidden(metal): %v", err)
			}
			hlCPU, err := cpuM.PromptHidden(context.Background(), g.InputIDs[:6])
			if err != nil {
				t.Fatalf("PromptHidden(cpu): %v", err)
			}
			cos := ink2Cosine32(hlMetal, hlCPU)
			t.Logf("PromptHidden cosine %.6f", cos)
			if cos < 0.7 && !kvUnstable {
				t.Errorf("PromptHidden cosine %.6f < %.6f", cos, 0.7)
			}

			phaMetal, err := e2e.PromptHiddenAll(context.Background(), g.InputIDs[:6])
			if err != nil {
				t.Fatalf("PromptHiddenAll(metal): %v", err)
			}
			phaCPU, err := cpuM.PromptHiddenAll(context.Background(), g.InputIDs[:6])
			if err != nil {
				t.Fatalf("PromptHiddenAll(cpu): %v", err)
			}
			for i := range phaCPU {
				cos := ink2Cosine32(phaMetal[i], phaCPU[i])
				t.Logf("PromptHiddenAll[%d] cosine %.6f", i, cos)
				if cos < 0.7 && !kvUnstable {
					t.Errorf("PromptHiddenAll[%d] cosine %.6f < %.6f", i, cos, 0.7)
				}
			}
		})
	}
}

func TestInkling2PagedMoEBitIdenticalMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	g := loadInkling2Golden(t)
	gguf := inkling2TinyDir + "/inkling2-loop-tiny.gguf"
	giwPath := filepath.Join(t.TempDir(), "inkling2.int4.giw")
	if err := decoder.TranscodeGIW(context.Background(), gguf, giwPath, "int4", false, giwcodec.TargetMetal); err != nil {
		t.Fatalf("TranscodeGIW: %v", err)
	}

	cpuM, err := decoder.Load(giwPath, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	defer cpuM.Close()

	_, unpaged := loadInkling2Metal(t, giwPath, decoder.Options{Quant: "int4", ResidentContext: 256})

	want := make([][]float32, len(g.InputIDs))
	for p, id := range g.InputIDs {
		lg, err := unpaged.Forward(ink2EmbedRow(cpuM, id), p)
		if err != nil {
			t.Fatalf("unpaged Forward pos %d: %v", p, err)
		}
		want[p] = slices.Clone(lg)
	}

	for _, arm := range []struct {
		name   string
		path   string
		direct bool
		pread  string
	}{
		{"giw_pread", giwPath, false, "1"},
		{"giw_mmap", giwPath, false, "0"},
		{"gguf_direct", gguf, true, "0"},
	} {
		t.Run(arm.name, func(t *testing.T) {
			opts := decoder.Options{
				Quant:           "int4",
				DirectLoad:      arm.direct,
				MoECacheExperts: true,
				MoECacheSlots:   2,
				ResidentContext: 256,
				Knobs:           &decoder.Knobs{"GOINFER_MOE_PREAD": arm.pread},
			}
			checkInkling2LedgerAndScratch(t, arm.path, decoder.Options{
				Quant:           "int4",
				DirectLoad:      arm.direct,
				MoECacheExperts: true,
				MoECacheSlots:   2,
				ResidentContext: 256,
				Knobs:           &decoder.Knobs{"GOINFER_MOE_PREAD": arm.pread},
			})

			_, paged := loadInkling2Metal(t, arm.path, opts)

			if !paged.r.ink.paged || paged.r.ink.slots != 2 {
				t.Fatalf("paged=%v slots=%d, want true and 2", paged.r.ink.paged, paged.r.ink.slots)
			}
			if got := len(paged.r.ink.phys); got != 6 {
				t.Fatalf("len(phys) = %d, want 6 physical pools", got)
			}
			if paged.r.layers[2].ink.phys.pool != paged.r.layers[4].ink.phys.pool ||
				paged.r.layers[4].ink.phys.pool != paged.r.layers[6].ink.phys.pool {
				t.Fatal("loop visits 2, 4, 6 do not share physical layer 2's expertPool")
			}

			for p, id := range g.InputIDs {
				lg, err := paged.Forward(ink2EmbedRow(cpuM, id), p)
				if err != nil {
					t.Fatalf("paged Forward pos %d: %v", p, err)
				}
				for v := range lg {
					if math.Float32bits(lg[v]) != math.Float32bits(want[p][v]) {
						t.Fatalf("pos %d vocab %d: paged %#x (%g) != unpaged %#x (%g)",
							p, v, math.Float32bits(lg[v]), lg[v], math.Float32bits(want[p][v]), want[p][v])
					}
				}
			}
			if arm.pread == "1" && paged.r.ink.phys[0].pool.scalePreads.Load() == 0 {
				t.Error("expected .giw scale preads on giw_pread arm, got 0")
			}

			// ForwardNoLogits (pagedNoHead) across 0..len-2 followed by Forward on the last token must also be bit-exact.
			paged.Reset()
			last := len(g.InputIDs) - 1
			for p := range last {
				if err := paged.ForwardNoLogits(ink2EmbedRow(cpuM, g.InputIDs[p]), p); err != nil {
					t.Fatalf("ForwardNoLogits pos %d: %v", p, err)
				}
			}
			lgLast, err := paged.Forward(ink2EmbedRow(cpuM, g.InputIDs[last]), last)
			if err != nil {
				t.Fatalf("Forward last: %v", err)
			}
			for v := range lgLast {
				if math.Float32bits(lgLast[v]) != math.Float32bits(want[last][v]) {
					t.Fatalf("ForwardNoLogits+Forward vocab %d: got %#x, want %#x",
						v, math.Float32bits(lgLast[v]), math.Float32bits(want[last][v]))
				}
			}
		})
	}
}

// TestInkling2WideMoEInterMetal exercises moeInter = 32 (narrowDown == false, the uint4 moeExpertRows down kernel) on
// resident and paged (MoECacheSlots: 2) builds of a model whose experts are rebuilt at that width.
func TestInkling2WideMoEInterMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	base, err := decoder.Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", decoder.Options{Backend: "cpu", Quant: "int4", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	w := cloneInkling2WideInter(base.Weights(), 32)

	build := func(o decoder.Options) (*decoder.Model, *metalResident) {
		o.Backend, o.RequireBackend, o.Quant, o.ResidentContext = "metal", true, "int4", 128
		m, err := decoder.NewModelWithOptions(cloneInkling2WideInter(base.Weights(), 32), o)
		if err != nil {
			t.Fatalf("NewModelWithOptions: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		mr, _ := m.ResidentForwardForTest().(*metalResident)
		if mr == nil {
			t.Fatal("no metal resident")
		}
		return m, mr
	}
	cpuM, err := decoder.NewModelWithOptions(w, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer cpuM.Close()
	prompt := []int{3, 17, 42, 5, 88, 23}
	wantCPU := ink2CPUSeqLogits(t, cpuM, prompt)

	_, unpaged := build(decoder.Options{})
	if unpaged.r.ink.narrowDown {
		t.Fatal("expected narrowDown == false for moeInter=32")
	}
	_, paged := build(decoder.Options{MoECacheExperts: true, MoECacheSlots: 2})
	for p, id := range prompt {
		emb := ink2EmbedRow(cpuM, id)
		uLg, err := unpaged.Forward(emb, p)
		if err != nil {
			t.Fatal(err)
		}
		pLg, err := paged.Forward(emb, p)
		if err != nil {
			t.Fatal(err)
		}
		if cos := ink2Cosine32(uLg, wantCPU[p]); cos < 0.99 {
			t.Errorf("pos %d: wide32 cosine vs CPU %.6f < 0.99", p, cos)
		}
		for v := range uLg {
			if math.Float32bits(pLg[v]) != math.Float32bits(uLg[v]) {
				t.Fatalf("pos %d vocab %d: paged %#x != unpaged %#x", p, v, math.Float32bits(pLg[v]), math.Float32bits(uLg[v]))
			}
		}
	}
}

func loadInkling2Metal(t *testing.T, path string, opts decoder.Options) (*decoder.Model, *metalResident) {
	t.Helper()
	opts.Backend, opts.RequireBackend = "metal", true
	m, err := decoder.Load(path, opts)
	if err != nil {
		t.Fatalf("Load(metal, %s): %v", path, err)
	}
	t.Cleanup(func() { _ = m.Close() })
	mr, _ := m.ResidentForwardForTest().(*metalResident)
	if mr == nil {
		t.Fatalf("%s: no metal resident", path)
	}
	return m, mr
}

// checkInkling2LedgerAndScratch holds a build to the memory gate: the scratch line to the decode and step lists, the
// decoder's price of decode's scratch to the build's list, and every plan line. Aliasing is off, since a no-copy window
// is charged page-wide beside a tiny tensor.
func checkInkling2LedgerAndScratch(t *testing.T, path string, opts decoder.Options) {
	t.Helper()
	opts.Backend = "metal"
	opts.Knobs = &decoder.Knobs{"GOINFER_METAL_ALIAS": "0"}
	read, exactRed, ok := metalGateRow(t, filepath.Base(path), path, opts, opts.KVPrecision == "i8")
	if !ok {
		t.Fatalf("%s did not build resident", path)
	}
	for _, e := range exactRed {
		t.Error(e)
	}
	if fails := memgate.Check(read, metalRounding); len(fails) > 0 {
		t.Errorf("memgate.Check failures: %v", fails)
	}
}

func cloneInkling2WideInter(src *darch.Weights, newInter int) *darch.Weights {
	archCopy := *src.Arch
	moCopy := *src.Arch.MoE
	moCopy.IntermediateDim = newInter
	archCopy.MoE = &moCopy
	archCopy.IntermediateDim = newInter

	H := archCopy.HiddenDim
	quantInt4 := func(f []float32, rows, cols int) linalg.WeightMat {
		return linalg.QuantizeInt4(f, rows, cols, 32)
	}
	widenProj := func(wm *linalg.WeightMat) linalg.WeightMat {
		rows, cols := wm.Rows(), wm.Cols()
		if rows == 0 {
			return linalg.WeightMat{}
		}
		buf := make([]float32, rows*cols)
		row := make([]float32, cols)
		for r := range rows {
			wm.Row(r, row)
			copy(buf[r*cols:(r+1)*cols], row)
		}
		return quantInt4(buf, rows, cols)
	}
	makeMat := func(rows, cols, seed int) linalg.WeightMat {
		f := make([]float32, rows*cols)
		for i := range f {
			f[i] = 0.05 * float32(math.Sin(float64(seed*977+i*31)))
		}
		return quantInt4(f, rows, cols)
	}

	out := &darch.Weights{
		Arch:      &archCopy,
		Embed:     src.Embed,
		FinalNorm: slices.Clone(src.FinalNorm),
		LMHead:    src.LMHead,
		Layers:    make([]darch.LayerWeights, len(src.Layers)),
	}
	physBuilt := make(map[int][]archparts.ExpertWeights)
	for l := range src.Layers {
		lw := src.Layers[l]
		phys := archCopy.WeightLayerOf(l)
		if phys == l {
			lw.QProj = widenProj(&lw.QProj)
			lw.KProj = widenProj(&lw.KProj)
			lw.VProj = widenProj(&lw.VProj)
			lw.OProj = widenProj(&lw.OProj)
			lw.GProj = widenProj(&lw.GProj)
			inkCopy := *lw.Inkling
			inkCopy.SinkProj = widenProj(&inkCopy.SinkProj)
			inkCopy.Rel = widenProj(&inkCopy.Rel)
			if inkCopy.KConvProj.Rows() > 0 {
				inkCopy.KConvProj = widenProj(&inkCopy.KConvProj)
				inkCopy.VConvProj = widenProj(&inkCopy.VConvProj)
			}
			lw.Inkling = &inkCopy
			ex := make([]archparts.ExpertWeights, len(lw.Experts))
			for e := range ex {
				ex[e] = archparts.ExpertWeights{
					Gate: makeMat(newInter, H, l*100+e*3+1),
					Up:   makeMat(newInter, H, l*100+e*3+2),
					Down: makeMat(H, newInter, l*100+e*3+3),
				}
			}
			physBuilt[phys] = ex
			lw.Experts = ex
		} else {
			lw.Inkling = out.Layers[phys].Inkling
			lw.Experts = physBuilt[phys]
		}
		out.Layers[l] = lw
	}
	return out
}

// TestInkling2_metalNativeExperts drives Options.NativeExperts on Metal through the tiny Inkling 2 rewritten with native
// gate‖up experts (testassets.WriteNativeTinyInkling2GGUF; down stays F32 and loads at quant): every physical layer's
// gate‖up stack is native on Metal, logits track CPU NativeExperts at cosine >= 0.99 for both int8int8 and int4, and
// int4 with 2-slot paging is bit-identical to unpaged int4.
func TestInkling2_metalNativeExperts(t *testing.T) {
	if dev, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	} else {
		dev.ReleaseObjects()
	}
	gguf := filepath.Join(t.TempDir(), "inkling2-native-tiny.gguf")
	if err := testassets.WriteNativeTinyInkling2GGUF(inkling2TinyDir+"/inkling2-loop-tiny.gguf", gguf); err != nil {
		t.Fatal(err)
	}
	ids := []int{3, 17, 42, 5, 88, 23, 23, 61, 7, 70, 11, 54}
	runMetal := func(t *testing.T, m *decoder.Model) [][]float32 {
		t.Helper()
		rf := m.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("expected Metal resident, got path %s", m.DecodePath())
		}
		rf.Reset()
		out := make([][]float32, len(ids))
		for i, id := range ids {
			lg, err := rf.Forward(ink2EmbedRow(m, id), i)
			if err != nil {
				t.Fatalf("Forward pos %d: %v", i, err)
			}
			out[i] = slices.Clone(lg)
		}
		return out
	}
	for _, quant := range []string{"int8int8", "int4"} {
		t.Run(quant, func(t *testing.T) {
			cpu, err := decoder.Load(gguf, decoder.Options{Backend: "cpu", Quant: quant, NativeExperts: true})
			if err != nil {
				t.Fatal(err)
			}
			defer cpu.Close()
			want := ink2CPUSeqLogits(t, cpu, ids)
			var unpaged [][]float32
			for _, paged := range []bool{false, true} {
				if paged && quant != "int4" {
					continue
				}
				opts := decoder.Options{Backend: "metal", Quant: quant, NativeExperts: true, KVPrecision: "f32"}
				if paged {
					opts.MoECacheExperts, opts.MoECacheSlots = true, 2
				}
				m, err := decoder.Load(gguf, opts)
				if err != nil {
					t.Fatalf("Load (paged=%v): %v", paged, err)
				}
				mr, ok := m.ResidentForwardForTest().(*metalResident)
				if !ok || mr.r.ink == nil {
					m.Close()
					t.Fatalf("expected Metal Inkling 2 resident, got path %s", m.DecodePath())
				}
				r := mr.r
				for p := range r.ink.phys {
					pl := &r.ink.phys[p]
					if pl.guNative == "" || pl.downNative != "" {
						t.Errorf("phys %d: guNative=%q downNative=%q, want native gate‖up and %s down", p, pl.guNative, pl.downNative, quant)
					}
					if paged && pl.pool == nil {
						t.Errorf("phys %d: expected paged expertPool", p)
					}
				}
				got := runMetal(t, m)
				m.Close()
				for i := range ids {
					c := ink2Cosine32(got[i], want[i])
					t.Logf("paged=%v pos %d: cos(metal, cpu) = %.6f", paged, i, c)
					if c < 0.99 {
						t.Errorf("paged=%v pos %d: cos(metal, cpu) = %.6f < 0.99", paged, i, c)
					}
				}
				if !paged {
					unpaged = got
				} else {
					for i := range got {
						if !slices.Equal(got[i], unpaged[i]) {
							t.Fatalf("pos %d: paged Metal NativeExperts not bit-identical to unpaged", i)
						}
					}
				}
			}
		})
	}
}

type stubNativeWeightsModel struct {
	residentModel
	w *darch.Weights
}

func (s stubNativeWeightsModel) Weights() *darch.Weights { return s.w }

func wrapTestGGMLMat(t *testing.T, kind linalg.Kind, rows, cols int) linalg.WeightMat {
	t.Helper()
	rb, ok := linalg.GGMLRowBytes(kind, cols)
	if !ok {
		t.Fatalf("GGMLRowBytes(%s, %d): not ok", kind, cols)
	}
	wm, err := linalg.WrapGGML(kind, make([]byte, rows*rb), rows, cols, 1)
	if err != nil {
		t.Fatalf("WrapGGML(%s): %v", kind, err)
	}
	return wm
}

// TestNativeExperts_unsupportedKindsDeclineCleanly verifies that the CPU-only native GGUF kinds
// (IQ1_M, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) are not reported as Metal GPU-supported by isNativeGGML
// and cleanly return a descriptive error from collectNativeStack without panicking.
func TestNativeExperts_unsupportedKindsDeclineCleanly(t *testing.T) {
	unsupported := []linalg.Kind{
		linalg.KindIQ1M, linalg.KindIQ3XXS, linalg.KindIQ3S, linalg.KindIQ4NL, linalg.KindIQ4XS,
	}
	for _, kind := range unsupported {
		wm := wrapTestGGMLMat(t, kind, 4, 256)
		if isNativeGGML(&wm) {
			t.Errorf("isNativeGGML(%s) = true, want false", kind)
		}
		_, _, _, _, _, err := collectNativeStack([]*linalg.WeightMat{&wm}, 1)
		if err == nil || !strings.Contains(err.Error(), "no native kernel") || !strings.Contains(err.Error(), string(kind)) {
			t.Errorf("collectNativeStack(%s): err = %v, want descriptive no-native-kernel decline", kind, err)
		}
	}
	gpuSupported := []linalg.Kind{
		linalg.KindQ2_0, linalg.KindMXFP4, linalg.KindNVFP4, linalg.KindIQ1S,
		linalg.KindIQ2XXS, linalg.KindIQ2XS, linalg.KindIQ2S,
	}
	for _, kind := range gpuSupported {
		wm := wrapTestGGMLMat(t, kind, 4, 256)
		if !isNativeGGML(&wm) {
			t.Errorf("isNativeGGML(%s) = false, want true", kind)
		}
		gotKind, _, _, _, _, err := collectNativeStack([]*linalg.WeightMat{&wm}, 1)
		if err != nil || gotKind != kind {
			t.Errorf("collectNativeStack(%s) = (%s, %v), want (%s, nil)", kind, gotKind, err, kind)
		}
	}
}

// TestNativeDense_unsupportedKindsDeclineCleanly verifies that unsupportedNativeDenseProj flags every
// native GGUF kind without a Metal dense kernel (including IQ1_M, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS)
// while passing NVFP4 and MXFP4.
func TestNativeDense_unsupportedKindsDeclineCleanly(t *testing.T) {
	unsupported := []linalg.Kind{
		linalg.KindQ2_0, linalg.KindIQ1S, linalg.KindIQ1M,
		linalg.KindIQ2XXS, linalg.KindIQ2XS, linalg.KindIQ2S,
		linalg.KindIQ3XXS, linalg.KindIQ3S, linalg.KindIQ4NL, linalg.KindIQ4XS,
	}
	for _, kind := range unsupported {
		m := stubNativeWeightsModel{
			w: &darch.Weights{
				Layers: []darch.LayerWeights{{QProj: wrapTestGGMLMat(t, kind, 4, 256)}},
			},
		}
		why := unsupportedNativeDenseProj(m)
		if !strings.Contains(why, string(kind)) {
			t.Errorf("unsupportedNativeDenseProj(%s) = %q, want kind named", kind, why)
		}
	}
	for _, kind := range []linalg.Kind{linalg.KindNVFP4, linalg.KindMXFP4} {
		m := stubNativeWeightsModel{
			w: &darch.Weights{
				Layers: []darch.LayerWeights{{QProj: wrapTestGGMLMat(t, kind, 4, 256)}},
			},
		}
		if why := unsupportedNativeDenseProj(m); why != "" {
			t.Errorf("unsupportedNativeDenseProj(%s) = %q, want empty", kind, why)
		}
	}
}
