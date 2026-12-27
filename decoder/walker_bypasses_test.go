package decoder

import (
	"compress/gzip"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

func TestWalkerBypass_qwen35BatchedGatedAttnReadsProgram(t *testing.T) {
	m, err := Load("../testdata/qwen35-tiny", Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	ids := []int{1, 5, 9, 13}
	ref, err := runProgram(m, m.prog, ids, modeBatch)
	if err != nil {
		t.Fatalf("unchanged batch forward: %v", err)
	}

	c := cloneProgram(m.prog)
	patched := 0
	for l := range c.Layers {
		for i := range c.Layers[l] {
			if c.Layers[l][i].Kind == opGatedAttn {
				c.Layers[l][i].Gated.Attn.Scale *= 8
				patched++
			}
		}
	}
	if patched == 0 {
		t.Fatal("qwen35-tiny has no opGatedAttn layer")
	}

	gotBatch, err := runProgram(m, c, ids, modeBatch)
	if err != nil {
		t.Fatalf("perturbed batch forward: %v", err)
	}
	if outcome(ref, gotBatch, nil) != "changed" {
		t.Fatal("WalkBatch on qwen35-tiny ignored perturbed Gated.Attn.Scale in Program (still reading Architecture)")
	}
	gotTok, err := runProgram(m, c, ids, modeToken)
	if err != nil {
		t.Fatalf("perturbed token forward: %v", err)
	}
	if d := relL2(gotBatch, gotTok); d >= 1e-6 {
		t.Fatalf("perturbed WalkBatch logits diverged from WalkToken logits on qwen35-tiny: relL2=%g, want < 1e-6", d)
	}
}

func unpackTinySafetensorsGZ(t *testing.T, cfgPath, gzPath string) string {
	t.Helper()
	cfg, err := os.ReadFile(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o600); err != nil {
		t.Fatal(err)
	}
	gzf, err := os.Open(gzPath)
	if err != nil {
		t.Fatal(err)
	}
	defer gzf.Close()
	gr, err := gzip.NewReader(gzf)
	if err != nil {
		t.Fatal(err)
	}
	defer gr.Close()
	out, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.Copy(out, gr); err != nil {
		_ = out.Close()
		t.Fatal(err)
	}
	if err := out.Close(); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestWalkerBypass_embedStageReadsProgram(t *testing.T) {
	t.Run("postScaleNorm", func(t *testing.T) {
		m, err := Load("testdata/olmicro-tiny", Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		if m.prog.Embed.NormEps == 0 {
			t.Fatal("olmicro-tiny Program.Embed.NormEps = 0, want > 0")
		}
		ids := []int{2, 6, 11, 15}
		c := cloneProgram(m.prog)
		c.Embed.NormEps = 0 // disable post-scale EmbedNorm in Program while m.w.Arch.EmbedNorm stays populated

		for _, mode := range []walkerMode{modeToken, modeBatch} {
			ref, err := runProgram(m, m.prog, ids, mode)
			if err != nil {
				t.Fatalf("%s unchanged: %v", mode, err)
			}
			got, err := runProgram(m, c, ids, mode)
			if err != nil {
				t.Fatalf("%s perturbed: %v", mode, err)
			}
			if outcome(ref, got, nil) != "changed" {
				t.Errorf("%s ignored Embed.NormEps=0 in Program (still reading Architecture.EmbedNorm)", mode)
			}
		}

		// Also verify modeMulti (DecodeMultiStep) on a multi-step-eligible fixture grafted with EmbedNorm.
		ml, err := Load("../testdata/llama-tiny", Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			t.Fatal(err)
		}
		defer ml.Close()
		mml := *ml
		wl := *ml.w
		al := *ml.w.Arch
		al.EmbedNorm = make([]float32, al.HiddenDim)
		for i := range al.EmbedNorm {
			al.EmbedNorm[i] = 2.5
		}
		al.EmbedNormEps = 1e-5
		wl.Arch = &al
		mml.w = &wl
		mml.prog = buildProgram(mml.w.Arch, nil)
		refMulti, err := runProgram(&mml, mml.prog, ids, modeMulti)
		if err != nil {
			t.Fatalf("multi unchanged: %v", err)
		}
		cm := cloneProgram(mml.prog)
		cm.Embed.NormEps = 0
		gotMulti, err := runProgram(&mml, cm, ids, modeMulti)
		if err != nil {
			t.Fatalf("multi perturbed: %v", err)
		}
		if outcome(refMulti, gotMulti, nil) != "changed" {
			t.Error("multi ignored Embed.NormEps=0 in Program (still reading Architecture.EmbedNorm)")
		}
	})

	t.Run("preScaleNorm", func(t *testing.T) {
		dir := unpackTinySafetensorsGZ(t, "testdata/inkling2_loop_tiny_config.json", "testdata/inkling2_loop_tiny.safetensors.gz")
		m, err := Load(dir, Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		if m.prog.Embed.PreScaleNormEps == 0 {
			t.Fatal("inkling2-loop-tiny Program.Embed.PreScaleNormEps = 0, want > 0")
		}
		ids := []int{2, 7, 12}
		ref, err := runProgram(m, m.prog, ids, modeToken)
		if err != nil {
			t.Fatalf("unchanged: %v", err)
		}
		c := cloneProgram(m.prog)
		c.Embed.PreScaleNormEps = 10.0 // perturb pre-scale EmbedNorm epsilon in Program only
		got, err := runProgram(m, c, ids, modeToken)
		if err != nil {
			t.Fatalf("perturbed: %v", err)
		}
		if outcome(ref, got, nil) != "changed" {
			t.Fatal("RunLayers ignored perturbed Embed.PreScaleNormEps in Program (still reading Architecture.NormEps)")
		}
	})

	t.Run("plePadID", func(t *testing.T) {
		m, err := Load("../testdata/gemma4-moe-kv-tiny", Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()

		// Graft synthetic PLE tables onto a shallow model clone so RunLayersFromEmbed exercises PLE pad lookup.
		mm := *m
		wCopy := *m.w
		archCopy := *m.w.Arch
		g4Copy := *m.w.Arch.Gemma4
		const pleDim = 4
		g4Copy.HiddenSizePerLayerInput = pleDim
		g4Copy.PadTokenID = 0
		archCopy.Gemma4 = &g4Copy
		wCopy.Arch = &archCopy
		totalPLE := archCopy.NumLayers * pleDim
		pleTokData := make([]float32, 8*totalPLE)
		for tok := range 8 {
			for j := range totalPLE {
				pleTokData[tok*totalPLE+j] = float32(tok*10+j+1) * 0.25
			}
		}
		wCopy.PerLayerTokenEmbed = linalg.WrapF32(pleTokData, 8, totalPLE)
		wCopy.PerLayerModelProj = linalg.WrapF32(make([]float32, totalPLE*archCopy.HiddenDim), totalPLE, archCopy.HiddenDim)
		wCopy.PerLayerProjNorm = make([]float32, pleDim)
		for i := range wCopy.PerLayerProjNorm {
			wCopy.PerLayerProjNorm[i] = 1
		}
		wCopy.Layers = slices.Clone(m.w.Layers)
		for l := range wCopy.Layers {
			gate := make([]float32, pleDim*archCopy.HiddenDim)
			proj := make([]float32, archCopy.HiddenDim*pleDim)
			for i := range gate {
				gate[i] = 0.1
			}
			for i := range proj {
				proj[i] = 0.1
			}
			wCopy.Layers[l].PLEGate = linalg.WrapF32(gate, pleDim, archCopy.HiddenDim)
			wCopy.Layers[l].PLEProj = linalg.WrapF32(proj, archCopy.HiddenDim, pleDim)
			wCopy.Layers[l].PostPLENorm = make([]float32, archCopy.HiddenDim)
			for i := range wCopy.Layers[l].PostPLENorm {
				wCopy.Layers[l].PostPLENorm[i] = 1
			}
		}
		mm.w = &wCopy
		mm.prog = buildProgram(mm.w.Arch, nil)
		// Add opPLE to layer 0 so PLE inputs affect the residual output of RunLayersFromEmbed.
		mm.prog.Layers[0] = append(slices.Clone(mm.prog.Layers[0]), op{
			Kind:  opPLE,
			Norms: program.NormEpsParams{Eps: archCopy.NormEps, AddOne: archCopy.RMSAddOne},
		})

		hIn := make([]float32, archCopy.HiddenDim)
		for i := range hIn {
			hIn[i] = 0.05 * float32(i+1)
		}
		out0, err := mm.runLayersFromEmbed(slices.Clone(hIn), mm.NewCache(4))
		if err != nil {
			t.Fatalf("pad=0 RunLayersFromEmbed: %v", err)
		}

		c := cloneProgram(mm.prog)
		c.Embed.PLEPadID = 3 // change PLEPadID in Program while archCopy.Gemma4.PadTokenID remains 0
		mm2 := mm
		mm2.prog = c
		out3, err := mm2.runLayersFromEmbed(slices.Clone(hIn), mm2.NewCache(4))
		if err != nil {
			t.Fatalf("pad=3 RunLayersFromEmbed: %v", err)
		}
		if outcome(out0, out3, nil) != "changed" {
			t.Fatal("RunLayersFromEmbed ignored perturbed Embed.PLEPadID in Program (still reading Architecture.Gemma4.PadTokenID)")
		}
	})
}

func TestWalkerBypass_nsaReadsProgram(t *testing.T) {
	cfg, err := os.ReadFile("testdata/llama_nsa_tiny_config.json")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o600); err != nil {
		t.Fatal(err)
	}
	gzf, err := os.Open("testdata/llama_nsa_tiny.safetensors.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer gzf.Close()
	gr, err := gzip.NewReader(gzf)
	if err != nil {
		t.Fatal(err)
	}
	defer gr.Close()
	out, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.Copy(out, gr); err != nil {
		_ = out.Close()
		t.Fatal(err)
	}
	if err := out.Close(); err != nil {
		t.Fatal(err)
	}

	m, err := Load(dir, Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	ids := []int{2, 17, 45, 88, 13, 199, 7, 64, 120, 31, 5, 211}
	c := cloneProgram(m.prog)
	patched := 0
	for l := range c.Layers {
		for i := range c.Layers[l] {
			if c.Layers[l][i].Kind == opAttention && c.Layers[l][i].NSA.BlockSize > 0 {
				c.Layers[l][i].NSA.WindowSize = 0
				c.Layers[l][i].NSA.BlockCounts = 1
				c.Layers[l][i].Attn.Scale *= 4
				patched++
			}
		}
	}
	if patched == 0 {
		t.Fatal("llama-nsa Program carries no NSA parameters on opAttention")
	}

	var tokPerturbed []float32
	for _, mode := range []walkerMode{modeToken, modeBatch, modeMulti} {
		ref, err := runProgram(m, m.prog, ids, mode)
		if err != nil {
			t.Fatalf("%s unchanged: %v", mode, err)
		}
		got, err := runProgram(m, c, ids, mode)
		if err != nil {
			t.Fatalf("%s perturbed: %v", mode, err)
		}
		if outcome(ref, got, nil) != "changed" {
			t.Errorf("%s ignored perturbed NSA / Attn.Scale parameters in Program (still reading Architecture)", mode)
		}
		if mode == modeToken {
			tokPerturbed = got
		} else if tokPerturbed != nil && outcome(tokPerturbed, got, nil) != "same" {
			t.Errorf("%s perturbed NSA logits diverged from modeToken", mode)
		}
	}
}

func TestWalkerBypass_senseNovaMHCReadsProgram(t *testing.T) {
	m, err := Load("testdata/sensenova-loop-tiny", Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	ids := []int{1, 7, 42, 100, 5, 19}
	ref, err := runProgram(m, m.prog, ids, modeToken)
	if err != nil {
		t.Fatalf("unchanged: %v", err)
	}

	c := cloneProgram(m.prog)
	patched := 0
	for i := range c.SenseNovaVisits {
		if c.SenseNovaVisits[i].Streams > 0 {
			c.SenseNovaVisits[i].FixedIdentity = true
			c.SenseNovaVisits[i].PreScale *= 4
			patched++
		}
	}
	if patched == 0 {
		t.Fatal("sensenova-loop-tiny Program has no mHC visits")
	}

	got, err := runProgram(m, c, ids, modeToken)
	if err != nil {
		t.Fatalf("perturbed: %v", err)
	}
	if outcome(ref, got, nil) != "changed" {
		t.Fatal("WalkToken ignored perturbed SenseNovaVisits parameters in Program (still reading Architecture.SenseNovaLoop)")
	}
}
