package decoder

import (
	"context"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// TestMM5_noFamilySwitchInPricing is G-MP4: Metal's and CUDA's KV pricing and the
// state lists read the operations' declarations, so none of them names a mixer, a family or a family's parameters.
func TestMM5_noFamilySwitchInPricing(t *testing.T) {
	banned := []string{"ResidentLayerOps", "Mixer", "KVSrcAtResident", "MLAResidentParams", "HeadDimAtResident", "KVHeadsAtResident",
		".qwen35", ".lfm2", ".kda", ".granite", ".nemotron", ".gemma4", ".mla", "isLinearLayer", "isConvLayer", "isMambaLayer",
		".Qwen35", ".LFM2", ".KDA", ".Granite", ".Nemotron", ".Gemma4", ".MLA", "IsLinearLayer", "IsConvLayer", "IsMambaLayer"}
	scanPricingBodies(t, map[string][]string{
		"../internal/runtime/memprice/metal.go":  {"MetalKVPartsFor", "MetalRowBytesFor"},
		"../internal/runtime/memprice/cuda.go":   {"CUDAKVParts", "CUDAKVRowBytes"},
		"../internal/runtime/memprice/state.go":  {"StateSpecs", "StateBuffers", "RecurrentCheckpointBuffers"},
		"../internal/runtime/memprice/cpu.go":    {"CPUKVBytesForCtx", "CPUKVBytesForRows", "CPURewindBytesForCtx"},
		"../internal/runtime/memprice/webgpu.go": {"WebGPUKVRowBytes", "WebGPUKVBuffersOf", "WebGPUKVBytesPerPos"},
		"residentneed.go":                        {"MetalKVRowBytes", "cudaKVParts"},
		"fitplan.go":                             {"kvBytesPerPositionAllLayers"},
	}, banned, "KV and state pricing reads the operations' declarations (LayerBuffers), not the family")
}

// TestMM5b_decodeScratchNamesNoFamily is G-MS4: Metal's decode scratch is
// priced from the operations' per-row declarations and the head's (program.Buffers, program.HeadBuffers), so its pricing function
// names no mixer, operation kind of one, FFN form, family or family parameter. Metal's own terms are read by a row's name
// (MetalRowTerms), which the scan reads too. An operation's parameters are read from the operation; a layer whose V is its K (no
// v projection, a shape the weights fix) is read from the weights.
func TestMM5b_decodeScratchNamesNoFamily(t *testing.T) {
	banned := []string{"ResidentLayerOps", "Mixer", "KVSrcAtResident", "HeadDimAtResident", "KVHeadsAtResident",
		"Qwen35", "Nemotron", "MLA", "Gemma4", "GptOss", "DeltaNet", "Mamba", "KDA", "ShortConv", "PLE", "MoEResident", "QKNormWhole",
		"NonGatedMLP", "OpAttention", "OpGatedAttn", "Ffn", ".qwen35", ".lfm2", ".kda", ".granite", ".nemotron", ".gemma4", ".mla"}
	scanPricingBodies(t, map[string][]string{
		"../internal/runtime/memprice/metal.go": {"MetalDecodeScratchBytes", "ComputeMetalDecodeRows", "MetalRowTerms", "MetalMoETerms"},
		"metal_scratch.go":                      {"MetalDecodeScratchBytes"},
	}, banned, "decode's scratch is priced from the operations' per-row declarations and the head's, not the family")
}

// scanPricingBodies reports every function or variable in funcs (file to names) whose body or value names one of banned, and every
// name it finds no declaration for.
func scanPricingBodies(t *testing.T, funcs map[string][]string, banned []string, why string) {
	t.Helper()
	for file, names := range funcs {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		fs := token.NewFileSet()
		f, err := parser.ParseFile(fs, file, src, 0)
		if err != nil {
			t.Fatal(err)
		}
		found := map[string]bool{}
		bodies := map[string]ast.Node{} // each declaration's body (a function's) or value (a variable's)
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				if d.Body != nil {
					bodies[d.Name.Name] = d.Body
				}
			case *ast.GenDecl:
				for _, sp := range d.Specs {
					if vs, ok := sp.(*ast.ValueSpec); ok {
						for i, n := range vs.Names {
							if i < len(vs.Values) {
								bodies[n.Name] = vs.Values[i]
							}
						}
					}
				}
			}
		}
		for _, name := range names {
			node, ok := bodies[name]
			if !ok {
				continue
			}
			found[name] = true
			body := string(src[fs.Position(node.Pos()).Offset:fs.Position(node.End()).Offset])
			for _, b := range banned {
				if strings.Contains(body, b) {
					t.Errorf("%s: %s names %q: %s", file, name, b, why)
				}
			}
		}
		for _, name := range names {
			if !found[name] {
				t.Errorf("%s: no func %s to scan; the scan reads nothing for it", file, name)
			}
		}
	}
}

// stateSpecsByFamily is the family-keyed state list the operations' declarations replace: the oracle TestStateSpecs_fromTheOperations
// holds them to.
func stateSpecsByFamily(a *darch.Architecture, l int) []StateSpec {
	mamba := func(p archparts.Mamba2Params) []StateSpec {
		return []StateSpec{{Name: "window", Floats: (p.DConv - 1) * p.Mixer().ConvDim()}, {Name: "state", Floats: p.NHeads * p.HeadDim * p.DState}}
	}
	switch {
	case a.Qwen4 != nil:
		var out []StateSpec
		if a.IsLinearLayer(l) {
			if p := a.Qwen35; p != nil {
				keyDim, valueDim := p.NumKeyHeads*p.KeyHeadDim, p.NumValueHeads*p.ValueHeadDim
				if p.ConvKernel > 1 && 2*keyDim+valueDim > 0 {
					out = append(out, StateSpec{Name: "window", Floats: (p.ConvKernel - 1) * (2*keyDim + valueDim)})
				}
				if st := p.NumValueHeads * p.KeyHeadDim * p.ValueHeadDim; st > 0 {
					out = append(out, StateSpec{Name: "state", Floats: st})
				}
			}
		} else if q4 := a.Qwen4; q4.IndexerCompressRatio > 0 && q4.IndexerHeadDim > 0 {
			out = append(out, StateSpec{Name: "qsa-tail", Floats: q4.IndexerCompressRatio * q4.IndexerHeadDim})
		}
		if q4 := a.Qwen4; q4.PLEIndexOf(l) >= 0 && q4.PLEConvKernelSize > 1 {
			if hist := (q4.PLEConvKernelSize - 1) * q4.NgramSize * q4.HCCount * a.HiddenDim; hist > 0 {
				out = append(out, StateSpec{Name: "ple-conv", Floats: hist})
			}
		}
		return out
	case a.Qwen35 != nil && a.IsLinearLayer(l):
		p := a.Qwen35
		keyDim, valueDim := p.NumKeyHeads*p.KeyHeadDim, p.NumValueHeads*p.ValueHeadDim
		return []StateSpec{{Name: "window", Floats: (p.ConvKernel - 1) * (2*keyDim + valueDim)}, {Name: "state", Floats: p.NumValueHeads * p.KeyHeadDim * p.ValueHeadDim}}
	case a.LFM2 != nil && a.IsConvLayer(l):
		return []StateSpec{{Name: "window", Floats: (a.LFM2.ConvLCache - 1) * a.LFM2.ConvDim}}
	case a.KDA != nil && a.IsLinearLayer(l):
		p := a.KDA
		win := (p.ConvKernel - 1) * p.NumHeads * p.HeadDim
		return []StateSpec{{Name: "window-q", Floats: win}, {Name: "window-k", Floats: win}, {Name: "window-v", Floats: win}, {Name: "state", Floats: p.NumHeads * p.HeadDim * p.HeadDim}}
	case a.Granite != nil && a.IsMambaLayer(l):
		g := a.Granite
		return mamba(archparts.Mamba2Params{NHeads: g.NHeads, HeadDim: g.HeadDim, DState: g.DState, NGroups: g.NGroups, DConv: g.DConv})
	case a.Inkling2 != nil:
		kv := a.NumKVHeads * a.HeadDim
		return []StateSpec{{Name: "window", Floats: (a.Inkling2.ConvK - 1) * (2*kv + 2*a.HiddenDim)}}
	case a.Nemotron != nil && a.Nemotron.BlockKind[l] == archparts.NemoMamba:
		n := a.Nemotron
		return mamba(archparts.Mamba2Params{NHeads: n.NHeads, HeadDim: n.HeadDim, DState: n.DState, NGroups: n.NGroups, DConv: n.DConv})
	}
	return nil
}

// checkpointByFamily is the family-keyed checkpoint list: every state buffer, except on a KDA, short-conv, Inkling 2 or Qwen4 model,
// which keeps none (CUDA's ckptCovers declines Qwen4 via r.q4 == nil and CPU keeps no recurrent checkpoint).
func checkpointByFamily(a *darch.Architecture) []int64 {
	if a.KDA != nil || a.LFM2 != nil || a.Inkling2 != nil || a.Qwen4 != nil {
		return nil
	}
	var out []int64
	for l := range a.NumLayers {
		for _, s := range stateSpecsByFamily(a, l) {
			if s.Floats > 0 {
				out = append(out, int64(s.Floats)*4)
			}
		}
	}
	return out
}

// TestStateSpecs_fromTheOperations is MM5's state half: every family's state,
// derived from its layers' operations (layerBuffers, program.Buffers), is the list the family switch gave, layer by layer, and so is the
// checkpoint, on every registered model type's representative config (each must resolve) and on every fixture under testdata whose config
// resolves (the others are named). Each of the five families with state is compared, by name.
func TestStateSpecs_fromTheOperations(t *testing.T) {
	families := map[string]bool{}
	check := func(name string, a *darch.Architecture) {
		t.Helper()
		layers := 0
		for l := range a.NumLayers {
			got, want := memprice.StateSpecs(a, l), stateSpecsByFamily(a, l)
			if !reflect.DeepEqual(got, want) {
				t.Errorf("%s layer %d: the operations declare %v, the family switch %v", name, l, got, want)
			}
			if len(want) > 0 {
				layers++
			}
		}
		if got, want := memprice.RecurrentCheckpointBuffers(a), checkpointByFamily(a); !reflect.DeepEqual(got, want) {
			t.Errorf("%s: the checkpoint from the operations is %v, the family switch's %v", name, got, want)
		}
		if layers == 0 {
			return
		}
		for fam, on := range map[string]bool{"DeltaNet": a.Qwen35 != nil, "short conv": a.LFM2 != nil, "KDA": a.KDA != nil, "Granite Mamba-2": a.Granite != nil,
			"Nemotron-H Mamba-2": a.Nemotron != nil, "Inkling 2": a.Inkling2 != nil, "Qwen4": a.Qwen4 != nil} {
			if on {
				families[fam] = true
			}
		}
	}
	keys := make([]string, 0, len(registry))
	for k := range registry {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, mt := range keys {
		cfg := representativeConfig(mt)
		if cfg == nil {
			t.Errorf("model type %q has no representative config", mt)
			continue
		}
		a, _, err := resolveArchitecture(cfg)
		if err != nil {
			t.Errorf("model type %q: %v", mt, err)
			continue
		}
		check(mt, a)
	}
	dirs, err := filepath.Glob("../testdata/*/config.json")
	more, err2 := filepath.Glob("selftestdata/*/config.json")
	dirs = append(dirs, more...)
	if err != nil || err2 != nil || len(dirs) == 0 {
		t.Fatalf("no testdata configs (%v, %v)", err, err2)
	}
	var unresolved []string
	for _, p := range dirs {
		dir := filepath.Dir(p)
		cfg, err := loadConfig(os.DirFS(dir), "config.json")
		var a *darch.Architecture
		if err == nil {
			a, _, err = resolveArchitecture(cfg)
		}
		if err != nil {
			unresolved = append(unresolved, filepath.Base(dir)) // a tower, an encoder or a family the decoder does not load
			continue
		}
		check(filepath.Base(dir), a)
	}
	// The towers, encoders and speech models under testdata: a decoder config that stops resolving is red, not a longer list.
	slices.Sort(unresolved)
	if want := []string{"embeddinggemma2-tiny", "gemma4-audio-tiny", "gemma4-vision-tiny", "glm-ocr-vision-tiny", "pixtral-projector-tiny",
		"qwen3vl-vision-tiny", "siglip-tiny", "whisper-tiny-rand", "whisper-tiny-ts"}; !reflect.DeepEqual(unresolved, want) {
		t.Errorf("the testdata configs that do not resolve are %v, want exactly %v", unresolved, want)
	}
	for _, fam := range []string{"DeltaNet", "short conv", "KDA", "Granite Mamba-2", "Nemotron-H Mamba-2"} {
		if !families[fam] {
			t.Errorf("no config with %s state was compared", fam)
		}
	}
}

// TestLayerShape_kvRowsAreWhatTheCPUCacheHolds is G-MP6: every layer's declarations
// (layerBuffers, through layerShapeOf) are what the CPU walker's own cache holds after a prefill, which it sizes without the list. Per
// position: K and V of the width the walker writes, with the layer's KV heads, at the KV precision, and the window its ring keeps; MLA's
// latent row in f32; no other row. Per slot: each recurrent state entry is the size of the walker's state, its conv windows full. Each
// committed fixture is loaded with its weights and prefilled 6 positions. No committed fixture shares KV across layers, so that case is
// held on Gemma 4's representative config at four layers with the last two sharing: the two that own their KV declare K and V, the two
// that read another's declare no row.
func TestLayerShape_kvRowsAreWhatTheCPUCacheHolds(t *testing.T) {
	g4 := representativeConfig("gemma4")
	g4.NumLayers, g4.SharedKVLayers = 4, 2
	g4.LayerTypes = []string{"sliding_attention", "full_attention", "sliding_attention", "full_attention"}
	a4, _, err := resolveArchitecture(g4)
	if err != nil {
		t.Fatal(err)
	}
	for l := range a4.NumLayers {
		rows := 0
		for _, b := range memprice.LayerBuffers(a4, l) {
			if b.Unit == program.PerPosition {
				rows++
			}
		}
		if owns := a4.Gemma4KVSrcAt(l) == l; owns != (l < 2) || (owns && rows != 2) || (!owns && rows != 0) {
			t.Errorf("Gemma 4 layer %d (reads layer %d's KV): declares %d rows; want K and V on layers 0 and 1, none on 2 and 3", l, a4.Gemma4KVSrcAt(l), rows)
		}
	}
	const n = 6 // past every fixture's conv window (at most 3 rows) and gemma2-tiny's 4-position sliding window
	rowsOf := func(w [][]float32) int {
		total := 0
		for _, r := range w {
			total += len(r)
		}
		return total
	}
	kinds := map[string]int{}
	for _, dir := range []string{"../testdata/llama-tiny", "../testdata/gemma2-tiny", "../testdata/mistral-tiny-window", "selftestdata/qwen35-tiny",
		"../testdata/deepseek-tiny", "../testdata/lfm2-tiny", "../testdata/bailing_hybrid-tiny", "../testdata/nemotron-tiny"} {
		m, err := Load(dir, Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			t.Fatalf("%s: %v", dir, err)
		}
		a := m.w.Arch
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (i*7 + 1) % m.Config().VocabSize
		}
		cache := m.NewCache(n)
		if _, err := m.prefillLogits(context.Background(), ids, cache); err != nil {
			m.Close()
			t.Fatalf("%s: prefill: %v", dir, err)
		}
		for l := range a.NumLayers {
			declared, held := map[string]int{}, map[string]int{}
			for _, b := range memprice.LayerBuffers(a, l) {
				if b.Unit == program.PerRow { // a step's activations, which the cache does not hold
					continue
				}
				if _, again := declared[b.Name]; again {
					t.Errorf("%s layer %d declares %q twice", dir, l, b.Name)
				}
				declared[b.Name] = b.Elems
				switch {
				case b.Unit == program.PerPosition && (b.Name == "k" || b.Name == "v"):
					win := 0
					if l < len(cache.c.Rings) && cache.c.Rings[l] != nil {
						win = cache.c.Rings[l].W
					}
					if b.Prec != program.PrecKV || b.Heads != a.KVHeadsAt(l) || b.Window != win {
						t.Errorf("%s layer %d: %q is at precision %d with %d heads and window %d; want the KV precision, %d heads and the ring's %d", dir, l,
							b.Name, b.Prec, b.Heads, b.Window, a.KVHeadsAt(l), win)
					}
				case b.Unit == program.PerPosition && b.Name == "latent":
					if b.Prec != program.PrecF32 {
						t.Errorf("%s layer %d: the latent row is at precision %d, not f32", dir, l, b.Prec)
					}
				case b.Unit == program.PerPosition:
					t.Errorf("%s layer %d declares a row %q the cache has no counterpart for", dir, l, b.Name)
				}
			}
			if ck, cv, base := cache.LayerKV(l); len(ck) > 0 && n > base {
				held["k"], held["v"] = len(ck)/(n-base), len(cv)/(n-base)
			}
			if l < len(cache.c.MLALatent) && len(cache.c.MLALatent[l]) > 0 {
				held["latent"] = len(cache.c.MLALatent[l]) / n
			}
			if l < len(cache.c.Delta) && cache.c.Delta[l] != nil {
				held["window"], held["state"] = rowsOf(cache.c.Delta[l].ConvWin), len(cache.c.Delta[l].S)
				kinds["DeltaNet"]++
			}
			if l < len(cache.c.Mamba) && cache.c.Mamba[l] != nil {
				held["window"], held["state"] = rowsOf(cache.c.Mamba[l].ConvWin), len(cache.c.Mamba[l].SSM)
				kinds["Mamba-2"]++
			}
			if l < len(cache.c.Conv) && cache.c.Conv[l] != nil {
				held["window"] = rowsOf(cache.c.Conv[l].ConvWin)
				kinds["short conv"]++
			}
			if l < len(cache.c.KDA) && cache.c.KDA[l] != nil {
				k := cache.c.KDA[l]
				held["window-q"], held["window-k"], held["window-v"], held["state"] = rowsOf(k.ConvWinQ), rowsOf(k.ConvWinK), rowsOf(k.ConvWinV), len(k.S)
				kinds["KDA"]++
			}
			if !reflect.DeepEqual(declared, held) {
				t.Errorf("%s layer %d: declares %v; the CPU cache holds %v", dir, l, declared, held)
			}
			switch {
			case declared["latent"] > 0:
				kinds["latent"]++
			case declared["k"] > 0:
				kinds["k/v"]++
			}
		}
		m.Close()
	}
	t.Logf("layers compared: %v", kinds)
	for _, k := range []string{"k/v", "latent", "DeltaNet", "Mamba-2", "short conv", "KDA"} {
		if kinds[k] == 0 {
			t.Errorf("no %s layer compared", k)
		}
	}
}

// TestMM5_handTableCUDA is G-MP3 for CUDA's half: on the same six fixtures,
// CUDA's KV per 64-row block (cudaKVParts' null blocks) at the precision CUDA delivers for -kv f16 and at f32, written as arithmetic on
// each config's numbers. CUDA holds MLA's latent at the cache's precision (f16 here, unlike Metal), and a family its f16 kernels do not
// cover at f32. Two more rows: llama-tiny's int8 block (one f32 scale per position and head), and one slot of gemma2-tiny at 1,024
// positions with the windowed cache on, whose two sliding layers hold window+slack positions plus a block and whose two full layers
// hold the context.
func TestMM5_handTableCUDA(t *testing.T) {
	for _, c := range []struct {
		dir                string
		numbers            func(*Config) bool
		f16Block, f32Block int64
	}{
		{"../testdata/llama-tiny", func(c *Config) bool { return c.NumLayers == 4 && c.NumKVHeads == 2 && c.HeadDim == 16 },
			4 * 2 * (2 * 16) * 2 * 64, 4 * 2 * (2 * 16) * 4 * 64},
		{"../testdata/deepseek-tiny", func(c *Config) bool { return c.NumLayers == 4 && c.KVLoRARank == 16 && c.QKRopeHeadDim == 8 },
			4 * (16 + 8) * 2 * 64, 4 * (16 + 8) * 4 * 64},
		{"selftestdata/qwen35-tiny", func(c *Config) bool { return c.NumLayers == 4 && c.NumKVHeads == 2 && c.HeadDim == 16 },
			1 * 2 * (2 * 16) * 2 * 64, 1 * 2 * (2 * 16) * 4 * 64},
		{"../testdata/gemma2-tiny", func(c *Config) bool { return c.NumLayers == 4 && c.NumKVHeads == 2 && c.HeadDim == 32 },
			4 * 2 * (2 * 32) * 2 * 64, 4 * 2 * (2 * 32) * 4 * 64},
		// lfm2 has no f16 kernels on CUDA: f32 either way, on its one attention layer
		{"../testdata/lfm2-tiny", func(c *Config) bool {
			return c.NumLayers == 4 && c.NumKVHeads == 2 && c.HiddenDim == 64 && c.NumHeads == 4
		},
			1 * 2 * (2 * 16) * 4 * 64, 1 * 2 * (2 * 16) * 4 * 64},
		{"../testdata/nemotron-tiny", func(c *Config) bool { return c.NumKVHeads == 2 && c.HeadDim == 16 },
			2 * 2 * (2 * 16) * 2 * 64, 2 * 2 * (2 * 16) * 4 * 64},
	} {
		m, err := Load(c.dir, Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			t.Fatalf("%s: %v", c.dir, err)
		}
		if !c.numbers(m.Config()) {
			t.Errorf("%s: the config no longer has the numbers the table is written from", c.dir)
		}
		if _, n := m.cudaKVParts(4096, true, false); n != c.f16Block {
			t.Errorf("%s: the plan prices %d B of KV a block at -kv f16; the hand table %d", c.dir, n, c.f16Block)
		}
		if _, n := m.cudaKVParts(4096, false, false); n != c.f32Block {
			t.Errorf("%s: the plan prices %d B of KV a block at f32; the hand table %d", c.dir, n, c.f32Block)
		}
		m.Close()
	}
	m, err := Load("../testdata/llama-tiny", Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatal(err)
	}
	if _, n := m.cudaKVParts(4096, false, true); n != 4*2*(2*16+4*2)*64 {
		t.Errorf("llama-tiny: the plan prices %d B of KV a block at int8; the hand table %d", n, 4*2*(2*16+4*2)*64)
	}
	m.Close()
	g, err := Load("../testdata/gemma2-tiny", Options{Backend: "cpu", Quant: "f32", ResidentWindowedKV: true})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if g.Config().SlidingWindow != 4 {
		t.Fatalf("gemma2-tiny's window is %d; the table is written for 4", g.Config().SlidingWindow)
	}
	row := int64(2*32) * 2 * 64                                      // one K or V block at f16
	held := int64((4+WindowedKVSlack+KVBlockRows-1)/KVBlockRows + 1) // a sliding layer's blocks
	want := 2*2*row*16 + 2*2*row*held + 2*4*16                       // full layers over 16 blocks, sliding layers, two tables
	if slot, _ := g.cudaKVParts(1024, true, false); slot != want {
		t.Errorf("gemma2-tiny windowed at 1,024 positions: the plan prices %d B a slot; the hand table %d", slot, want)
	}
}

// TestMM5_handTable is G-MP3: on six fixtures, Metal's KV per 64-row block, the
// recurrent state per slot and its checkpoint per slot are written here as arithmetic on each config's numbers, and the plan's figures
// (metalKVParts' null block, stateBuffers, recurrentCheckpointBuffers) must equal them. Each row checks the config numbers it uses, so a
// fixture that changes is red, not stale.
func TestMM5_handTable(t *testing.T) {
	for _, c := range []struct {
		dir, kv                     string // kv: the precision Metal delivers the cache at
		numbers                     func(*Config) bool
		perBlock, state, checkpoint int64
	}{
		// four attention layers, K and V of 2 heads × 16, f16
		{"../testdata/llama-tiny", kvPrecF16, func(c *Config) bool { return c.NumLayers == 4 && c.NumKVHeads == 2 && c.HeadDim == 16 },
			4 * 2 * (2 * 16) * 2 * 64, 0, 0},
		// four MLA layers, one latent row of 16 + 8, f32 (Metal keeps an MLA cache in f32)
		{"../testdata/deepseek-tiny", kvPrecF32, func(c *Config) bool { return c.NumLayers == 4 && c.KVLoRARank == 16 && c.QKRopeHeadDim == 8 },
			4 * (16 + 8) * 4 * 64, 0, 0},
		// one full-attention layer's K and V; three DeltaNet layers' conv window (3 rows of 2·32 + 64) and state (4 × 16 × 16), f32, all
		// checkpointed
		{"selftestdata/qwen35-tiny", kvPrecF16, func(c *Config) bool {
			return c.NumLayers == 4 && c.NumKVHeads == 2 && c.HeadDim == 16 && c.LinearConvKernelDim == 4 && c.LinearNumKeyHeads == 2 &&
				c.LinearKeyHeadDim == 16 && c.LinearNumValueHeads == 4 && c.LinearValueHeadDim == 16
		}, 1 * 2 * (2 * 16) * 2 * 64, 3 * ((4-1)*(2*(2*16)+4*16) + 4*16*16) * 4, 3 * ((4-1)*(2*(2*16)+4*16) + 4*16*16) * 4},
		// two sliding and two full layers, each holding the whole context on Metal
		{"../testdata/gemma2-tiny", kvPrecF16, func(c *Config) bool { return c.NumLayers == 4 && c.NumKVHeads == 2 && c.HeadDim == 32 },
			4 * 2 * (2 * 32) * 2 * 64, 0, 0},
		// one attention layer (2 heads × 64/4); three short-conv layers' window of 2 rows of 64, which no checkpoint copies
		{"../testdata/lfm2-tiny", kvPrecF16, func(c *Config) bool {
			return c.NumLayers == 4 && c.NumKVHeads == 2 && c.HiddenDim == 64 && c.NumHeads == 4 && c.ConvLCache == 3
		}, 1 * 2 * (2 * 16) * 2 * 64, 3 * (3 - 1) * 64 * 4, 0},
		// two attention layers; two Mamba-2 layers' conv window (3 rows of 8·8 + 2·1·16) and SSM state (8 × 8 × 16), checkpointed
		{"../testdata/nemotron-tiny", kvPrecF16, func(c *Config) bool {
			return c.NumKVHeads == 2 && c.HeadDim == 16 && c.MambaNumHeads == 8 && c.MambaHeadDim == 8 && c.SSMStateSize == 16 && c.NGroups == 1 &&
				c.ConvKernel == 4
		}, 2 * 2 * (2 * 16) * 2 * 64, 2 * ((4-1)*(8*8+2*1*16) + 8*8*16) * 4, 2 * ((4-1)*(8*8+2*1*16) + 8*8*16) * 4},
	} {
		m, err := Load(c.dir, Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			t.Fatalf("%s: %v", c.dir, err)
		}
		if !c.numbers(m.Config()) {
			t.Errorf("%s: the config no longer has the numbers the table is written from", c.dir)
		}
		if d := m.KVDeliveredFor("metal"); d != c.kv {
			t.Errorf("%s: Metal delivers %s, the table is %s", c.dir, d, c.kv)
		}
		if _, perBlock := memprice.MetalKVPartsFor(m.w.Arch, 4096, m.KVDeliveredFor("metal"), m.LayerBuffers, m.MetalWindowBlocks()); perBlock != c.perBlock {
			t.Errorf("%s: the plan prices %d B of KV a block; the hand table %d", c.dir, perBlock, c.perBlock)
		}
		sum := func(bs []int64) (n int64) {
			for _, b := range bs {
				n += b
			}
			return n
		}
		if state, ckpt := sum(memprice.StateBuffers(m.w.Arch)), sum(memprice.RecurrentCheckpointBuffers(m.w.Arch)); state != c.state || ckpt != c.checkpoint {
			t.Errorf("%s: the plan prices %d B of state and %d B of checkpoint a slot; the hand table %d and %d", c.dir, state, ckpt, c.state, c.checkpoint)
		}
		m.Close()
	}
}
