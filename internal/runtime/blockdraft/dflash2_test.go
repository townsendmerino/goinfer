package blockdraft

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// TestLoadDFlashConfig_museGlimmer15 parses the exact config.json schema
// published by meta-models/Muse-Glimmer-1.5-30B-assistant and verifies every
// DFlash 2 field and invalid-config rejection.
func TestLoadDFlashConfig_museGlimmer15(t *testing.T) {
	museCfg := `{
	  "architectures": ["DFlash2DraftModel"],
	  "model_type": "qwen3",
	  "hidden_size": 6656,
	  "intermediate_size": 19968,
	  "num_hidden_layers": 5,
	  "num_attention_heads": 32,
	  "num_key_value_heads": 8,
	  "head_dim": 128,
	  "rms_norm_eps": 1e-05,
	  "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
	  "vocab_size": 202048,
	  "is_causal": false,
	  "dflash_config": {
	    "block_size": 16,
	    "mask_token_id": 201818,
	    "target_layer_ids": [1, 13, 25, 37, 49],
	    "conv_kernel_size": 2,
	    "conv_group_size": 16,
	    "selector_rank": 256,
	    "selector_top_k": 16
	  },
	  "sliding_window": 2048,
	  "use_sliding_window": true,
	  "layer_types": [
	    "sliding_attention",
	    "sliding_attention",
	    "sliding_attention",
	    "sliding_attention",
	    "sliding_attention"
	  ]
	}`
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(museCfg), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadDFlashConfig(dir)
	if err != nil {
		t.Fatalf("LoadDFlashConfig(Muse 1.5): %v", err)
	}
	if cfg.DFlash2 == nil {
		t.Fatal("DFlash2 config is nil")
	}
	if cfg.HiddenSize != 6656 || cfg.NumHiddenLayers != 5 || cfg.NumAttentionHeads != 32 || cfg.NumKeyValueHeads != 8 || cfg.HeadDim != 128 {
		t.Errorf("unexpected geometry: %+v", cfg)
	}
	if cfg.BlockSize != 16 || cfg.MaskTokenID != 201818 || !slices.Equal(cfg.TargetLayerIDs, []int{1, 13, 25, 37, 49}) {
		t.Errorf("unexpected draft protocol: block=%d mask=%d taps=%v", cfg.BlockSize, cfg.MaskTokenID, cfg.TargetLayerIDs)
	}
	v2 := cfg.DFlash2
	if v2.ConvKernelSize != 2 || v2.ConvGroupSize != 16 || v2.SelectorRank != 256 || v2.SelectorTopK != 16 {
		t.Errorf("unexpected conv/selector config: %+v", v2)
	}
	if v2.SlidingWindow != 2048 || !v2.UseSlidingWindow || len(v2.LayerTypes) != 5 || !v2.IsCausalExplicit || v2.IsCausal {
		t.Errorf("unexpected attention config: %+v", v2)
	}
	if v2.InputEmbeddingScale != 1 || v2.OutputMultiplier != 1 || v2.FinalLogitSoftcapping != 0 {
		t.Errorf("unexpected default scales: %+v", v2)
	}

	// OpenDFlash (resident streaming) must refuse DFlash 2 from config alone.
	if _, err := OpenDFlash(dir); err == nil || !strings.Contains(err.Error(), "DFlash 2") {
		t.Errorf("OpenDFlash on DFlash 2 dir = %v, want DFlash 2 refusal", err)
	}

	// Invalid DFlash 2 configs must be rejected cleanly.
	for _, tc := range []struct {
		name, replace, with, want string
	}{
		{"indivisible group size", `"conv_group_size": 16`, `"conv_group_size": 15`, "must divide"},
		{"missing vocab", `"vocab_size": 202048,`, ``, "vocab_size"},
		{"top_k exceeds vocab", `"selector_top_k": 16`, `"selector_top_k": 300000`, "exceeds vocab_size"},
		{"mismatched layer_types", `"num_hidden_layers": 5`, `"num_hidden_layers": 4`, "layer_types len"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			badDir := t.TempDir()
			bad := strings.Replace(museCfg, tc.replace, tc.with, 1)
			if bad == museCfg {
				t.Fatalf("test setup error: %q not found in fixture", tc.replace)
			}
			if err := os.WriteFile(filepath.Join(badDir, "config.json"), []byte(bad), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := LoadDFlashConfig(badDir); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want error containing %q", err, tc.want)
			}
		})
	}
}

type dflash2FixtureOpts struct {
	hidden         int
	layers         int
	nHeads         int
	nKV            int
	headDim        int
	inter          int
	nTaps          int
	blockSize      int
	vocab          int
	convK          int
	convG          int
	rank           int
	topK           int
	slidingWindow  int
	isCausal       *bool
	layerTypes     []string
	bf16           bool
	identityConv   bool
	customTensors  func(ts map[string]stTensor)
	embScale       float64
	outMult        float64
	logitSoftcap   float64
	includeV1Clone bool
}

func writeTestSTBF16(t *testing.T, path string, tensors map[string]stTensor) {
	t.Helper()
	type entry struct {
		Dtype   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets []int  `json:"data_offsets"`
	}
	header := map[string]entry{}
	var data []byte
	for name, tt := range tensors {
		start := len(data)
		for _, v := range tt.f32 {
			bits := math.Float32bits(v)
			bf := uint16(bits >> 16)
			data = binary.LittleEndian.AppendUint16(data, bf)
		}
		header[name] = entry{Dtype: "BF16", Shape: tt.shape, Offsets: []int{start, len(data)}}
	}
	hb, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var out []byte
	out = binary.LittleEndian.AppendUint64(out, uint64(len(hb)))
	out = append(out, hb...)
	out = append(out, data...)
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
}

func detMat(r, c int, seed float32) stTensor {
	vals := make([]float32, r*c)
	for i := range vals {
		vals[i] = float32(math.Sin(float64(i+1)*0.17+float64(seed))) * 0.25
	}
	return stTensor{shape: []int{r, c}, f32: vals}
}

func identityBaseKernel(k, hidden int) stTensor {
	vals := make([]float32, 2*k*hidden)
	for side := range 2 {
		for ch := range hidden {
			vals[side*k*hidden+ch] = 1
		}
	}
	return stTensor{shape: []int{2, k, hidden}, f32: vals}
}

func buildDFlash2Fixture(t *testing.T, o dflash2FixtureOpts) (v2Dir, v1Dir string) {
	t.Helper()
	taps := make([]int, o.nTaps)
	for i := range taps {
		taps[i] = i + 1
	}
	qDim := o.nHeads * o.headDim
	kvDim := o.nKV * o.headDim
	nGroups := o.hidden / o.convG

	ts := map[string]stTensor{
		"fc.weight":          detMat(o.hidden, o.nTaps*o.hidden, 1),
		"hidden_norm.weight": {shape: []int{o.hidden}, f32: ones(o.hidden)},
		"norm.weight":        {shape: []int{o.hidden}, f32: ones(o.hidden)},
	}
	for i := range o.layers {
		p := fmt.Sprintf("layers.%d.", i)
		s := float32(i+1) * 3.1
		ts[p+"self_attn.q_proj.weight"] = detMat(qDim, o.hidden, s+0.1)
		ts[p+"self_attn.k_proj.weight"] = detMat(kvDim, o.hidden, s+0.2)
		ts[p+"self_attn.v_proj.weight"] = detMat(kvDim, o.hidden, s+0.3)
		ts[p+"self_attn.o_proj.weight"] = detMat(o.hidden, qDim, s+0.4)
		ts[p+"mlp.gate_proj.weight"] = detMat(o.inter, o.hidden, s+0.5)
		ts[p+"mlp.up_proj.weight"] = detMat(o.inter, o.hidden, s+0.6)
		ts[p+"mlp.down_proj.weight"] = detMat(o.hidden, o.inter, s+0.7)
		ts[p+"self_attn.q_norm.weight"] = stTensor{shape: []int{o.headDim}, f32: ones(o.headDim)}
		ts[p+"self_attn.k_norm.weight"] = stTensor{shape: []int{o.headDim}, f32: ones(o.headDim)}
		ts[p+"input_layernorm.weight"] = stTensor{shape: []int{o.hidden}, f32: ones(o.hidden)}
		ts[p+"post_attention_layernorm.weight"] = stTensor{shape: []int{o.hidden}, f32: ones(o.hidden)}
	}

	if o.includeV1Clone {
		v1Dir = t.TempDir()
		v1Cfg := map[string]any{
			"hidden_size":         o.hidden,
			"num_hidden_layers":   o.layers,
			"num_attention_heads": o.nHeads,
			"num_key_value_heads": o.nKV,
			"head_dim":            o.headDim,
			"intermediate_size":   o.inter,
			"rms_norm_eps":        1e-5,
			"rope_parameters":     map[string]any{"rope_theta": 500000.0, "rope_type": "default"},
			"dflash_config": map[string]any{
				"block_size":       o.blockSize,
				"mask_token_id":    o.vocab - 1,
				"target_layer_ids": taps,
			},
		}
		cb, _ := json.Marshal(v1Cfg)
		if err := os.WriteFile(filepath.Join(v1Dir, "config.json"), cb, 0o644); err != nil {
			t.Fatal(err)
		}
		writeTestST(t, filepath.Join(v1Dir, "model.safetensors"), ts)
	}

	for i := range o.layers {
		p := fmt.Sprintf("layers.%d.", i)
		if o.identityConv {
			ts[p+"attention_conv.base_kernel"] = identityBaseKernel(o.convK, o.hidden)
			ts[p+"attention_conv.kernel_projection.weight"] = stTensor{shape: []int{2 * o.convK * nGroups, o.hidden}, f32: make([]float32, 2*o.convK*nGroups*o.hidden)}
			ts[p+"mlp_conv.base_kernel"] = identityBaseKernel(o.convK, o.hidden)
			ts[p+"mlp_conv.kernel_projection.weight"] = stTensor{shape: []int{2 * o.convK * nGroups, o.hidden}, f32: make([]float32, 2*o.convK*nGroups*o.hidden)}
		} else {
			ts[p+"attention_conv.base_kernel"] = identityBaseKernel(o.convK, o.hidden)
			ts[p+"attention_conv.kernel_projection.weight"] = detMat(2*o.convK*nGroups, o.hidden, float32(i)+11)
			ts[p+"mlp_conv.base_kernel"] = identityBaseKernel(o.convK, o.hidden)
			ts[p+"mlp_conv.kernel_projection.weight"] = detMat(2*o.convK*nGroups, o.hidden, float32(i)+17)
		}
	}
	ts["candidate_selector.hidden_projection.weight"] = detMat(o.rank, o.hidden, 23)
	ts["candidate_selector.predecessor_codebook"] = detMat(o.vocab, o.rank, 29)
	ts["candidate_selector.successor_codebook"] = detMat(o.vocab, o.rank, 31)
	if o.customTensors != nil {
		o.customTensors(ts)
	}

	v2Dir = t.TempDir()
	dfCfg := map[string]any{
		"block_size":       o.blockSize,
		"mask_token_id":    o.vocab - 1,
		"target_layer_ids": taps,
		"conv_kernel_size": o.convK,
		"conv_group_size":  o.convG,
		"selector_rank":    o.rank,
		"selector_top_k":   o.topK,
	}
	if o.embScale != 0 {
		dfCfg["input_embedding_scale"] = o.embScale
	}
	if o.outMult != 0 {
		dfCfg["output_multiplier"] = o.outMult
	}
	if o.logitSoftcap != 0 {
		dfCfg["final_logit_softcapping"] = o.logitSoftcap
	}
	v2Cfg := map[string]any{
		"architectures":       []string{"DFlash2DraftModel"},
		"model_type":          "qwen3",
		"hidden_size":         o.hidden,
		"num_hidden_layers":   o.layers,
		"num_attention_heads": o.nHeads,
		"num_key_value_heads": o.nKV,
		"head_dim":            o.headDim,
		"intermediate_size":   o.inter,
		"rms_norm_eps":        1e-5,
		"vocab_size":          o.vocab,
		"rope_parameters":     map[string]any{"rope_theta": 500000.0, "rope_type": "default"},
		"dflash_config":       dfCfg,
	}
	if o.slidingWindow > 0 {
		v2Cfg["sliding_window"] = o.slidingWindow
		v2Cfg["use_sliding_window"] = true
	}
	if o.layerTypes != nil {
		v2Cfg["layer_types"] = o.layerTypes
	}
	if o.isCausal != nil {
		v2Cfg["is_causal"] = *o.isCausal
	}
	cb, _ := json.Marshal(v2Cfg)
	if err := os.WriteFile(filepath.Join(v2Dir, "config.json"), cb, 0o644); err != nil {
		t.Fatal(err)
	}
	if o.bf16 {
		writeTestSTBF16(t, filepath.Join(v2Dir, "model.safetensors"), ts)
	} else {
		writeTestST(t, filepath.Join(v2Dir, "model.safetensors"), ts)
	}
	return v2Dir, v1Dir
}

// TestDFlash2_identityConvMatchesV1 proves that a DFlash 2 trunk whose dynamic
// convolutions are initialized to the identity (base_kernel[:,0,:]=1, rest 0,
// kernel_projection=0) produces outputs bit-close to DFlash v1 on the exact
// same trunk weights.
func TestDFlash2_identityConvMatchesV1(t *testing.T) {
	nonCausal := false
	v2Dir, v1Dir := buildDFlash2Fixture(t, dflash2FixtureOpts{
		hidden: 8, layers: 2, nHeads: 2, nKV: 1, headDim: 4, inter: 12,
		nTaps: 2, blockSize: 4, vocab: 16, convK: 2, convG: 4, rank: 4, topK: 4,
		isCausal: &nonCausal, identityConv: true, includeV1Clone: true,
	})
	d1, err := LoadDFlash(v1Dir)
	if err != nil {
		t.Fatalf("LoadDFlash(v1): %v", err)
	}
	defer d1.Close()
	d2, err := LoadDFlash(v2Dir)
	if err != nil {
		t.Fatalf("LoadDFlash(v2): %v", err)
	}
	defer d2.Close()
	if d1.IsDFlash2() || !d2.IsDFlash2() {
		t.Fatalf("IsDFlash2: v1=%v v2=%v", d1.IsDFlash2(), d2.IsDFlash2())
	}

	be := naiveBackend{}
	ctxCat := [][]float32{
		{0.2, -0.3, 0.5, 0.1, -0.4, 0.6, 0.2, -0.1, 0.3, 0.4, -0.2, 0.1, 0.5, -0.5, 0.2, 0.3},
		{-0.1, 0.4, 0.2, -0.3, 0.1, -0.2, 0.5, 0.3, -0.4, 0.2, 0.3, -0.1, 0.2, 0.1, -0.3, 0.4},
	}
	blockIn := [][]float32{
		{0.5, -0.2, 0.1, 0.3, -0.4, 0.2, 0.6, -0.1},
		{0.1, 0.3, -0.5, 0.2, 0.4, -0.1, 0.2, 0.3},
		{-0.2, 0.1, 0.4, -0.3, 0.2, 0.5, -0.2, 0.1},
		{0.3, -0.4, 0.2, 0.1, -0.1, 0.3, 0.4, -0.2},
	}
	f1, err := d1.FuseContext(be, ctxCat)
	if err != nil {
		t.Fatal(err)
	}
	f2, err := d2.FuseContext(be, ctxCat)
	if err != nil {
		t.Fatal(err)
	}
	out1, err := d1.DraftBlock(be, f1, blockIn)
	if err != nil {
		t.Fatal(err)
	}
	out2, err := d2.DraftBlock(be, f2, blockIn)
	if err != nil {
		t.Fatal(err)
	}
	for i := range out1 {
		for j := range out1[i] {
			if diff := math.Abs(float64(out1[i][j] - out2[i][j])); diff > 1e-6 {
				t.Fatalf("pos %d ch %d: v2=%g v1=%g diff=%g", i, j, out2[i][j], out1[i][j], diff)
			}
		}
	}
}

// TestGroupedDynamicConv_exactMath checks block-local zero padding, channel
// grouping, base_kernel + dynamic delta addition, and pre/post side separation
// against hand-computed values.
func TestGroupedDynamicConv_exactMath(t *testing.T) {
	// hidden=4, kernel_size=2, group_size=2 -> numGroups=2, projRows=2*2*2=8.
	// base_kernel shape [2, 2, 4]:
	//   side 0, tap 0: [1, 2, 3, 4], tap 1: [0.5, 0.5, 0.25, 0.25]
	//   side 1, tap 0: [2, 2, 2, 2], tap 1: [1, 0, -1, 0]
	base := []float32{
		// side 0
		1, 2, 3, 4,
		0.5, 0.5, 0.25, 0.25,
		// side 1
		2, 2, 2, 2,
		1, 0, -1, 0,
	}
	// kernelProj [8, 4]: row 0 picks x[0] for (side=0,tap=0,g=0);
	// row 3 picks x[1] for (side=0,tap=1,g=1); row 6 picks x[2] for (side=1,tap=1,g=0).
	projW := make([]float32, 8*4)
	projW[0*4+0] = 1  // side 0, tap 0, g 0 += x[t][0]
	projW[3*4+1] = 2  // side 0, tap 1, g 1 += 2*x[t][1]
	projW[6*4+2] = -1 // side 1, tap 1, g 0 += -x[t][2]

	conv := groupedDynamicConv{
		kernelSize: 2,
		groupSize:  2,
		numGroups:  2,
		hidden:     4,
		baseKernel: base,
		kernelProj: linalg.WrapF32(projW, 8, 4),
	}
	x := [][]float32{
		{1, 2, 3, 4},
		{2, -1, 1, 2},
	}
	pre, postDyn := conv.prepare(naiveBackend{}, x)

	// Position 0: tap 1 is zero-padded; dyn(s=0,tap=0,g=0) = x[0][0] = 1, g=1 = 0.
	// ch0: (1+1)*1=2, ch1: (2+1)*2=6, ch2: (3+0)*3=9, ch3: (4+0)*4=16.
	wantPre0 := []float32{2, 6, 9, 16}
	// Position 1: dyn(s=0,tap=0,g=0) = x[1][0] = 2; dyn(s=0,tap=1,g=1) = 2*x[1][1] = -2.
	// ch0: (1+2)*2 + 0.5*1 = 6.5
	// ch1: (2+2)*(-1) + 0.5*2 = -3.0
	// ch2: 3*1 + (0.25-2)*3 = 3 - 5.25 = -2.25
	// ch3: 4*2 + (0.25-2)*4 = 8 - 7 = 1.0
	wantPre1 := []float32{6.5, -3.0, -2.25, 1.0}
	for c := range 4 {
		if math.Abs(float64(pre[0][c]-wantPre0[c])) > 1e-6 {
			t.Errorf("pre[0][%d] = %g, want %g", c, pre[0][c], wantPre0[c])
		}
		if math.Abs(float64(pre[1][c]-wantPre1[c])) > 1e-6 {
			t.Errorf("pre[1][%d] = %g, want %g", c, pre[1][c], wantPre1[c])
		}
	}

	y := [][]float32{
		{1, 1, 1, 1},
		{2, 2, 2, 2},
	}
	post := conv.finish(y, postDyn)
	// Position 0: tap 1 zero-padded -> 2*y[0] = [2, 2, 2, 2].
	// Position 1: dyn(s=1,tap=1,g=0) = -x[1][2] = -1.
	// ch0: 2*2 + (1-1)*1 = 4
	// ch1: 2*2 + (0-1)*1 = 3
	// ch2: 2*2 + (-1)*1 = 3
	// ch3: 2*2 + 0*1 = 4
	wantPost0 := []float32{2, 2, 2, 2}
	wantPost1 := []float32{4, 3, 3, 4}
	for c := range 4 {
		if math.Abs(float64(post[0][c]-wantPost0[c])) > 1e-6 {
			t.Errorf("post[0][%d] = %g, want %g", c, post[0][c], wantPost0[c])
		}
		if math.Abs(float64(post[1][c]-wantPost1[c])) > 1e-6 {
			t.Errorf("post[1][%d] = %g, want %g", c, post[1][c], wantPost1[c])
		}
	}
}

// TestDFlash2_slidingWindowAndCausality verifies that sliding-window attention
// masks out context keys older than sliding_window while attending bidirectional
// block peers when is_causal=false, and masks future block keys when is_causal=true.
func TestDFlash2_slidingWindowAndCausality(t *testing.T) {
	if lo, hi := attentionVisibleRange(10, 14, false, 4); lo != 7 || hi != 13 {
		t.Fatalf("bidirectional sliding range = [%d,%d], want [7,13]", lo, hi)
	}
	if lo, hi := attentionVisibleRange(10, 14, true, 4); lo != 7 || hi != 10 {
		t.Fatalf("causal sliding range = [%d,%d], want [7,10]", lo, hi)
	}

	nonCausal := false
	causal := true
	dirSW, _ := buildDFlash2Fixture(t, dflash2FixtureOpts{
		hidden: 4, layers: 1, nHeads: 1, nKV: 1, headDim: 4, inter: 4,
		nTaps: 1, blockSize: 3, vocab: 8, convK: 2, convG: 2, rank: 2, topK: 4,
		slidingWindow: 4, isCausal: &nonCausal, layerTypes: []string{"sliding_attention"},
		identityConv: true,
	})
	dSW, err := LoadDFlash(dirSW)
	if err != nil {
		t.Fatal(err)
	}
	defer dSW.Close()

	be := naiveBackend{}
	// 6 context positions + 3 block positions = 9 keys.
	// For block pos 0 (qPos=6) with window 4, visible keys are [3..8]; pos 0..2 are masked out!
	ctxA := make([][]float32, 6)
	ctxB := make([][]float32, 6)
	for i := range 6 {
		ctxA[i] = []float32{float32(i + 1), -0.5, 0.25, 0.75}
		ctxB[i] = slices.Clone(ctxA[i])
	}
	// Mutate position 0 (outside window 4 for every block query qPos >= 6: 6-0=6 >= 4).
	ctxB[0] = []float32{999, -999, 500, -500}
	blockIn := [][]float32{{0.1, 0.2, 0.3, 0.4}, {-0.2, 0.5, 0.1, -0.3}, {0.4, -0.1, 0.2, 0.2}}

	fA, _ := dSW.FuseContext(be, ctxA)
	fB, _ := dSW.FuseContext(be, ctxB)
	outA, err := dSW.DraftBlock(be, fA, blockIn)
	if err != nil {
		t.Fatal(err)
	}
	outB, err := dSW.DraftBlock(be, fB, blockIn)
	if err != nil {
		t.Fatal(err)
	}
	for i := range outA {
		for j := range outA[i] {
			if diff := math.Abs(float64(outA[i][j] - outB[i][j])); diff > 1e-6 {
				t.Fatalf("sliding window leaked masked key 0 into pos %d ch %d: %g vs %g", i, j, outA[i][j], outB[i][j])
			}
		}
	}

	// Mutate position 4 (inside window 4 for qPos=6,7: 6-4=2 < 4) — output MUST change.
	ctxC := make([][]float32, 6)
	for i := range 6 {
		ctxC[i] = slices.Clone(ctxA[i])
	}
	ctxC[4] = []float32{50, -50, 25, -25}
	fC, _ := dSW.FuseContext(be, ctxC)
	outC, _ := dSW.DraftBlock(be, fC, blockIn)
	maxDiff := 0.0
	for j := range outA[0] {
		maxDiff = max(maxDiff, math.Abs(float64(outA[0][j]-outC[0][j])))
	}
	if maxDiff < 1e-3 {
		t.Fatalf("visible context key 4 had negligible effect on pos 0 (maxDiff=%g)", maxDiff)
	}

	// Verify causal vs bidirectional: mutating the last block slot changes slot 0
	// under bidirectional attention (is_causal=false) but leaves slot 0 identical
	// under causal attention (is_causal=true).
	dirCausal, _ := buildDFlash2Fixture(t, dflash2FixtureOpts{
		hidden: 4, layers: 1, nHeads: 1, nKV: 1, headDim: 4, inter: 4,
		nTaps: 1, blockSize: 3, vocab: 8, convK: 2, convG: 2, rank: 2, topK: 4,
		slidingWindow: 4, isCausal: &causal, layerTypes: []string{"sliding_attention"},
		identityConv: true,
	})
	dCausal, err := LoadDFlash(dirCausal)
	if err != nil {
		t.Fatal(err)
	}
	defer dCausal.Close()
	blockMut := [][]float32{slices.Clone(blockIn[0]), slices.Clone(blockIn[1]), {10, -10, 5, -5}}

	bi1, _ := dSW.DraftBlock(be, fA, blockIn)
	bi2, _ := dSW.DraftBlock(be, fA, blockMut)
	biDiff := 0.0
	for j := range bi1[0] {
		biDiff = max(biDiff, math.Abs(float64(bi1[0][j]-bi2[0][j])))
	}
	if biDiff < 1e-3 {
		t.Errorf("bidirectional block attention did not attend future block slot (diff=%g)", biDiff)
	}

	ca1, _ := dCausal.DraftBlock(be, fA, blockIn)
	ca2, _ := dCausal.DraftBlock(be, fA, blockMut)
	for j := range ca1[0] {
		if diff := math.Abs(float64(ca1[0][j] - ca2[0][j])); diff > 1e-6 {
			t.Errorf("causal block attention leaked future block slot into pos 0 ch %d: diff=%g", j, diff)
		}
	}
}

// TestDFlash2_candidateSelectorAndRollback exercises the bilinear candidate
// selector (confirming that pairwise transition scores flip a greedy unary
// argmax to a coherent path seeded by anchorID), BF16 loading, ProposeDraftIDs,
// Context.TruncateTo rollback, and ReleaseHostWeights.
func TestDFlash2_candidateSelectorAndRollback(t *testing.T) {
	nonCausal := false
	const (
		hidden    = 4
		vocab     = 8
		rank      = 2
		topK      = 3
		blockSize = 3 // anchor + 2 draft tokens
	)
	dir, _ := buildDFlash2Fixture(t, dflash2FixtureOpts{
		hidden: hidden, layers: 1, nHeads: 1, nKV: 1, headDim: 4, inter: 4,
		nTaps: 1, blockSize: blockSize, vocab: vocab, convK: 2, convG: 2, rank: rank, topK: topK,
		slidingWindow: 16, isCausal: &nonCausal, layerTypes: []string{"sliding_attention"},
		bf16: true,
		customTensors: func(ts map[string]stTensor) {
			// Hidden projection maps any draft hidden to positive rank vector via first 2 coords.
			hp := []float32{
				1, 0, 0, 0,
				0, 1, 0, 0,
			}
			// Predecessor codebook:
			//   anchor=1 -> [10, 0]
			//   token=5  -> [0, 10]
			pred := make([]float32, vocab*rank)
			pred[1*rank+0] = 10
			pred[5*rank+1] = 10
			// Successor codebook:
			//   token=5 -> [10, 0]  (strongly preferred after anchor=1)
			//   token=6 -> [0, 10]  (strongly preferred after token=5)
			succ := make([]float32, vocab*rank)
			succ[5*rank+0] = 10
			succ[6*rank+1] = 10
			ts["candidate_selector.hidden_projection.weight"] = stTensor{shape: []int{rank, hidden}, f32: hp}
			ts["candidate_selector.predecessor_codebook"] = stTensor{shape: []int{vocab, rank}, f32: pred}
			ts["candidate_selector.successor_codebook"] = stTensor{shape: []int{vocab, rank}, f32: succ}
		},
	})
	d, err := LoadDFlash(dir)
	if err != nil {
		t.Fatalf("LoadDFlash(BF16 v2): %v", err)
	}
	defer d.Close()

	be := naiveBackend{}
	// Draft hidden rows with positive coords 0 and 1 so gated predecessor vectors stay positive.
	draftHidden := [][]float32{
		{1, 1, 0, 0},
		{1, 1, 0, 0},
	}
	// Unary logits put token 2 slightly ahead of 5 and 6 at both positions, so naive
	// argmax would pick [2, 2], while the bilinear transition 1 -> 5 -> 6 adds +100
	// and flips the selected path to [5, 6].
	callIdx := 0
	logitsFn := func([]float32) []float32 {
		defer func() { callIdx++ }()
		if callIdx == 0 {
			return []float32{0, 0, 5.0, 1.0, 0, 4.0, 3.0, 0} // top-3: 2(5), 5(4), 6(3)
		}
		return []float32{0, 0, 5.0, 1.0, 0, 3.0, 4.0, 0} // top-3: 2(5), 6(4), 5(3)
	}
	got, err := d.SelectDraftIDs(be, draftHidden, 1, logitsFn)
	if err != nil {
		t.Fatalf("SelectDraftIDs: %v", err)
	}
	if !slices.Equal(got, []int{5, 6}) {
		t.Fatalf("SelectDraftIDs = %v, want [5 6] (bilinear path should override unary argmax [2 2])", got)
	}

	// Out-of-range anchor must fail cleanly.
	if _, err := d.SelectDraftIDs(be, draftHidden, vocab, func([]float32) []float32 { return make([]float32, vocab) }); err == nil {
		t.Error("out-of-range anchor token was not rejected")
	}

	// End-to-end ProposeDraftIDs + context ExtendContext / TruncateTo rollback determinism.
	ctx := d.NewContext()
	fused1, err := d.FuseContext(be, [][]float32{{0.2, 0.3, -0.1, 0.4}, {-0.3, 0.5, 0.2, 0.1}})
	if err != nil {
		t.Fatal(err)
	}
	d.ExtendContext(be, ctx, fused1)
	embedFn := func(ids []int) [][]float32 {
		out := make([][]float32, len(ids))
		for i, id := range ids {
			out[i] = []float32{float32(id+1) * 0.1, 0.2, -0.1, 0.3}
		}
		return out
	}
	headFn := func(h []float32) []float32 {
		lg := make([]float32, vocab)
		for v := range vocab {
			lg[v] = h[v%hidden] * float32(v+1) * 0.2
		}
		return lg
	}
	draftA, err := d.ProposeDraftIDs(be, ctx, 1, embedFn, headFn)
	if err != nil {
		t.Fatalf("ProposeDraftIDs (before rollback): %v", err)
	}
	if len(draftA) != blockSize-1 {
		t.Fatalf("draft len = %d, want %d", len(draftA), blockSize-1)
	}
	// Speculatively extend, then roll back to len 2 and re-draft: must match draftA exactly.
	fusedExtra, err := d.FuseContext(be, [][]float32{{0.9, -0.8, 0.7, -0.6}})
	if err != nil {
		t.Fatal(err)
	}
	d.ExtendContext(be, ctx, fusedExtra)
	if ctx.Len() != 3 {
		t.Fatalf("ctx.Len = %d, want 3", ctx.Len())
	}
	ctx.TruncateTo(2)
	if ctx.Len() != 2 {
		t.Fatalf("ctx.Len after TruncateTo(2) = %d, want 2", ctx.Len())
	}
	draftB, err := d.ProposeDraftIDs(be, ctx, 1, embedFn, headFn)
	if err != nil {
		t.Fatalf("ProposeDraftIDs (after rollback): %v", err)
	}
	if !slices.Equal(draftA, draftB) {
		t.Errorf("after rollback: draft=%v, want %v", draftB, draftA)
	}

	// ReleaseHostWeights clears DFlash 2 state and guards subsequent drafting with ErrReleased.
	if err := d.ReleaseHostWeights(); err != nil {
		t.Fatalf("ReleaseHostWeights: %v", err)
	}
	if d.IsDFlash2() {
		t.Error("IsDFlash2 still true after ReleaseHostWeights")
	}
	if _, err := d.SelectDraftIDs(be, draftHidden, 1, headFn); !errors.Is(err, ErrReleased) {
		t.Errorf("SelectDraftIDs after release = %v, want ErrReleased", err)
	}
}
