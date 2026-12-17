//go:build cuda

package towers

import (
	"compress/gzip"
	"encoding/json"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/vision"
)

// TestG4ATower_matchesCPU holds the CUDA audio blocks, between the host's subsampler and tail, to the CPU Forward and to
// transformers' golden at soft-token cosine 0.9999 (the Metal tower's bar, G-S5d's) on the committed tiny random tower
// (testdata/gemma4-audio-tiny: finite clip bounds binding in most projections, 33 soft tokens so the window binds). It also
// checks the tower's weight bytes are the float32 sum of the layers' tensors.
func TestG4ATower_matchesCPU(t *testing.T) {
	f, err := os.Open("../../../../testdata/gemma4-audio-tiny/golden.json.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		TValid   int       `json:"t_valid"`
		Features []float32 `json:"features"`
		Embed    []float32 `json:"embed"`
	}
	if err := json.NewDecoder(zr).Decode(&g); err != nil {
		t.Fatal(err)
	}
	enc, err := audio.LoadGemma4AudioEncoder("../../../../testdata/gemma4-audio-tiny")
	if err != nil {
		t.Fatal(err)
	}
	a, err := NewG4ATower(enc, testPTX())
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	defer a.Close()
	var want int64
	pb := func(p audio.Gemma4Proj) int { return len(p.W) }
	for _, l := range enc.Layers {
		want += 4 * int64(len(l.FF1.PreNorm)+len(l.FF1.PostNorm)+pb(l.FF1.Up)+pb(l.FF1.Down)+len(l.FF2.PreNorm)+len(l.FF2.PostNorm)+
			pb(l.FF2.Up)+pb(l.FF2.Down)+len(l.NormPreAttn)+len(l.NormPostAttn)+len(l.NormOut)+pb(l.Q)+pb(l.K)+pb(l.V)+pb(l.Post)+
			len(l.RelK)+len(l.PerDimScale)+len(l.ConvPreNorm)+pb(l.ConvStart)+len(l.ConvW)+len(l.ConvNorm)+pb(l.ConvEnd))
	}
	if a.WeightBytes() != want {
		t.Errorf("weight bytes %d, want %d", a.WeightBytes(), want)
	}
	cpu, err := enc.Forward(g.Features, g.TValid)
	if err != nil {
		t.Fatal(err)
	}
	h, n, err := enc.Subsample(g.Features, g.TValid)
	if err != nil {
		t.Fatal(err)
	}
	hb, err := a.Blocks(h, n)
	if err != nil {
		t.Fatal(err)
	}
	got, err := enc.FinishBlocks(hb, n)
	if err != nil {
		t.Fatal(err)
	}
	wc, wh := g4Worst(got, cpu, enc.TextHiddenSize), g4Worst(got, g.Embed, enc.TextHiddenSize)
	t.Logf("tiny audio tower, %d soft tokens: CUDA blocks against the CPU tower worst soft-token cosine %.9f, against transformers %.9f", n, wc, wh)
	if wc < 0.9999 || wh < 0.9999 {
		t.Errorf("worst soft-token cosine %.9f (CPU) / %.9f (transformers), under 0.9999", wc, wh)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Blocks(h, n); err == nil {
		t.Error("Blocks after Close: no error")
	}
}

// TestG4AWalkBlock_refusesMisroutedOps holds the CUDA audio tower's walker to the registers, weights and forms its launches
// take (vision.MisroutedTowerOpsForTest, then the cases only this tower has): an op that does not fit is an error before
// anything is queued. The tower has no device, so any launch panics.
func TestG4AWalkBlock_refusesMisroutedOps(t *testing.T) {
	const H = 8
	hp := g4Proj{out: H, in: H}
	ff := g4aFF{up: g4Proj{out: 4 * H, in: H}, down: g4Proj{out: H, in: 4 * H}}
	ly := &g4aLayer{ff1: ff, ff2: ff, q: hp, k: hp, v: hp, post: hp, convStart: g4Proj{out: 2 * H, in: H}, convEnd: hp}
	type tc = struct {
		name string
		cfg  audio.Gemma4AudioConfig
		op   vision.TowerOp
	}
	base := audio.Gemma4AudioConfig{HiddenSize: H, NumAttentionHeads: 2, ConvKernelSize: 3, ContextLeft: 3}
	var cases []tc
	for _, m := range vision.MisroutedTowerOpsForTest() {
		cases = append(cases, tc{m.Name, base, m.Op})
	}
	cases = append(cases, []tc{
		{"a layer norm", base, vision.TowerOp{Kind: vision.TowerNorm, In: vision.TowerX, Out: vision.TowerXN, W: vision.TowerNormFF1Pre, Form: vision.TowerLayerNorm}},
		{"a norm of a weight the tower lacks", base, vision.TowerOp{Kind: vision.TowerNorm, In: vision.TowerX, Out: vision.TowerXN, W: vision.TowerNorm2, Form: vision.TowerRMSNorm}},
		{"a linear of a weight the tower lacks", base, vision.TowerOp{Kind: vision.TowerLinear, In: vision.TowerXN, Out: vision.TowerMid, W: vision.TowerWFC1}},
		{"the up linear into a hidden-width register", base, vision.TowerOp{Kind: vision.TowerLinear, In: vision.TowerXN, Out: vision.TowerQ, W: vision.TowerWFF1Up}},
		{"the conv start into a hidden-width register", base, vision.TowerOp{Kind: vision.TowerLinear, In: vision.TowerXN, Out: vision.TowerCtx, W: vision.TowerWConvStart}},
		{"a linear into mid2, which the tower lacks", base, vision.TowerOp{Kind: vision.TowerLinear, In: vision.TowerXN, Out: vision.TowerMid2, W: vision.TowerWFF1Up}},
		{"local attention over no keys", base, vision.TowerOp{Kind: vision.TowerLocalAttention, Out: vision.TowerCtx, Window: 0, Scale: 50}},
		{"local attention past the relative keys", base, vision.TowerOp{Kind: vision.TowerLocalAttention, Out: vision.TowerCtx, Window: 3, Scale: 50}},
		{"local attention with no softcap", base, vision.TowerOp{Kind: vision.TowerLocalAttention, Out: vision.TowerCtx, Window: 2}},
		{"a kind the tower lacks", base, vision.TowerOp{Kind: vision.TowerRoPE, Out: vision.TowerQ}},
		{"local attention past the kernel's keys", audio.Gemma4AudioConfig{HiddenSize: H, NumAttentionHeads: 2, ConvKernelSize: 3, ContextLeft: g4aMaxWindow + 10},
			vision.TowerOp{Kind: vision.TowerLocalAttention, Out: vision.TowerCtx, Window: g4aMaxWindow + 1, Scale: 50}},
		{"a depthwise kernel of no size", audio.Gemma4AudioConfig{HiddenSize: H, NumAttentionHeads: 2, ContextLeft: 3},
			vision.TowerOp{Kind: vision.TowerDWConv, In: vision.TowerCtx, Out: vision.TowerXN, W: vision.TowerConvW}},
	}...)
	r := &g4aRegs{}
	for _, c := range cases {
		a := &G4ATower{cfg: c.cfg}
		err := func() (err error) {
			defer func() {
				if recover() != nil {
					t.Errorf("%s: queued instead of refused", c.name)
				}
			}()
			return a.walkBlock(vision.TowerBlock{c.op}, ly, r, 4)
		}()
		if err == nil {
			t.Errorf("%s: accepted", c.name)
		}
	}
}
