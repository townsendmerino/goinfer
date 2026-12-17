//go:build darwin && goinfer_testhooks

package metal

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/guard/memgate"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/giw"
	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

// TestQwen35ResidentParityMetal is the Metal twin of cuda's TestQwen35ResidentParityCUDA — the
// whole-model gate the "Done means" bar in the porting task requires before FeatDeltaNet is real,
// not just declared. Read that file's header comment; this mirrors its structure exactly: the
// resident runner vs the CPU program walker, fed the same fixed token sequence, run LONG (three
// of every four layers carry compounding recurrent state, so a wiring bug shows as a decaying
// cosine, not a bad first token), then a REPLAY after Reset to prove the state actually resets
// rather than merely starting zeroed.
func TestQwen35ResidentParityMetal(t *testing.T) {
	for _, fx := range []struct{ name, quant string }{
		{"qwen3_5-tiny", "int4"}, // int4: at int8 Metal declines a recurrent family (G44)
		{"qwen3_5_moe-tiny", "int4"},
		{"olmicro-tiny", "int4"},
		{"lfm2-tiny", "int4"},
		{"lfm3-tiny", "int4"},
		{"spark2-5-tiny", "int4"},
		{"glm4-tiny", "int4"},
		{"exaone4-tiny", "int4"},
		{"olmo2-tiny", "int4"},
		{"starcoder2-tiny", "int4"},
		{"granitemoe-tiny", "int4"},
		{"gpt-bigcode-tiny", "int4"},
		{"qwen1-tiny", "int4"},
		{"arcee-tiny", "int4"},
		{"seed-oss-tiny", "int4"},
		{"ernie4-5-tiny", "int4"},
		{"helium-tiny", "int4"},
		{"stablelm-tiny", "int4"},
		{"olmo-tiny", "int4"},
		{"hunyuan-dense-tiny", "int4"},
		{"olmoe-tiny", "int4"},
		{"dots1-tiny", "int4"},
		{"glm1-tiny", "int4"},
		{"hunyuan-moe-tiny", "int4"},
	} {
		t.Run(fx.name, func(t *testing.T) {
			qwen35ResidentParityMetal(t, "../../decoder/testdata/"+fx.name, fx.quant)
		})
	}
	if ck := os.Getenv("GOINFER_DNET_CKPT_METAL"); ck != "" { // a bigger/real checkpoint, opt-in
		t.Run("env", func(t *testing.T) { qwen35ResidentParityMetal(t, ck, "int4") })
	}
}

func qwen35ResidentParityMetal(t *testing.T, ckpt, quant string) {
	p := deltaNetParityMetal(t, ckpt, quant)
	// DRIFT is the wiring signal, checked separately from the absolute floor on purpose: a
	// recurrence that is merely coarse sits flat and low, while one that is wired wrong decays.
	if p.first-p.worst > 0.02 {
		t.Errorf("cosine DRIFTS over the run: tok1 %.6f -> worst %.6f (delta %.4f). The recurrent state "+
			"compounds; a decaying cosine is a wiring error, not quantization noise", p.first, p.worst, p.first-p.worst)
	}
	if p.worst < 0.95 {
		t.Errorf("worst cosine %.6f < 0.95 — below the resident-path floor the other families hold", p.worst)
	}
	if p.replay < 0.9999999 {
		t.Errorf("replaying the same tokens after Reset gives DIFFERENT logits (worst self-cosine "+
			"%.9f): the recurrent state carried over from the first sequence. metalResident.Reset "+
			"must zero the DeltaNet {win, state}", p.replay)
	}
}

// deltaNetParity is one run of deltaNetParityMetal: the worst and first cosines against the CPU, and the replay's worst
// self-cosine.
type deltaNetParity struct{ worst, first, replay float64 }

// failsBar reports whether p is outside TestQwen35ResidentParityMetal's bar.
func (p deltaNetParity) failsBar() bool {
	return p.first-p.worst > 0.02 || p.worst < 0.95 || p.replay < 0.9999999
}

// deltaNetParityMetal runs ckpt resident on Metal against the CPU at quant and returns the readings, asserting only that the
// build went resident.
func deltaNetParityMetal(t *testing.T, ckpt, quant string) deltaNetParity {
	t.Helper()
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		// Stat the weights, not the directory, so a partial or absent external fixture skips cleanly.
		t.Skipf("no qwen3_5 fixture at %s (committed tiny fixtures are in decoder/testdata; refforward's docs/anchors.md names their pin script): %v", ckpt, err)
	}
	if v := os.Getenv("GOINFER_DNET_QUANT_METAL"); v != "" {
		quant = v
	}

	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: quant})
	if err != nil {
		t.Fatalf("load metal: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		// Non-vacuity: this test is worthless if it silently measures CPU-vs-CPU, and a declined
		// residency is exactly how that happens.
		t.Fatalf("qwen3.5 did not go resident (BuildResident refused) — decode path %q; decline: %s", mRes.DecodePath(), mRes.ResidentDecline())
	}
	t.Logf("resident decode path: %s", mRes.DecodePath())

	// The CPU arm runs at the SAME weight quant, so what is being measured is WIRING, not the
	// int8 gap. The resident path still quantizes activations the CPU keeps in f32, which is the
	// floor this cosine sits on — it should be flat, not decaying.
	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()

	ntok := 128
	if v := os.Getenv("GOINFER_DNET_NTOK_METAL"); v != "" {
		if n, e := strconv.Atoi(v); e == nil {
			ntok = n
		}
	}
	_, _, _, _, _, _, vocab := mCPU.Dims()
	checks := map[int]bool{1: true, 2: true, 4: true, 8: true, 16: true, 64: true, 128: true, 512: true}

	cache := mCPU.NewCache(ntok + 1)
	rf.Reset()
	worst, first, agree := 1.0, 1.0, 0
	var firstRun [][]float32 // the resident's own opening logits, for the replay check below
	for i := range ntok {
		tok := (i*131 + 7) % vocab
		lc, err := mCPU.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		if len(firstRun) < 16 {
			firstRun = append(firstRun, slices.Clone(lr))
		}
		if argmaxF32(lc) == argmaxF32(lr) {
			agree++
		}
		cos, maxAbs := cosF32(lc, lr)
		if i == 0 {
			first = cos
		}
		if cos < worst {
			worst = cos
		}
		if checks[i+1] || i+1 == ntok {
			t.Logf("  tok %4d: cosine=%.6f maxAbs=%.4g argmax_match=%v", i+1, cos, maxAbs, argmaxF32(lc) == argmaxF32(lr))
		}
	}
	t.Logf("  worst cosine over %d tokens: %.6f (tok1 %.6f, drift %.4f); argmax agree %d/%d",
		ntok, worst, first, first-worst, agree, ntok)

	// SECOND GENERATION on the same model — a REPLAY, not another CPU comparison. The recurrent
	// state compounds and is NOT positional, so unlike a KV cache the next sequence cannot simply
	// overwrite it; it has to be zeroed (audit C-01's CUDA analogue). Comparing generation 2
	// against the CPU would not catch a missing reset either — the decay gate shrinks stale state
	// faster than a short comparison notices (measured on CUDA). So this replays the first run's
	// opening tokens and requires the resident to reproduce ITS OWN logits: same inputs + same
	// (reset) state => the same output, to f32 determinism.
	const replay = 16
	rf.Reset()
	worstReplay := 1.0
	for i := range replay {
		lr, err := rf.Forward(mRes.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		if cos, _ := cosF32(firstRun[i], lr); cos < worstReplay {
			worstReplay = cos
		}
	}
	t.Logf("  replay of the first %d tokens after Reset: worst self-cosine %.9f", replay, worstReplay)
	return deltaNetParity{worst: worst, first: first, replay: worstReplay}
}

const qwen4TinyDir = "../../decoder/testdata/qwen4-moe-tiny"
const qwen4TinyGoldenPath = "../../decoder/testdata/qwen4_moe_tiny_text_golden.json"

type qwen4TinyGolden struct {
	PromptIDs       []int     `json:"prompt_ids"`
	Argmax          int       `json:"argmax"`
	LastLogits      []float32 `json:"last_logits"`
	ContinuationIDs []int     `json:"continuation_ids"`
}

func loadQwen4Golden(t *testing.T) qwen4TinyGolden {
	t.Helper()
	raw, err := os.ReadFile(qwen4TinyGoldenPath)
	if err != nil {
		t.Fatal(err)
	}
	var g qwen4TinyGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

func qwen4Cosine32(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	if aa == 0 || bb == 0 {
		return 0
	}
	return ab / math.Sqrt(aa*bb)
}

func qwen4CPUSeqLogits(t *testing.T, m *decoder.Model, ids []int) [][]float32 {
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

func loadQwen4Metal(t *testing.T, path string, opts decoder.Options) (*decoder.Model, *metalResident) {
	t.Helper()
	opts.Backend = "metal"
	m, err := decoder.Load(path, opts)
	if err != nil {
		t.Fatalf("Metal Load(%s, %+v): %v", path, opts, err)
	}
	t.Cleanup(func() { _ = m.Close() })
	rf := m.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("Metal Load(%s) did not go resident (decline: %s)", path, m.ResidentDecline())
	}
	mr, ok := rf.(*metalResident)
	if !ok {
		t.Fatalf("expected *metalResident, got %T", rf)
	}
	return m, mr
}

func checkQwen4LedgerAndScratch(t *testing.T, path string, opts decoder.Options) {
	t.Helper()
	opts.Backend = "metal"
	knobs := decoder.Knobs{"GOINFER_METAL_ALIAS": "0"}
	if opts.Knobs != nil {
		for k, v := range *opts.Knobs {
			knobs[k] = v
		}
	}
	opts.Knobs = &knobs
	read, exactRed, ok := metalGateRow(t, "qwen4", path, opts, opts.KVPrecision == "i8")
	if !ok {
		t.Fatalf("metalGateRow declined %s (%+v)", path, opts)
	}
	for _, r := range exactRed {
		t.Error(r)
	}
	if errs := memgate.Check(read, metalRounding); len(errs) > 0 {
		for _, e := range errs {
			t.Errorf("memgate: %v", e)
		}
	}
}

func buildQwen4TestGIW(t *testing.T, quant string) string {
	t.Helper()
	m, err := decoder.Load(qwen4TinyDir, decoder.Options{Backend: "metal", Quant: quant, DirectLoad: true, ResidentContext: 128})
	if err != nil {
		t.Fatalf("Load(%s) for GIW: %v", quant, err)
	}
	blob, err := giwcodec.SerializeWeightsForTarget(m.Weights(), "qwen4-moe-tiny", giwcodec.TargetMetal, false, false)
	_ = m.Close()
	if err != nil {
		t.Fatalf("SerializeWeightsForTarget(%s): %v", quant, err)
	}
	out := filepath.Join(t.TempDir(), "qwen4."+quant+".giw")
	if err := os.WriteFile(out, giw.Write(blob, nil), 0o600); err != nil {
		t.Fatalf("WriteFile(%s): %v", out, err)
	}
	return out
}

// qwen4ArgmaxTieNoise sets when a different argmax counts as a tie: the CPU's gap between the two tokens is at most this
// many times the position's RMS logit difference between Metal and the CPU. Two logits closer than the implementations'
// ordinary disagreement have no determined order.
const qwen4ArgmaxTieNoise = 2.0

// qwen4RMSDiff is the root-mean-square elementwise difference of a and b.
func qwen4RMSDiff(a, b []float32) float64 {
	var ss float64
	for i := range a {
		d := float64(a[i] - b[i])
		ss += d * d
	}
	return math.Sqrt(ss / float64(len(a)))
}

// qwen4SelectionTieMax is the largest relative score gap between the last QSA group selected and the first one left
// out that counts as a near-tie.
const qwen4SelectionTieMax = 0.02

// qwen4SelectionTie is a position whose logits fell below the parity bar, with the QSA group scores Metal computed there.
type qwen4SelectionTie struct {
	pos    int
	cos    float64
	scores []float32
}

// qwen4SelectionTieAt records position p of r's last forward. The fixture has one QSA layer, so q4.scores holds its scores;
// scores exist only when the selection ran (more complete groups than the budget).
func qwen4SelectionTieAt(t *testing.T, r *resident, p int, cos float64) qwen4SelectionTie {
	t.Helper()
	q4 := r.q4
	if q4.nQSA != 1 {
		t.Fatalf("the selection-tie check reads one QSA layer's scores; the model has %d", q4.nQSA)
	}
	tie := qwen4SelectionTie{pos: p, cos: cos}
	for l := range r.layers {
		if ql := r.layers[l].q4; ql != nil && !ql.isLinear && ql.idxCompCount > q4.idxGroupBudget {
			tie.scores = slices.Clone(q4.scores.Floats()[:ql.idxCompCount])
		}
	}
	return tie
}

// qwen4CheckSelectionFlip passes a position below the bar only when both hold: Metal's QSA scores there put the last
// selected group and the first one left out within qwen4SelectionTieMax of each other, and re-running that position with
// those two groups swapped meets the bar against the CPU, which shows the CPU took the other group.
func qwen4CheckSelectionFlip(t *testing.T, mr *metalResident, e2e *decoder.Model, seq []int, wantCPU [][]float32, tie qwen4SelectionTie, bar float64) {
	t.Helper()
	q4 := mr.r.q4
	b := q4.idxGroupBudget
	if len(tie.scores) <= b {
		t.Errorf("pos %d: cosine vs CPU %.6f < %.6f, and no QSA group selection ran there", tie.pos, tie.cos, bar)
		return
	}
	sorted := slices.Clone(tie.scores)
	slices.SortFunc(sorted, func(x, y float32) int { return cmp.Compare(y, x) })
	in, out := sorted[b-1], sorted[b]
	rel := float64(in-out) / math.Abs(float64(in))
	if rel > qwen4SelectionTieMax {
		t.Errorf("pos %d: cosine vs CPU %.6f < %.6f, and the selection boundary is not a tie (scores %.4f vs %.4f, gap %.2f%%)",
			tie.pos, tie.cos, bar, in, out, 100*rel)
		return
	}
	mr.Reset()
	for p := range tie.pos {
		if _, err := mr.Forward(e2e.EmbedResidentForTest(seq[p]), p); err != nil {
			t.Fatalf("replay pos %d: %v", p, err)
		}
	}
	q4.plantDefect = qwen4PlantSwapBoundary
	lg, err := mr.Forward(e2e.EmbedResidentForTest(seq[tie.pos]), tie.pos)
	q4.plantDefect = 0
	if err != nil {
		t.Fatalf("swapped forward pos %d: %v", tie.pos, err)
	}
	swapped := qwen4Cosine32(lg, wantCPU[tie.pos])
	t.Logf("pos %d: QSA selection tie (scores %.4f vs %.4f, gap %.2f%%): cosine vs CPU %.6f as selected, %.6f with the two groups swapped",
		tie.pos, in, out, 100*rel, tie.cos, swapped)
	if swapped < bar {
		t.Errorf("pos %d: with the tied QSA groups swapped, cosine vs CPU %.6f < %.6f: the drop is not the selection flip", tie.pos, swapped, bar)
	}
	if a, c := argmaxF32(lg), argmaxF32(wantCPU[tie.pos]); a != c {
		t.Errorf("pos %d: with the tied QSA groups swapped, argmax %d vs CPU %d", tie.pos, a, c)
	}
}

func TestQwen4ResidentParityMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	g := loadQwen4Golden(t)
	// 30 tokens (matching CUDA's TestQwen4_cudaResidentParity): the 14 golden prompt tokens
	// (crossing EOS=2 at index 6 and past indexer_budget=8) plus 16 more tokens including a
	// second EOS=2 so PLE segment reset and QSA top-k block selection fire repeatedly.
	seq := append(slices.Clone(g.PromptIDs), 17, 29, 2, 41, 53, 67, 89, 101, 123, 145, 167, 189, 211, 233, 19, 31)

	giwInt8 := buildQwen4TestGIW(t, "int8int8")
	giwInt4 := buildQwen4TestGIW(t, "int4")

	cases := []struct {
		name         string
		path         string
		quant        string
		direct       bool
		kvPrec       string
		wantW8       bool
		minCos       float64
		meanCos      float64
		minArgMatch  int
		checkGoldArg bool
	}{
		{"safetensors_int8int8_f16kv", qwen4TinyDir, "int8int8", true, "f16", true, 0.999, 0.999, 30, true},
		{"safetensors_int4_f16kv", qwen4TinyDir, "int4", true, "f16", false, 0.999, 0.999, 30, true},
		{"giw_int8int8_f16kv", giwInt8, "int8int8", false, "f16", true, 0.999, 0.999, 30, true},
		{"giw_int8int8_f32kv", giwInt8, "int8int8", false, "f32", true, 0.9999, 0.9999, 30, true},
		{"giw_int8int8_i8kv", giwInt8, "int8int8", false, "i8", true, 0.999, 0.999, 30, true},
		{"giw_int4_f16kv", giwInt4, "int4", false, "f16", false, 0.999, 0.999, 30, true},
		{"giw_int4_f32kv", giwInt4, "int4", false, "f32", false, 0.999, 0.999, 30, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cpuM, err := decoder.Load(tc.path, decoder.Options{Backend: "cpu", Quant: tc.quant, DirectLoad: tc.direct})
			if err != nil {
				t.Fatalf("CPU Load: %v", err)
			}
			defer cpuM.Close()
			wantCPU := qwen4CPUSeqLogits(t, cpuM, seq)

			opts := decoder.Options{
				Quant:           tc.quant,
				DirectLoad:      tc.direct,
				KVPrecision:     tc.kvPrec,
				ResidentContext: 128,
			}
			checkQwen4LedgerAndScratch(t, tc.path, opts)

			e2e, mr := loadQwen4Metal(t, tc.path, opts)
			r := mr.r
			if r.q4 == nil {
				t.Fatal("r.q4 is nil on a Qwen4 resident build")
			}
			if r.q4.w8 != tc.wantW8 {
				t.Fatalf("r.q4.w8 = %v, want %v", r.q4.w8, tc.wantW8)
			}
			if got := mr.ResidentQuant(); tc.wantW8 && got != tc.quant {
				t.Fatalf("ResidentQuant = %q, want %q", got, tc.quant)
			}

			pass1 := make([][]float32, len(seq))
			worstCPU, sumCPU := 1.0, 0.0
			argmaxMatches := 0
			var tied []qwen4SelectionTie
			for p, id := range seq {
				emb := e2e.EmbedResidentForTest(id)
				lg, err := mr.Forward(emb, p)
				if err != nil {
					t.Fatalf("Forward pos %d: %v", p, err)
				}
				pass1[p] = slices.Clone(lg)
				cos := qwen4Cosine32(lg, wantCPU[p])
				if cos < tc.minCos {
					// Below the bar only where the QSA block selection sits on a near-tie; checked after the pass.
					tied = append(tied, qwen4SelectionTieAt(t, r, p, cos))
					continue
				}
				worstCPU = min(worstCPU, cos)
				sumCPU += cos
				if a, c := argmaxF32(lg), argmaxF32(wantCPU[p]); a == c {
					argmaxMatches++
				} else if gap, noise := float64(wantCPU[p][c]-wantCPU[p][a]), qwen4RMSDiff(lg, wantCPU[p]); gap <= qwen4ArgmaxTieNoise*noise {
					t.Logf("pos %d: argmax %d vs CPU %d, a logit tie (CPU gap %.3g <= %g x RMS logit difference %.3g)", p, a, c, gap, qwen4ArgmaxTieNoise, noise)
					argmaxMatches++
				} else {
					t.Errorf("pos %d: argmax %d vs CPU %d, CPU logit gap %.3g > %g x RMS logit difference %.3g", p, a, c, gap, qwen4ArgmaxTieNoise, noise)
				}
			}
			for _, tie := range tied {
				qwen4CheckSelectionFlip(t, mr, e2e, seq, wantCPU, tie, tc.minCos)
			}
			n := len(seq) - len(tied)
			meanCos := sumCPU / float64(n)
			lastGoldIdx := len(g.PromptIDs) - 1
			cosMetalGold := qwen4Cosine32(pass1[lastGoldIdx], g.LastLogits)
			cosCPUGold := qwen4Cosine32(wantCPU[lastGoldIdx], g.LastLogits)
			t.Logf("worst=%.7f mean=%.7f vs CPU; argmax %d/%d; golden pos %d: metal=%.6f cpu=%.6f (argmax=%d golden=%d)",
				worstCPU, meanCos, argmaxMatches, len(seq), lastGoldIdx, cosMetalGold, cosCPUGold, argmaxF32(pass1[lastGoldIdx]), g.Argmax)
			if meanCos < tc.meanCos {
				t.Errorf("mean cosine vs CPU %.6f < %.6f", meanCos, tc.meanCos)
			}
			if argmaxMatches+len(tied) < tc.minArgMatch {
				t.Errorf("argmax matches vs CPU = %d/%d (%d positions at a QSA selection tie), want >= %d", argmaxMatches, n, len(tied), tc.minArgMatch)
			}
			if tc.checkGoldArg && argmaxF32(pass1[lastGoldIdx]) != g.Argmax {
				t.Errorf("golden argmax at pos %d = %d, want %d", lastGoldIdx, argmaxF32(pass1[lastGoldIdx]), g.Argmax)
			}
			if tc.checkGoldArg && cosMetalGold < 0.99 {
				t.Errorf("golden cosine at pos %d = %.6f, want >= 0.99", lastGoldIdx, cosMetalGold)
			}
			if cosMetalGold < cosCPUGold-0.02 {
				t.Errorf("golden cosine at pos %d: metal %.6f trails cpu %.6f", lastGoldIdx, cosMetalGold, cosCPUGold)
			}

			// Reset + Forward(id, pos) must be bit-identical to pass1.
			mr.Reset()
			for p, id := range seq {
				lg := r.Forward(id, p)
				if err := r.takeExecErr(); err != nil {
					t.Fatalf("Reset+Forward(id) pos %d: %v", p, err)
				}
				for v := range lg {
					if math.Float32bits(lg[v]) != math.Float32bits(pass1[p][v]) {
						t.Fatalf("Reset+Forward(id) pos %d vocab %d: got %#x, want %#x",
							p, v, math.Float32bits(lg[v]), math.Float32bits(pass1[p][v]))
					}
				}
			}

			// ForwardN must route sequentially and match pass1 bit-identically.
			embs := make([][]float32, len(seq))
			for p, id := range seq {
				embs[p] = e2e.EmbedResidentForTest(id)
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

			// ForwardNoLogits on prefix + Forward on final token must match pass1[last] bit-identically.
			for p := range len(seq) - 1 {
				if err := mr.ForwardNoLogits(embs[p], p); err != nil {
					t.Fatalf("ForwardNoLogits pos %d: %v", p, err)
				}
			}
			lastLg, err := mr.Forward(embs[len(seq)-1], len(seq)-1)
			if err != nil {
				t.Fatalf("Forward last after ForwardNoLogits: %v", err)
			}
			for v := range lastLg {
				if math.Float32bits(lastLg[v]) != math.Float32bits(pass1[len(seq)-1][v]) {
					t.Fatalf("ForwardNoLogits+Forward last vocab %d: got %#x, want %#x",
						v, math.Float32bits(lastLg[v]), math.Float32bits(pass1[len(seq)-1][v]))
				}
			}

			// PromptHidden and PromptHiddenAll on Metal (CPU batched walker does not implement OpQwen4).
			hlMetal, err := e2e.PromptHidden(context.Background(), seq[:10])
			if err != nil {
				t.Fatalf("PromptHidden(metal): %v", err)
			}
			phaMetal, err := e2e.PromptHiddenAll(context.Background(), seq[:10])
			if err != nil {
				t.Fatalf("PromptHiddenAll(metal): %v", err)
			}
			if len(hlMetal) != e2e.Weights().Arch.HiddenDim || len(phaMetal) != 10 {
				t.Fatalf("PromptHidden/All shapes = (%d, %d), want (%d, 10)", len(hlMetal), len(phaMetal), e2e.Weights().Arch.HiddenDim)
			}
			if cos := qwen4Cosine32(hlMetal, phaMetal[9]); cos < 0.999 {
				t.Errorf("PromptHidden vs PromptHiddenAll[last] cosine %.6f < 0.999", cos)
			}
		})
	}
}

func TestQwen4PagedMoEBitIdenticalMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	g := loadQwen4Golden(t)
	seq := append(slices.Clone(g.PromptIDs), 17, 29, 2, 41, 53, 67, 89, 101, 123, 145, 167, 189, 211, 233, 19, 31)
	giwPath := buildQwen4TestGIW(t, "int4")

	unpagedM, unpaged := loadQwen4Metal(t, giwPath, decoder.Options{Quant: "int4", ResidentContext: 128})
	want := make([][]float32, len(seq))
	for p, id := range seq {
		lg, err := unpaged.Forward(unpagedM.EmbedResidentForTest(id), p)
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
		{"safetensors_direct", qwen4TinyDir, true, "0"},
	} {
		t.Run(arm.name, func(t *testing.T) {
			opts := decoder.Options{
				Quant:           "int4",
				DirectLoad:      arm.direct,
				MoECacheExperts: true,
				MoECacheSlots:   2,
				ResidentContext: 128,
				Knobs:           &decoder.Knobs{"GOINFER_MOE_PREAD": arm.pread},
			}
			checkQwen4LedgerAndScratch(t, arm.path, opts)

			pagedM, paged := loadQwen4Metal(t, arm.path, opts)
			if !paged.r.q4.paged || paged.r.q4.slots != 2 {
				t.Fatalf("paged=%v slots=%d, want true and 2", paged.r.q4.paged, paged.r.q4.slots)
			}

			for p, id := range seq {
				lg, err := paged.Forward(pagedM.EmbedResidentForTest(id), p)
				if err != nil {
					t.Fatalf("paged Forward pos %d: %v", p, err)
				}
				for v := range lg {
					if math.Float32bits(lg[v]) != math.Float32bits(want[p][v]) {
						t.Fatalf("pos %d vocab %d: paged %#x != unpaged %#x",
							p, v, math.Float32bits(lg[v]), math.Float32bits(want[p][v]))
					}
				}
			}

			var totalHits, totalStages int
			for l := range paged.r.layers {
				if pool := paged.r.layers[l].q4.pool; pool != nil {
					totalHits += pool.hits
					totalStages += pool.stages
				}
			}
			t.Logf("%s: expert pool hits=%d stages=%d", arm.name, totalHits, totalStages)
			if totalHits == 0 || totalStages == 0 {
				t.Fatalf("expected both pool hits and stages over %d tokens, got hits=%d stages=%d",
					len(seq), totalHits, totalStages)
			}
		})
	}
}

func TestQwen4PrefixReuseAndRewindMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}

	genGreedy := func(t *testing.T, m *decoder.Model, prompt []int, n int) ([]int, *decoder.Generation) {
		t.Helper()
		ch, g := m.Generate(context.Background(), prompt, n, decoder.SamplingParams{Temperature: 0})
		var out []int
		for tok := range ch {
			out = append(out, tok)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if g.ResidentDeclined != "" {
			t.Fatalf("Generate declined resident path: %q", g.ResidentDeclined)
		}
		return out, g
	}

	mShared, mr := loadQwen4Metal(t, qwen4TinyDir, decoder.Options{Quant: "int8int8", DirectLoad: true, ResidentContext: 128})

	// Turn 1: prompt crossing EOS=2 so PLE segment-relative history resets mid-prompt.
	prompt1 := []int{1, 10, 20, 30, 2, 40, 50}
	gen1, g1 := genGreedy(t, mShared, prompt1, 4)
	t.Logf("turn 1: prompt=%d reused=%d gen=%v", len(prompt1), g1.PrefillReused, gen1)

	// Turn 2: strict extension of turn 1's committed sequence so prefix reuse fires (PrefillReused > 0).
	prompt2 := append(append(slices.Clone(prompt1), gen1...), 60, 70, 80, 90)
	gen2, g2 := genGreedy(t, mShared, prompt2, 6)
	t.Logf("turn 2 (reuse): prompt=%d reused=%d gen=%v", len(prompt2), g2.PrefillReused, gen2)
	if g2.PrefillReused <= 0 {
		t.Fatalf("turn 2 did not reuse prefix: PrefillReused = %d, want > 0", g2.PrefillReused)
	}

	mFresh2, _ := loadQwen4Metal(t, qwen4TinyDir, decoder.Options{Quant: "int8int8", DirectLoad: true, ResidentContext: 128})
	fresh2, _ := genGreedy(t, mFresh2, prompt2, 6)
	if !slices.Equal(gen2, fresh2) {
		t.Fatalf("reused turn 2 tokens %v != fresh load tokens %v (PrefillReused=%d)", gen2, fresh2, g2.PrefillReused)
	}

	// Turn 3: divergent prompt triggers a full reset through Generate and must match a fresh load.
	prompt3 := []int{5, 15, 25, 35, 2, 45, 55, 65, 75, 85, 95, 105}
	gen3, g3 := genGreedy(t, mShared, prompt3, 6)
	t.Logf("turn 3 (reset): prompt=%d reused=%d gen=%v", len(prompt3), g3.PrefillReused, gen3)
	if g3.PrefillReused != 0 {
		t.Fatalf("turn 3 should not reuse prefix on divergent prompt: PrefillReused = %d", g3.PrefillReused)
	}
	mFresh3, _ := loadQwen4Metal(t, qwen4TinyDir, decoder.Options{Quant: "int8int8", DirectLoad: true, ResidentContext: 128})
	fresh3, _ := genGreedy(t, mFresh3, prompt3, 6)
	if !slices.Equal(gen3, fresh3) {
		t.Fatalf("reset turn 3 tokens %v != fresh load tokens %v", gen3, fresh3)
	}

	// Turn 4: shorter prefix of Turn 3 (rewind / re-prefill through Generate) must match a fresh load.
	prompt4 := slices.Clone(prompt3[:6])
	gen4, g4 := genGreedy(t, mShared, prompt4, 6)
	t.Logf("turn 4 (shorter prefix): prompt=%d reused=%d gen=%v", len(prompt4), g4.PrefillReused, gen4)
	// Qwen4 state cannot rewind to a mid-sequence position (no recurrent snapshots), so a prefix shorter than the
	// cached sequence must re-prefill from position 0.
	if g4.PrefillReused != 0 {
		t.Fatalf("turn 4 reused %d positions of a longer cached sequence, want 0 (re-prefill from 0)", g4.PrefillReused)
	}
	mFresh4, _ := loadQwen4Metal(t, qwen4TinyDir, decoder.Options{Quant: "int8int8", DirectLoad: true, ResidentContext: 128})
	fresh4, _ := genGreedy(t, mFresh4, prompt4, 6)
	if !slices.Equal(gen4, fresh4) {
		t.Fatalf("rewind turn 4 tokens %v != fresh load tokens %v", gen4, fresh4)
	}

	// Direct TruncateTo(3) and TruncateTo(0) invariants on per-sequence pleTokens.
	mr.Reset()
	var resetLogits []float32
	for i, tok := range prompt3 {
		lg, err := mr.Forward(mShared.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("reset forward[%d]: %v", i, err)
		}
		if i == len(prompt3)-1 {
			resetLogits = slices.Clone(lg)
		}
	}
	mr.TruncateTo(3)
	if got := len(mr.r.q4.pleTokens); got != 3 {
		t.Fatalf("pleTokens len after TruncateTo(3) = %d, want 3", got)
	}
	mr.TruncateTo(0)
	var truncLogits []float32
	for i, tok := range prompt3 {
		lg, err := mr.Forward(mShared.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("post-TruncateTo(0) forward[%d]: %v", i, err)
		}
		if i == len(prompt3)-1 {
			truncLogits = slices.Clone(lg)
		}
	}
	for j := range resetLogits {
		if math.Float32bits(truncLogits[j]) != math.Float32bits(resetLogits[j]) {
			t.Fatalf("post-TruncateTo(0) logits diverged at vocab %d: got %g, want %g", j, truncLogits[j], resetLogits[j])
		}
	}
}

func TestQwen4PLEReadErrorPropagatesMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	m, _ := loadQwen4Metal(t, qwen4TinyDir, decoder.Options{Quant: "int8int8", DirectLoad: true, ResidentContext: 128})

	a := m.BackendView().Weights().Arch
	q4 := a.Qwen4
	if q4 == nil || len(q4.PLELayerIDs) == 0 {
		t.Fatalf("expected Qwen4 arch with PLE layers")
	}
	pleLayer := a.Qwen4Head.Layers[q4.PLELayerIDs[0]-1].PLE
	origTable := pleLayer.NgramTable
	origShards := pleLayer.DiskShards
	t.Cleanup(func() {
		pleLayer.NgramTable = origTable
		pleLayer.DiskShards = origShards
	})

	injected := errors.New("injected ple disk read failure")

	// 1. Fail on the first prefill token.
	pleLayer.NgramTable = nil
	pleLayer.DiskShards = []archparts.Qwen4NgramShard{{
		RowStart: 0,
		Rows:     1 << 30,
		RowInto:  func(int, []float32) error { return injected },
	}}
	ch, g := m.Generate(context.Background(), []int{1, 10}, 4, decoder.SamplingParams{Temperature: 0})
	for range ch {
	}
	if err := g.Err(); err == nil || !strings.Contains(err.Error(), injected.Error()) {
		t.Fatalf("prefill PLE read failure: Generate.Err() = %v, want error containing %q", err, injected.Error())
	}

	// 2. Succeed on 2-token prefill, then fail on the first decode token.
	readsPerToken := (q4.NgramSize - 1) * q4.HeadsPerNgram
	failAfter := 2 * readsPerToken
	reads := 0
	pleLayer.DiskShards = []archparts.Qwen4NgramShard{{
		RowStart: 0,
		Rows:     1 << 30,
		RowInto: func(off int, dst []float32) error {
			reads++
			if reads > failAfter {
				return injected
			}
			copy(dst, origTable[off:off+len(dst)])
			return nil
		},
	}}
	ch2, g2 := m.Generate(context.Background(), []int{1, 10}, 4, decoder.SamplingParams{Temperature: 0})
	for range ch2 {
	}
	if err := g2.Err(); err == nil || !strings.Contains(err.Error(), injected.Error()) {
		t.Fatalf("decode PLE read failure: Generate.Err() = %v, want error containing %q", err, injected.Error())
	}
}

// TestQwen4PlantedDefectsMetal proves the parity bar goes red when each of the three Qwen4-specific
// pieces (4-stream HC residual injection, QSA block-sparse selection, and PLE dilated conv injection)
// is broken on a Metal resident build via its struct-field plantDefect mask.
func TestQwen4PlantedDefectsMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	g := loadQwen4Golden(t)
	// 24 tokens: crosses EOS=2 and exceeds indexer_budget=8 so QSA top-k block selection runs.
	seq := append(slices.Clone(g.PromptIDs), 15, 31, 47, 63, 79, 95, 111, 127, 143, 159)

	cpuM, err := decoder.Load(qwen4TinyDir, decoder.Options{Backend: "cpu", Quant: "int8int8", DirectLoad: true})
	if err != nil {
		t.Fatalf("CPU Load: %v", err)
	}
	defer cpuM.Close()
	wantCPU := qwen4CPUSeqLogits(t, cpuM, seq)

	e2e, mr := loadQwen4Metal(t, qwen4TinyDir, decoder.Options{Quant: "int8int8", DirectLoad: true, ResidentContext: 128})

	runWorstCos := func(defect uint32) float64 {
		mr.r.q4.plantDefect = defect
		mr.Reset()
		worst := 1.0
		for p, id := range seq {
			lg, err := mr.Forward(e2e.EmbedResidentForTest(id), p)
			if err != nil {
				t.Fatalf("Forward pos %d (defect=%#x): %v", p, defect, err)
			}
			worst = min(worst, qwen4Cosine32(lg, wantCPU[p]))
		}
		mr.r.q4.plantDefect = 0
		return worst
	}

	clean := runWorstCos(0)
	if clean < 0.995 {
		t.Fatalf("clean baseline worst cosine = %.6f, want >= 0.995", clean)
	}

	for _, tc := range []struct {
		name   string
		defect uint32
	}{
		{"HC_skip_inject", qwen4PlantSkipHC},
		{"QSA_reverse_blocks", qwen4PlantSkipQSA},
		{"PLE_skip_inject", qwen4PlantSkipPLE},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := runWorstCos(tc.defect)
			t.Logf("%s: clean=%.6f planted=%.6f", tc.name, clean, got)
			if got >= 0.995 {
				t.Fatalf("planted defect %s did not break parity bar: worst cosine %.6f >= 0.995", tc.name, got)
			}
		})
	}
}

func TestQwen4DeclinesAndPathsMetal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}

	// 1. f32 quant declines cleanly to CPU.
	mF32, err := decoder.Load(qwen4TinyDir, decoder.Options{Backend: "metal", Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatalf("Load f32: %v", err)
	}
	defer mF32.Close()
	if mF32.ResidentForwardForTest() != nil {
		t.Fatal("f32 Qwen4 load went resident on Metal; expected decline to CPU")
	}
	if !strings.Contains(mF32.ResidentDecline(), "f32") {
		t.Fatalf("f32 decline = %q, want mention of f32", mF32.ResidentDecline())
	}

	// 2. PrefillPath, VerifyPath, SampleAvailable, GreedyChainAvailable on a resident Qwen4 load.
	_, mr := loadQwen4Metal(t, qwen4TinyDir, decoder.Options{Quant: "int8int8", DirectLoad: true, ResidentContext: 128})
	if ok, why := mr.PrefillPath(); ok || !strings.Contains(why, "Qwen4") {
		t.Fatalf("PrefillPath = (%v, %q), want (false, ...Qwen4...)", ok, why)
	}
	if ok, why := mr.VerifyPath(); ok || !strings.Contains(why, "Qwen4") {
		t.Fatalf("VerifyPath = (%v, %q), want (false, ...Qwen4...)", ok, why)
	}
	if mr.SampleAvailable() {
		t.Fatal("SampleAvailable = true on Qwen4, want false")
	}
	if mr.GreedyChainAvailable() {
		t.Fatal("GreedyChainAvailable = true on Qwen4, want false")
	}

	// 3. Empty FinalNorm is refused for non-Qwen4 families.
	mNonQ4, err := decoder.Load("../../decoder/testdata/seed-oss-tiny", decoder.Options{Backend: "cpu", Quant: "int8int8"})
	if err != nil {
		t.Fatalf("Load seed-oss-tiny: %v", err)
	}
	defer mNonQ4.Close()
	mNonQ4.BackendView().Weights().FinalNorm = nil
	be := &metalBackend{}
	rf, ok, err := be.BuildResident(mNonQ4)
	if rf != nil {
		_ = rf.Close()
	}
	if ok || err == nil || !strings.Contains(err.Error(), "FinalNorm") {
		t.Fatalf("BuildResident on non-Qwen4 model with empty FinalNorm: ok=%v err=%v, want FinalNorm error", ok, err)
	}
	t.Logf("non-Qwen4 empty FinalNorm refused as expected: %v", err)
}
