//go:build darwin && goinfer_testhooks

package metal

import (
	"os"
	"slices"
	"strconv"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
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
