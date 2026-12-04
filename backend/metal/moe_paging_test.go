//go:build darwin && goinfer_testhooks

package metal

import (
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestMoEPaging_matchesNonPaged proves the property a cache has to have — generalizing the same
// check gemma4_moe.go's paging carries ("the continuation is BYTE-IDENTICAL across all three slot
// counts"). Builds the resident THREE times against qwen3_5_moe-tiny (nE=4, topK=2: the paged
// configs are slots=2, forcing eviction every token since it equals topK, and slots=3, one spare)
// under GOINFER_METAL_MOE_SLOTS unset/2/3, drives the SAME token sequence through each, and
// requires EXACT logit equality — not a cosine floor. Reuse must not be observable in the output.
func TestMoEPaging_matchesNonPaged(t *testing.T) {
	const ckpt = "../../decoder/testdata/qwen3_5_moe-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Fatalf("no qwen3_5_moe fixture at %s: restore the committed fixture (refforward's docs/anchors.md names its pin script): %v", ckpt, err)
	}

	run := func(t *testing.T, slotsEnv string) [][]float32 {
		if slotsEnv == "" {
			os.Unsetenv("GOINFER_METAL_MOE_SLOTS")
		} else {
			t.Setenv("GOINFER_METAL_MOE_SLOTS", slotsEnv)
		}
		mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: "int4"})
		if err != nil {
			t.Fatalf("load metal (slots=%q): %v", slotsEnv, err)
		}
		defer mRes.Close()
		rf := mRes.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("not resident (slots=%q): %s", slotsEnv, mRes.ResidentDecline())
		}
		_, _, _, _, _, _, vocab := mRes.Dims()
		rf.Reset()
		const ntok = 32
		out := make([][]float32, ntok)
		for i := range ntok {
			lr, err := rf.Forward(mRes.EmbedResidentForTest((i*131+7)%vocab), i)
			if err != nil {
				t.Fatalf("forward[%d] (slots=%q): %v", i, slotsEnv, err)
			}
			out[i] = slices.Clone(lr)
		}
		return out
	}
	// t.Setenv forbids parallel subtests sharing the var, but these run sequentially anyway (each
	// needs the FULL resident build to see the env var it was set before).
	base := run(t, "") // non-paged: all 4 experts stacked resident, today's existing behavior
	for _, slots := range []string{"2", "3"} {
		t.Run("slots="+slots, func(t *testing.T) {
			got := run(t, slots)
			for i := range base {
				if len(got[i]) != len(base[i]) {
					t.Fatalf("tok %d: length %d != %d", i, len(got[i]), len(base[i]))
				}
				for j := range base[i] {
					if got[i][j] != base[i][j] {
						t.Fatalf("tok %d elem %d: paged(slots=%s)=%v != non-paged=%v — "+
							"reuse is observable in the output, which a cache must never allow",
							i, j, slots, got[i][j], base[i][j])
					}
				}
			}
			t.Logf("slots=%s: %d tokens, exact logit match against the non-paged (all-experts-resident) run", slots, len(base))
		})
	}
}

// TestMoEPaging_fillsPagedProfile: the generic paged decode (forwardLogitsMoEPaged) accumulates pagedProfile as its Gemma 4 twin
// does, with phase 2 asynchronous (the shipped decode, its GPU time read when the token's buffers are waited on) and waited on.
// On qwen3_5_moe-tiny at 2 slots, which is top-k, every token stages.
func TestMoEPaging_fillsPagedProfile(t *testing.T) {
	const ckpt = "../../decoder/testdata/qwen3_5_moe-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("no qwen3_5_moe fixture at %s: %v", ckpt, err)
	}
	defer func(v bool) { pagedAsyncPhase2On = v }(pagedAsyncPhase2On)
	for _, async := range []bool{true, false} {
		pagedAsyncPhase2On = async
		t.Setenv("GOINFER_METAL_MOE_SLOTS", "2")
		m, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: "int4"})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		a, ok := m.ResidentForwardForTest().(*metalResident)
		if !ok || a.r.moe == nil || !a.r.moe.paged {
			m.Close()
			t.Fatalf("no paged generic-MoE Metal resident: %s", m.ResidentDecline())
		}
		_, _, _, _, _, _, vocab := m.Dims()
		a.Reset()
		p0 := a.r.PagedProfile()
		for i := range 4 {
			if _, err := a.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i); err != nil {
				t.Fatalf("forward %d: %v", i, err)
			}
		}
		p1 := a.r.PagedProfile()
		m.Close()
		for _, c := range []struct {
			name   string
			before int64
			after  int64
		}{
			{"p1WallNanos", p0.p1WallNanos, p1.p1WallNanos}, {"p1GpuNanos", p0.p1GpuNanos, p1.p1GpuNanos},
			{"stageWallNanos", p0.stageWallNanos, p1.stageWallNanos}, {"p2WallNanos", p0.p2WallNanos, p1.p2WallNanos},
			{"p2GpuNanos", p0.p2GpuNanos, p1.p2GpuNanos},
		} {
			if c.after <= c.before {
				t.Errorf("phase 2 async=%v: pagedProfile.%s did not advance over 4 paged decode tokens (%d -> %d)", async, c.name, c.before, c.after)
			}
		}
	}
}

// TestMoEPaging_hitsBeforeStaging: forwardLogitsMoEPaged commits a layer's routed experts ahead of its first miss, and a gated
// shared expert's own compute, before it reads the misses. The logits must be the same bits as with every miss read first
// (moeResident.stageBeforeHits), and that early buffer must have been committed, with routed experts in it.
func TestMoEPaging_hitsBeforeStaging(t *testing.T) {
	const ckpt = "../../decoder/testdata/qwen3_5_moe-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("no qwen3_5_moe fixture at %s: %v", ckpt, err)
	}
	t.Setenv("GOINFER_METAL_MOE_SLOTS", "3") // 4 experts, top-2: hits and misses in one layer's batch
	run := func(stageFirst bool) ([][]float32, pagedProfile) {
		m, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: "int4"})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		defer m.Close()
		a, ok := m.ResidentForwardForTest().(*metalResident)
		if !ok || a.r.moe == nil || !a.r.moe.paged {
			t.Fatalf("no paged generic-MoE Metal resident: %s", m.ResidentDecline())
		}
		if a.r.moe.sharedInter == 0 || a.r.moe.sharedUngated {
			t.Fatal("the fixture's shared expert is not gated: the early shared compute goes untested")
		}
		a.r.moe.stageBeforeHits = stageFirst
		_, _, _, _, _, _, vocab := m.Dims()
		a.Reset()
		p0 := a.r.PagedProfile()
		var out [][]float32
		for i := range 48 {
			lr, err := a.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
			if err != nil {
				t.Fatalf("forward %d: %v", i, err)
			}
			out = append(out, slices.Clone(lr))
		}
		p1 := a.r.PagedProfile()
		return out, pagedProfile{p2EarlyBufs: p1.p2EarlyBufs - p0.p2EarlyBufs, p2EarlyExps: p1.p2EarlyExps - p0.p2EarlyExps}
	}
	want, pOff := run(true)
	got, pOn := run(false)
	if pOff.p2EarlyBufs != 0 {
		t.Fatalf("stageBeforeHits set, yet %d early phase 2 buffers were committed", pOff.p2EarlyBufs)
	}
	if pOn.p2EarlyBufs == 0 || pOn.p2EarlyExps == 0 {
		t.Fatalf("early buffers %d with %d routed experts over 48 tokens: the early path did not run with routed experts in it", pOn.p2EarlyBufs, pOn.p2EarlyExps)
	}
	for i := range want {
		for j := range want[i] {
			if got[i][j] != want[i][j] {
				t.Fatalf("token %d logit %d: %v with the early experts, %v with every miss read first", i, j, got[i][j], want[i][j])
			}
		}
	}
	t.Logf("48 tokens, the same logits; %d early buffers, %d routed experts in them", pOn.p2EarlyBufs, pOn.p2EarlyExps)
}
