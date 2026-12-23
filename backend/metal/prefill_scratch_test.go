//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestPrefillScratch_zeroFilled: the pass's f16 scratch (prefillScratchU16) relies on Metal handing back a new buffer
// full of zeros. Each round dirties and releases a buffer of the same size first, so a recycled allocation that kept
// its old bytes would show here.
func TestPrefillScratch_zeroFilled(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	for _, n := range []int{8, 4096, 1 << 20, 6 << 20} {
		for round := range 8 {
			dirty := make([]uint16, n)
			for i := range dirty {
				dirty[i] = 0x3c00 // 1.0h
			}
			d.ReleaseBuf(NewBufferU16s(d, dirty))
			b := gpu.NewBufferLenOf[uint16](d, n)
			for i, h := range b.U16s()[:n] {
				if h != 0 {
					d.ReleaseBuf(b)
					t.Fatalf("n=%d round %d: element %d of a new buffer is %#x, not zero", n, round, i, h)
				}
			}
			d.ReleaseBuf(b)
		}
	}
}

// TestPrefillScratch_identical (default-run, tiny dense fixture): the pass's last-row logits are bit-equal with its
// scratch allocated zero-filled by Metal and with it copied from a zeroed Go slice, as it was.
func TestPrefillScratch_identical(t *testing.T) {
	m, err := decoder.Load(mc3ChainFixture, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 512})
	if err != nil {
		t.Skipf("load %s: %v", mc3ChainFixture, err)
	}
	defer m.Close()
	a := m.ResidentForwardForTest().(*metalResident)
	defer func() { prefillScratchCopy = false }()
	for _, n := range []int{20, 100, 300} {
		embs := getEmbs(a.r, mc3ChainPrompt(3, n))
		var out [2][]float32
		for i, copyArm := range []bool{true, false} {
			prefillScratchCopy = copyArm
			lg, err := a.PrefillLast(context.Background(), embs, 0)
			if err != nil {
				t.Fatalf("n=%d: %v", n, err)
			}
			out[i] = slices.Clone(lg)
		}
		for j := range out[0] {
			if math.Float32bits(out[0][j]) != math.Float32bits(out[1][j]) {
				t.Fatalf("n=%d logit %d: zero-filled %v, copied %v", n, j, out[1][j], out[0][j])
			}
		}
	}
}

// TestPrefillScratch_AB: a fresh prompt's pass, wall time, with the scratch copied from Go (as it was) and zero-filled
// by Metal, arms alternated rep by rep, logits compared every rep. GOINFER_AUDIT_MODEL picks the checkpoint (default the
// 1.5B), GOINFER_PSCRATCH_MS the prompt lengths (default 512, 2048). GOINFER_PSCRATCH_R20=1 copies only R-20's sites
// in the copied arm (xF and the MoE routing buffers), so the ratio is R-20's alone. By day, in-process.
//
//	GOINFER_PSCRATCH=1 go test -tags goinfer_testhooks -count=1 -run '^TestPrefillScratch_AB$' -v ./metal/
func TestPrefillScratch_AB(t *testing.T) {
	if os.Getenv("GOINFER_PSCRATCH") != "1" {
		t.Skip("set GOINFER_PSCRATCH=1 (loads a real checkpoint)")
	}
	Ms := []int{512, 2048}
	if v := os.Getenv("GOINFER_PSCRATCH_MS"); v != "" {
		Ms = nil
		for f := range strings.SplitSeq(v, ",") {
			if n, err := strconv.Atoi(strings.TrimSpace(f)); err == nil && n > 0 {
				Ms = append(Ms, n)
			}
		}
	}
	name, a := auditLoad(t, "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", 1, slices.Max(Ms)+64, nil)
	defer func() { prefillScratchCopy, prefillR20Copy = false, false }()
	r20 := os.Getenv("GOINFER_PSCRATCH_R20") == "1"
	t0 := time.Now()
	reps := auditReps(7)
	for _, M := range Ms {
		embs := auditEmbs(a.r, M, M)
		ms := map[bool][]float64{}
		var ref []float32
		for rep := range reps + 1 {
			order := []bool{true, false}
			if rep%2 == 1 {
				order = []bool{false, true}
			}
			for _, copyArm := range order {
				if r20 {
					prefillR20Copy = copyArm
				} else {
					prefillScratchCopy = copyArm
				}
				st := time.Now()
				lg, err := a.PrefillLast(context.Background(), embs, 0)
				if err != nil {
					t.Fatalf("M=%d: %v", M, err)
				}
				dt := time.Since(st).Seconds() * 1e3
				if ref == nil {
					ref = slices.Clone(lg)
				}
				for j := range ref {
					if math.Float32bits(ref[j]) != math.Float32bits(lg[j]) {
						t.Fatalf("M=%d rep %d: logit %d differs between the arms", M, rep, j)
					}
				}
				if rep > 0 { // rep 0 warms both arms
					ms[copyArm] = append(ms[copyArm], dt)
				}
			}
		}
		ratio := make([]float64, reps)
		for i := range ratio {
			ratio[i] = ms[true][i] / ms[false][i]
		}
		auditHB("p-scratch", t0, "%s M=%d: copied %.2f ms, zero-filled %.2f ms (medians of %d); RESULT copied/zero-filled median %.3f (per rep %s)",
			name, M, auditMedian(ms[true]), auditMedian(ms[false]), reps, auditMedian(ratio), auditFmt3(ratio))
	}
}

// TestPrefillScratch_moeRoutingWrittenFirst (default-run, R-20): on the three committed MoE fixtures (Mixtral, and the
// gated-shared DeltaNet hybrids Qwen3.5 and Qwen3-Next), the batched pass's last-row logits are bit-equal with its
// scratch copied from zeroed Go slices, zero-filled by Metal, and with the expert-major branch's five routing buffers
// poisoned to 0xFF bytes. The poisoned arm is the claim R-20 rests on: the router GEMM, the route kernels and the host
// write every element of moeLogits, moeIdx, moeWgt, rowIdxBuf and rowWgtBuf before anything reads it.
func TestPrefillScratch_moeRoutingWrittenFirst(t *testing.T) {
	defer func() { prefillScratchCopy, prefillScratchPoison = false, false }()
	for _, ckpt := range []string{"../../testdata/mixtral-tiny", "../../testdata/qwen35-tiny", "../../testdata/qwen3next-tiny"} {
		t.Run(ckpt[len("../../testdata/"):], func(t *testing.T) {
			if _, err := os.Stat(ckpt + "/config.json"); err != nil {
				t.Skipf("no fixture (%s/config.json)", ckpt)
			}
			m, err := decoder.Load(ckpt, decoder.Options{Quant: "int4"})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			r, err := buildResident(m, metalCtxPlan{})
			if err != nil {
				t.Fatalf("resident: %v", err)
			}
			if r.moe == nil || !r.prefillOK {
				t.Fatalf("not a batched-prefill MoE resident (moe %v, prefillOK %v)", r.moe != nil, r.prefillOK)
			}
			embs := getEmbs(r, []int{1, 7, 42, 100, 5, 200, 13, 88, 21, 64, 9, 150, 3, 77, 30, 11, 6, 25, 99, 4})
			arms := []struct {
				name         string
				copy, poison bool
			}{{"copied", true, false}, {"zero-filled", false, false}, {"poisoned", false, true}}
			var ref []float32
			for _, a := range arms {
				prefillScratchCopy, prefillScratchPoison = a.copy, a.poison
				r.resetDeltaNet() // a fresh sequence: a DeltaNet layer's state carries over from the previous arm otherwise
				lg := r.PrefillLast(embs, 0)
				if err := r.takeExecErr(); err != nil {
					t.Fatalf("%s: %v", a.name, err)
				}
				if ref == nil {
					ref = slices.Clone(lg)
					continue
				}
				for j := range ref {
					if math.Float32bits(ref[j]) != math.Float32bits(lg[j]) {
						t.Fatalf("%s arm: logit %d is %v, copied arm %v", a.name, j, lg[j], ref[j])
					}
				}
			}
			t.Logf("%d rows: logits bit-equal copied / zero-filled / routing buffers poisoned", len(embs))
		})
	}
}

// TestResetDeltaNet_clearsState (default-run, R-20): resetDeltaNet clears every DeltaNet layer's conv window and
// recurrent state in place. A forward dirties them first, so a reset that missed a layer, or the end of a buffer,
// shows here.
func TestResetDeltaNet_clearsState(t *testing.T) {
	const ckpt = "../../testdata/qwen35-tiny"
	if _, err := os.Stat(ckpt + "/config.json"); err != nil {
		t.Skipf("no fixture (%s/config.json)", ckpt)
	}
	m, err := decoder.Load(ckpt, decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	r, err := buildResident(m, metalCtxPlan{})
	if err != nil {
		t.Fatalf("resident: %v", err)
	}
	if r.dnet == nil {
		t.Fatal("no DeltaNet layers in the fixture")
	}
	nWin, nSt := (r.dnet.convK-1)*r.dnet.convDim, r.dnet.stateElems
	for i, id := range []int{1, 7, 42, 100, 5} {
		r.Forward(id, i)
	}
	layers, dirty := 0, 0
	for i := range r.layers {
		if L := r.layers[i].delta; L != nil {
			layers++
			for _, v := range L.state.Floats()[:nSt] {
				if v != 0 {
					dirty++
					break
				}
			}
		}
	}
	if layers == 0 || dirty != layers {
		t.Fatalf("%d of %d DeltaNet layers have nonzero state after 5 tokens: the test would not see a missed clear", dirty, layers)
	}
	r.resetDeltaNet()
	for i := range r.layers {
		L := r.layers[i].delta
		if L == nil {
			continue
		}
		for what, v := range map[string][]float32{"win": L.win.Floats()[:nWin], "state": L.state.Floats()[:nSt]} {
			for j, x := range v {
				if x != 0 {
					t.Fatalf("layer %d %s[%d] = %v after resetDeltaNet", i, what, j, x)
				}
			}
		}
	}
	t.Logf("%d DeltaNet layers dirtied by a forward, then cleared (win %d, state %d floats each)", layers, nWin, nSt)
}

// lastBlockFixtures are residents whose last layer runs a steel attention kernel: dense layers at head dims 128 and 64, and a
// gated-attention hybrid (qwen35vl-tiny, head dim 64). The Gemma one (sandwich norms, head dim 256) is a generated fixture.
func lastBlockFixtures(t *testing.T, run func(t *testing.T, r *resident)) {
	for _, c := range []struct{ heads, kvHeads, hd int }{{12, 2, 128}, {8, 2, 64}} {
		t.Run(fmt.Sprintf("dense-hd%d", c.hd), func(t *testing.T) { run(t, shallowFixture(t, c.heads, c.kvHeads, c.hd, 2)) })
	}
	for _, name := range []string{"qwen35vl-tiny", "gemma4-dense-scaled"} {
		t.Run(name, func(t *testing.T) {
			dir := filepath.Join("..", "..", "testdata", name)
			if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
				t.Skipf("generated fixture (scripts/worktree_fixtures.sh): %v", err)
			}
			if _, err := CreateSystemDefaultDevice(); err != nil {
				t.Skipf("no metal device: %v", err)
			}
			m, err := decoder.Load(dir, decoder.Options{Quant: "int4", ResidentContext: 256, ResidentKVSlots: 2})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			r, err := buildResident(m, metalCtxPlan{})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			run(t, r)
		})
	}
}

func lastBlockRowsOf(r *resident, n, salt int) [][]float32 {
	embs := make([][]float32, n)
	for i := range embs {
		embs[i] = mc3Emb(r, (i*37+salt*11+3)%r.V)
	}
	return embs
}

// TestPrefillLastBlock_sameAsEveryRow: a prefill whose last layer computes only its last block of rows gives the logits, and leaves
// the cache, of one that computes every row. The cache is read through the tokens decoded after it.
func TestPrefillLastBlock_sameAsEveryRow(t *testing.T) {
	lastBlockFixtures(t, func(t *testing.T, r *resident) {
		r.ensurePrefill()
		for _, start := range []int{0, 5} {
			for _, M := range []int{1, 32, 33, 40, 64, 65, 100} {
				prefix, embs, next := lastBlockRowsOf(r, max(start, 1), 1), lastBlockRowsOf(r, M, 2), lastBlockRowsOf(r, 3, 3)
				arm := func(whole bool) (out [][]float32) {
					r.pf.wholeLastLayer = whole
					r.stopExec()
					r.resetRecurrent()
					if start > 0 {
						r.prefillLast(prefix, 0, nil, nil)
					}
					out = append(out, r.prefillLast(embs, start, nil, nil))
					for i, e := range next {
						out = append(out, slices.Clone(r.ForwardEmb(e, start+M+i)))
					}
					return out
				}
				want, got := arm(true), arm(false)
				for i := range want {
					if len(want[i]) == 0 || len(got[i]) != len(want[i]) {
						t.Fatalf("start %d, %d rows: no logits", start, M)
					}
					if n := diffBits(got[i], want[i]); n != 0 {
						t.Errorf("start %d, %d rows, output %d: %d of %d logits differ from the pass that computes every row", start, M, i, n, r.V)
					}
				}
			}
		}
	})
}

// TestPrefillLastBlock_view: which rows the last layer keeps, and that no other layer drops any.
func TestPrefillLastBlock_view(t *testing.T) {
	lastBlockFixtures(t, func(t *testing.T, r *resident) {
		r.ensurePrefill()
		last := r.nL - 1
		first := slices.IndexFunc(r.layers, func(L residLayer) bool { return slices.Contains(L.steps, stepAttention) })
		type viewCase struct {
			layer, M, wantM, wantFrom int
			whole                     bool
		}
		cases := []viewCase{{last, 32, 32, 0, false}, {last, 33, 1, 32, false}, {last, 64, 32, 32, false}, {last, 100, 4, 96, false}, {last, 100, 100, 0, true}}
		if first != last { // the hybrid's one attention layer is its last
			cases = append(cases, viewCase{first, 100, 100, 0, false})
		}
		for _, c := range cases {
			r.pf.wholeLastLayer = c.whole
			const start = 7
			ps := r.newPrefillPass(sliceRows(lastBlockRowsOf(r, c.M, 0)), start, nil, nil, nil)
			L := &r.layers[c.layer]
			if v := ps.lastBlock(c.layer, L, ps.layerUFor(L)); v.M != c.wantM || v.startPos != start+c.wantFrom {
				t.Errorf("layer %d of %d, %d rows (whole %v): the rest of the layer runs %d rows from position %d, want %d from %d",
					c.layer, r.nL, c.M, c.whole, v.M, v.startPos, c.wantM, start+c.wantFrom)
			}
			ps.release()
		}
		r.pf.wholeLastLayer = false
	})
}
