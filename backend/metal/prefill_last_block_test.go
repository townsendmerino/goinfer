//go:build darwin && goinfer_testhooks

package metal

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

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
