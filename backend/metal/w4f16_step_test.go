//go:build darwin

package metal

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestW4F16Step_rowsShareWeightReads holds the batched step on the W4F16 lane at every batch size it takes: each row's logits are
// single-token decode's bits, and the projections run on the kernels that read the weights once for several rows, never once per row.
func TestW4F16Step_rowsShareWeightReads(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	t.Setenv("GOINFER_METAL_DECODE_LANE", "")
	const depth = 3 // rows start at unequal positions depth..depth+B-1 on their own slots
	for _, name := range []string{"llama-tiny", "gemma1-tiny", "smollm3-tiny", "ministral3-tiny", "phi3-tiny", "granite-dense-tiny"} {
		t.Run(name, func(t *testing.T) {
			m, err := decoder.Load(filepath.Join("..", "..", "testdata", name), decoder.Options{Quant: "int4", ResidentContext: 32, ResidentKVSlots: 2 * batchMaxSeqs})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			r, err := buildResident(m, metalCtxPlan{})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			if r.batch == nil {
				t.Fatalf("no batched step: %s", r.batchIneligible())
			}
			for l := range r.layers {
				if !r.canUseF16Lane(l) {
					t.Fatalf("layer %d is not on the W4F16 lane", l)
				}
			}
			// slot s and its twin s+batchMaxSeqs hold the same history; the twin decodes alone.
			for s := range 2 * batchMaxSeqs {
				if err := r.useKVSlot(s); err != nil {
					t.Fatal(err)
				}
				for pos := range depth + s%batchMaxSeqs {
					r.ForwardEmb(mc3Emb(r, (pos*7+s%batchMaxSeqs*13+1)%r.V), pos)
				}
			}
			for B := 2; B <= batchMaxSeqs; B++ {
				seqs := make([]batchSeq, B)
				ref := make([][]float32, B)
				for i := range seqs {
					seqs[i] = batchSeq{slot: i, pos: depth + i, emb: mc3Emb(r, (B*11+i*5+2)%r.V)}
					if err := r.useKVSlot(i + batchMaxSeqs); err != nil {
						t.Fatal(err)
					}
					ref[i] = slices.Clone(r.ForwardEmb(seqs[i].emb, seqs[i].pos))
				}
				counts := map[Pipeline]int{}
				r.stopExec()
				r.d.SetDispatchHook(func(p Pipeline) { counts[p]++ })
				got, _, err := r.forwardMulti(seqs)
				r.d.SetDispatchHook(nil)
				if err != nil {
					t.Fatal(err)
				}
				diff := 0
				for i := range got {
					for j := range got[i] {
						if math.Float32bits(got[i][j]) != math.Float32bits(ref[i][j]) {
							diff++
						}
					}
				}
				if diff != 0 {
					t.Errorf("B=%d: %d of %d logits differ from single-token decode", B, diff, B*r.V)
				}
				if n := counts[r.pQmvF16BiasExact] + counts[r.pQmvF16Resid] + counts[r.pQmvF16Swiglu]; n != 0 {
					t.Errorf("B=%d: %d projections read the weights for one row alone, want 0", B, n)
				}
				rows := 0
				for n := 2; n <= w4f16RowsMax; n++ {
					if a, o, g := counts[r.pQmvF16BiasRows[n]], counts[r.pQmvF16ResidRows[n]], counts[r.pQmvF16SwigluRows[n]]; a != g || o != 2*a {
						t.Errorf("B=%d: %d-row dispatches: qkv %d, o and down %d, gate|up %d; want o and down at twice the others", B, n, a, o, g)
					}
					rows += n * counts[r.pQmvF16BiasRows[n]]
				}
				if rows != B*r.nL {
					t.Errorf("B=%d: the shared reads served %d rows over %d layers, want %d", B, rows, r.nL, B*r.nL)
				}
			}
		})
	}
}

// TestW4F16RowRun pins how a step's rows split over the shared reads: runs of w4f16RowsMax at most, and no run of one row.
func TestW4F16RowRun(t *testing.T) {
	want := map[int][]int{2: {2}, 3: {3}, 4: {4}, 5: {3, 2}, 6: {4, 2}, 7: {4, 3}, 8: {4, 4}}
	for B := 2; B <= batchMaxSeqs; B++ {
		var got []int
		for left := B; left > 0; left -= got[len(got)-1] {
			got = append(got, w4f16RowRun(left))
		}
		if !slices.Equal(got, want[B]) {
			t.Errorf("%d rows run as %v, want %v", B, got, want[B])
		}
	}
}
