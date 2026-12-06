package cpuengine

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// logitsOf returns router logits whose softmax is p scaled by a constant, so every comparison of scores, and of sums of two
// scores, is the comparison of the p values written in a test.
func logitsOf(p ...float64) []float32 {
	out := make([]float32, len(p))
	for i, v := range p {
		out[i] = float32(math.Log(v))
	}
	return out
}

// The three selection rules, on a case written so each picks differently. Eight experts in four groups of two, one group kept,
// two experts chosen:
//
//	group 0: 0.90 0.01   best 0.90, top-2 sum 0.91
//	group 1: 0.60 0.50   best 0.60, top-2 sum 1.10
//	group 2: 0.10 0.10
//	group 3: 0.20 0.01
//
// DeepSeek-V2 group_limited_greedy keeps the group with the best expert (0), so experts {0, 1}; DeepSeek-V3 noaux_tc keeps the
// group with the best two (1), so {2, 3}; plain greedy top-k ignores groups, so {0, 2}.
func TestRouteExperts_groupRules(t *testing.T) {
	logits := logitsOf(0.90, 0.01, 0.60, 0.50, 0.10, 0.10, 0.20, 0.01)
	for _, c := range []struct {
		name string
		moe  darch.MoEConfig
		want []int
	}{
		{"V2 group_limited_greedy", darch.MoEConfig{NGroup: 4, TopkGroup: 1, GroupMaxScore: true}, []int{0, 1}},
		{"V3 noaux_tc", darch.MoEConfig{NGroup: 4, TopkGroup: 1}, []int{2, 3}},
		{"plain greedy", darch.MoEConfig{}, []int{0, 2}},
	} {
		idx, _ := RouteExperts(logits, nil, 2, &c.moe)
		if got := slices.Sorted(slices.Values(idx)); !slices.Equal(got, c.want) {
			t.Errorf("%s: experts %v, want %v", c.name, got, c.want)
		}
	}
}

// Ties: two groups with the same best expert keep the lower group index, and so do two experts with the same score inside
// the kept groups. torch.topk leaves the order of equal values unspecified, so this is goinfer's rule, not a copy of
// transformers'; it is deterministic.
func TestRouteExperts_groupMaxTies(t *testing.T) {
	// group 0: 0.5 0.1, group 1: 0.5 0.4 (equal best), group 2: 0.3 0.3. One group kept: group 0, though group 1's top-2 sum is
	// larger (V3 would keep group 1).
	logits := logitsOf(0.5, 0.1, 0.5, 0.4, 0.3, 0.3)
	idx, _ := RouteExperts(logits, nil, 2, &darch.MoEConfig{NGroup: 3, TopkGroup: 1, GroupMaxScore: true})
	if !slices.Equal(idx, []int{0, 1}) {
		t.Errorf("tied group maxima: experts %v, want [0 1] (the lower group)", idx)
	}
	// Two groups kept (0 and 1); experts 0 and 2 tie at 0.5, and expert 0 comes first.
	idx, _ = RouteExperts(logits, nil, 3, &darch.MoEConfig{NGroup: 3, TopkGroup: 2, GroupMaxScore: true})
	if !slices.Equal(idx, []int{0, 2, 3}) {
		t.Errorf("tied experts: %v, want [0 2 3]", idx)
	}
}

// A group count of 1 (DeepSeek-V2-Lite) or 0 is plain greedy top-k bit for bit, whatever GroupMaxScore says, and a V3 config
// (GroupMaxScore false) routes as it did before the flag existed: both are compared against routes computed here from first
// principles, over random router logits.
func TestRouteExperts_oneGroupIsPlainGreedy(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for trial := range 200 {
		logits := make([]float32, 64)
		for i := range logits {
			logits[i] = float32(r.NormFloat64() * 3)
		}
		plainIdx, plainW := RouteExperts(logits, nil, 6, &darch.MoEConfig{RoutedScale: 16})
		// First principles: softmax, then the six largest, the lower index first on a tie.
		sm := SoftmaxF32(logits)
		order := make([]int, len(sm))
		for i := range order {
			order[i] = i
		}
		slices.SortStableFunc(order, func(a, b int) int {
			switch {
			case sm[a] > sm[b]:
				return -1
			case sm[a] < sm[b]:
				return 1
			}
			return 0
		})
		if !slices.Equal(plainIdx, order[:6]) {
			t.Fatalf("trial %d: plain greedy %v, want %v", trial, plainIdx, order[:6])
		}
		for _, n := range []int{0, 1} {
			for _, gm := range []bool{false, true} {
				idx, w := RouteExperts(logits, nil, 6, &darch.MoEConfig{RoutedScale: 16, NGroup: n, TopkGroup: 1, GroupMaxScore: gm})
				if !slices.Equal(idx, plainIdx) || !slices.Equal(w, plainW) {
					t.Fatalf("trial %d: NGroup %d GroupMaxScore %v routed %v %v, plain greedy %v %v", trial, n, gm, idx, w, plainIdx, plainW)
				}
			}
		}
	}
}

// groupLimit with maxScore false is V3's rule: a group's score is the sum of its two best selection scores. With 8 groups and 4
// kept (DeepSeek-V3's shape, scaled down to 2 experts a group), the kept groups are exactly the four best sums.
func TestGroupLimit_v3SumOfTopTwo(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for trial := range 200 {
		sel := make([]float32, 16)
		for i := range sel {
			sel[i] = r.Float32()
		}
		for _, maxScore := range []bool{false, true} {
			out := groupLimit(sel, 8, 4, maxScore)
			score := make([]float32, 8)
			for g := range 8 {
				a, b := sel[2*g], sel[2*g+1]
				if maxScore {
					score[g] = max(a, b)
				} else {
					score[g] = a + b
				}
			}
			kept := 0
			for g := range 8 {
				in := !math.IsInf(float64(out[2*g]), -1)
				better := 0
				for h := range 8 {
					if score[h] > score[g] || (score[h] == score[g] && h < g) {
						better++
					}
				}
				if in != (better < 4) {
					t.Fatalf("trial %d maxScore %v: group %d (score %v, %d better) kept=%v", trial, maxScore, g, score[g], better, in)
				}
				if in {
					kept++
					if out[2*g] != sel[2*g] || out[2*g+1] != sel[2*g+1] {
						t.Fatalf("trial %d: kept group %d changed its scores", trial, g)
					}
				}
			}
			if kept != 4 {
				t.Fatalf("trial %d maxScore %v: kept %d groups, want 4", trial, maxScore, kept)
			}
		}
	}
}
