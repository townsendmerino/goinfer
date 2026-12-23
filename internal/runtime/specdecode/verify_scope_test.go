package specdecode

import "testing"

type countingScoper struct {
	isDecode      bool
	entered, left int
}

func (s *countingScoper) ArgmaxVerifyIsDecode() bool { return s.isDecode }

func (s *countingScoper) EnterExactAttention() func() {
	s.entered++
	return func() { s.left++ }
}

// TestEnterVerify_holdsTheScope: an n-gram generation leaves the exact-attention scope alone only when it is greedy, untraced and its
// resident's argmax verify runs decode's kernels. Every other one enters it once and releases it once.
func TestEnterVerify_holdsTheScope(t *testing.T) {
	for _, isDecode := range []bool{true, false} {
		for _, sampled := range []bool{true, false} {
			for _, traced := range []bool{true, false} {
				s := &countingScoper{isDecode: isDecode}
				want := 1
				if isDecode && !sampled && !traced {
					want = 0
				}
				leave := EnterVerify(s, sampled, traced)
				if s.entered != want || s.left != 0 {
					t.Errorf("argmax verify is decode %v, sampled %v, traced %v: entered %d times and left %d before the release, want %d and 0", isDecode, sampled, traced, s.entered, s.left, want)
				}
				if leave(); s.left != want {
					t.Errorf("argmax verify is decode %v, sampled %v, traced %v: left %d times, want %d", isDecode, sampled, traced, s.left, want)
				}
			}
		}
	}
}
