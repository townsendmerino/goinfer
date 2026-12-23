package decoder

import (
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/specdecode"
)

type scopeCountingResident struct {
	fakeSubsystems
	ResidentForward
	isDecode bool
	entered  *int
}

func (f scopeCountingResident) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }

func (f scopeCountingResident) ArgmaxVerifyIsDecode() bool { return f.isDecode }

func (f scopeCountingResident) EnterExactAttention() func() {
	*f.entered++
	return func() {}
}

// TestGenNgram_verifyScope: an n-gram generation leaves the exact-attention scope alone only when it is greedy, untraced and its
// resident's argmax verify runs decode's kernels; a sampled or traced one verifies through ForwardN, which does not.
func TestGenNgram_verifyScope(t *testing.T) {
	m, _ := loadWithFakeResident(t)
	base := m.resident
	defer func() { m.resident = base }()
	trace := specTracer(func(specdecode.SpecTrace) {})
	for _, c := range []struct {
		name     string
		isDecode bool
		temp     float64
		tr       specTracer
		want     int
	}{
		{"greedy, decode's kernels", true, 0, nil, 0},
		{"sampled", true, 0.7, nil, 1},
		{"traced", true, 0, trace, 1},
		{"greedy, another verify kernel", false, 0, nil, 1},
	} {
		n := 0
		m.resident = scopeCountingResident{ResidentForward: base, isDecode: c.isDecode, entered: &n}
		out, _, err := m.genNgram(t.Context(), []int{3, 5, 7}, 2, &NgramDrafter{}, 2, SamplingParams{Temperature: c.temp}, c.tr, nil)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		for range out {
		}
		if n != c.want {
			t.Errorf("%s: entered the exact-attention scope %d times, want %d", c.name, n, c.want)
		}
	}
}
