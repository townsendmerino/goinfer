//go:build darwin

package metal

import "testing"

func TestOverBudget(t *testing.T) {
	for _, c := range []struct {
		need, budget int64
		ok, refused  bool
	}{{5, 10, true, false}, {10, 10, true, false}, {11, 10, true, true}, {11, 0, false, false}} {
		if err := overBudget(c.need, c.budget, c.ok); (err != nil) != c.refused {
			t.Errorf("need %d, budget %d (readable %v): %v, want refused %v", c.need, c.budget, c.ok, err, c.refused)
		}
	}
	if err := audioTowerFits(1 << 50); err == nil {
		t.Error("a petabyte encoder fits this machine")
	}
}
