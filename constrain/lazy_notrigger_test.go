package constrain

import "testing"

// TestLazyMasker_noTriggerNeverArms: a lazy masker given no non-empty trigger folds output without panicking and never
// arms.
func TestLazyMasker_noTriggerNeverArms(t *testing.T) {
	for _, triggers := range [][]string{nil, {""}} {
		l := NewLazyMasker(NewMasker(JSON(), [][]byte{[]byte("x"), []byte("{")}, nil), triggers...)
		if l.Gate([]int{0, 1, 0}) || l.Armed() {
			t.Errorf("triggers %q: armed", triggers)
		}
		l.Process([]int{0, 1, 0, 1}, make([]float32, 2))
		if l.Armed() || l.Arms() != 0 {
			t.Errorf("triggers %q: armed %d times", triggers, l.Arms())
		}
	}
}
