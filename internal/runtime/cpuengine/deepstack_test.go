package cpuengine

import "testing"

// TestAddDeepstack pins the injection's arithmetic (S10): set l is added only to the rows of the batch that fall in the
// image runs, at the right offsets, whatever the batch's start position (a chunked or resumed prefill), and nowhere else.
// With two runs the second reads the set's rows after the first's, also when the batch skips or cuts the first.
func TestAddDeepstack(t *testing.T) {
	const hidden = 2
	one := &DeepstackRows{Spans: []ImageSpan{{Pos: 3, Len: 3}}, Rows: [][]float32{{10, 11, 20, 21, 30, 31}}}
	two := &DeepstackRows{Spans: []ImageSpan{{Pos: 1, Len: 2}, {Pos: 4, Len: 1}}, Rows: [][]float32{{10, 11, 20, 21, 30, 31}}}
	for _, tc := range []struct {
		ds          *DeepstackRows
		startPos, K int
		want        []float32
	}{
		{one, 0, 8, []float32{0, 0, 0, 0, 0, 0, 10, 11, 20, 21, 30, 31, 0, 0, 0, 0}}, // the whole prompt in one batch
		{one, 4, 3, []float32{20, 21, 30, 31, 0, 0}},                                 // a batch starting inside the run
		{one, 0, 3, []float32{0, 0, 0, 0, 0, 0}},                                     // a batch ending before it
		{two, 0, 6, []float32{0, 0, 10, 11, 20, 21, 0, 0, 30, 31, 0, 0}},             // both runs in one batch
		{two, 2, 3, []float32{20, 21, 0, 0, 30, 31}},                                 // a batch cutting the first run
		{two, 3, 2, []float32{0, 0, 30, 31}},                                         // a batch past the first run
	} {
		h := make([]float32, tc.K*hidden)
		AddDeepstack(h, tc.ds, 0, tc.startPos, tc.K, hidden)
		for i := range h {
			if h[i] != tc.want[i] {
				t.Fatalf("%d runs, startPos %d, K %d: h = %v, want %v", len(tc.ds.Spans), tc.startPos, tc.K, h, tc.want)
			}
		}
	}
}
