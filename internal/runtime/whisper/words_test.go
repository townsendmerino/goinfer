package whisper

import (
	"math"
	"slices"
	"testing"
)

// The expected values below are what transformers 5.11.0's _dynamic_time_warping, _median_filter and _merge_punctuations
// return on the same inputs.

func TestDTW_path(t *testing.T) {
	cases := []struct {
		m          []float32
		rows, cols int
		text, time []int
	}{
		{[]float32{0.9, 0.1, 0, 0, 0.1, 0.8, 0.7, 0.1, 0, 0.1, 0.2, 0.9}, 3, 4, []int{0, 1, 1, 1, 2, 2}, []int{0, 0, 1, 2, 2, 3}},
		// all ties: the left move wins, then the path climbs the first column
		{[]float32{1, 1, 1, 1, 1, 1}, 2, 3, []int{0, 1, 1, 1}, []int{0, 0, 1, 2}},
	}
	for i, c := range cases {
		text, time := dtw(c.m, c.rows, c.cols)
		if !slices.Equal(text, c.text) || !slices.Equal(time, c.time) {
			t.Errorf("case %d: path text %v time %v, want %v %v", i, text, time, c.text, c.time)
		}
	}
}

func TestMedianFilter_reflects(t *testing.T) {
	for _, c := range []struct {
		width int
		want  []float32
	}{
		{3, []float32{1, 4, 2, 4, 3, 7, 3}},
		{5, []float32{4, 2, 4, 3, 4, 3, 7}},
		{15, []float32{5, 1, 4, 2, 8, 3, 7}}, // a row no longer than width/2 is left alone
	} {
		m := []float32{5, 1, 4, 2, 8, 3, 7}
		medianFilter(m, 1, len(m), c.width)
		if !slices.Equal(m, c.want) {
			t.Errorf("width %d: %v, want %v", c.width, m, c.want)
		}
	}
}

func TestTokenTimes_matchesTransformers(t *testing.T) {
	// one head, three rows peaking at frames 0, 2 and 5 of 8 over a background that differs by row (a column equal on
	// every row would normalise to 0/0); transformers gives 0, 0.02 and 0.04 s with all 8 frames and with the first 4
	n := 8
	w := make([]float32, 3*n)
	for r, f := range []int{0, 2, 5} {
		for j := range n {
			w[r*n+j] = 0.01 * float32(r+1)
		}
		w[r*n+f] = 0.9
	}
	want := []float64{0, float64(float32(0.02)), float64(float32(0.04))}
	for _, frames := range []int{16, 8} {
		if got := tokenTimes([][]float32{w}, 3, n, frames, 1); !slices.Equal(got, want) {
			t.Errorf("%d frames: times %v, want %v", frames, got, want)
		}
	}
}

func TestMergePunctuation(t *testing.T) {
	in := []string{" (", " hello", ",", " world", "!", " \"", "yes", "\""}
	var g []wordGroup
	for i, s := range in {
		g = append(g, wordGroup{text: s, from: i, to: i + 1})
	}
	got := mergePunctuation(g)
	want := []wordGroup{{" ( hello,", 0, 3}, {" world!", 3, 5}, {" \"yes\"", 5, 8}}
	if !slices.Equal(got, want) {
		t.Errorf("%v, want %v", got, want)
	}
}

func TestSplitSpaces(t *testing.T) {
	in := []wordGroup{{" Qu", 0, 1}, {"il", 1, 2}, {"ter", 2, 3}, {".", 3, 4}, {" is", 4, 5}, {" ", 5, 6}}
	got := splitSpaces(in)
	want := []wordGroup{{" Quilter", 0, 3}, {".", 3, 4}, {" is", 4, 5}, {" ", 5, 6}}
	if !slices.Equal(got, want) {
		t.Errorf("%v, want %v", got, want)
	}
}

func TestCutShort(t *testing.T) {
	for _, c := range []struct {
		b    string
		want bool
	}{{"ab", false}, {"\xe4\xb8", true}, {"\xe4\xb8\xad", false}, {"a\xf0\x9f", true}, {"\xff", false}} {
		if got := cutShort([]byte(c.b)); got != c.want {
			t.Errorf("%q: %v, want %v", c.b, got, c.want)
		}
	}
}

func TestRound2(t *testing.T) {
	if got := round2(float64(float32(0.76)) + 0); math.Abs(got-0.76) > 0 {
		t.Errorf("round2: %v", got)
	}
}
