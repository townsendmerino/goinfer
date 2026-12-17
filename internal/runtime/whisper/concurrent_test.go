package whisper

import (
	"maps"
	"slices"
	"sync"
	"testing"
)

// One CPU Transcriber serves several transcriptions at once (serve's --speech-concurrent): run together, each gives the
// tokens it gives alone. Run it under -race.
func TestTranscribe_concurrentRunsMatchAlone(t *testing.T) {
	tr, _ := tinyTS(t)
	g := loadPolicy(t)
	names := slices.Sorted(maps.Keys(g.Cases))
	opts := polConfigs["all"]
	alone := make([][]int, len(names))
	for i, n := range names {
		c := g.Cases[n]
		r, err := tr.TranscribeWith(tsClip(c.Samples, c.A, c.B), opts)
		if err != nil {
			t.Fatal(err)
		}
		alone[i] = r.Tokens
	}
	together := make([][]int, len(names))
	var wg sync.WaitGroup
	for i, n := range names {
		wg.Go(func() {
			c := g.Cases[n]
			r, err := tr.TranscribeWith(tsClip(c.Samples, c.A, c.B), opts)
			if err != nil {
				t.Error(err)
				return
			}
			together[i] = r.Tokens
		})
	}
	wg.Wait()
	if len(names) < 2 {
		t.Fatalf("%d cases: nothing ran together", len(names))
	}
	for i, n := range names {
		if !slices.Equal(alone[i], together[i]) {
			t.Errorf("%s: alone %v, together %v", n, alone[i], together[i])
		}
	}
}
