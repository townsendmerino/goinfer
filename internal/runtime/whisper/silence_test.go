package whisper

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/audio"
)

// noise is n samples of seeded white noise at db below full scale (RMS).
func noise(n int, db float64, seed uint64) []float32 {
	r, a := rand.New(rand.NewPCG(seed, 1)), math.Pow(10, db/20)
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(a * r.NormFloat64())
	}
	return x
}

func TestSoundMap_skip(t *testing.T) {
	const sec = SampleRate
	speech := noise(10*sec, -20, 1)
	with := func(tail []float32) []float32 { return slices.Concat(speech, tail) }
	click := noise(5*sec, -62, 2)
	for i := range soundFrame {
		click[2*sec+i] = 0.8
		if i%2 == 1 {
			click[2*sec+i] = -0.8
		}
	}
	syllable := noise(5*sec, -62, 3)
	copy(syllable[2*sec:], noise(sec/5, -45, 4))
	far, swell := noise(5*sec, -72, 10), noise(5*sec, -62, 12)
	for i := range far { // syllables of 200 ms, every 400 ms
		if i/(sec/5)%2 == 1 {
			far[i] *= 5.6
		}
		swell[i] *= float32(math.Pow(10, 0.2*math.Sin(2*math.Pi*float64(i)/(2*sec))))
	}
	offset := make([]float32, 5*sec)
	for i := range offset {
		offset[i] = 0.25
	}
	for _, c := range []struct {
		name string
		x    []float32
		want bool // the 5 s from second 10 on are silent
	}{
		{"zeros after speech", with(make([]float32, 5*sec)), true},
		{"room noise after speech", with(noise(5*sec, -62, 5)), true},
		{"a click in the room noise", with(click), true},
		{"a constant offset", with(offset), true},
		{"a quiet syllable in the room noise", with(syllable), false},
		{"a second speaker 25 dB under the first", with(noise(5*sec, -45, 6)), false},
		{"a second speaker 37 dB under the first, in a quiet room", with(far), false},
		{"a hum that swells, 42 dB under the speech", with(swell), true},
		{"speech", with(noise(5*sec, -20, 7)), false},
		{"nothing but zeros", make([]float32, 15*sec), true},
		{"nothing but a quiet room", noise(15*sec, -65, 8), true},
		{"a quiet recording throughout", noise(15*sec, -50, 9), false},
	} {
		if got := newSoundMap(c.x).window(1000, 500).skip > 0; got != c.want {
			t.Errorf("%s: silent = %v, want %v", c.name, got, c.want)
		}
	}
	if m := newSoundMap(speech); m.window(1000, 2000).skip == 0 {
		t.Error("the padding after a short clip's end is not silent")
	}
	if newSoundMap(nil).window(0, WindowFrames).skip == 0 || (*soundMap)(nil).window(0, WindowFrames).skip != 0 {
		t.Error("an empty clip is silent, and the guard off calls nothing silent")
	}
}

// TestSoundMap_skipEndsAtSound: sound that starts too near a silent window's end to count begins the next window.
func TestSoundMap_skipEndsAtSound(t *testing.T) {
	x := make([]float32, 20*SampleRate)
	copy(x, noise(10*SampleRate, -20, 1))
	from := 15*SampleRate - 2*soundFrame
	copy(x[from:], noise(len(x)-from, -20, 2))
	m := newSoundMap(x)
	n := m.window(1000, 500).skip
	if want := from/hop - 1000; n != want {
		t.Fatalf("passed over %d frames, want %d: up to the sound", n, want)
	}
	if m.window(1000+n, 500).skip != 0 {
		t.Error("the window that starts at the sound is silent")
	}
}

func TestSoundMap_within(t *testing.T) {
	m := &soundMap{samples: 10 * SampleRate}
	segs := []Segment{{Start: 1, End: 4}, {Start: 8, End: 12}, {Start: 10, End: 11}, {Start: 13, End: 14}}
	got := m.within(slices.Clone(segs))
	if len(got) != 2 || got[0].End != 4 || got[1].Start != 8 || got[1].End != 10 {
		t.Errorf("segments of a 10 s clip: %+v; want 1-4 and 8-10", got)
	}
	if off := (*soundMap)(nil).within(segs); len(off) != len(segs) {
		t.Errorf("the guard off kept %d of %d segments", len(off), len(segs))
	}
}

// countForward is the CPU encoder, counting the windows it runs.
type countForward struct {
	enc   *audio.WhisperEncoder
	calls int
}

func (c *countForward) Forward(f []float32) ([]float32, error) { c.calls++; return c.enc.Forward(f) }
func (c *countForward) Close() error                           { return nil }

// TestTranscribe_skipSilence: with the guard a silent window runs no encoder pass and gives no text, and a clip with sound in every
// window transcribes as it does without it.
func TestTranscribe_skipSilence(t *testing.T) {
	tr, g := tinyTS(t)
	cpu, err := audio.LoadWhisperEncoder(tsDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { cpu.Close() })
	dev := &countForward{enc: cpu}
	tr.Enc.SetDevice(dev)
	defer tr.Enc.SetDevice(nil)

	r, err := tr.TranscribeWith(make([]float32, 65*SampleRate), TranscribeOptions{SkipSilence: true})
	if err != nil {
		t.Fatal(err)
	}
	if dev.calls != 0 || len(r.Segments) != 0 || len(r.Tokens) != 0 || len(r.Windows) != 3 {
		t.Errorf("65 s of zeros: %d encoder passes, %d segments, %d tokens, %d windows; want 0, 0, 0 and 3 skipped", dev.calls, len(r.Segments), len(r.Tokens), len(r.Windows))
	}
	for _, w := range r.Windows {
		if !w.Skipped {
			t.Errorf("the silent window at %d was not skipped", w.Seek)
		}
	}

	clip := noise(20*SampleRate, -20, 11)
	on, err := tr.TranscribeWith(clip, TranscribeOptions{SkipSilence: true})
	if err != nil {
		t.Fatal(err)
	}
	if on.Windows[0].Skipped {
		t.Error("a window full of sound was skipped")
	}
	for _, s := range on.Segments {
		if s.Start >= 20 || s.End > 20 {
			t.Errorf("a segment at %.2f-%.2f in a 20 s clip", s.Start, s.End)
		}
	}
	c := g.Cases["long68s"]
	clip = tsClip(c.Samples, c.A, c.B)
	off, err := tr.TranscribeWith(clip, TranscribeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if on, err = tr.TranscribeWith(clip, TranscribeOptions{SkipSilence: true}); err != nil {
		t.Fatal(err)
	}
	for _, w := range on.Windows {
		if w.Skipped && w.Seek < len(clip)/hop {
			t.Errorf("a clip with sound throughout: the window at %d was skipped", w.Seek)
		}
	}
	if n := len(on.Tokens); n == 0 || n > len(off.Tokens) || !slices.Equal(on.Tokens, off.Tokens[:n]) {
		t.Errorf("a clip with sound throughout: %d tokens with the guard, %d without, want the same ones up to the clip's end", n, len(off.Tokens))
	}
}

// swelling is sec seconds of noise at db whose level swings by 10 dB either way over 2 s, as breathing does.
func swelling(sec int, db float64, seed uint64) []float32 {
	x := noise(sec*SampleRate, db, seed)
	for i := range x {
		x[i] *= float32(math.Pow(10, 0.5*math.Sin(2*math.Pi*float64(i)/(2*SampleRate))))
	}
	return x
}

func TestSoundMap_window(t *testing.T) {
	speech := noise(10*SampleRate, -20, 1)
	blip := noise(10*SampleRate, -80, 2)
	copy(blip[4*SampleRate:], noise(SampleRate/5, -57, 3))
	for _, c := range []struct {
		name         string
		tail         []float32
		apart, quiet bool
	}{
		{"as loud", noise(10*SampleRate, -20, 4), false, false},
		{"15 dB under", noise(10*SampleRate, -35, 5), false, false},
		{"28 dB under", noise(10*SampleRate, -48, 6), true, false},
		{"breathing, under the clip's floor", swelling(10, -66, 7), true, true},
	} {
		w := newSoundMap(slices.Concat(speech, c.tail)).window(1000, 1000)
		if w.skip != 0 || w.apart != c.apart || w.quiet != c.quiet {
			t.Errorf("%s: %+v, want apart %v and quiet %v", c.name, w, c.apart, c.quiet)
		}
		if few := w.tooFewWords(0); few != c.quiet {
			t.Errorf("%s: no text is too little = %v, want %v", c.name, few, c.quiet)
		}
		if w.tooFewWords(int(w.seconds) + 1) {
			t.Errorf("%s: a token a second is too little", c.name)
		}
	}
	m := newSoundMap(slices.Concat(speech, blip)) // 0.2 s of quiet sound: passed over up to it, and then with it
	if n := m.window(1000, 1000).skip; n < 395 || n > 405 {
		t.Errorf("passed over %d frames, want about 400: up to the blip", n)
	} else if rest := 1000 - n; m.window(1000+n, rest).skip != rest {
		t.Errorf("the window that starts at the blip: %+v, want it passed over", m.window(1000+n, rest))
	}
}

// TestTranscribe_quietWindow: a window far under the clip's loud part is decoded without the earlier text, and the guard off leaves it in.
func TestTranscribe_quietWindow(t *testing.T) {
	tr, _ := tinyTS(t)
	clip := slices.Concat(noise(40*SampleRate, -20, 1), noise(60*SampleRate, -48, 2))
	for _, guard := range []bool{true, false} {
		r, err := tr.TranscribeWith(clip, TranscribeOptions{ConditionOnPrev: true, SkipSilence: guard})
		if err != nil {
			t.Fatal(err)
		}
		first, quiet := r.Windows[0].PromptLen, 0
		for _, w := range r.Windows {
			if w.Seek < 4100 || w.Skipped {
				continue
			}
			quiet++
			if without := w.PromptLen == first; without != guard {
				t.Errorf("guard %v: the quiet window at %d has a prompt of %d tokens, the first window's has %d", guard, w.Seek, w.PromptLen, first)
			}
		}
		if quiet == 0 {
			t.Errorf("guard %v: no quiet window was decoded: the test shows nothing", guard)
		}
	}
}

// TestTranscribe_tooFewWords: a quiet window whose text is too little for its sound is decoded and dropped; the guard off keeps its text.
func TestTranscribe_tooFewWords(t *testing.T) {
	tr, _ := tinyTS(t)
	tr.Gen.MaxLength = 8 // three tokens of prompt, so at most five a window
	clip := slices.Concat(noise(30*SampleRate, -20, 1), swelling(60, -66, 2))
	sound := newSoundMap(clip)
	for _, guard := range []bool{true, false} {
		r, err := tr.TranscribeWith(clip, TranscribeOptions{SkipSilence: guard})
		if err != nil {
			t.Fatal(err)
		}
		windows := 0
		for _, w := range r.Windows {
			heard := sound.window(w.Seek, min(len(clip)/hop-w.Seek, WindowFrames))
			if len(w.Attempts) == 0 || !heard.quiet || heard.seconds < 5 { // five tokens are enough for less
				continue
			}
			windows++
			text := slices.ContainsFunc(r.Segments, func(s Segment) bool { return s.Seek == w.Seek })
			if w.Skipped != guard || text == guard {
				t.Errorf("guard %v: the quiet window at %d: skipped %v, its text kept %v", guard, w.Seek, w.Skipped, text)
			}
		}
		if windows == 0 {
			t.Errorf("guard %v: no quiet window was decoded: the test shows nothing", guard)
		}
		if len(r.Segments) == 0 {
			t.Errorf("guard %v: the loud part gave no text", guard)
		}
	}
}
