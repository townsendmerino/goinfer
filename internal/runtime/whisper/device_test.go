package whisper

import (
	"errors"
	"slices"
	"sync"
	"testing"
)

// cpuDevice is a DecoderDevice that steps a CPU decoder: what the hook sends it is checked by running it.
type cpuDevice struct {
	d        *Decoder
	st       *State
	begun    int
	closed   int
	beginErr error
}

func (c *cpuDevice) Begin(enc []float32) (err error) {
	if c.beginErr != nil {
		return c.beginErr
	}
	c.begun++
	c.st, err = c.d.NewState(enc)
	return err
}

func (c *cpuDevice) Forward(x []float32, pos int, all bool) ([]float32, error) {
	if pos != c.st.pos {
		return nil, errors.New("a step out of order")
	}
	rows, err := c.st.forwardEmbedded(x, all)
	return slices.Concat(rows...), err
}

func (c *cpuDevice) Close() error { c.closed++; return nil }

// TestDecoderDevice_hook: a decoder with a device produces the CPU decoder's logits through it, steps only the newest State, refuses a clone, and closes the
// device with itself, once.
func TestDecoderDevice_hook(t *testing.T) {
	_, _, cases := tinyCases(t)
	enc := cases[0].enc
	ids, _, _ := tinyCases(t)
	plain, host, d := loadTiny(t, defectNone), loadTiny(t, defectNone), loadTiny(t, defectNone)
	dev := &cpuDevice{d: host}
	if err := d.SetDevice(dev); err != nil {
		t.Fatal(err)
	}
	ps, err := plain.NewState(enc)
	if err != nil {
		t.Fatal(err)
	}
	s1, err := d.NewState(enc)
	if err != nil {
		t.Fatal(err)
	}
	for _, step := range []struct {
		ids []int
		all bool
	}{{ids[:2], true}, {ids[2:3], false}, {ids[3:], false}} {
		want, err := ps.Forward(step.ids, step.all)
		if err != nil {
			t.Fatal(err)
		}
		got, err := s1.Forward(step.ids, step.all)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) {
			t.Fatalf("%d logits rows through the device, %d on the CPU", len(got), len(want))
		}
		for i := range got {
			if !slices.Equal(got[i], want[i]) {
				t.Fatalf("row %d differs through the device", i)
			}
		}
	}
	if s1.Pos() != len(ids) {
		t.Errorf("the state is at %d after %d tokens", s1.Pos(), len(ids))
	}
	if _, err := s1.Clone().Forward(ids[:1], false); !errors.Is(err, errStateReplaced) {
		t.Errorf("stepping a clone of a device state: %v, want %v", err, errStateReplaced)
	}
	if _, err := d.NewState(enc); err != nil {
		t.Fatal(err)
	}
	if _, err := s1.Forward(ids[:1], false); !errors.Is(err, errStateReplaced) {
		t.Errorf("stepping a replaced state: %v, want %v", err, errStateReplaced)
	}
	dev.beginErr = errors.New("no memory")
	if _, err := d.NewState(enc); !errors.Is(err, dev.beginErr) {
		t.Errorf("a device that refuses to begin: %v", err)
	}
	if dev.begun != 2 {
		t.Errorf("the device began %d requests, want 2", dev.begun)
	}
	_, _ = d.Close(), d.Close()
	if dev.closed != 1 {
		t.Errorf("two Closes closed the device %d times, want 1", dev.closed)
	}
}

// TestDecoderDevice_concurrentStates: States of several goroutines on one device each get their own request's logits or errStateReplaced.
func TestDecoderDevice_concurrentStates(t *testing.T) {
	ids, _, cases := tinyCases(t)
	plain, host, d := loadTiny(t, defectNone), loadTiny(t, defectNone), loadTiny(t, defectNone)
	if err := d.SetDevice(&cpuDevice{d: host}); err != nil {
		t.Fatal(err)
	}
	const workers, rounds = 4, 30
	encs, want := make([][]float32, workers), make([][]float32, workers)
	for w := range encs {
		encs[w] = slices.Clone(cases[0].enc)
		for i := range encs[w] {
			encs[w][i] *= 1 + float32(w)
		}
		s, err := plain.NewState(encs[w])
		if err != nil {
			t.Fatal(err)
		}
		l, err := s.Forward(ids[:2], false)
		if err != nil {
			t.Fatal(err)
		}
		want[w] = l[0]
	}
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for range rounds {
				s, err := d.NewState(encs[w])
				if err != nil {
					t.Error(err)
					return
				}
				l, err := s.Forward(ids[:2], false)
				if errors.Is(err, errStateReplaced) {
					continue
				}
				if err != nil || !slices.Equal(l[0], want[w]) {
					t.Errorf("worker %d: another request's logits (%v)", w, err)
					return
				}
			}
		})
	}
	wg.Wait()
}

// TestDecoderDevice_replaced: SetDevice closes the device it replaces, whose State then returns an error, and a closed decoder keeps no device.
func TestDecoderDevice_replaced(t *testing.T) {
	ids, _, cases := tinyCases(t)
	d := loadTiny(t, defectNone)
	a, b, c := &cpuDevice{d: loadTiny(t, defectNone)}, &cpuDevice{d: loadTiny(t, defectNone)}, &cpuDevice{}
	if err := d.SetDevice(a); err != nil {
		t.Fatal(err)
	}
	s, err := d.NewState(cases[0].enc)
	if err != nil {
		t.Fatal(err)
	}
	if err := d.SetDevice(b); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Forward(ids[:1], false); !errors.Is(err, errStateReplaced) {
		t.Errorf("a state of the replaced device: %v, want %v", err, errStateReplaced)
	}
	if err := d.SetDevice(nil); err != nil || a.closed != 1 || b.closed != 1 {
		t.Errorf("closed %d and %d times (%v), want once each", a.closed, b.closed, err)
	}
	_ = d.Close()
	if err := d.SetDevice(c); !errors.Is(err, errDecoderClosed) || c.closed != 1 {
		t.Errorf("a device for a closed decoder: %v, closed %d times", err, c.closed)
	}
}
