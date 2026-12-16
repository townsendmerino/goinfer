package whisper

import (
	"errors"
	"slices"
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
	d.SetDevice(dev)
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
