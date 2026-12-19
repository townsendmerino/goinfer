//go:build darwin

package towers

import (
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// testAdmission is a Admission over a stated fixed cap and live reading, counting what the process holds from here on.
func testAdmission(t *testing.T, fixed, live *int64) *Admission {
	t.Helper()
	d, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	d.ReleaseObjects()
	base, _ := deviceHeld()
	a := NewAdmission(func() (int64, int64, bool) { return *fixed, *live, true })
	a.held = func() (int64, bool) {
		h, ok := deviceHeld()
		return h - base, ok
	}
	clock := time.Now()
	a.now = func() time.Time { return clock }
	a.sleep = func(d time.Duration) { clock = clock.Add(d) }
	return a
}

func tinyWhisper(t *testing.T) (*audio.WhisperEncoder, *whisper.Decoder) {
	t.Helper()
	enc, err := audio.LoadWhisperEncoder(tinyWhisperDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { enc.Close() })
	dec, err := whisper.Load(tinyWhisperDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dec.Close() })
	return enc, dec
}

const plenty = int64(1) << 40

// loadedEncoder admits enc with memory to spare and returns its weights' bytes and what the process then holds.
func loadedEncoder(t *testing.T, a *Admission, enc *audio.WhisperEncoder) (dev audio.WhisperDevice, weights, held int64) {
	t.Helper()
	dev, err := a.WhisperEncoder(enc)
	if err != nil {
		t.Fatalf("the encoder: %v", err)
	}
	t.Cleanup(func() { dev.Close() })
	held, _ = a.held()
	return dev, dev.(interface{ WeightBytes() int64 }).WeightBytes(), held
}

// TestAdmission_liveMemoryCreditsALoadedTower: with the live reading the ceiling, the half of an encoder's weights that reading is
// sure to exclude does not come off it again. The decoder is admitted up to the byte, through the function the registry calls.
func TestAdmission_liveMemoryCreditsALoadedTower(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, dec := tinyWhisper(t)
	_, weights, held := loadedEncoder(t, a, enc)
	need := WhisperDecoderBytes(dec)
	fits := need + held - weights/2
	live = fits - 1
	if d, err := a.WhisperDecoder(dec); err == nil {
		d.Close()
		t.Errorf("a decoder of %d bytes was admitted with one byte too few", need)
	}
	live = fits
	d, err := a.WhisperDecoder(dec)
	if err != nil {
		t.Fatalf("the decoder needs %d bytes and %d read as free beside an encoder of %d, but: %v", need, live, held, err)
	}
	d.Close()
}

// TestAdmission_neverOverWhatIsFree: however much of the encoder's weights the live reading has dropped by, from half (inactive
// pages) to all of them, nothing is admitted that did not fit beside the whole encoder.
func TestAdmission_neverOverWhatIsFree(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, _ := tinyWhisper(t)
	_, weights, held := loadedEncoder(t, a, enc)
	const left = 8 << 20 // what is free beside the encoder, its activations written
	for _, dropped := range []int64{weights / 2, weights * 3 / 4, weights} {
		live = held + left - dropped
		if err := a.admit(left + 1); err == nil {
			t.Errorf("the reading fell by %d of %d: admitted one byte over the %d free", dropped, weights, left)
		}
	}
}

// TestAdmission_fixedCapSubtractsWhatIsHeld: with the fixed share of RAM the ceiling, all the process holds comes off it.
func TestAdmission_fixedCapSubtractsWhatIsHeld(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, dec := tinyWhisper(t)
	_, _, held := loadedEncoder(t, a, enc)
	need := WhisperDecoderBytes(dec)
	fixed = held + need - 1
	if d, err := a.WhisperDecoder(dec); err == nil {
		d.Close()
		t.Errorf("a decoder of %d bytes was admitted beside %d held, over a cap of %d", need, held, fixed)
	}
	fixed = held + need
	d, err := a.WhisperDecoder(dec)
	if err != nil {
		t.Fatalf("at the cap: %v", err)
	}
	d.Close()
}

// TestAdmission_countsWhatIsLoaded: a buffer no tower uploaded comes off both limits. The live reading may not show it: its
// pages are unwritten, as a decoder's KV is before its first token.
func TestAdmission_countsWhatIsLoaded(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	d, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()
	const need = 1 << 20
	d.NewBufferLenOn(mem.LineTest, 16<<20)
	held, _ := a.held()
	if held < 64<<20 {
		t.Fatalf("%d bytes held after a 64 MiB allocation", held)
	}
	for name, limit := range map[string]*int64{"the fixed cap": &fixed, "the live reading": &live} {
		*limit = held + need - 1
		if err := a.admit(need); err == nil {
			t.Errorf("%s: %d bytes admitted beside %d held, over %d", name, need, held, *limit)
		}
		*limit = held + need
		if err := a.admit(need); err != nil {
			t.Errorf("%s: %v", name, err)
		}
		*limit = plenty
	}
}

// TestAdmission_waitsOutAStaleReading: a live reading taken before the encoder's upload does not exclude it, so the decoder is
// judged only on one that cannot be that old, and refused when that one has no room.
func TestAdmission_waitsOutAStaleReading(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, dec := tinyWhisper(t)
	_, weights, held := loadedEncoder(t, a, enc)
	need := WhisperDecoderBytes(dec)
	fresh := need + held - weights/2 - 1 // one byte too few
	uploadedAt := a.now()
	a.limits = func() (int64, int64, bool) {
		if a.now().Sub(uploadedAt) <= time.Second {
			return fixed, fresh + weights/2, true
		}
		return fixed, fresh, true
	}
	if d, err := a.WhisperDecoder(dec); err == nil {
		d.Close()
		t.Errorf("a decoder of %d bytes was admitted on a reading from before the encoder", need)
	}
	if waited := a.now().Sub(uploadedAt); waited <= time.Second || waited > 2*time.Second {
		t.Errorf("waited %v for a reading that is at most a second old", waited)
	}
}

// TestAdmission_closeEndsTheCredit: a closed tower's bytes are no longer counted as in the live reading, and only once.
func TestAdmission_closeEndsTheCredit(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, _ := tinyWhisper(t)
	dev, weights, _ := loadedEncoder(t, a, enc)
	if a.uploaded != weights || weights == 0 {
		t.Fatalf("%d bytes counted for an encoder of %d", a.uploaded, weights)
	}
	for range 2 {
		if err := dev.Close(); err != nil {
			t.Fatal(err)
		}
		if a.uploaded != 0 {
			t.Fatalf("%d bytes still counted after Close", a.uploaded)
		}
	}
}

// TestAdmission_aTowerClosedDuringTheWait: the wait for a fresh reading does not keep the credit of a tower that closed in it.
func TestAdmission_aTowerClosedDuringTheWait(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, _ := tinyWhisper(t)
	d, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()
	d.NewBufferLenOn(mem.LineTest, 16<<20) // unwritten, so it comes off the live reading
	other, _ := a.held()
	dev, _, _ := loadedEncoder(t, a, enc)
	sleep, closed := a.sleep, false
	a.sleep = func(w time.Duration) {
		sleep(w)
		closed = true
		if err := dev.Close(); err != nil {
			t.Fatal(err)
		}
	}
	live = other + 1<<20
	if err := a.admit(live - other + 1); err == nil {
		t.Error("one byte over what is free was admitted on the credit of a closed encoder")
	}
	if !closed {
		t.Error("the encoder was not closed during a wait, so this checked nothing")
	}
}
