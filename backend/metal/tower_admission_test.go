//go:build darwin

package metal

import (
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/internal/towers"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// testAdmission is a towerAdmission over a stated fixed cap and live reading, counting what the process holds from here on.
func testAdmission(t *testing.T, fixed, live *int64) *towerAdmission {
	t.Helper()
	d, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	d.ReleaseObjects()
	base, _ := deviceHeld()
	a := newTowerAdmission()
	a.held = func() (int64, bool) {
		h, ok := deviceHeld()
		return h - base, ok
	}
	a.limits = func() (int64, int64, bool) { return *fixed, *live, true }
	clock := time.Now()
	a.now = func() time.Time { return clock }
	a.sleep = func(d time.Duration) { clock = clock.Add(d) }
	return a
}

func tinyWhisper(t *testing.T) (*audio.WhisperEncoder, *whisper.Decoder) {
	t.Helper()
	const dir = "../../testdata/whisper-tiny-rand"
	enc, err := audio.LoadWhisperEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { enc.Close() })
	dec, err := whisper.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dec.Close() })
	return enc, dec
}

const plenty = int64(1) << 40

// loadedEncoder admits enc with memory to spare and returns its weights' bytes and what the process then holds.
func loadedEncoder(t *testing.T, a *towerAdmission, enc *audio.WhisperEncoder) (dev audio.WhisperDevice, weights, held int64) {
	t.Helper()
	dev, err := a.whisperEncoder(enc)
	if err != nil {
		t.Fatalf("the encoder: %v", err)
	}
	t.Cleanup(func() { dev.Close() })
	held, _ = a.held()
	return dev, dev.(interface{ WeightBytes() int64 }).WeightBytes(), held
}

// TestTowerAdmission_liveMemoryCountsATowerOnce: with the live reading the ceiling, an encoder's weights, which that reading already
// excludes, do not come off it again. The decoder is admitted up to the byte, through the function the registry calls.
func TestTowerAdmission_liveMemoryCountsATowerOnce(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, dec := tinyWhisper(t)
	_, weights, held := loadedEncoder(t, a, enc)
	need := towers.WhisperDecoderBytes(dec)
	// The encoder's activations are allocated and not yet written, so the reading has fallen by the weights alone.
	fits := need + held - weights
	live = fits - 1
	if d, err := a.whisperDecoder(dec); err == nil {
		d.Close()
		t.Errorf("a decoder of %d bytes was admitted with one byte too few", need)
	}
	live = fits
	d, err := a.whisperDecoder(dec)
	if err != nil {
		t.Fatalf("the decoder needs %d bytes and %d are free, %d of them for the encoder's unwritten activations, but: %v", need, live, held-weights, err)
	}
	d.Close()
}

// TestTowerAdmission_fixedCapSubtractsWhatIsHeld: with the fixed share of RAM the ceiling, all the process holds comes off it.
func TestTowerAdmission_fixedCapSubtractsWhatIsHeld(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, dec := tinyWhisper(t)
	_, _, held := loadedEncoder(t, a, enc)
	need := towers.WhisperDecoderBytes(dec)
	fixed = held + need - 1
	if d, err := a.whisperDecoder(dec); err == nil {
		d.Close()
		t.Errorf("a decoder of %d bytes was admitted beside %d held, over a cap of %d", need, held, fixed)
	}
	fixed = held + need
	d, err := a.whisperDecoder(dec)
	if err != nil {
		t.Fatalf("at the cap: %v", err)
	}
	d.Close()
}

// TestTowerAdmission_countsWhatIsLoaded: a buffer no tower uploaded comes off both limits. The live reading may not show it: its
// pages are unwritten, as a decoder's KV is before its first token.
func TestTowerAdmission_countsWhatIsLoaded(t *testing.T) {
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

// TestTowerAdmission_waitsOutAStaleReading: a live reading taken before the encoder's upload does not exclude it, so the decoder is
// judged only on one that cannot be that old, and refused when that one has no room.
func TestTowerAdmission_waitsOutAStaleReading(t *testing.T) {
	fixed, live := plenty, plenty
	a := testAdmission(t, &fixed, &live)
	enc, dec := tinyWhisper(t)
	_, weights, held := loadedEncoder(t, a, enc)
	need := towers.WhisperDecoderBytes(dec)
	fresh := need + held - weights - 1 // one byte too few
	uploadedAt := a.now()
	a.limits = func() (int64, int64, bool) {
		if a.now().Sub(uploadedAt) <= time.Second {
			return fixed, fresh + weights, true
		}
		return fixed, fresh, true
	}
	if d, err := a.whisperDecoder(dec); err == nil {
		d.Close()
		t.Errorf("a decoder of %d bytes was admitted on a reading from before the encoder", need)
	}
	if waited := a.now().Sub(uploadedAt); waited <= time.Second || waited > 2*time.Second {
		t.Errorf("waited %v for a reading that is at most a second old", waited)
	}
}

// TestTowerAdmission_closeEndsTheCredit: a closed tower's bytes are no longer counted as in the live reading, and only once.
func TestTowerAdmission_closeEndsTheCredit(t *testing.T) {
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
