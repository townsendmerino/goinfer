//go:build darwin

package metal

import (
	"sync"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/internal/towers"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// liveReadingMaxAge is longer than the live reading can be out of date: macOS may serve one up to a second old (probe.Read).
const liveReadingMaxAge = 1100 * time.Millisecond

// towerAdmission admits the audio towers against the resident memory guard's limits (metalMemoryCeiling's two bounds). Its
// readings and its clock are fields, so a test states the machine.
type towerAdmission struct {
	limits func() (fixed, live int64, ok bool) // the fixed share of RAM and the live available memory (0: unknown); ok false: unreadable
	held   func() (int64, bool)                // the bytes this process holds on the GPU
	now    func() time.Time
	sleep  func(time.Duration)

	mu         sync.Mutex
	uploaded   int64     // the bytes the open towers admitted here wrote to the GPU
	lastUpload time.Time // when the last of them finished
}

func newTowerAdmission() *towerAdmission {
	return &towerAdmission{limits: towerLimits, held: deviceHeld, now: time.Now, sleep: time.Sleep}
}

// towerLimits is metalMemoryCeiling's two bounds, apart.
func towerLimits() (fixed, live int64, ok bool) {
	ram, err := physicalRAM()
	if err != nil || ram == 0 {
		return 0, 0, false
	}
	if metalMemoryCeilingForTest > 0 {
		return metalMemoryCeilingForTest, 0, true
	}
	return metalStaticCeiling(ram), metalLiveAvailable(), true
}

func deviceHeld() (int64, bool) {
	d, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		return 0, false // the tower's own constructor reports the missing device
	}
	defer d.ReleaseObjects()
	return int64(d.CurrentAllocatedSize()), true
}

// budget is what a tower may take beside all the process holds on the GPU. The fixed share covers the whole process, so everything
// held comes off it. The live reading already excludes the pages that have been written, so inLive, the part of held known to be
// written, does not come off it again. The rest does: an unwritten buffer, such as a decoder's KV before its first token, and
// weights aliased from a mapped file still read as available.
func (a *towerAdmission) budget(inLive int64) (int64, bool) {
	fixed, live, ok := a.limits()
	if !ok {
		return 0, false
	}
	held, ok := a.held()
	if !ok {
		return 0, false
	}
	b := fixed - held
	if live > 0 {
		b = min(b, live-max(held-inLive, 0))
	}
	return b, true
}

// admit refuses a tower of need bytes that the budget does not hold. The towers' own uploads count as in the live reading only
// once no reading can predate them, so a tower refused without that waits the remainder of liveReadingMaxAge and reads again.
func (a *towerAdmission) admit(need int64) error {
	b, ok := a.budget(0)
	err := towers.CheckBudget(need, b, ok)
	if err == nil {
		return nil
	}
	a.mu.Lock()
	uploaded, last := a.uploaded, a.lastUpload
	a.mu.Unlock()
	if uploaded == 0 {
		return err
	}
	if d := liveReadingMaxAge - a.now().Sub(last); d > 0 {
		a.sleep(d)
	}
	b, ok = a.budget(uploaded)
	return towers.CheckBudget(need, b, ok)
}

// loaded counts an admitted tower's upload until the tower is closed. The caller has not handed t out yet.
func (a *towerAdmission) loaded(t interface{ Uploaded(onClose func()) int64 }) {
	var n int64
	n = t.Uploaded(func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		a.uploaded -= n
	})
	a.mu.Lock()
	defer a.mu.Unlock()
	a.uploaded += n
	a.lastUpload = a.now()
}

func (a *towerAdmission) whisperEncoder(enc *audio.WhisperEncoder) (audio.WhisperDevice, error) {
	if err := a.admit(towers.AudioTowerBytes(enc)); err != nil {
		return nil, err
	}
	t, err := towers.NewAudioTower(enc)
	if err != nil {
		return nil, err // not a typed nil
	}
	a.loaded(t)
	return t, nil
}

func (a *towerAdmission) whisperDecoder(dec *whisper.Decoder) (whisper.DecoderDevice, error) {
	if err := a.admit(towers.WhisperDecoderBytes(dec)); err != nil {
		return nil, err
	}
	t, err := towers.NewWhisperDecoder(dec)
	if err != nil {
		return nil, err // not a typed nil
	}
	a.loaded(t)
	return t, nil
}

func (a *towerAdmission) qwenASREncoder(enc *audio.QwenASREncoder) (audio.QwenASRDevice, error) {
	if err := a.admit(towers.QwenASRTowerBytes(enc)); err != nil {
		return nil, err
	}
	t, err := towers.NewQwenASRTower(enc)
	if err != nil {
		return nil, err // not a typed nil
	}
	a.loaded(t)
	return t, nil
}
