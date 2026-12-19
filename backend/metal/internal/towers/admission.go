//go:build darwin

package towers

import (
	"sync"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// LiveReadingMaxAge is longer than the live reading can be out of date: macOS may serve one up to a second old (probe.Read).
const LiveReadingMaxAge = 1100 * time.Millisecond

// Admission admits the audio towers against the resident memory guard's two limits. Its readings and its clock are fields, so a
// test states the machine.
type Admission struct {
	limits func() (fixed, live int64, ok bool) // see NewAdmission
	held   func() (int64, bool)                // the bytes this process holds on the GPU
	now    func() time.Time
	sleep  func(time.Duration)

	mu         sync.Mutex
	uploaded   int64     // the bytes the open towers admitted here wrote to the GPU
	lastUpload time.Time // when the last of them finished
}

// NewAdmission admits against limits: the fixed share of RAM this process may take, the live available memory (0: unknown), and ok
// false when the machine's RAM is unreadable, which refuses nothing.
func NewAdmission(limits func() (fixed, live int64, ok bool)) *Admission {
	return &Admission{limits: limits, held: deviceHeld, now: time.Now, sleep: time.Sleep}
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
// held comes off it. The live reading already excludes part of what is held; inLive is how much of that is certain, and does not
// come off it again. The rest does: an unwritten buffer, such as a decoder's KV before its first token, and weights aliased from a
// mapped file still read as available.
func (a *Admission) budget(inLive int64) (int64, bool) {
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
// once no reading can predate them, so a tower refused without that waits the remainder of LiveReadingMaxAge and reads again.
func (a *Admission) admit(need int64) error {
	b, ok := a.budget(0)
	err := CheckBudget(need, b, ok)
	if err == nil {
		return nil
	}
	for {
		a.mu.Lock()
		uploaded, wait := a.uploaded, LiveReadingMaxAge-a.now().Sub(a.lastUpload)
		a.mu.Unlock()
		if uploaded == 0 {
			b, ok = a.budget(0)
			return CheckBudget(need, b, ok)
		}
		if wait <= 0 {
			b, ok = a.budget(uploaded / 2) // the reading counts an inactive app page at half (probe.Reading), and these can be inactive
			return CheckBudget(need, b, ok)
		}
		a.sleep(wait) // then look again: a tower may have opened or closed meanwhile
	}
}

// loaded counts an admitted tower's upload until the tower is closed. The caller has not handed the tower out yet.
func (a *Admission) loaded(g *gridVAccel) {
	n := g.uploaded
	g.onClose = func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		a.uploaded -= n
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.uploaded += n
	a.lastUpload = a.now()
}

// WhisperEncoder builds the device for a Whisper-style encoder (multimodal.RegisterWhisperDevice), or refuses it.
func (a *Admission) WhisperEncoder(enc *audio.WhisperEncoder) (audio.WhisperDevice, error) {
	if err := a.admit(AudioTowerBytes(enc)); err != nil {
		return nil, err
	}
	t, err := NewAudioTower(enc)
	if err != nil {
		return nil, err // not a typed nil
	}
	a.loaded(t.g)
	return t, nil
}

// WhisperDecoder builds the device for Whisper's decoder (whisper.RegisterDevice), or refuses it.
func (a *Admission) WhisperDecoder(dec *whisper.Decoder) (whisper.DecoderDevice, error) {
	if err := a.admit(WhisperDecoderBytes(dec)); err != nil {
		return nil, err
	}
	t, err := NewWhisperDecoder(dec)
	if err != nil {
		return nil, err // not a typed nil
	}
	a.loaded(t.g)
	return t, nil
}

// QwenASREncoder builds the device for Qwen3-ASR's encoder layers (multimodal.RegisterQwenASRDevice), or refuses it.
func (a *Admission) QwenASREncoder(enc *audio.QwenASREncoder) (audio.QwenASRDevice, error) {
	if err := a.admit(QwenASRTowerBytes(enc)); err != nil {
		return nil, err
	}
	t, err := NewQwenASRTower(enc)
	if err != nil {
		return nil, err // not a typed nil
	}
	a.loaded(t.g)
	return t, nil
}
