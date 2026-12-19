//go:build darwin

package metal

import (
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/internal/towers"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// towerAdmission admits the audio towers against the resident memory guard's limits (metalMemoryCeiling's two bounds). Its
// readings are fields, so a test states the machine.
type towerAdmission struct {
	limits func() (fixed, live int64, ok bool) // the fixed share of RAM and the live available memory (0: unknown); ok false: unreadable
	held   func() (int64, bool)                // the bytes this process holds on the GPU
}

func newTowerAdmission() *towerAdmission {
	return &towerAdmission{limits: towerLimits, held: deviceHeld}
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

func (a *towerAdmission) budget() (int64, bool) {
	fixed, live, ok := a.limits()
	if !ok {
		return 0, false
	}
	held, ok := a.held()
	if !ok {
		return 0, false
	}
	if live > 0 && live < fixed {
		return live - held, true
	}
	return fixed - held, true
}

func (a *towerAdmission) admit(need int64) error {
	b, ok := a.budget()
	return towers.CheckBudget(need, b, ok)
}

func (a *towerAdmission) whisperEncoder(enc *audio.WhisperEncoder) (audio.WhisperDevice, error) {
	if err := a.admit(towers.AudioTowerBytes(enc)); err != nil {
		return nil, err
	}
	t, err := towers.NewAudioTower(enc)
	if err != nil {
		return nil, err // not a typed nil
	}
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
	return t, nil
}
