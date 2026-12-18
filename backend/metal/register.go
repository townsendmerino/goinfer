//go:build darwin

package metal

import (
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/internal/towers"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
)

// init registers the Metal decoder backend, its memory/hardware/fit probes, its device ledger leaser,
// and its multimodal vision/audio/embedding accelerators when this package is blank-imported.
func init() {
	decoder.RegisterBackend("metal", func() (decoder.Backend, error) {
		return &metalBackend{}, nil
	})
	decoder.RegisterMemoryProbe("metal", func() (int64, bool) {
		ram, err := physicalRAM()
		if err != nil || ram == 0 {
			return 0, false
		}
		return metalMemoryCeiling(ram), true
	})
	decoder.RegisterBuildDemand("metal", buildDemand)
	decoder.RegisterHardwareInfo("metal", metalHardwareInfo)
	decoder.RegisterMetalWindowPool(func(m *decoder.Model) int { return windowPoolBlocks(m) })

	gpu.NewLeaser = func() gpu.Leaser { return &deviceLedger{} }

	embeddinggemma2.RegisterAccelerator("metal", func(m *embeddinggemma2.Model) (embeddinggemma2.Accelerator, error) {
		return towers.NewEG2Accel(m)
	})
	embeddinggemma2.RegisterAudioAccelerator("metal", func(enc *audio.Gemma4AudioEncoder) (embeddinggemma2.AudioAccelerator, error) {
		return towers.NewG4AAccel(enc)
	})
	multimodal.RegisterWhisperDevice("metal", func(enc *audio.WhisperEncoder) (audio.WhisperDevice, error) {
		budget, ok := towerBudget()
		if err := towers.CheckBudget(towers.AudioTowerBytes(enc), budget, ok); err != nil {
			return nil, err
		}
		t, err := towers.NewAudioTower(enc)
		if err != nil {
			return nil, err // not a typed nil
		}
		return t, nil
	})
	whisper.RegisterDevice("metal", func(dec *whisper.Decoder) (whisper.DecoderDevice, error) {
		budget, ok := towerBudget()
		if err := towers.CheckBudget(towers.WhisperDecoderBytes(dec), budget, ok); err != nil {
			return nil, err
		}
		t, err := towers.NewWhisperDecoder(dec)
		if err != nil {
			return nil, err // not a typed nil
		}
		return t, nil
	})
	multimodal.RegisterQwenASRDevice("metal", func(enc *audio.QwenASREncoder) (audio.QwenASRDevice, error) {
		budget, ok := towerBudget()
		if err := towers.CheckBudget(towers.QwenASRTowerBytes(enc), budget, ok); err != nil {
			return nil, err
		}
		t, err := towers.NewQwenASRTower(enc)
		if err != nil {
			return nil, err // not a typed nil
		}
		return t, nil
	})
	multimodal.RegisterGemma4Tower("metal", func(enc *vision.Gemma4Encoder) (multimodal.Gemma4TowerAccelerator, error) {
		return towers.NewG4VAccel(enc)
	})
	multimodal.RegisterQwen3Tower("metal", func(enc *vision.Qwen3VisionEncoder) (multimodal.GridTowerAccelerator, error) {
		return towers.NewQwen3VAccel(enc)
	})
	multimodal.RegisterGlmOcrTower("metal", func(enc *vision.GlmOcrVisionEncoder) (multimodal.GridTowerAccelerator, error) {
		return towers.NewGlmOcrVAccel(enc)
	})
	vision.RegisterResident(func(enc *vision.Encoder) (vision.ResidentEncoder, error) {
		return towers.NewSiglipVResident(enc)
	})
	vision.RegisterQwenResident(func(enc *vision.QwenVisionEncoder) (vision.QwenResidentEncoder, error) {
		return towers.NewQwen25VResident(enc)
	})
	multimodal.MarkResidentTower(multimodal.TowerSigLIP, "metal")
	multimodal.MarkResidentTower(multimodal.TowerQwen25VL, "metal")
}

// towerBudget is the part of residentBudget this process has not allocated on the GPU yet, so a tower is counted beside the
// models and towers already loaded; false when RAM is unreadable.
func towerBudget() (int64, bool) {
	budget, ok := residentBudget()
	if !ok {
		return 0, false
	}
	d, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		return 0, false // the tower's own constructor reports the missing device
	}
	defer d.ReleaseObjects()
	return budget - int64(d.CurrentAllocatedSize()), true
}
