package serveapp

import (
	"context"
	"fmt"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towerfit"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towerload"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/tokenizer"
)

type (
	visionRoute    = towerfit.VisionRoute
	deviceFallback = towerfit.DeviceFallback
)

const (
	discreteKeptNote = towerfit.DiscreteKeptNote
	mmprojKeptNote   = towerfit.MMProjKeptNote
)

var (
	towerInt8           = towerfit.TowerInt8
	enableResidentTower = towerfit.EnableResidentTower
	attachResidentTower = towerfit.AttachResidentTower
	attachWhisperDevice = towerfit.AttachWhisperDevice
	visionModelType     = towerfit.VisionModelType
	readTowerDims       = towerfit.ReadTowerDims
	towerVRAMEstimate   = towerfit.TowerVRAMEstimate
	metalTowerEstimate  = towerfit.MetalTowerEstimate
)

func (cfg *config) towerConfig() towerfit.Config {
	return towerfit.Config{
		Backend:         cfg.load.Backend,
		VisionPath:      cfg.visionPath,
		VisionDevice:    cfg.visionDevice,
		VisionQuant:     cfg.visionQuant,
		VisionMaxPixels: cfg.visionMaxPixels,
	}
}

func (cfg *config) towerBackend() string { return cfg.towerConfig().TowerBackend() }

func (cfg *config) routeVisionTower(family string, mmproj bool) visionRoute {
	return cfg.towerConfig().RouteVisionTower(family, mmproj)
}

func towerReserve(cfg config, modelPath string) int64 {
	return towerfit.Reserve(cfg.towerConfig(), modelPath)
}

func webgpuTowerFits(cfg config, dir string) error {
	return towerfit.WebGPUTowerFits(cfg.towerConfig(), dir)
}

func (s *server) loadVisionTower(cfg config) error {
	switch cfg.visionDevice {
	case "", "auto", "cpu", "gpu":
	default:
		return fmt.Errorf("-vision-device %q: want auto, cpu or gpu", cfg.visionDevice)
	}
	dir := cfg.visionPath
	if dir == "" {
		if len(cfg.models) == 1 {
			dir = towerload.Discover(s.soleModelSource(cfg))
		}
		if dir == "" {
			return nil
		}
	}
	if err := towers.VisionPathError(dir); err != nil {
		return err
	}
	if len(cfg.models) != 1 {
		return fmt.Errorf("-vision needs exactly one --model (got %d)", len(cfg.models))
	}
	opts := towerload.Options{Tower: cfg.towerConfig(), Require: cfg.requireBE}
	if err := towerload.Attach(dir, opts, s.towerTargets()); err != nil {
		return err
	}
	for _, lm := range s.models {
		lm.reloadWithTower(dir, opts)
	}
	return nil
}

// reloadWithTower makes lm's reload attach the tower in dir again, as startup did.
func (lm *loadedModel) reloadWithTower(dir string, opts towerload.Options) {
	load := lm.residence.reload
	if load == nil {
		return
	}
	lm.residence.reload = func(ctx context.Context) (*loadedModel, error) {
		lm, err := load(ctx)
		if err != nil {
			return nil, err
		}
		if err := towerload.Attach(dir, opts, []towerload.Target{lm}); err != nil {
			lm.closeEntryNatives()
			_ = lm.model.Close()
			return nil, err
		}
		return lm, nil
	}
}

// towerTargets is every startup model, the targets a tower loaded at startup attaches to.
func (s *server) towerTargets() []towerload.Target {
	out := make([]towerload.Target, 0, len(s.models))
	for _, lm := range s.models {
		out = append(out, lm)
	}
	return out
}

func (lm *loadedModel) TowerName() string                    { return lm.name }
func (lm *loadedModel) TowerTokenizer() *tokenizer.Tokenizer { return lm.tk }
func (lm *loadedModel) TowerModel() *decoder.Model           { return lm.model }
func (lm *loadedModel) SetVision(v towers.VisionTower)       { lm.vision = v }
func (lm *loadedModel) SetAudio(a towers.AudioTower)         { lm.audio = a }

func (s *server) soleModelSource(cfg config) string {
	for _, lm := range s.models {
		if lm.source != "" {
			return lm.source
		}
	}
	return cfg.models[0].path
}
