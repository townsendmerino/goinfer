package decoder

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	"github.com/townsendmerino/goinfer/internal/runtime/giw"
)

// FitQuery answers FitAnswer for path and opts. An error is a load that would fail before its memory check, for a reason
// other than memory (an unreadable .giw, an unknown quant).
func FitQuery(path string, opts Options) (FitAnswer, error) {
	return fitQueryAt(path, opts, hostRAMAvailable)
}

// FitQueryAvailable is FitQuery against a recorded machine instead of this one: the available host memory is availableBytes
// (0 for unknown, which proceeds unpriced) rather than the probe's reading. `fit -profile` and the night queue's check use it to
// price a load before the box it will run on is in the state it will run in.
func FitQueryAvailable(path string, opts Options, availableBytes int64) (FitAnswer, error) {
	return fitQueryAt(path, opts, func() int64 { return availableBytes })
}

// fitQueryAt is FitQuery with the available-memory reading passed in.
func fitQueryAt(path string, opts Options, read func() int64) (FitAnswer, error) {
	opts = opts.withAutoBackend()
	if strings.HasSuffix(path, ".giw") {
		cfg, baked, err := readGIWConfig(path)
		if err != nil {
			return FitAnswer{}, err
		}
		avail := read() // once: an unpriced answer reports the reading, which the guard's own result does not carry
		d := decideGIWFitAt(cfg, opts, func() int64 { return avail })
		a := giwFitAnswer(cfg, opts, d, avail)
		a.DecodePath, a.DecodeUnknown = decodePathBeforeLoad(cfg, opts, baked)
		if a.DecodePath == "" && a.Fits {
			a.DecodePath, a.DecodeUnknown, a.ResidentCtx = planGIWResidency(path, opts)
		}
		return a, nil
	}
	quant, err := parseQuant(opts.Quant)
	if err != nil {
		return FitAnswer{}, err
	}
	if err := checkHalf16Load(quant, path, opts.Backend); err != nil {
		return FitAnswer{}, err
	}
	f := fitCheckForAt(path, opts.Quant, quant, opts, read)
	pin, decline := f.decide()
	a := FitAnswer{Guard: "resident", Fits: decline == nil, Ctx: f.effCtx, CtxPinned: f.pinned, NeedBytes: f.need(),
		BudgetBytes: f.budget(), WeightBytes: f.weightBytes, KVBytes: f.kvBytes, AvailBytes: f.availBytes}
	if f.cfg != nil {
		a.MaxCtx = f.cfg.MaxPositions
	}
	if pin > 0 {
		at := f.atCtx(pin)
		a.Ctx, a.CtxCapped, a.KVBytes, a.NeedBytes = pin, true, at.kvBytes, at.need()
	}
	if f.noGuard || !f.known() {
		a.Unpriced = unpricedReason(opts, f.cfg != nil && f.weightBytes > 0, f.availBytes)
	}
	if decline != nil {
		a.Decline, a.Streamable = decline.Error(), decline.DenseStreamable
	}
	a.DecodePath, a.DecodeUnknown = decodePathBeforeLoad(f.cfg, opts, opts.Quant)
	return a, nil
}

// unpricedReason says why a memory check proceeded without a verdict; avail is the available-memory reading the check was priced
// against (FitQueryAvailable's recorded one, not necessarily this machine's).
func unpricedReason(opts Options, readable bool, avail int64) string {
	switch {
	case loadKnob(opts, knobNoFitGuard) != "":
		return "the fit guard is off (GOINFER_NO_FIT_GUARD)"
	case avail <= 0:
		return "this machine's available memory could not be read"
	case !readable:
		return "the checkpoint's size or config could not be read"
	}
	return "nothing is pinned and the model declares no maximum context"
}

// decodePathBeforeLoad is the decode path a load reports, where that is fixed before the weights are opened: on the CPU
// backend, a GPU backend this binary does not carry (NewBackend falls back), or Metal where the architecture fails its
// feature gate (its BuildDemand report). Anything that may go resident is decided by the backend after the weights are opened.
func decodePathBeforeLoad(cfg *Config, opts Options, quant string) (path, unknown string) {
	switch {
	case !decodesOnCPUBeforeLoad(cfg, opts):
		return "", fmt.Sprintf("%s residency is decided once the weights are opened (its memory guard and plan); a .giw is opened to ask", opts.Backend)
	case quant == "":
		return "", "the quant is read from the weights"
	}
	return fmt.Sprintf("cpu (%s)", quant), ""
}

// decodesOnCPUBeforeLoad reports whether a load under opts is known, before its weights are opened, to decode on the CPU:
// the CPU backend, a GPU backend this binary does not carry, or Metal where the architecture fails its feature gate. False
// where a backend decides residency once the weights are open.
func decodesOnCPUBeforeLoad(cfg *Config, opts Options) bool {
	be := opts.Backend
	return be == "" || be == "cpu" || !slices.Contains(CompiledBackends(), be) ||
		(be == "metal" && cfg != nil && !buildDemandFor(cfg, opts, 0, 0, false).Resident)
}

// planGIWResidency is a .giw load's decode path on a GPU backend: the bundle opened as Load opens it (mapped, its weights
// file-backed and untouched) but with no resident built, the backend's own pre-build checks asked (Model.plannedDecodePath),
// then closed.
func planGIWResidency(path string, opts Options) (decodePath, unknown string, ctx int) {
	opts.planResidency = true
	m, err := Load(path, opts)
	if err != nil {
		return "", "the .giw does not open: " + err.Error(), 0
	}
	defer m.Close()
	return m.plannedDecodePath()
}

// PlanResidentLoad opens path as Load does with opts (on opts.Backend, so its KV precision resolves as that load's does), builds
// no resident, and returns the backend's own price of the build (ResidencyPricer). why is set, with a zero price, when the load
// would not go resident: the model is not eligible, or the build declines or refuses it (its reason or error text), or the backend
// cannot price its build. err is the load's own error.
func PlanResidentLoad(path string, opts Options) (p ResidentPrice, why string, err error) {
	opts.planResidency = true
	m, err := Load(path, opts)
	if err != nil {
		return ResidentPrice{}, "", err
	}
	defer m.Close()
	rb, why := m.residencyGate()
	if why != "" {
		return ResidentPrice{}, why, nil
	}
	pr, ok := rb.(ResidencyPricer)
	if !ok {
		return ResidentPrice{}, m.be.Name() + " decides its residency only by building it", nil
	}
	if p, err = pr.PriceResident(m); err != nil {
		if d, ok := errors.AsType[*ResidentDeclineError](err); ok {
			return ResidentPrice{}, d.Reason, nil
		}
		return ResidentPrice{}, err.Error(), nil
	}
	return p, "", nil
}

// GIWHeaderCheck reports whether path is a .giw this build reads, from its header alone: the bundle container, the weights
// format version and a Config that resolves to an architecture. It does not read past the header, so it does not prove the
// bundle loads (a truncated payload or a missing tensor fails only at Load).
func GIWHeaderCheck(path string) error {
	_, _, err := readGIWConfig(path)
	return err
}

// readGIWConfig reads a .giw's Config and baked quant from its header without walking a weight, and refuses a copied-f32 bundle, as Load's .giw branch does
// before guardGIWFit (resolveArchitecture included, which may backfill fields). The mapping touches only the header pages.
func readGIWConfig(path string) (*Config, string, error) {
	data, err := mapGIW(path)
	if err != nil {
		return nil, "", fmt.Errorf("decoder: mmap .giw: %w", err)
	}
	defer func() { _ = unmapGIW(data) }()
	blob, _, err := giw.Read(data)
	if err != nil {
		return nil, "", fmt.Errorf("decoder: parse .giw bundle: %w", err)
	}
	r, cfgJSON, baked, err := readGIWHeadReader(blob)
	if err != nil {
		return nil, "", err
	}
	var cfg Config
	if err := json.Unmarshal(cfgJSON, &cfg); err != nil {
		return nil, "", &SerializeError{Reason: "config json: " + err.Error()}
	}
	if r.OpensCopiedF32() { // a load refuses it, so fit does not say it fits
		return nil, "", fmt.Errorf("%s: %w", filepath.Base(path), errCopiedF32Bundle)
	}
	if _, _, err := resolveArchitecture(&cfg); err != nil {
		return nil, "", &SerializeError{Reason: "arch: " + err.Error()}
	}
	return &cfg, baked, nil
}
