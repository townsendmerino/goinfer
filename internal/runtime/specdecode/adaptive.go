package specdecode

import (
	"math"
	"slices"
	"time"
)

// AdaptiveDepth chooses the per-round draft depth from a running estimate of per-position acceptance.
type AdaptiveDepth struct {
	MaxDraft   int       // ceiling on tokens drafted per round (default 8)
	Theta      float64   // marginal cost of one extra verify node, in units of one single-token target step
	Cost       []float64 // optional measured cost curve: Cost[m] is time to verify m rows
	Lambda     float64   // EMA retention for the acceptance estimate (default 0.8)
	ProbeEvery int       // force D>=1 after this many idle (D=0) rounds (default 16; 64 with Cost curve)

	alpha  float64
	idle   int
	inited bool
}

// EnsureAdaptive initializes default fields on a if not already initialized.
func EnsureAdaptive(a *AdaptiveDepth) { a.ensure() }

// SetAlpha overrides a's running acceptance estimate (used by unit tests).
func SetAlpha(a *AdaptiveDepth, alpha float64) { a.alpha = alpha }

// IdleCount returns a's consecutive idle-round count (used by unit tests).
func IdleCount(a *AdaptiveDepth) int { return a.idle }

func (a *AdaptiveDepth) ensure() {
	if a.inited {
		return
	}
	if a.MaxDraft <= 0 {
		a.MaxDraft = 8
	}
	if a.Theta <= 0 || math.IsNaN(a.Theta) {
		a.Theta = DefaultTheta
	}
	if a.Lambda <= 0 || a.Lambda >= 1 {
		a.Lambda = 0.8
	}
	if a.ProbeEvery <= 0 {
		a.ProbeEvery = 16
		if len(a.Cost) > 1 {
			a.ProbeEvery = 64
		}
	}
	a.alpha = 0.9
	a.inited = true
}

// Depth returns how many of the proposedLen drafted tokens to verify this round.
func (a *AdaptiveDepth) Depth(proposedLen int) int {
	a.ensure()
	if proposedLen <= 0 {
		return 0
	}
	maxD := min(proposedLen, a.MaxDraft)
	if a.Theta >= 1 {
		return 0
	}
	if a.idle >= a.ProbeEvery {
		return 1
	}
	if len(a.Cost) > 1 {
		best, bd, e, p := 1.0, 0, 1.0, 1.0
		for d := 1; d <= maxD && d+1 < len(a.Cost); d++ {
			p *= a.alpha
			e += p
			if r := e / a.Cost[d+1]; r > best {
				best, bd = r, d
			}
		}
		return bd
	}
	if a.alpha <= a.Theta {
		return 0
	}
	if a.alpha >= 0.999 {
		return maxD
	}
	d := int(math.Floor(math.Log(a.Theta) / math.Log(a.alpha)))
	if d < 0 {
		d = 0
	}
	return min(d, maxD)
}

// Observe folds this round's realized outcome into the acceptance estimate.
func (a *AdaptiveDepth) Observe(accepted, observed int) {
	a.ensure()
	if observed <= 0 {
		a.idle++
		return
	}
	a.idle = 0
	rate := float64(accepted) / float64(observed)
	a.alpha = a.Lambda*a.alpha + (1-a.Lambda)*rate
}

// Alpha is the current running per-position acceptance estimate (for telemetry).
func (a *AdaptiveDepth) Alpha() float64 { a.ensure(); return a.alpha }

// VerifyCostReporter is an OPTIONAL ResidentForward extension reporting a measured cost curve.
type VerifyCostReporter interface {
	VerifyCost() []float64
}

// DefaultTheta is the fallback marginal verify-node cost (the CPU value).
const DefaultTheta = 0.5

// SequentialVerifyTheta is Theta for a resident whose ForwardN is a loop of single-token forwards.
const SequentialVerifyTheta = 1.02

// ThetaFor returns the measured marginal verify-node cost for a backend.
func ThetaFor(backend string) float64 {
	switch backend {
	case "metal":
		return 0.96
	case "cuda":
		return 0.251
	default:
		return DefaultTheta
	}
}

// SpecMode identifies the active decoding path selected by AdaptivePolicy.
type SpecMode uint8

const (
	// SpecModePlain runs single-token target decode (L=1).
	SpecModePlain SpecMode = iota
	// SpecModeMTP runs k=1 (M=2) built-in MTP speculation.
	SpecModeMTP
	// SpecModeDFlash runs block-drafting speculation (L=K).
	SpecModeDFlash
)

// String returns a short human-readable mode name.
func (m SpecMode) String() string {
	switch m {
	case SpecModePlain:
		return "plain"
	case SpecModeMTP:
		return "mtp"
	case SpecModeDFlash:
		return "dflash"
	default:
		return "unknown"
	}
}

// AdaptiveTokens configures optional model-specific token triggers for dual-drafter routing.
// Zero or negative IDs disable the corresponding trigger.
type AdaptiveTokens struct {
	ToolCallOpen  int
	ToolCallClose int
	ThinkOpen     int
	ThinkClose    int
	CodeFenceIDs  []int
}

func (t AdaptiveTokens) isCodeFence(id int) bool {
	return id > 0 && slices.Contains(t.CodeFenceIDs, id)
}

// AdaptivePolicyConfig tunes dimensionless throughput self-gating (MTP <-> Plain) and
// dual-drafter routing (DFlash <-> MTP <-> Plain). Zero fields take conservative defaults.
type AdaptivePolicyConfig struct {
	HasDFlash    bool
	HasMTP       bool
	EnableL1Gate bool // enable MTP <-> Plain self-gating even when HasDFlash is also true
	Stochastic   bool
	PromptLen    int
	Tokens       AdaptiveTokens
	Now          func() time.Time

	// MTP <-> Plain self-gating parameters.
	MTPWarmupRounds   int                  // initial MTP rounds before calibrating L=1 (default 8)
	MTPEvalRounds     int                  // steady-state MTP evaluation window in rounds (default 8)
	MTPReprobeRounds  int                  // MTP reprobe window in rounds (default 4)
	CalibrateL1Tokens int                  // plain L=1 tokens measured to calibrate tps_l1 (default 6)
	MTPSwitchRatio    float64              // step down MTP -> Plain when tps_mtp < tps_l1*ratio (default 0.98)
	MTPRecoverRatio   float64              // reprobe stays in MTP only when tps_mtp >= tps_l1*ratio (default 1.05)
	MTPLowStreak      int                  // consecutive low windows required in steady-state MTP (default 2)
	PlainReprobeMin   int                  // initial plain tokens before reprobing MTP (default 16)
	PlainReprobeMax   int                  // exponential-backoff cap in plain tokens (default 128)
	Initial           *AdaptiveCalibration // optional prior calibration from the same attached model

	// DFlash <-> MTP/Plain parameters.
	DFlashEvalWindow           int     // non-code DFlash window in rounds (default 6)
	DFlashCodeEvalWindow       int     // fenced-code / tool-call DFlash window (default 8)
	DFlashStochasticEvalWindow int     // stochastic / think DFlash window (default 10)
	DFlashSwitchRatio          float64 // prose DFlash -> fallback ratio (default 0.88)
	DFlashCodeSwitchRatio      float64 // code DFlash -> fallback ratio (default 0.78)
	DFlashStepRatioPrior       float64 // prior DFlash/fallback step-time ratio before fallback is measured
	DFlashReprobeMin           int     // prose fallback steps before reprobing DFlash (default 24)
	DFlashCodeReprobeMin       int     // code/think fallback steps before reprobing DFlash (default 12)
	DFlashReprobeMax           int     // exponential-backoff cap for DFlash reprobe (default 48)
}

// AdaptiveCalibration captures the hardware/model-level L=1 calibration and backoff state
// learned by an AdaptivePolicy so subsequent generations on the same attached target skip
// redundant L=1 calibration bursts and prompt MTP KV resets.
type AdaptiveCalibration struct {
	Calibrated           bool
	L1StepSecs           float64
	Mode                 SpecMode
	PlainReprobeInterval int
	PromptLen            int
}

// AdaptivePolicyStats reports cumulative mode activity and transition counts for one generation.
type AdaptivePolicyStats struct {
	PlainTokens      int
	MTPRounds        int
	DFlashRounds     int
	SwitchesToPlain  int
	SwitchesToMTP    int
	SwitchesToDFlash int
	Reprobes         int
	CalibratedL1TPS  float64
	LastMTPTPS       float64
}

// AdaptivePolicy routes speculative decoding between DFlash, MTP, and plain L=1 using
// dimensionless realized throughput comparisons, token-triggered transitions, hysteresis streaks,
// and exponential reprobe backoff.
type AdaptivePolicy struct {
	cfg     AdaptivePolicyConfig
	now     func() time.Time
	active  SpecMode
	longCtx bool
	l1Gate  bool

	inToolCall  bool
	inCodeFence bool
	inThink     bool

	// DFlash window state.
	dfWinSteps      int
	dfWinToks       int
	dfWinSecs       float64
	dfWindowsPassed int
	dfLowStreak     int
	dfRatioMin      float64
	dfRatioMax      float64

	// MTP EMA and self-gating state.
	mtpEmaAL        float64
	mtpEmaSecs      float64
	mtpHasSecs      bool
	mtpWinRounds    int
	mtpWinToks      int
	mtpWinSecs      float64
	mtpWindowsPass  int
	mtpLowStreak    int
	mtpSinceDFProbe int
	dfReprobeInt    int

	// Plain L=1 calibration and reprobe state.
	l1Calibrated    bool
	calibratingL1   bool
	calL1Toks       int
	calL1Secs       float64
	l1EmaSecs       float64
	l1HasSecs       bool
	plainSinceProbe int
	plainReprobeInt int
	lastMTPTPS      float64
	calibratedL1TPS float64
	stats           AdaptivePolicyStats
}

func sanitizeSecs(dt float64) float64 {
	if math.IsNaN(dt) || math.IsInf(dt, 0) || dt < 1e-6 {
		return 1e-6
	}
	return dt
}

func validPosFloat(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func doubleClamped(iv, minIV, maxIV int) int {
	if iv > maxIV/2 {
		iv = maxIV
	} else {
		iv *= 2
	}
	return min(max(iv, minIV), maxIV)
}

// NewAdaptivePolicy constructs a ready-to-use AdaptivePolicy with defaults filled in.
func NewAdaptivePolicy(cfg AdaptivePolicyConfig) *AdaptivePolicy {
	if !cfg.HasDFlash && !cfg.HasMTP {
		cfg.HasMTP = true
	}
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.MTPWarmupRounds <= 0 {
		cfg.MTPWarmupRounds = 8
	}
	if cfg.MTPEvalRounds <= 0 {
		cfg.MTPEvalRounds = 8
	}
	if cfg.MTPReprobeRounds <= 0 {
		cfg.MTPReprobeRounds = 4
	}
	if cfg.CalibrateL1Tokens <= 0 {
		cfg.CalibrateL1Tokens = 6
	}
	if !validPosFloat(cfg.MTPSwitchRatio) {
		cfg.MTPSwitchRatio = 0.98
	}
	if !validPosFloat(cfg.MTPRecoverRatio) {
		cfg.MTPRecoverRatio = max(1.05, cfg.MTPSwitchRatio)
	}
	if cfg.MTPLowStreak <= 0 {
		cfg.MTPLowStreak = 2
	}
	if cfg.PlainReprobeMin <= 0 {
		cfg.PlainReprobeMin = 16
	}
	if cfg.PlainReprobeMax < cfg.PlainReprobeMin {
		cfg.PlainReprobeMax = max(128, cfg.PlainReprobeMin)
	}
	if cfg.DFlashEvalWindow <= 0 {
		cfg.DFlashEvalWindow = 6
	}
	if cfg.DFlashCodeEvalWindow <= 0 {
		cfg.DFlashCodeEvalWindow = 8
	}
	if cfg.DFlashStochasticEvalWindow <= 0 {
		cfg.DFlashStochasticEvalWindow = 10
	}
	if !validPosFloat(cfg.DFlashSwitchRatio) {
		cfg.DFlashSwitchRatio = 0.88
	}
	if !validPosFloat(cfg.DFlashCodeSwitchRatio) {
		cfg.DFlashCodeSwitchRatio = 0.78
	}
	if cfg.DFlashReprobeMin <= 0 {
		cfg.DFlashReprobeMin = 24
	}
	if cfg.DFlashCodeReprobeMin <= 0 {
		cfg.DFlashCodeReprobeMin = 12
	}
	if cfg.DFlashReprobeMax < cfg.DFlashReprobeMin {
		cfg.DFlashReprobeMax = max(48, cfg.DFlashReprobeMin)
	}

	dfRatioMin, dfRatioMax := 1.10, 3.00
	mtpPriorAL := 1.85
	if cfg.Stochastic {
		mtpPriorAL = 1.70
	}
	if !cfg.HasMTP {
		mtpPriorAL = 1.0
		dfRatioMin = 1.25
		if !validPosFloat(cfg.DFlashStepRatioPrior) {
			cfg.DFlashStepRatioPrior = 1.85
		}
	} else if !validPosFloat(cfg.DFlashStepRatioPrior) {
		cfg.DFlashStepRatioPrior = 1.35
	}

	startMode := SpecModeMTP
	if cfg.HasDFlash {
		startMode = SpecModeDFlash
	}

	p := &AdaptivePolicy{
		cfg:             cfg,
		now:             cfg.Now,
		active:          startMode,
		longCtx:         cfg.PromptLen > 2048,
		l1Gate:          cfg.EnableL1Gate || !cfg.HasDFlash,
		dfRatioMin:      dfRatioMin,
		dfRatioMax:      dfRatioMax,
		mtpEmaAL:        mtpPriorAL,
		dfReprobeInt:    cfg.DFlashReprobeMin,
		plainReprobeInt: cfg.PlainReprobeMin,
	}
	if init := cfg.Initial; init != nil && init.Calibrated && validPosFloat(init.L1StepSecs) && !cfg.HasDFlash {
		p.l1Calibrated = true
		p.l1HasSecs = true
		p.l1EmaSecs = sanitizeSecs(init.L1StepSecs)
		p.calibratedL1TPS = 1.0 / p.l1EmaSecs
		if init.PlainReprobeInterval > 0 {
			p.plainReprobeInt = min(max(init.PlainReprobeInterval, cfg.PlainReprobeMin), cfg.PlainReprobeMax)
		}
		switch init.Mode {
		case SpecModePlain:
			p.active = SpecModePlain
		case SpecModeMTP:
			p.active = SpecModeMTP
			p.mtpWindowsPass = 1
		}
	}
	return p
}

// Calibration returns the current L=1 calibration and backoff state for cross-generation reuse.
func (p *AdaptivePolicy) Calibration() AdaptiveCalibration {
	mode := p.active
	if mode == SpecModeMTP && p.l1Calibrated && p.mtpWindowsPass == 0 {
		// An unconfirmed reprobe interrupted by EOS/MaxTokens must not flip cached mode to MTP.
		mode = SpecModePlain
	}
	return AdaptiveCalibration{
		Calibrated:           p.l1Calibrated,
		L1StepSecs:           p.l1EmaSecs,
		Mode:                 mode,
		PlainReprobeInterval: p.plainReprobeInt,
		PromptLen:            p.cfg.PromptLen,
	}
}

// Mode returns the currently selected SpecMode.
func (p *AdaptivePolicy) Mode() SpecMode { return p.active }

// Now returns the current timestamp from the policy's injectable clock.
func (p *AdaptivePolicy) Now() time.Time { return p.now() }

// CalibratingL1 reports whether the policy is currently inside its initial L=1 calibration burst.
func (p *AdaptivePolicy) CalibratingL1() bool { return p.calibratingL1 }

// PlainReprobeInterval returns the active plain-token reprobe interval (for telemetry and tests).
func (p *AdaptivePolicy) PlainReprobeInterval() int { return p.plainReprobeInt }

// DFlashReprobeInterval returns the active fallback-step interval before reprobing DFlash.
func (p *AdaptivePolicy) DFlashReprobeInterval() int { return p.dfReprobeInt }

// Stats returns a snapshot of the policy's cumulative counters and calibrated rates.
func (p *AdaptivePolicy) Stats() AdaptivePolicyStats {
	st := p.stats
	st.CalibratedL1TPS = p.calibratedL1TPS
	st.LastMTPTPS = p.lastMTPTPS
	return st
}

// SeedPromptContext initializes think/tool/code-fence state from the prompt tail and seed token.
func (p *AdaptivePolicy) SeedPromptContext(promptTail []int, firstTok int) {
	t := p.cfg.Tokens
	thinking := false
	for _, tok := range promptTail {
		switch {
		case t.ThinkOpen > 0 && tok == t.ThinkOpen:
			thinking = true
		case t.ThinkClose > 0 && tok == t.ThinkClose:
			thinking = false
		}
	}
	if t.ThinkOpen > 0 && firstTok == t.ThinkOpen {
		thinking = true
	} else if t.ThinkClose > 0 && firstTok == t.ThinkClose {
		thinking = false
	}
	p.inThink = thinking
	if t.ToolCallOpen > 0 && firstTok == t.ToolCallOpen {
		p.inToolCall = true
		if p.cfg.HasMTP && p.active == SpecModeDFlash {
			p.active = SpecModeMTP
		}
	} else if t.isCodeFence(firstTok) {
		p.inCodeFence = true
	}
}

type tokenSignals struct {
	toolOpen   bool
	toolClose  bool
	thinkClose bool
	codeOpen   bool
}

func (p *AdaptivePolicy) scanTokens(emitted []int) tokenSignals {
	t := p.cfg.Tokens
	var sig tokenSignals
	for _, tok := range emitted {
		switch {
		case t.ToolCallOpen > 0 && tok == t.ToolCallOpen:
			p.inToolCall = true
			sig.toolOpen = true
		case t.ToolCallClose > 0 && tok == t.ToolCallClose:
			p.inToolCall = false
			sig.toolClose = true
		case t.ThinkOpen > 0 && tok == t.ThinkOpen:
			p.inThink = true
		case t.ThinkClose > 0 && tok == t.ThinkClose:
			p.inThink = false
			sig.thinkClose = true
		case !p.inToolCall && t.isCodeFence(tok):
			p.inCodeFence = !p.inCodeFence
			if p.inCodeFence {
				sig.codeOpen = true
			}
		}
	}
	return sig
}

// ObserveLookup updates token-trigger state for suffix/n-gram lookup emissions without penalizing
// DFlash's throughput window. Returns true when a <tool_call> token switches DFlash to MTP.
func (p *AdaptivePolicy) ObserveLookup(emitted []int) bool {
	sig := p.scanTokens(emitted)
	if sig.toolOpen && p.cfg.HasMTP && p.active == SpecModeDFlash {
		p.switchFromDFlash(false)
		return true
	}
	return false
}

// ObserveDFlash records one DFlash block-verify round and returns true if the policy stepped down
// to MTP (or Plain when no MTP head is attached).
func (p *AdaptivePolicy) ObserveDFlash(emitted []int, stepSecs float64) bool {
	p.stats.DFlashRounds++
	sig := p.scanTokens(emitted)
	if sig.toolOpen && p.cfg.HasMTP {
		p.switchFromDFlash(false)
		return true
	}
	p.dfWinSteps++
	p.dfWinToks += len(emitted)
	p.dfWinSecs += sanitizeSecs(stepSecs)

	codeLike := p.inCodeFence || p.inToolCall || p.inThink
	wideWin := p.cfg.Stochastic || (p.inThink && !p.inToolCall)
	requireStreak := wideWin || p.longCtx

	evalWin, ratio := p.cfg.DFlashEvalWindow, p.cfg.DFlashSwitchRatio
	switch {
	case wideWin:
		evalWin = p.cfg.DFlashStochasticEvalWindow
		if codeLike {
			ratio = p.cfg.DFlashCodeSwitchRatio
		}
	case codeLike:
		evalWin = p.cfg.DFlashCodeEvalWindow
		ratio = p.cfg.DFlashCodeSwitchRatio
	}
	if p.dfWinSteps < evalWin {
		return false
	}

	dfAL := float64(p.dfWinToks) / float64(p.dfWinSteps)
	dfStepSecs := sanitizeSecs(p.dfWinSecs / float64(p.dfWinSteps))
	fbAL, fbSecs, fbMeasured := p.fallbackEstimate()
	timeRatio := p.cfg.DFlashStepRatioPrior
	if fbMeasured {
		timeRatio = min(max(dfStepSecs/fbSecs, p.dfRatioMin), p.dfRatioMax)
	}
	minDFAL := fbAL * timeRatio * ratio
	p.resetDFlashWindow()

	if dfAL < minDFAL {
		if requireStreak {
			p.dfLowStreak++
			if p.dfLowStreak < 2 {
				return false
			}
		}
		p.switchFromDFlash(p.dfWindowsPassed == 0 && fbMeasured)
		return true
	}
	p.dfLowStreak = 0
	p.dfWindowsPassed++
	p.dfReprobeInt = p.dflashMinReprobe()
	return false
}

func (p *AdaptivePolicy) fallbackEstimate() (al, secs float64, measured bool) {
	if p.cfg.HasMTP {
		return p.mtpEmaAL, p.mtpEmaSecs, p.mtpHasSecs
	}
	return 1.0, p.l1EmaSecs, p.l1HasSecs
}

func (p *AdaptivePolicy) dflashMinReprobe() int {
	if (p.inCodeFence || p.inThink) && !p.inToolCall {
		return p.cfg.DFlashCodeReprobeMin
	}
	return p.cfg.DFlashReprobeMin
}

func (p *AdaptivePolicy) resetDFlashWindow() {
	p.dfWinSteps = 0
	p.dfWinToks = 0
	p.dfWinSecs = 0
}

func (p *AdaptivePolicy) resetMTPWindow() {
	p.mtpWinRounds = 0
	p.mtpWinToks = 0
	p.mtpWinSecs = 0
}

func (p *AdaptivePolicy) switchFromDFlash(backoff bool) {
	if p.cfg.HasMTP {
		p.active = SpecModeMTP
		p.stats.SwitchesToMTP++
	} else {
		p.active = SpecModePlain
		p.stats.SwitchesToPlain++
	}
	p.resetDFlashWindow()
	p.resetMTPWindow()
	p.dfWindowsPassed = 0
	p.dfLowStreak = 0
	p.mtpLowStreak = 0
	p.mtpSinceDFProbe = 0
	p.plainSinceProbe = 0
	minIV := p.dflashMinReprobe()
	if backoff {
		p.dfReprobeInt = doubleClamped(p.dfReprobeInt, minIV, p.cfg.DFlashReprobeMax)
	} else {
		p.dfReprobeInt = minIV
	}
}

func (p *AdaptivePolicy) switchToDFlash() {
	p.active = SpecModeDFlash
	p.stats.SwitchesToDFlash++
	p.stats.Reprobes++
	p.resetDFlashWindow()
	p.resetMTPWindow()
	p.dfWindowsPassed = 0
	p.dfLowStreak = 0
	p.mtpLowStreak = 0
	p.mtpSinceDFProbe = 0
	p.plainSinceProbe = 0
}

// ObserveMTP records one MTP k=1 verify round and returns true if the policy switched mode
// (promoting to DFlash, entering L=1 calibration, or stepping down to Plain).
func (p *AdaptivePolicy) ObserveMTP(emitted []int, stepSecs float64) bool {
	p.stats.MTPRounds++
	sig := p.scanTokens(emitted)

	stepAL := min(max(float64(len(emitted)), 1.0), 2.0)
	s := sanitizeSecs(stepSecs)
	p.mtpEmaAL = 0.85*p.mtpEmaAL + 0.15*stepAL
	if p.mtpHasSecs {
		p.mtpEmaSecs = 0.85*p.mtpEmaSecs + 0.15*s
	} else {
		p.mtpEmaSecs = s
		p.mtpHasSecs = true
	}

	if p.cfg.HasDFlash {
		if sig.toolOpen || sig.toolClose {
			p.mtpSinceDFProbe = 0
		} else {
			p.mtpSinceDFProbe++
		}
		if sig.thinkClose || sig.codeOpen {
			p.dfReprobeInt = p.cfg.DFlashReprobeMin
		}
		if !sig.toolOpen && !sig.toolClose &&
			(sig.thinkClose || sig.codeOpen || p.mtpSinceDFProbe >= p.dfReprobeInt) {
			p.switchToDFlash()
			return true
		}
	}
	if !p.l1Gate {
		return false
	}
	return p.evalMTPThroughput(len(emitted), s)
}

func (p *AdaptivePolicy) evalMTPThroughput(emittedLen int, stepSecs float64) bool {
	p.mtpWinRounds++
	p.mtpWinToks += emittedLen
	p.mtpWinSecs += stepSecs

	if !p.l1Calibrated {
		if p.mtpWinRounds < p.cfg.MTPWarmupRounds {
			return false
		}
		p.lastMTPTPS = float64(p.mtpWinToks) / sanitizeSecs(p.mtpWinSecs)
		p.resetMTPWindow()
		p.calibratingL1 = true
		p.calL1Toks = 0
		p.calL1Secs = 0
		p.active = SpecModePlain
		return true
	}

	evalRounds := p.cfg.MTPEvalRounds
	if p.mtpWindowsPass == 0 {
		evalRounds = p.cfg.MTPReprobeRounds
	}
	if p.mtpWinRounds < evalRounds {
		return false
	}

	mtpTPS := float64(p.mtpWinToks) / sanitizeSecs(p.mtpWinSecs)
	p.lastMTPTPS = mtpTPS
	p.resetMTPWindow()
	l1TPS := 1.0 / sanitizeSecs(p.l1EmaSecs)

	threshold := p.cfg.MTPSwitchRatio
	if p.mtpWindowsPass == 0 {
		threshold = p.cfg.MTPRecoverRatio
	}
	if mtpTPS < l1TPS*threshold {
		if p.mtpWindowsPass > 0 {
			p.mtpLowStreak++
			if p.mtpLowStreak < p.cfg.MTPLowStreak {
				return false
			}
		}
		backoff := p.mtpWindowsPass == 0
		p.switchMTPToPlain(backoff)
		return true
	}
	p.mtpLowStreak = 0
	p.mtpWindowsPass++
	p.plainReprobeInt = p.cfg.PlainReprobeMin
	return false
}

func (p *AdaptivePolicy) switchMTPToPlain(backoff bool) {
	p.active = SpecModePlain
	p.stats.SwitchesToPlain++
	p.mtpLowStreak = 0
	p.mtpWindowsPass = 0
	p.plainSinceProbe = 0
	if backoff {
		p.plainReprobeInt = doubleClamped(p.plainReprobeInt, p.cfg.PlainReprobeMin, p.cfg.PlainReprobeMax)
	} else {
		p.plainReprobeInt = p.cfg.PlainReprobeMin
	}
}

// ObservePlain records one plain L=1 decode step and returns true if the policy transitioned back
// to MTP (after L=1 calibration or reprobe timer) or to DFlash (in DFlash+Plain fallback mode).
func (p *AdaptivePolicy) ObservePlain(emitted []int, stepSecs float64) bool {
	n := max(1, len(emitted))
	p.stats.PlainTokens += n
	sig := p.scanTokens(emitted)
	s := sanitizeSecs(stepSecs)

	if p.calibratingL1 {
		p.calL1Toks += n
		p.calL1Secs += s
		if p.calL1Toks < p.cfg.CalibrateL1Tokens {
			return false
		}
		perTok := sanitizeSecs(p.calL1Secs / float64(p.calL1Toks))
		p.l1EmaSecs = perTok
		p.l1HasSecs = true
		p.calibratedL1TPS = 1.0 / perTok
		p.l1Calibrated = true
		p.calibratingL1 = false
		if p.lastMTPTPS < p.calibratedL1TPS*p.cfg.MTPSwitchRatio {
			p.switchMTPToPlain(false)
			return false
		}
		p.active = SpecModeMTP
		p.mtpWindowsPass++
		p.mtpLowStreak = 0
		p.resetMTPWindow()
		return true
	}

	perTok := sanitizeSecs(s / float64(n))
	if p.l1HasSecs {
		p.l1EmaSecs = 0.85*p.l1EmaSecs + 0.15*perTok
	} else {
		p.l1EmaSecs = perTok
		p.l1HasSecs = true
	}

	if p.cfg.HasDFlash && !p.cfg.HasMTP {
		if sig.toolOpen || sig.toolClose {
			p.plainSinceProbe = 0
		} else {
			p.plainSinceProbe += n
		}
		if sig.thinkClose || sig.codeOpen {
			p.dfReprobeInt = p.cfg.DFlashReprobeMin
		}
		if !sig.toolOpen && !sig.toolClose &&
			(sig.thinkClose || sig.codeOpen || p.plainSinceProbe >= p.dfReprobeInt) {
			p.switchToDFlash()
			return true
		}
		return false
	}

	if !p.cfg.HasMTP {
		return false
	}
	p.plainSinceProbe += n
	if p.plainSinceProbe >= p.plainReprobeInt {
		p.active = SpecModeMTP
		p.stats.SwitchesToMTP++
		p.stats.Reprobes++
		p.plainSinceProbe = 0
		p.mtpWindowsPass = 0
		p.mtpLowStreak = 0
		p.resetMTPWindow()
		return true
	}
	return false
}
