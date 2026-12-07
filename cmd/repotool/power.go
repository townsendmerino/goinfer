package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

const (
	powerExitOK           = 0
	powerExitUsage        = 2
	powerExitUnresolvable = 3
	powerMeasuredRank     = 3
)

var powerProvenanceRank = map[string]int{
	"cross-build-aa":     6,
	"direct-aa":          5,
	"effective-aa":       4,
	"replicate":          3,
	"model-inference":    2,
	"single-observation": 1,
	"floor-only":         0,
}

// ---------------------------------------------------------------- distributions

func powerNormCDF(x float64) float64 {
	return 0.5 * math.Erfc(-x/math.Sqrt2)
}

// powerZ computes the inverse standard normal CDF (Acklam's rational approximation + 1 Halley refinement).
func powerZ(p float64) float64 {
	if p <= 0 || p >= 1 {
		return math.NaN()
	}
	const (
		a1 = -3.969683028665376e+01
		a2 = 2.209460984245205e+02
		a3 = -2.759285104469687e+02
		a4 = 1.383577518672690e+02
		a5 = -3.066479806614716e+01
		a6 = 2.506628277459239e+00

		b1 = -5.447609879822406e+01
		b2 = 1.615858368580409e+02
		b3 = -1.556989798598866e+02
		b4 = 6.680131188771972e+01
		b5 = -1.328068155288572e+01

		c1 = -7.784894002430293e-03
		c2 = -3.223964580411365e-01
		c3 = -2.400758277161838e+00
		c4 = -2.549732539343734e+00
		c5 = 4.374664141464968e+00
		c6 = 2.938163982698783e+00

		d1 = 7.784695709041462e-03
		d2 = 3.224671290700398e-01
		d3 = 2.445134137142996e+00
		d4 = 3.754408661907416e+00

		pLow  = 0.02425
		pHigh = 1.0 - pLow
	)
	var x float64
	if p < pLow {
		q := math.Sqrt(-2 * math.Log(p))
		x = (((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q + c6) / ((((d1*q+d2)*q+d3)*q+d4)*q + 1)
	} else if p <= pHigh {
		q := p - 0.5
		r := q * q
		x = (((((a1*r+a2)*r+a3)*r+a4)*r+a5)*r + a6) * q / (((((b1*r+b2)*r+b3)*r+b4)*r+b5)*r + 1)
	} else {
		q := math.Sqrt(-2 * math.Log(1-p))
		x = -(((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q + c6) / ((((d1*q+d2)*q+d3)*q+d4)*q + 1)
	}
	// One Halley refinement step to reach full float64 precision.
	e := powerNormCDF(x) - p
	u := e * math.Sqrt(2*math.Pi) * math.Exp(0.5*x*x)
	x -= u / (1 + 0.5*x*u)
	return x
}

func powerBetaCF(a, b, x float64) float64 {
	const tiny, eps = 1e-300, 3e-16
	qab, qap, qam := a+b, a+1.0, a-1.0
	c, d := 1.0, 1.0-qab*x/qap
	if math.Abs(d) <= tiny {
		d = tiny
	}
	d = 1.0 / d
	h := d
	for m := 1; m < 10000; m++ {
		mf := float64(m)
		m2 := 2.0 * mf
		aa := mf * (b - mf) * x / ((qam + m2) * (a + m2))
		d = 1.0 + aa*d
		if math.Abs(d) <= tiny {
			d = tiny
		}
		d = 1.0 / d
		c = 1.0 + aa/c
		if math.Abs(c) <= tiny {
			c = tiny
		}
		h *= d * c
		aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))
		d = 1.0 + aa*d
		if math.Abs(d) <= tiny {
			d = tiny
		}
		d = 1.0 / d
		c = 1.0 + aa/c
		if math.Abs(c) <= tiny {
			c = tiny
		}
		de := d * c
		h *= de
		if math.Abs(de-1.0) < eps {
			break
		}
	}
	return h
}

func powerBetaInc(a, b, x float64) float64 {
	if x <= 0.0 {
		return 0.0
	}
	if x >= 1.0 {
		return 1.0
	}
	lgAB, _ := math.Lgamma(a + b)
	lgA, _ := math.Lgamma(a)
	lgB, _ := math.Lgamma(b)
	lbt := lgAB - lgA - lgB + a*math.Log(x) + b*math.Log1p(-x)
	if x < (a+1.0)/(a+b+2.0) {
		return math.Exp(lbt) * powerBetaCF(a, b, x) / a
	}
	return 1.0 - math.Exp(lbt)*powerBetaCF(b, a, 1.0-x)/b
}

func powerTCDF(t float64, df int) float64 {
	dff := float64(df)
	x := dff / (dff + t*t)
	tail := 0.5 * powerBetaInc(dff/2.0, 0.5, x)
	if t >= 0 {
		return 1.0 - tail
	}
	return tail
}

func powerTPPF(p float64, df int) float64 {
	if p == 0.5 {
		return 0.0
	}
	lo, hi := -1.0, 1.0
	for powerTCDF(lo, df) > p {
		lo *= 2.0
	}
	for powerTCDF(hi, df) < p {
		hi *= 2.0
	}
	for i := 0; i < 200; i++ {
		mid := 0.5 * (lo + hi)
		if powerTCDF(mid, df) < p {
			lo = mid
		} else {
			hi = mid
		}
		if hi-lo < 1e-12 {
			break
		}
	}
	return 0.5 * (lo + hi)
}

func powerNCTSF(c float64, df int, lam float64) float64 {
	const steps = 4000
	dff := float64(df)
	k := dff / 2.0
	lgK, _ := math.Lgamma(k)
	logc := math.Log(2.0) + k*math.Log(k) - lgK
	sdW := 1.0 / math.Sqrt(2.0*dff)
	wmax := 30.0
	if df > 2 {
		wmax = math.Max(1.0+14.0*sdW, 4.0)
	}
	h := wmax / steps
	total := 0.0
	for i := 0; i <= steps; i++ {
		w := float64(i) * h
		var fw float64
		if w == 0.0 {
			if df == 1 {
				fw = math.Exp(logc)
			}
		} else {
			fw = math.Exp(logc + (dff-1.0)*math.Log(w) - dff*w*w/2.0)
		}
		val := powerNormCDF(lam-c*w) * fw
		mult := 2.0
		if i == 0 || i == steps {
			mult = 1.0
		} else if i%2 == 1 {
			mult = 4.0
		}
		total += val * mult
	}
	return total * h / 3.0
}

func powerAt(n int, sd, margin, alpha float64, paired, oneSided bool) float64 {
	var df int
	var se float64
	if paired {
		df = n - 1
		se = sd / math.Sqrt(float64(n))
	} else {
		df = 2*n - 2
		se = sd * math.Sqrt(2.0/float64(n))
	}
	if df < 1 {
		return 0.0
	}
	lam := margin / se
	pCrit := 1.0 - alpha/2.0
	if oneSided {
		pCrit = 1.0 - alpha
	}
	crit := powerTPPF(pCrit, df)
	p := powerNCTSF(crit, df, lam)
	if !oneSided {
		p += 1.0 - powerNCTSF(-crit, df, lam)
	}
	return p
}

func powerNNormal(sd, margin, alpha, power float64, paired, oneSided bool) float64 {
	pCrit := 1.0 - alpha/2.0
	if oneSided {
		pCrit = 1.0 - alpha
	}
	za := powerZ(pCrit)
	zb := powerZ(power)
	n := math.Pow((za+zb)*sd/margin, 2)
	if !paired {
		return 2.0 * n
	}
	return n
}

func powerSolveN(sd, margin, alpha, power float64, paired, oneSided bool, maxN int) (int, float64, bool) {
	nz := powerNNormal(sd, margin, alpha, power, paired, oneSided)
	const loN = 2
	n := max(loN, int(math.Ceil(nz)))
	if maxN > 0 && n > maxN+50 {
		return 0, nz, false
	}
	for n > loN && powerAt(n-1, sd, margin, alpha, paired, oneSided) >= power {
		n--
	}
	for powerAt(n, sd, margin, alpha, paired, oneSided) < power {
		n++
		if maxN > 0 && n > maxN {
			return 0, nz, false
		}
	}
	if maxN > 0 && n > maxN {
		return 0, nz, false
	}
	return n, nz, true
}

func powerMinMarginAt(n int, sd, alpha, power float64, paired, oneSided bool) float64 {
	lo, hi := 0.0, 10.0*sd
	for powerAt(n, sd, hi, alpha, paired, oneSided) < power {
		hi *= 2.0
	}
	for i := 0; i < 80; i++ {
		mid := 0.5 * (lo + hi)
		if powerAt(n, sd, mid, alpha, paired, oneSided) >= power {
			hi = mid
		} else {
			lo = mid
		}
	}
	return hi
}

// ---------------------------------------------------------------- registry

type powerInstrument struct {
	MaxN int `json:"max_n"`
}

type powerSource struct {
	Commit string `json:"commit"`
	Note   string `json:"note"`
	Path   string `json:"path"`
	Line   any    `json:"line"`
	Quote  string `json:"quote"`
}

type powerEntry struct {
	ID         string            `json:"id"`
	Instrument string            `json:"instrument"`
	Cell       map[string]string `json:"cell"`
	Provenance string            `json:"provenance"`
	SD         *float64          `json:"sd"`
	SDKind     string            `json:"sd_kind"`
	Floor      float64           `json:"floor"`
	N          any               `json:"n"`
	Scope      string            `json:"scope"`
	Statistic  string            `json:"statistic"`
	Unit       string            `json:"unit"`
	Estimator  string            `json:"estimator"`
	Values     json.RawMessage   `json:"values"`
	Source     []powerSource     `json:"source"`
}

type powerGap struct {
	Instrument string `json:"instrument"`
}

type powerRegistry struct {
	Instruments map[string]powerInstrument `json:"instruments"`
	Entries     []powerEntry               `json:"entries"`
	Gaps        []powerGap                 `json:"gaps"`
}

func powerLoadRegistry(path string) (*powerRegistry, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var reg powerRegistry
	if err := json.Unmarshal(raw, &reg); err != nil {
		return nil, err
	}
	return &reg, nil
}

func powerParseCell(s string) (map[string]string, error) {
	parts := strings.Split(s, "/")
	if len(parts) != 4 || parts[0] == "" || parts[1] == "" || parts[2] == "" || parts[3] == "" {
		return nil, fmt.Errorf("cell must be machine/backend/model/depth, e.g. nobara/cuda/1.5B/d128 (got %q)", s)
	}
	return map[string]string{
		"machine": parts[0],
		"backend": parts[1],
		"model":   parts[2],
		"depth":   parts[3],
	}, nil
}

func powerFmtCell(q map[string]string) string {
	return strings.Join([]string{q["machine"], q["backend"], q["model"], q["depth"]}, "/")
}

func powerMatchCell(entryCell, q map[string]string) (int, bool) {
	spec := 0
	for _, k := range []string{"machine", "backend", "model", "depth"} {
		ev := entryCell[k]
		if ev == "" || ev == "*" {
			continue
		}
		if !strings.EqualFold(ev, q[k]) {
			return 0, false
		}
		spec++
	}
	return spec, true
}

func powerCandidates(reg *powerRegistry, instrument string, cellQ map[string]string, usableOnly bool) []powerEntry {
	type ranked struct {
		measured bool
		rank     int
		spec     int
		sd       float64
		entry    powerEntry
	}
	var list []ranked
	for _, e := range reg.Entries {
		if e.Instrument != instrument {
			continue
		}
		spec, ok := powerMatchCell(e.Cell, cellQ)
		if !ok {
			continue
		}
		if usableOnly && e.SD == nil {
			continue
		}
		rank, ok := powerProvenanceRank[e.Provenance]
		if !ok {
			rank = -1
		}
		sd := 0.0
		if e.SD != nil {
			sd = *e.SD
		}
		list = append(list, ranked{
			measured: rank >= powerMeasuredRank,
			rank:     rank,
			spec:     spec,
			sd:       sd,
			entry:    e,
		})
	}
	sort.SliceStable(list, func(i, j int) bool {
		a, b := list[i], list[j]
		if a.measured != b.measured {
			return a.measured
		}
		if a.rank != b.rank {
			return a.rank > b.rank
		}
		if a.spec != b.spec {
			return a.spec > b.spec
		}
		return a.sd > b.sd
	})
	out := make([]powerEntry, len(list))
	for i, r := range list {
		out[i] = r.entry
	}
	return out
}

func powerLookup(reg *powerRegistry, instrument string, cellQ map[string]string, entryID string) (powerEntry, []powerEntry, error) {
	if _, ok := reg.Instruments[instrument]; !ok {
		var names []string
		for k := range reg.Instruments {
			names = append(names, k)
		}
		sort.Strings(names)
		return powerEntry{}, nil, fmt.Errorf("unknown instrument %q; the registry has: %s", instrument, strings.Join(names, ", "))
	}
	if entryID != "" {
		for _, e := range reg.Entries {
			if e.ID == entryID {
				if e.SD == nil {
					return powerEntry{}, nil, fmt.Errorf("entry %s carries no sd (%s): a floor, not a noise for N", entryID, e.Provenance)
				}
				return e, nil, nil
			}
		}
		return powerEntry{}, nil, fmt.Errorf("no registry entry with id %q", entryID)
	}
	c := powerCandidates(reg, instrument, cellQ, true)
	if len(c) == 0 {
		fl := powerCandidates(reg, instrument, cellQ, false)
		var near []string
		for _, e := range reg.Entries {
			if e.Instrument == instrument {
				near = append(near, e.ID)
				if len(near) == 12 {
					break
				}
			}
		}
		var b strings.Builder
		fmt.Fprintf(&b, "registry miss: no entry with an sd for %s %s", instrument, powerFmtCell(cellQ))
		if len(fl) > 0 {
			ids := make([]string, len(fl))
			for i, e := range fl {
				ids[i] = e.ID
			}
			fmt.Fprintf(&b, "\n  (floor-only entries cover it: %s)", strings.Join(ids, ", "))
		}
		nearStr := "none"
		if len(near) > 0 {
			nearStr = strings.Join(near, ", ")
		}
		fmt.Fprintf(&b, "\n  entries for this instrument: %s", nearStr)
		b.WriteString("\n  pass --sd (and --floor) to supply the noise, and record where it came from")
		for _, g := range reg.Gaps {
			if g.Instrument == instrument {
				b.WriteString("\n  the registry lists this instrument's gaps in noise-registry.md section 7")
				break
			}
		}
		return powerEntry{}, nil, errors.New(b.String())
	}
	return c[0], c[1:], nil
}

func powerEntrySD(e powerEntry, paired bool) (float64, string, error) {
	if e.SD == nil {
		return 0, "", fmt.Errorf("entry %s has no sd", e.ID)
	}
	if paired {
		switch e.SDKind {
		case "paired_log_ratio":
			return *e.SD, "the entry's paired sd", nil
		case "arm_log_level":
			return math.Sqrt2 * (*e.SD), "sqrt(2) x the entry's arm-level sd (independent arms, no common-mode credit)", nil
		}
	} else {
		switch e.SDKind {
		case "arm_log_level":
			return *e.SD, "the entry's arm-level sd", nil
		case "paired_log_ratio":
			return 0, "", fmt.Errorf("entry %s is a paired statistic; an unpaired design needs an arm-level sd (pass --sd), because "+
				"the pairing already removed common-mode noise that two independent arms would carry", e.ID)
		}
	}
	return 0, "", fmt.Errorf("entry %s has sd_kind %q, which power cannot use", e.ID, e.SDKind)
}

func powerRecomputeSD(e powerEntry) (*float64, error) {
	if len(e.Values) == 0 || string(e.Values) == "null" || e.Estimator == "" || e.Estimator == "quoted" || e.Estimator == "log_sd_pct" {
		return nil, nil
	}
	switch e.Estimator {
	case "rms_log_about_0":
		var vals []float64
		if err := json.Unmarshal(e.Values, &vals); err != nil || len(vals) == 0 {
			return nil, err
		}
		sum := 0.0
		for _, v := range vals {
			l := math.Log(v)
			sum += l * l
		}
		r := math.Sqrt(sum / float64(len(vals)))
		return &r, nil
	case "sd_log":
		var vals []float64
		if err := json.Unmarshal(e.Values, &vals); err != nil || len(vals) < 2 {
			return nil, err
		}
		ls := make([]float64, len(vals))
		mean := 0.0
		for i, v := range vals {
			ls[i] = math.Log(v)
			mean += ls[i]
		}
		mean /= float64(len(ls))
		ss := 0.0
		for _, x := range ls {
			ss += (x - mean) * (x - mean)
		}
		r := math.Sqrt(ss / float64(len(ls)-1))
		return &r, nil
	case "pair_diff":
		var pairs [][2]float64
		if err := json.Unmarshal(e.Values, &pairs); err != nil || len(pairs) == 0 {
			return nil, err
		}
		ss := 0.0
		for _, pr := range pairs {
			d := math.Log(pr[0]) - math.Log(pr[1])
			ss += d * d
		}
		r := math.Sqrt(ss / float64(2*len(pairs)))
		return &r, nil
	default:
		return nil, fmt.Errorf("entry %s: unknown estimator %q", e.ID, e.Estimator)
	}
}

func powerFmtSrc(s powerSource) string {
	if s.Commit != "" {
		if s.Note != "" {
			return fmt.Sprintf("commit %s (%s)", s.Commit, s.Note)
		}
		return "commit " + s.Commit
	}
	loc := s.Path
	if s.Line != nil {
		loc += fmt.Sprintf(":%v", s.Line)
	}
	if s.Quote != "" {
		return fmt.Sprintf(`%s "%s"`, loc, s.Quote)
	}
	return loc
}

// ---------------------------------------------------------------- binomial / ece / fidelity / worstcase

type powerStratum struct {
	w float64
	n int
	p float64
}

func powerParseStrata(items []string, defaultP float64) ([]powerStratum, error) {
	var out []powerStratum
	for _, it := range items {
		parts := strings.Split(it, ":")
		if len(parts) != 2 && len(parts) != 3 {
			return nil, fmt.Errorf("--stratum is WEIGHT:N or WEIGHT:N:P (got %q)", it)
		}
		w, err1 := strconv.ParseFloat(parts[0], 64)
		n, err2 := strconv.Atoi(parts[1])
		pk := defaultP
		var err3 error
		if len(parts) == 3 {
			pk, err3 = strconv.ParseFloat(parts[2], 64)
		}
		if err1 != nil || err2 != nil || err3 != nil || w <= 0 || n <= 0 || pk <= 0 || pk >= 1 {
			return nil, fmt.Errorf("--stratum %q: weight and n must be > 0 and p in (0, 1)", it)
		}
		out = append(out, powerStratum{w: w, n: n, p: pk})
	}
	return out, nil
}

func powerBinomialSE(p float64, n int) float64 {
	return math.Sqrt(p * (1 - p) / float64(n))
}

func powerStratifiedSE(strata []powerStratum) float64 {
	tw := 0.0
	for _, s := range strata {
		tw += s.w
	}
	sum := 0.0
	for _, s := range strata {
		wt := s.w / tw
		sum += wt * wt * s.p * (1 - s.p) / float64(s.n)
	}
	return math.Sqrt(sum)
}

func powerBinomialN(p, halfWidth float64, conf *float64) int {
	zz := 1.0
	if conf != nil {
		zz = powerZ(0.5 + *conf/2)
	}
	return int(math.Ceil(zz*zz*p*(1-p)/(halfWidth*halfWidth) - 1e-9))
}

func powerECEFloor(p float64, bins, n int) float64 {
	return math.Sqrt(2.0/math.Pi) * math.Sqrt(float64(bins)*p*(1-p)/float64(n))
}

func powerECESDBounds(p float64, n int) (float64, float64) {
	v := p * (1 - p) / float64(n)
	return math.Sqrt((1 - 2.0/math.Pi) * v), math.Sqrt(v)
}

func powerECEN(p float64, bins int, floor float64) int {
	return int(math.Ceil(2.0*float64(bins)*p*(1-p)/(math.Pi*floor*floor) - 1e-9))
}

func powerStdev(xs []float64) float64 {
	mean := 0.0
	for _, x := range xs {
		mean += x
	}
	mean /= float64(len(xs))
	ss := 0.0
	for _, x := range xs {
		ss += (x - mean) * (x - mean)
	}
	return math.Sqrt(ss / float64(len(xs)-1))
}

func powerFidelitySpreads(path string) (agreeSD, klCV float64, nPrompts int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, 0, err
	}
	defer f.Close()
	type posVal struct {
		agree float64
		kl    float64
	}
	type pairKey struct {
		cell   string
		prompt string
	}
	type armPair struct {
		candidate []posVal
		exact     []posVal
	}
	per := make(map[pairKey]*armPair)
	var order []pairKey
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var r struct {
			Cell   string  `json:"cell"`
			Prompt string  `json:"prompt"`
			Arm    string  `json:"arm"`
			Agree  bool    `json:"agree"`
			KL     float64 `json:"kl"`
		}
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			return 0, 0, 0, err
		}
		k := pairKey{cell: r.Cell, prompt: r.Prompt}
		ap, ok := per[k]
		if !ok {
			ap = &armPair{}
			per[k] = ap
			order = append(order, k)
		}
		ag := 0.0
		if r.Agree {
			ag = 1.0
		}
		pv := posVal{agree: ag, kl: r.KL}
		if r.Arm == "candidate" {
			ap.candidate = append(ap.candidate, pv)
		} else if r.Arm == "exact" {
			ap.exact = append(ap.exact, pv)
		}
	}
	var dag, kc, ke []float64
	for _, k := range order {
		d := per[k]
		if len(d.candidate) == 0 || len(d.candidate) != len(d.exact) {
			continue
		}
		n := float64(len(d.candidate))
		var scA, seA, scK, seK float64
		for i := range d.candidate {
			scA += d.candidate[i].agree
			scK += d.candidate[i].kl
			seA += d.exact[i].agree
			seK += d.exact[i].kl
		}
		dag = append(dag, 100.0*(scA/n-seA/n))
		kc = append(kc, scK/n)
		ke = append(ke, seK/n)
	}
	if len(dag) < 2 {
		return 0, 0, 0, fmt.Errorf("%s: fewer than 2 complete prompts", path)
	}
	me, mc := 0.0, 0.0
	for i := range kc {
		mc += kc[i]
		me += ke[i]
	}
	me /= float64(len(ke))
	mc /= float64(len(kc))
	ratio := mc / me
	resid := make([]float64, len(kc))
	for i := range kc {
		resid[i] = kc[i] - ratio*ke[i]
	}
	return powerStdev(dag), powerStdev(resid) / me, len(dag), nil
}

// ---------------------------------------------------------------- subcommands

func powerCmdBinomial(args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("power binomial", flag.ContinueOnError)
	fs.SetOutput(errOut)
	pVal := fs.Float64("p", math.NaN(), "proportion expected (required)")
	hw := fs.Float64("half-width", math.NaN(), "half-width wanted")
	nVal := fs.Int("n", -1, "sample size")
	conf := fs.Float64("conf", 0.95, "two-sided confidence")
	var strata stringSliceFlag
	fs.Var(&strata, "stratum", "W:N[:P] stratum (repeatable)")
	if err := fs.Parse(args); err != nil {
		return powerExitUsage
	}
	if math.IsNaN(*pVal) || *pVal <= 0 || *pVal >= 1 {
		fmt.Fprintln(errOut, "power binomial: --p must be in (0, 1)")
		return powerExitUsage
	}
	zc := powerZ(0.5 + *conf/2)
	if len(strata) > 0 {
		st, err := powerParseStrata(strata, *pVal)
		if err != nil {
			fmt.Fprintf(errOut, "power binomial: %v\n", err)
			return powerExitUsage
		}
		tw := 0.0
		for _, s := range st {
			tw += s.w
		}
		se := powerStratifiedSE(st)
		fmt.Fprintf(out, "weighted proportion over %d strata (weights normalized over %g):\n", len(st), tw)
		for _, s := range st {
			wt := s.w / tw
			sSE := powerBinomialSE(s.p, s.n)
			fmt.Fprintf(out, "  weight %.4f  n %d  p %.3f  stratum SE %.4f  contributes %.4f\n", wt, s.n, s.p, sSE, wt*sSE)
		}
		fmt.Fprintf(out, "SE of the weighted proportion = %.4f (%.2f points); %.0f%% half-width %.4f (%.2f points)\n",
			se, 100*se, 100**conf, zc*se, 100*zc*se)
		return powerExitOK
	}
	if *nVal >= 0 {
		se := powerBinomialSE(*pVal, *nVal)
		fmt.Fprintf(out, "p %.3f, n %d: SE = %.4f (%.2f points); %.0f%% Wald half-width = %.4f (%.2f points)\n",
			*pVal, *nVal, se, 100*se, 100**conf, zc*se, 100*zc*se)
		if float64(*nVal)*math.Min(*pVal, 1-*pVal) < 10 {
			fmt.Fprintln(out, "  warning: n*min(p,1-p) < 10, the Wald approximation is poor here")
		}
		return powerExitOK
	}
	if math.IsNaN(*hw) {
		fmt.Fprintln(errOut, "power binomial: give --half-width, --n or --stratum")
		return powerExitUsage
	}
	n1 := powerBinomialN(*pVal, *hw, nil)
	nc := powerBinomialN(*pVal, *hw, conf)
	fmt.Fprintf(out, "p %.3f, half-width %.4f (%.2f points):\n", *pVal, *hw, 100**hw)
	fmt.Fprintf(out, "  N = %d for it to be one SE (a 68%% interval), which is how the D6a amendment (2852eaa1) read +/-1.5 points\n", n1)
	fmt.Fprintf(out, "  N = %d for it to be the %.0f%% half-width (z = %.3f)\n", nc, 100**conf, zc)
	return powerExitOK
}

func powerCmdECE(args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("power ece", flag.ContinueOnError)
	fs.SetOutput(errOut)
	acc := fs.Float64("acc", math.NaN(), "accuracy / mean confidence (required)")
	bins := fs.Int("bins", 0, "occupied bins (required)")
	nVal := fs.Int("n", -1, "sample size")
	flVal := fs.Float64("floor", math.NaN(), "floor wanted")
	var strata stringSliceFlag
	fs.Var(&strata, "stratum", "W:N[:P] stratum (repeatable)")
	if err := fs.Parse(args); err != nil {
		return powerExitUsage
	}
	if math.IsNaN(*acc) || *acc <= 0 || *acc >= 1 || *bins < 1 {
		fmt.Fprintln(errOut, "power ece: --acc in (0, 1) and --bins >= 1")
		return powerExitUsage
	}
	given := 0
	if *nVal >= 0 {
		given++
	}
	if !math.IsNaN(*flVal) {
		given++
	}
	if len(strata) > 0 {
		given++
	}
	if given != 1 {
		fmt.Fprintln(errOut, "power ece: give exactly one of --n, --floor or --stratum")
		return powerExitUsage
	}
	fmt.Fprintf(out, "approximation: half-normal mean per bin, %d equally filled bins (an upper bound for %d occupied bins), accuracy %.3f\n",
		*bins, *bins, *acc)
	if !math.IsNaN(*flVal) {
		n := powerECEN(*acc, *bins, *flVal)
		fmt.Fprintf(out, "N = %d for the plug-in ECE of a calibrated model to average <= %.4f\n", n, *flVal)
		return powerExitOK
	}
	if len(strata) > 0 {
		st, err := powerParseStrata(strata, *acc)
		if err != nil {
			fmt.Fprintf(errOut, "power ece: %v\n", err)
			return powerExitUsage
		}
		tw := 0.0
		for _, s := range st {
			tw += s.w
		}
		fl, sdVar := 0.0, 0.0
		for _, s := range st {
			wt := s.w / tw
			sfl := powerECEFloor(s.p, *bins, s.n)
			fl += wt * sfl
			sdVar += wt * wt * s.p * (1 - s.p) / float64(s.n)
			fmt.Fprintf(out, "  weight %.4f  n %d  floor %.4f\n", wt, s.n, sfl)
		}
		fmt.Fprintf(out, "combined ECE floor = %.4f; its sd <= %.4f\n", fl, math.Sqrt(sdVar))
		return powerExitOK
	}
	fl := powerECEFloor(*acc, *bins, *nVal)
	lo, hi := powerECESDBounds(*acc, *nVal)
	fmt.Fprintf(out, "n %d: a perfectly calibrated model's plug-in ECE averages %.4f; its sd is %.4f-%.4f\n", *nVal, fl, lo, hi)
	return powerExitOK
}

func powerCmdList(args []string, reg *powerRegistry, out io.Writer) int {
	inst := ""
	if len(args) > 0 {
		inst = args[0]
	}
	for _, e := range reg.Entries {
		if inst != "" && e.Instrument != inst {
			continue
		}
		sdStr := "  -   "
		if e.SD != nil {
			sdStr = fmt.Sprintf("%.4f", *e.SD)
		}
		flStr := "0"
		if e.Floor != 0 {
			flStr = fmt.Sprintf("%.4f", e.Floor)
		}
		nStr := "?"
		if e.N != nil {
			nStr = fmt.Sprintf("%v", e.N)
		}
		cellStr := fmt.Sprintf("%s/%s/%s/%s",
			defaultStar(e.Cell["machine"]), defaultStar(e.Cell["backend"]),
			defaultStar(e.Cell["model"]), defaultStar(e.Cell["depth"]))
		fmt.Fprintf(out, "%-44s %-13s %-34s sd %s floor %-6s n %-4s %s\n",
			e.ID, e.Instrument, cellStr, sdStr, flStr, nStr, e.Provenance)
	}
	return powerExitOK
}

func defaultStar(s string) string {
	if s == "" {
		return "*"
	}
	return s
}

func powerCmdVerify(reg *powerRegistry, out io.Writer) int {
	bad := 0
	for _, e := range reg.Entries {
		r, err := powerRecomputeSD(e)
		if err != nil {
			fmt.Fprintf(out, "%-44s ERROR: %v\n", e.ID, err)
			bad++
			continue
		}
		if r == nil {
			continue
		}
		ok := e.SD != nil && math.Abs(*r-*e.SD) <= 5e-5
		if !ok {
			bad++
		}
		recStr := "None"
		if e.SD != nil {
			recStr = strconv.FormatFloat(*e.SD, 'f', -1, 64)
		}
		tag := "ok"
		if !ok {
			tag = "MISMATCH"
		}
		fmt.Fprintf(out, "%-44s recorded %s recomputed %.5f %s\n", e.ID, recStr, *r, tag)
	}
	fmt.Fprintf(out, "verify: %d mismatch(es)\n", bad)
	if bad == 0 {
		return powerExitOK
	}
	return powerExitUnresolvable
}

func powerCmdFidelity(args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("power fidelity", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fromPos := fs.String("from-positions", "", "fidelity.WritePositions JSONL")
	agreeSD := fs.Float64("agree-sd", math.NaN(), "sd of per-prompt agreement difference (points)")
	klCV := fs.Float64("kl-cv", math.NaN(), "sd of per-prompt KL residual / mean exact KL")
	agreeMargin := fs.Float64("agree-margin", 1.0, "points")
	klMargin := fs.Float64("kl-margin", 0.10, "fraction of exact mean KL")
	alpha := fs.Float64("alpha", 0.05, "one-sided alpha")
	power := fs.Float64("power", 0.80, "target power")
	maxPrompts := fs.Int("max-prompts", 400, "max prompts")
	if err := fs.Parse(args); err != nil {
		return powerExitUsage
	}
	src := "given"
	ag, cv := *agreeSD, *klCV
	if *fromPos != "" {
		var n int
		var err error
		ag, cv, n, err = powerFidelitySpreads(*fromPos)
		if err != nil {
			fmt.Fprintf(errOut, "power fidelity: %v\n", err)
			return powerExitUsage
		}
		src = fmt.Sprintf("estimated from %d prompts in %s (each sd is itself uncertain at that n)", n, *fromPos)
	}
	if math.IsNaN(ag) || math.IsNaN(cv) {
		fmt.Fprintln(out, "power fidelity: pass --from-positions, or both --agree-sd and --kl-cv")
		return powerExitUsage
	}
	fmt.Fprintf(out, "spreads (%s): agreement sd %.3f pts per prompt, KL residual cv %.4f\n", src, ag, cv)
	worst := 0
	allResolved := true
	criteria := []struct {
		name   string
		sd     float64
		margin float64
		unit   string
	}{
		{"agreement", ag, *agreeMargin, "pts"},
		{"KL ratio", cv, *klMargin, ""},
	}
	for _, c := range criteria {
		n, nz, ok := powerSolveN(c.sd, c.margin, *alpha, *power, true, true, *maxPrompts)
		if !ok {
			fmt.Fprintf(out, "  %-10s margin %g%s: cannot resolve within %d prompts (normal N %.0f) — widen the margin only with a reason, or change the instrument\n",
				c.name, c.margin, c.unit, *maxPrompts, nz)
			allResolved = false
		} else {
			fmt.Fprintf(out, "  %-10s margin %g%s: %d prompts (pooled across the gate's cells)\n", c.name, c.margin, c.unit, n)
			if n > worst {
				worst = n
			}
		}
	}
	if allResolved {
		fmt.Fprintf(out, "prompts for the gate: %d pooled (e.g. %d per cell over 5 cells); hard flips use the pooled Poisson bound and add no requirement\n",
			worst, int(math.Ceil(float64(worst)/5.0)))
	}
	return powerExitOK
}

func powerCmdWorstcase(args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("power worstcase", flag.ContinueOnError)
	fs.SetOutput(errOut)
	rate := fs.Float64("rate", math.NaN(), "bad-prompt rate to exclude")
	prompts := fs.Int("prompts", -1, "N all-passing prompts")
	alpha := fs.Float64("alpha", 0.05, "alpha")
	if err := fs.Parse(args); err != nil {
		return powerExitUsage
	}
	hasRate := !math.IsNaN(*rate)
	hasPrompts := *prompts >= 0
	if hasRate == hasPrompts {
		fmt.Fprintln(errOut, "power worstcase: pass exactly one of --rate or --prompts")
		return powerExitUsage
	}
	if hasRate {
		n := int(math.Ceil(math.Log(*alpha) / math.Log(1-*rate)))
		fmt.Fprintf(out, "%d prompts, all passing, exclude a bad-prompt rate >= %g at %.0f%% confidence\n", n, *rate, 100*(1-*alpha))
	} else {
		r := 1 - math.Pow(*alpha, 1.0/float64(*prompts))
		fmt.Fprintf(out, "%d all-passing prompts exclude a bad-prompt rate >= %.3f at %.0f%% confidence\n", *prompts, r, 100*(1-*alpha))
	}
	return powerExitOK
}

func powerCmdGate(args []string, reg *powerRegistry, out, errOut io.Writer) int {
	if len(args) < 2 {
		fmt.Fprintln(errOut, "power: usage: power <instrument> <cell> --bar RATIO [flags...]")
		return powerExitUsage
	}
	instrument, cellStr := args[0], args[1]
	fs := flag.NewFlagSet("power", flag.ContinueOnError)
	fs.SetOutput(errOut)
	bar := fs.Float64("bar", math.NaN(), "ratio the gate must resolve (required)")
	expect := fs.Float64("expect", 1.0, "expected true ratio")
	alpha := fs.Float64("alpha", 0.05, "alpha")
	power := fs.Float64("power", 0.8, "power")
	paired := fs.Bool("paired", false, "paired blocks")
	oneSided := fs.Bool("one-sided", false, "one-sided alpha")
	worstCase := fs.Bool("worst-case", false, "charge the floor twice")
	sdFlag := fs.Float64("sd", math.NaN(), "noise sd in log units")
	floorFlag := fs.Float64("floor", math.NaN(), "non-shrinking floor in log units")
	entryID := fs.String("entry", "", "registry entry id")
	maxNFlag := fs.Int("max-n", -1, "feasible cap")
	if err := fs.Parse(args[2:]); err != nil {
		return powerExitUsage
	}
	if math.IsNaN(*bar) || *bar <= 0 {
		fmt.Fprintln(errOut, "power: --bar must be a positive ratio")
		return powerExitUsage
	}
	if *alpha <= 0 || *alpha >= 1 || *power <= 0 || *power >= 1 || *expect <= 0 {
		fmt.Fprintln(errOut, "power: alpha and power in (0, 1), expect > 0")
		return powerExitUsage
	}
	cellQ, err := powerParseCell(cellStr)
	if err != nil {
		fmt.Fprintf(errOut, "power: %v\n", err)
		return powerExitUsage
	}
	inst, hasInst := reg.Instruments[instrument]
	var sd float64
	var sdNote, unit string
	var floor float64
	var entry *powerEntry
	var others []powerEntry
	if !math.IsNaN(*sdFlag) {
		sd = *sdFlag
		sdNote = "--sd (supplied)"
		if !math.IsNaN(*floorFlag) {
			floor = *floorFlag
		}
		if *paired {
			unit = "one paired block"
		} else {
			unit = "one unit per arm"
		}
	} else {
		e, oth, err := powerLookup(reg, instrument, cellQ, *entryID)
		if err != nil {
			fmt.Fprintf(errOut, "power: %v\n", err)
			return powerExitUsage
		}
		sd, sdNote, err = powerEntrySD(e, *paired)
		if err != nil {
			fmt.Fprintf(errOut, "power: %v\n", err)
			return powerExitUsage
		}
		entry = &e
		others = oth
		floor = e.Floor
		if !math.IsNaN(*floorFlag) {
			floor = *floorFlag
		}
		unit = e.Unit
		if unit == "" {
			unit = "?"
		}
	}
	maxN := 30
	if hasInst && inst.MaxN > 0 {
		maxN = inst.MaxN
	}
	if *maxNFlag >= 0 {
		maxN = *maxNFlag
	}
	delta := math.Abs(math.Log(*expect) - math.Log(*bar))
	charged := floor
	if *worstCase {
		charged = 2.0 * floor
	}
	margin := delta - charged
	side := "two-sided"
	if *oneSided {
		side = "one-sided"
	}
	design := "units per arm (unpaired)"
	if *paired {
		design = "paired blocks"
	}

	fmt.Fprintf(out, "instrument %s, cell %s\n", instrument, powerFmtCell(cellQ))
	if entry != nil {
		fmt.Fprintf(out, "  registry entry: %s [%s]\n", entry.ID, entry.Provenance)
		fmt.Fprintf(out, "    statistic: %s\n", entry.Statistic)
		fmt.Fprintf(out, "    n = %v; %s\n", entry.N, entry.Scope)
		for i, s := range entry.Source {
			if i >= 3 {
				break
			}
			fmt.Fprintf(out, "    source: %s\n", powerFmtSrc(s))
		}
		if len(others) > 0 {
			var parts []string
			for i, o := range others {
				if i >= 4 {
					break
				}
				osd := 0.0
				if o.SD != nil {
					osd = *o.SD
				}
				parts = append(parts, fmt.Sprintf("%s (sd %.4f, %s)", o.ID, osd, o.Provenance))
			}
			fmt.Fprintf(out, "    also covering this cell: %s\n", strings.Join(parts, ", "))
		}
	} else {
		fmt.Fprintln(out, "  noise: supplied on the command line")
	}
	fmt.Fprintf(out, "  sd = %.4f (log units, per %s): %s\n", sd, unit, sdNote)
	wcSuffix := ""
	if *worstCase {
		wcSuffix = "; charged twice (--worst-case)"
	}
	fmt.Fprintf(out, "  floor = %.4f (does not shrink with N)%s\n", floor, wcSuffix)
	fmt.Fprintf(out, "  bar %.4g, expected ratio %.4g: |ln(expect/bar)| = %.4f, margin after the floor = %.4f\n",
		*bar, *expect, delta, margin)
	fmt.Fprintf(out, "  alpha %.3g %s, power %.2f, %s, feasible max N %d\n", *alpha, side, *power, design, maxN)
	if margin <= 0 {
		fmt.Fprintf(out, "CANNOT RESOLVE at any N: the expected ratio sits within the non-shrinking floor (%.4f) of the bar. More runs"+
			" do not help; change the instrument or the design (a floor comes from order / cell effects that pairing or"+
			" counterbalancing inside the pass would re-draw).\n", charged)
		return powerExitUnresolvable
	}
	n, nz, ok := powerSolveN(sd, margin, *alpha, *power, *paired, *oneSided, maxN)
	if !ok {
		mm := powerMinMarginAt(maxN, sd, *alpha, *power, *paired, *oneSided)
		pw := powerAt(maxN, sd, margin, *alpha, *paired, *oneSided)
		dir := 1.0
		if *expect < *bar {
			dir = -1.0
		}
		lim := math.Exp(math.Log(*bar) + (mm+charged)*dir)
		fmt.Fprintf(out, "CANNOT RESOLVE at a feasible N (max N %d; the normal approximation wants %.1f): at N=%d the power is %.2f, and"+
			" the smallest resolvable expected ratio there is %.4f. Change the instrument.\n", maxN, nz, maxN, pw, lim)
		return powerExitUnresolvable
	}
	pw := powerAt(n, sd, margin, *alpha, *paired, *oneSided)
	fmt.Fprintf(out, "N = %d %s (exact t power %.3f; normal approximation %.1f)\n", n, design, pw, nz)
	return powerExitOK
}

func runPower(args []string) int {
	return runPowerWith(args, os.Stdout, os.Stderr)
}

func runPowerWith(args []string, out, errOut io.Writer) int {
	regPath := filepath.Join(ccRepoRoot(), "docs", "measurements", "noise-registry.json")
	var filtered []string
	for i := 0; i < len(args); i++ {
		if args[i] == "--registry" && i+1 < len(args) {
			regPath = args[i+1]
			i++
			continue
		}
		filtered = append(filtered, args[i])
	}
	if len(filtered) == 0 || filtered[0] == "-h" || filtered[0] == "--help" {
		fmt.Fprintln(out, "usage: repotool power [--registry PATH] <binomial|ece|fidelity|worstcase|list|verify|<instrument> <cell> --bar ...>")
		if len(filtered) > 0 {
			return powerExitOK
		}
		return powerExitUsage
	}
	switch filtered[0] {
	case "binomial":
		return powerCmdBinomial(filtered[1:], out, errOut)
	case "ece":
		return powerCmdECE(filtered[1:], out, errOut)
	case "fidelity":
		return powerCmdFidelity(filtered[1:], out, errOut)
	case "worstcase":
		return powerCmdWorstcase(filtered[1:], out, errOut)
	}
	reg, err := powerLoadRegistry(regPath)
	if err != nil {
		fmt.Fprintf(errOut, "power: load registry %s: %v\n", regPath, err)
		return powerExitUsage
	}
	switch filtered[0] {
	case "list":
		return powerCmdList(filtered[1:], reg, out)
	case "verify":
		return powerCmdVerify(reg, out)
	default:
		return powerCmdGate(filtered, reg, out, errOut)
	}
}
