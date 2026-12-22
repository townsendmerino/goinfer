package clairic

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
)

// DecodedNumber holds a decoded scalar number and its confidence.
type DecodedNumber struct {
	Value      float64
	IntValue   int64
	IsInt      bool
	Confidence float64
}

// DecodeNumber decodes a 151-wide number logit vector (and optional 10x1000 number_groups logits).
func DecodeNumber(logits []float32, decimals *int, groups *[NumberGroups][GroupClasses]float32) DecodedNumber {
	signLog := logSoftmax(logits[:2])
	expLog := logSoftmax(logits[2 : 2+ExponentClasses])

	expClass := argmaxF64(expLog)
	logProb := expLog[expClass]
	if expClass == 0 {
		return DecodedNumber{IsInt: true, Confidence: math.Exp(logProb)}
	}
	power := expClass - 1 + MinExponent
	kept := NumberDigits
	if decimals != nil {
		kept = power + *decimals + 1
	}
	if kept < 0 {
		return DecodedNumber{IsInt: true, Confidence: math.Exp(logProb)}
	}
	var digitLog [NumberDigits][]float64
	var digits [NumberDigits]int
	for s := range NumberDigits {
		dl := logSoftmax(logits[2+ExponentClasses+s*10 : 2+ExponentClasses+(s+1)*10])
		if s == 0 {
			dl[0] = MaskedLogit
		}
		digitLog[s] = dl
		digits[s] = argmaxF64(dl)
	}
	sign := argmaxF64(signLog)
	kept = min(kept, NumberDigits)
	logProb += signLog[sign]

	if groups == nil {
		for s := range kept {
			logProb += digitLog[s][digits[s]]
		}
		if kept < NumberDigits {
			logProb += roundingLogProb(digitLog[kept], digits[kept] >= 5)
		}
	} else {
		logProb += decodeNumberGroups(digitLog, expClass, kept, groups, &digits)
	}

	return formatDecodedNumber(digits, power, sign == 1, decimals, math.Exp(logProb))
}

func decodeNumberGroups(digitLog [NumberDigits][]float64, expClass, kept int, groups *[NumberGroups][GroupClasses]float32, digits *[NumberDigits]int) float64 {
	power := expClass - 1 + MinExponent
	var groupLog [NumberGroups][]float64
	var groupSlots [NumberGroups][GroupDigits]int
	var present [NumberGroups]bool
	var counted [NumberGroups]bool
	var logProb float64

	for g := range NumberGroups {
		gIdx := GroupLow + g
		anyInside := false
		for p := range GroupDigits {
			slot := power - (gIdx*GroupDigits + (GroupDigits - 1 - p))
			if slot >= 0 && slot < NumberDigits {
				groupSlots[g][p] = slot
				anyInside = true
			} else {
				groupSlots[g][p] = NumberDigits
			}
		}
		present[g] = anyInside
		if !anyInside {
			continue
		}
		scores := make([]float32, GroupClasses)
		for c := range GroupClasses {
			d0, d1, d2 := c/100, (c/10)%10, c%10
			var acc float64
			for p, d := range [3]int{d0, d1, d2} {
				if s := groupSlots[g][p]; s < NumberDigits {
					acc += digitLog[s][d]
				} else if d != 0 {
					acc += MaskedLogit
				}
			}
			scores[c] = float32(acc) + groups[g][c]
		}
		gl := logSoftmax(scores)
		groupLog[g] = gl
		best := argmaxF64(gl)
		for p, d := range [3]int{best / 100, (best / 10) % 10, best % 10} {
			if s := groupSlots[g][p]; s < NumberDigits {
				digits[s] = d
			}
		}
		for p := range GroupDigits {
			if groupSlots[g][p] < kept {
				counted[g] = true
				logProb += gl[best]
				break
			}
		}
	}

	if kept < NumberDigits {
		foundGroup := false
		for g := range NumberGroups {
			if !present[g] {
				continue
			}
			for p := range GroupDigits {
				if groupSlots[g][p] == kept {
					foundGroup = true
					if !counted[g] {
						logProb += groupRoundingLogProb(groupLog[g], p, digits[kept] >= 5)
					}
					break
				}
			}
			if foundGroup {
				break
			}
		}
		if !foundGroup {
			logProb += roundingLogProb(digitLog[kept], digits[kept] >= 5)
		}
	}
	return logProb
}

func roundingLogProb(dl []float64, up bool) float64 {
	lo, hi := 0, 5
	if up {
		lo, hi = 5, 10
	}
	return logSumExpF64(dl[lo:hi])
}

func groupRoundingLogProb(gl []float64, place int, up bool) float64 {
	div := 1
	if place == 0 {
		div = 100
	} else if place == 1 {
		div = 10
	}
	m := math.Inf(-1)
	for c, v := range gl {
		d := (c / div) % 10
		if (up && d >= 5) || (!up && d < 5) {
			if v > m {
				m = v
			}
		}
	}
	var sum float64
	for c, v := range gl {
		d := (c / div) % 10
		if (up && d >= 5) || (!up && d < 5) {
			sum += math.Exp(v - m)
		}
	}
	return m + math.Log(sum)
}

func formatDecodedNumber(digits [NumberDigits]int, power int, neg bool, decimals *int, conf float64) DecodedNumber {
	var b strings.Builder
	for _, d := range digits {
		b.WriteByte(byte('0' + d))
	}
	val, _ := strconv.ParseFloat(fmt.Sprintf("%se%d", b.String(), power-NumberDigits+1), 64)
	if decimals != nil {
		scale := math.Pow10(*decimals)
		val = math.Floor(val*scale+0.5) / scale
	}
	if val == 0 {
		return DecodedNumber{IsInt: true, Confidence: conf}
	}
	if neg {
		val = -val
	}
	if (decimals != nil && *decimals == 0) || (math.Trunc(val) == val && math.Abs(val) < float64(int64(1)<<53)) {
		iv := int64(math.Round(val))
		return DecodedNumber{Value: float64(iv), IntValue: iv, IsInt: true, Confidence: conf}
	}
	return DecodedNumber{Value: val, Confidence: conf}
}

// DecodeDate decodes a 484-wide date logit vector into an ISO-8601 YYYY-MM-DD date and confidence.
func DecodeDate(logits []float32) (string, float64) {
	digitOff := 0
	yearOff := YearDigits * 10
	monthOff := yearOff + YearClasses
	dayOff := monthOff + 12

	classLog := logSoftmax(logits[yearOff:monthOff])
	yearClass := argmaxF64(classLog)
	logProb := classLog[yearClass]
	var year int
	if yearClass < YearOutside {
		year = YearLow + yearClass
	} else {
		var d [YearDigits]int
		var dLogs [YearDigits][]float64
		for p := range YearDigits {
			dLogs[p] = logSoftmax(logits[digitOff+p*10 : digitOff+(p+1)*10])
			d[p] = argmaxF64(dLogs[p])
		}
		if d == [4]int{0, 0, 0, 0} {
			dLogs[3][0] = MaskedLogit
			d[3] = argmaxF64(dLogs[3])
		}
		year = d[0]*1000 + d[1]*100 + d[2]*10 + d[3]
		for p := range YearDigits {
			logProb += dLogs[p][d[p]]
		}
	}

	monthLog := logSoftmax(logits[monthOff:dayOff])
	dayLog := logSoftmax(logits[dayOff : dayOff+31])
	bestScore := math.Inf(-1)
	bestM, bestD := 0, 0
	for m := range 12 {
		dim := daysInMonth(year, m+1)
		for day := range dim {
			s := monthLog[m] + dayLog[day]
			if s > bestScore {
				bestScore = s
				bestM, bestD = m, day
			}
		}
	}
	logProb += bestScore
	return fmt.Sprintf("%04d-%02d-%02d", year, bestM+1, bestD+1), math.Exp(logProb)
}

func daysInMonth(year, month int) int {
	return time.Date(year, time.Month(month+1), 0, 0, 0, 0, 0, time.UTC).Day()
}

// DecodeTime decodes a 144-wide time logit vector into HH:MM or HH:MM:SS and confidence.
func DecodeTime(logits []float32) (string, float64) {
	hLog := logSoftmax(logits[:24])
	mLog := logSoftmax(logits[24:84])
	sLog := logSoftmax(logits[84:144])
	h, m, s := argmaxF64(hLog), argmaxF64(mLog), argmaxF64(sLog)
	conf := math.Exp(hLog[h] + mLog[m] + sLog[s])
	if s == 0 {
		return fmt.Sprintf("%02d:%02d", h, m), conf
	}
	return fmt.Sprintf("%02d:%02d:%02d", h, m, s), conf
}

func argmaxF64(v []float64) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func logSumExpF64(v []float64) float64 {
	m := math.Inf(-1)
	for _, x := range v {
		if x > m {
			m = x
		}
	}
	var sum float64
	for _, x := range v {
		sum += math.Exp(x - m)
	}
	return m + math.Log(sum)
}

func trimmedSpan(text string, offsets [][2]int, first, last int, trim [][2][TrimClasses]float32) (int, int) {
	runes := []rune(text)
	charStart, charEnd := offsets[first][0], offsets[last][1]
	for charStart < offsets[first][1]-1 && charStart < len(runes) && unicode.IsSpace(runes[charStart]) {
		charStart++
	}
	if len(trim) > last {
		tStart := argmaxF32(trim[first][0][:])
		tEnd := argmaxF32(trim[last][1][:])
		s := max(charStart, min(charStart+tStart, offsets[first][1]-1))
		e := min(charEnd, max(charEnd-tEnd, offsets[last][0]+1))
		if s < e {
			charStart, charEnd = s, e
		}
	}
	for charStart < charEnd-1 && charStart < len(runes) && unicode.IsSpace(runes[charStart]) {
		charStart++
	}
	return charStart, charEnd
}

func runeSlice(text string, lo, hi int) string {
	runes := []rune(text)
	lo = max(0, min(lo, len(runes)))
	hi = max(lo, min(hi, len(runes)))
	return string(runes[lo:hi])
}

// DecodeTextSpan picks the highest-scoring (start, length) span from [T][MaxSpan] scores and applies optional trim.
func DecodeTextSpan(scores [][]float32, trim [][2][TrimClasses]float32, text string, offsets [][2]int) (string, [2]int, float64) {
	if len(scores) == 0 || len(offsets) == 0 || text == "" {
		return "", [2]int{}, 0
	}
	bestVal := math.Inf(-1)
	bestT, bestL := 0, 0
	for t, row := range scores {
		for l, v := range row {
			if float64(v) > bestVal {
				bestVal = float64(v)
				bestT, bestL = t, l
			}
		}
	}
	var sumExp float64
	for _, row := range scores {
		for _, v := range row {
			if !math.IsInf(float64(v), -1) {
				sumExp += math.Exp(float64(v) - bestVal)
			}
		}
	}
	conf := 1.0 / sumExp
	last := min(bestT+bestL, len(offsets)-1)
	cs, ce := trimmedSpan(text, offsets, bestT, last, trim)
	return runeSlice(text, cs, ce), [2]int{cs, ce}, conf
}

// DecodeTagSpans decodes BIO tag logits [T][3] (0=O, 1=B, 2=I) into deduplicated spans and joint confidence.
func DecodeTagSpans(tagLogits [][3]float32, trim [][2][TrimClasses]float32, text string, offsets [][2]int) ([]string, [][2]int, float64) {
	const (
		tagBegin  = 1
		tagInside = 2
	)
	var spans [][2]int
	curStart, curEnd := -1, -1
	var logProb float64
	for pos, row := range tagLogits {
		lp := logSoftmax(row[:])
		lbl := argmaxF64(lp)
		logProb += lp[lbl]
		switch {
		case lbl == tagBegin:
			if curStart >= 0 {
				spans = append(spans, [2]int{curStart, curEnd})
			}
			curStart, curEnd = pos, pos
		case lbl == tagInside && curStart >= 0:
			curEnd = pos
		case curStart >= 0:
			spans = append(spans, [2]int{curStart, curEnd})
			curStart = -1
		}
	}
	if curStart >= 0 {
		spans = append(spans, [2]int{curStart, curEnd})
	}
	var values []string
	var charSpans [][2]int
	for _, sp := range spans {
		if sp[0] >= len(offsets) {
			continue
		}
		last := min(sp[1], len(offsets)-1)
		cs, ce := trimmedSpan(text, offsets, sp[0], last, trim)
		s := runeSlice(text, cs, ce)
		if strings.TrimSpace(s) == "" {
			continue
		}
		charSpans = append(charSpans, [2]int{cs, ce})
		if !slices.Contains(values, s) {
			values = append(values, s)
		}
	}
	return values, charSpans, math.Exp(logProb)
}

// EstimatePrediction holds the decoded distribution summary for an estimate field.
type EstimatePrediction struct {
	Value     float64   `json:"value"`
	Mean      float64   `json:"mean"`
	Median    float64   `json:"median"`
	P10       float64   `json:"p10"`
	P90       float64   `json:"p90"`
	Quantiles []float64 `json:"quantiles,omitempty"`
	PBelow    float64   `json:"p_below"`
	PAbove    float64   `json:"p_above"`
}

// DecodeEstimate decodes bin logits, sub-bin offsets, and 2-way overflow logits over [low, high].
func DecodeEstimate(logits, offsets []float32, overflow [2]float32, low, high float64, scale string, step float64) EstimatePrediction {
	bins := len(logits)
	lp := logSoftmax(logits)
	probs := make([]float64, bins)
	cdf := make([]float64, bins)
	var cum float64
	for i, v := range lp {
		p := math.Exp(v)
		probs[i] = p
		cum += p
		cdf[i] = cum
	}
	var mean, unitMean float64
	for i, p := range probs {
		shift := float64(sigmoidf(offsets[i]))
		center := (float64(i) + shift) / float64(bins)
		unitMean += p * center
		mean += p * fromUnit(center, low, high, scale)
	}
	quantiles := make([]float64, 99)
	for q := 1; q <= 99; q++ {
		u := quantileFromCDF(cdf, probs, float64(q)/100.0, bins)
		val := fromUnit(u, low, high, scale)
		if step > 0 {
			val = snapToStep(val, step, low, high)
		}
		quantiles[q-1] = val
	}
	val := mean
	if scale == "log" {
		val = fromUnit(unitMean, low, high, scale)
	}
	if step > 0 {
		val = snapToStep(mean, step, low, high)
	}
	ov := logSoftmax([]float32{0, overflow[0], overflow[1]})
	return EstimatePrediction{
		Value:     val,
		Mean:      mean,
		Median:    quantiles[49],
		P10:       quantiles[9],
		P90:       quantiles[89],
		Quantiles: quantiles,
		PBelow:    math.Exp(ov[1]),
		PAbove:    math.Exp(ov[2]),
	}
}

func fromUnit(u, low, high float64, scale string) float64 {
	if scale == "log" && low > 0 && high > low {
		return low * math.Pow(high/low, u)
	}
	return low + u*(high-low)
}

func quantileFromCDF(cdf, probs []float64, frac float64, bins int) float64 {
	idx := 0
	for idx < bins-1 && cdf[idx] < frac {
		idx++
	}
	prev := 0.0
	if idx > 0 {
		prev = cdf[idx-1]
	}
	inside := 0.5
	if probs[idx] > 0 {
		inside = min(1.0, max(0.0, (frac-prev)/probs[idx]))
	}
	return (float64(idx) + inside) / float64(bins)
}

func snapToStep(v, step, low, high float64) float64 {
	snapped := low + math.Round((v-low)/step)*step
	return min(high, max(low, snapped))
}

func argmaxF32(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

var numeralRunRe = regexp.MustCompile(`(?:\.\d+|\d+(?:[,. '\x{00a0}]\d+)*)`)

// CopiedNumber checks the number_pointer head (copy_gate + copy_query span) and copies an overlapping printed numeral
// from text when gate >= 0.5 and gate*prob >= 0.5, matching clairic_runtime/model.py:copied_number.
func CopiedNumber(copyScores [][]float32, copyGate float32, numLogits []float32, text string, offsets [][2]int, decimals *int, readout float64) (DecodedNumber, [2]int, bool) {
	if len(copyScores) == 0 || len(offsets) == 0 || text == "" {
		return DecodedNumber{}, [2]int{}, false
	}
	gate := float64(sigmoidf(copyGate))
	if gate < 0.5 {
		return DecodedNumber{}, [2]int{}, false
	}
	bestVal := math.Inf(-1)
	bestT, bestL := 0, 0
	for t, row := range copyScores {
		for l, v := range row {
			if float64(v) > bestVal {
				bestVal = float64(v)
				bestT, bestL = t, l
			}
		}
	}
	var sumExp float64
	for _, row := range copyScores {
		for _, v := range row {
			if !math.IsInf(float64(v), -1) {
				sumExp += math.Exp(float64(v) - bestVal)
			}
		}
	}
	prob := 1.0 / sumExp
	conf := gate * prob
	if conf < 0.5 || bestT >= len(offsets) {
		return DecodedNumber{}, [2]int{}, false
	}
	last := min(bestT+bestL, len(offsets)-1)
	cs, ce := offsets[bestT][0], offsets[last][1]
	runes := []rune(text)
	for cs < ce && cs < len(runes) && !unicode.IsLetter(runes[cs]) && !unicode.IsDigit(runes[cs]) {
		cs++
	}
	// Find printed numerals overlapping [cs, ce) in rune coordinates.
	byteToRune := make([]int, len(text)+1)
	ri := 0
	for bi := range text {
		byteToRune[bi] = ri
		ri++
	}
	byteToRune[len(text)] = ri

	matches := numeralRunRe.FindAllStringIndex(text, -1)
	bestIdx := -1
	bestDist := math.MaxInt
	for i, loc := range matches {
		rs, re := byteToRune[loc[0]], byteToRune[loc[1]]
		if rs < ce && re > cs {
			d := absInt(rs-cs) + absInt(re-ce)
			if d < bestDist {
				bestDist = d
				bestIdx = i
			}
		}
	}
	if bestIdx < 0 {
		return DecodedNumber{}, [2]int{}, false
	}
	loc := matches[bestIdx]
	printed := text[loc[0]:loc[1]]
	mag, ok := parsePrintedNumeral(printed)
	if !ok {
		return DecodedNumber{}, [2]int{}, false
	}
	signLog := logSoftmax(numLogits[:2])
	expLog := logSoftmax(numLogits[2 : 2+ExponentClasses])
	neg := argmaxF64(signLog) == 1
	wantExp := argmaxF64(expLog)

	// Exponent check unless copy_gate is very confident (>= 0.9).
	if gate < 0.9 && mag > 0 {
		gotExp := int(math.Floor(math.Log10(mag))) - MinExponent + 1
		if gotExp != wantExp {
			return DecodedNumber{}, [2]int{}, false
		}
	}
	val := mag
	if decimals != nil {
		sc := math.Pow10(*decimals)
		val = math.Floor(val*sc+0.5) / sc
	}
	if val == 0 {
		return DecodedNumber{IsInt: true, Confidence: conf}, [2]int{byteToRune[loc[0]], byteToRune[loc[1]]}, true
	}
	if neg {
		val = -val
	}
	// Veto power-of-10 rescaling mismatches (e.g., 482.5 million vs 482500000).
	if readout != 0 && sameSignificantDigits(readout, val) && math.Abs(readout-val) > 1e-9 {
		return DecodedNumber{}, [2]int{}, false
	}
	span := [2]int{byteToRune[loc[0]], byteToRune[loc[1]]}
	if (decimals != nil && *decimals == 0) || (math.Trunc(val) == val && math.Abs(val) < float64(int64(1)<<53)) {
		iv := int64(math.Round(val))
		return DecodedNumber{Value: float64(iv), IntValue: iv, IsInt: true, Confidence: conf}, span, true
	}
	return DecodedNumber{Value: val, Confidence: conf}, span, true
}

func parsePrintedNumeral(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, false
	}
	// Strip spaces/apostrophes used as thousands separators; handle standard US comma thousands.
	cleaned := strings.NewReplacer(" ", "", "\u00a0", "", "'", "").Replace(s)
	if strings.Contains(cleaned, ",") && strings.Contains(cleaned, ".") {
		if strings.LastIndex(cleaned, ",") < strings.LastIndex(cleaned, ".") {
			cleaned = strings.ReplaceAll(cleaned, ",", "")
		} else {
			cleaned = strings.ReplaceAll(cleaned, ".", "")
			cleaned = strings.ReplaceAll(cleaned, ",", ".")
		}
	} else if strings.Count(cleaned, ",") > 1 {
		cleaned = strings.ReplaceAll(cleaned, ",", "")
	} else if strings.Contains(cleaned, ",") {
		parts := strings.Split(cleaned, ",")
		if len(parts[1]) == 3 {
			cleaned = parts[0] + parts[1]
		} else {
			cleaned = parts[0] + "." + parts[1]
		}
	}
	v, err := strconv.ParseFloat(cleaned, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return math.Abs(v), true
}

func sameSignificantDigits(a, b float64) bool {
	sa := strings.TrimRight(strings.ReplaceAll(strconv.FormatFloat(math.Abs(a), 'e', 8, 64)[:10], ".", ""), "0")
	sb := strings.TrimRight(strings.ReplaceAll(strconv.FormatFloat(math.Abs(b), 'e', 8, 64)[:10], ".", ""), "0")
	return sa != "" && sa == sb
}

func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// DecodeSpelledAnswer decodes answer-slot token IDs up to endID (newline) and returns the trimmed string and mean confidence.
func DecodeSpelledAnswer(tok Tokenizer, ids []int, logProbs []float64, endID int) (string, float64) {
	cut := len(ids)
	for i, id := range ids {
		if id == endID {
			cut = i
			break
		}
	}
	if cut == 0 {
		return "", 0
	}
	text, _ := tok.Decode(ids[:cut])
	var sumLP float64
	for i := range cut {
		sumLP += logProbs[i]
	}
	return strings.TrimSpace(text), math.Exp(sumLP / float64(cut))
}
