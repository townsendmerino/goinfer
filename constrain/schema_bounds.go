package constrain

import (
	"encoding/json"
	"fmt"
	"math"
	"strconv"
)

// intRange is an integer node's bounds, inclusive. noLo and noHi stand for an absent bound.
type intRange struct{ lo, hi int64 }

const (
	noLo = math.MinInt64
	noHi = math.MaxInt64
	// maxBound is the largest magnitude a bound may have: a magnitude ten times it still fits a uint64.
	maxBound = 1_000_000_000_000_000_000
	// noMag is an unbounded side of a magnitude interval, and a magnitude saturates below it.
	noMag = math.MaxUint64
)

// numberKeywords reads the numeric bounds of a number or integer schema. An integer takes minimum, maximum,
// exclusiveMinimum and exclusiveMaximum, each at most 10^18 in magnitude; a number takes minimum 0 only, since the
// grammar bounds a fraction by no rule but its sign. A bound of minimum 0 alone is nonNeg, with no range.
func numberKeywords(s map[string]any, intOnly bool) (nonNeg bool, r *intRange, err error) {
	lo, hi := int64(noLo), int64(noHi)
	bounded := false
	for _, kw := range [...]string{"minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"} {
		raw, ok := s[kw]
		if !ok {
			continue
		}
		v, exact, err := boundValue(raw, kw)
		if err != nil {
			return false, nil, err
		}
		if !intOnly {
			if kw != "minimum" || v != 0 {
				return false, nil, fmt.Errorf("constrain: a number takes only minimum:0 (the grammar bounds a fraction by its sign alone), got %s %v; use type integer for other bounds", kw, raw)
			}
			return true, nil, nil
		}
		if math.Abs(v) > maxBound {
			return false, nil, fmt.Errorf("constrain: %s %v is beyond ±10^18, the largest integer bound supported", kw, raw)
		}
		bounded = true
		switch kw {
		case "minimum":
			lo = max(lo, intBound(v, exact, math.Ceil, 0))
		case "exclusiveMinimum":
			lo = max(lo, intBound(v, exact, math.Floor, 1))
		case "maximum":
			hi = min(hi, intBound(v, exact, math.Floor, 0))
		case "exclusiveMaximum":
			hi = min(hi, intBound(v, exact, math.Ceil, -1))
		}
	}
	switch {
	case !bounded:
		return false, nil, nil
	case lo > hi:
		return false, nil, fmt.Errorf("constrain: integer bounds admit no value (minimum %d > maximum %d)", lo, hi)
	case lo == 0 && hi == noHi:
		return true, nil, nil
	}
	return lo >= 0, &intRange{lo, hi}, nil
}

// boundValue is a numeric keyword's value. An integer literal is also returned exactly, so a bound past 2^53 is not
// rounded.
func boundValue(raw any, kw string) (float64, *int64, error) {
	switch v := raw.(type) {
	case json.Number:
		if i, err := strconv.ParseInt(v.String(), 10, 64); err == nil {
			return float64(i), &i, nil
		}
		if f, err := v.Float64(); err == nil {
			return f, nil, nil
		}
	case float64:
		return v, nil, nil
	}
	return 0, nil, fmt.Errorf("constrain: %s must be a number", kw)
}

// intBound is the integer bound a keyword value sets: v rounded, plus step; exact plus step for an integer literal.
func intBound(v float64, exact *int64, round func(float64) float64, step int64) int64 {
	if exact != nil {
		return *exact + step
	}
	return int64(round(v)) + step
}

// magRange is the magnitudes a number of the given sign may take: [xlo, xhi], noMag for no upper end; ok is false
// when there are none.
func (r *intRange) magRange(neg bool) (xlo, xhi uint64, ok bool) {
	lo, hi := r.lo, r.hi
	if neg {
		lo, hi = negBound(hi, noLo), negBound(lo, noHi)
	}
	if hi < 0 {
		return 0, 0, false
	}
	xlo, xhi = uint64(max(lo, 0)), noMag
	if hi != noHi {
		xhi = uint64(hi)
	}
	return xlo, xhi, true
}

// negBound is -b, with an absent bound mapped to the absent bound of the other side.
func negBound(b int64, absent int64) int64 {
	if b == noLo || b == noHi {
		return absent
	}
	return -b
}

// reachable reports that an integer whose digits so far spell mag (sign neg; digits is false before the first) can
// still end inside r. After a leading 0 no digit follows, so the value is mag.
func (r *intRange) reachable(neg, digits bool, mag uint64, zero bool) bool {
	xlo, xhi, ok := r.magRange(neg)
	switch {
	case !ok:
		return false
	case !digits:
		return true // "-": any magnitude in [xlo, xhi] is still ahead
	case zero:
		return xlo == 0
	}
	// The values ahead are mag, then mag·10..mag·10+9, mag·100..mag·100+99, and so on.
	for w := uint64(1); mag <= xhi; w *= 10 {
		if mag+w-1 >= xlo {
			return true
		}
		if mag > maxBound {
			return false
		}
		mag *= 10
	}
	return false
}

// holds reports that the integer spelled so far is inside r.
func (r *intRange) holds(neg bool, mag uint64) bool {
	xlo, xhi, ok := r.magRange(neg)
	return ok && mag >= xlo && mag <= xhi
}

// A bounded integer's frame keeps its sign in pos and its magnitude so far in count and sel, as uint32 halves; the
// magnitude saturates above maxBound·10.
func numMag(f *frame) uint64 { return uint64(uint32(f.count)) | uint64(uint32(f.sel))<<32 }

func setNumMag(f *frame, m uint64) { f.count, f.sel = int(uint32(m)), int(uint32(m>>32)) }

// boundStart checks a bounded integer's first byte against its range; f.num already holds the sub-state it leads to.
func boundStart(f *frame, b byte) bool {
	f.pos = 0
	if b == '-' {
		f.pos = 1
	}
	m := uint64(0)
	if b >= '1' && b <= '9' {
		m = uint64(b - '0')
	}
	setNumMag(f, m)
	return f.n.bounds.reachable(f.pos == 1, b != '-', m, b == '0')
}

// boundDigit checks a bounded integer's next digit against its range, the sub-state already advanced past it.
func boundDigit(f *frame, b byte) bool {
	m := numMag(f)
	if m <= maxBound {
		m = m*10 + uint64(b-'0')
	}
	if !f.n.bounds.reachable(f.pos == 1, true, m, f.num == snZero) {
		return false
	}
	setNumMag(f, m)
	return true
}

// numDone reports that the number in f is complete and, for a bounded integer, inside its range.
func numDone(f *frame) bool {
	return snTerminal(f.num) && (f.n.bounds == nil || f.n.bounds.holds(f.pos == 1, numMag(f)))
}
