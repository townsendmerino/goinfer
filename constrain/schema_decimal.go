package constrain

import (
	"fmt"
	"math/big"
)

// A number with bounds is written as a plain decimal: no exponent, and no more fraction digits than its node's scale.
// The scale leaves the digits of the larger bound and the fraction decDigits in all, so every value the grammar can
// write near a bound is an integer count of 10^-scale, and two of them never round to one float64: what is inside an
// exclusive bound here is inside it for a reader that parses float64s.

// decDigits is the decimal digits a float64 always tells apart.
const decDigits = 15

// compileNumber compiles a schema of type number. A lenient compile holds it to minimum 0 and to no other bound.
func (c compiler) compileNumber(s map[string]any) (*node, error) {
	n := &node{kind: kNumber}
	if c.lenient {
		if raw, ok := s["minimum"]; ok {
			v, _, err := boundValue(raw, "minimum")
			n.nonNeg = err == nil && v == 0
		}
		return n, nil
	}
	lo, loOpen, err := tighterBound(s, "minimum", "exclusiveMinimum", 1)
	if err != nil {
		return nil, err
	}
	hi, hiOpen, err := tighterBound(s, "maximum", "exclusiveMaximum", -1)
	if err != nil {
		return nil, err
	}
	switch {
	case lo == nil && hi == nil:
		return n, nil
	case hi == nil && lo.Sign() == 0 && !loOpen:
		n.nonNeg = true
		return n, nil
	}
	n.scale = decDigits - 1
	for _, b := range []*big.Rat{lo, hi} {
		if b != nil {
			n.scale = min(n.scale, decDigits-intDigits(b))
		}
	}
	r := &intRange{noLo, noHi}
	if lo != nil {
		if r.lo, err = scaled(lo, n.scale); err != nil {
			return nil, err
		}
		if loOpen {
			r.lo++
		}
	}
	if hi != nil {
		if r.hi, err = scaled(hi, n.scale); err != nil {
			return nil, err
		}
		if hiOpen {
			r.hi--
		}
	}
	if r.lo > r.hi {
		return nil, fmt.Errorf("constrain: the number's bounds admit no value of at most %d digits (from %s to %s)", decDigits, lo.RatString(), hi.RatString())
	}
	n.bounds, n.nonNeg = r, r.lo >= 0
	return n, nil
}

// tighterBound is the tighter of an inclusive and an exclusive bound keyword, nil when s has neither. sign is 1 for
// lower bounds, where the larger is the tighter, and -1 for upper ones.
func tighterBound(s map[string]any, incl, excl string, sign int) (b *big.Rat, open bool, err error) {
	for _, kw := range [...]string{incl, excl} {
		raw, ok := s[kw]
		if !ok {
			continue
		}
		v, ok := ratOf(raw)
		if !ok {
			return nil, false, fmt.Errorf("constrain: %s must be a number within the grammar's range, got %v", kw, raw)
		}
		if b == nil || v.Cmp(b)*sign > 0 || kw == excl && v.Cmp(b) == 0 {
			b, open = v, kw == excl
		}
	}
	return b, open, nil
}

// intDigits is the decimal digits of b's integer part, at least 1.
func intDigits(b *big.Rat) int {
	q := new(big.Int).Quo(b.Num(), b.Denom())
	return len(q.Abs(q).String())
}

// scaled is b in units of 10^-scale. A bound the scale cannot spell exactly is refused.
func scaled(b *big.Rat, scale int) (int64, error) {
	if scale >= 0 {
		v := new(big.Rat).Mul(b, new(big.Rat).SetInt64(int64(pow10(scale))))
		if v.IsInt() {
			return v.Num().Int64(), nil
		}
	}
	return 0, fmt.Errorf("constrain: a number's bounds are supported up to %d digits, those before the larger bound's decimal point and those after either's counted together", decDigits)
}

// decStep checks a bounded number's next byte, the sub-state already advanced past it.
func decStep(f *frame, b byte) bool {
	old, digits := numMag(f), f.cand
	switch {
	case f.num == snExpSign:
		return false
	case b == '.':
		if f.n.scale == 0 {
			return false
		}
	case f.num == snFrac && int(digits) == f.n.scale:
		return false
	default:
		if f.num == snFrac {
			f.cand++
		}
		if old <= maxBound {
			setNumMag(f, old*10+uint64(b-'0'))
		}
	}
	if !f.n.decReachable(f) {
		setNumMag(f, old)
		f.cand = digits
		return false
	}
	return true
}

// decReachable reports that the number spelled so far in f can still end inside n's bounds. The frame keeps the sign
// and the digits as boundStart does, and how many of the digits are after the point in cand.
func (n *node) decReachable(f *frame) bool {
	xlo, xhi, ok := n.bounds.magRange(f.pos == 1)
	if !ok || f.num == snNeg {
		return ok
	}
	w := pow10(n.scale - int(f.cand))
	v := satMul(numMag(f), w)
	// The values ahead are v to v+w-1, and before the point also those of every longer integer part.
	for v <= xhi {
		if v+w-1 >= xlo {
			return true
		}
		if f.num != snInt {
			return false
		}
		v, w = satMul(v, 10), satMul(w, 10)
	}
	return false
}

// outOfBounds reports that v is outside n's bounds, read as the schema states them: a bounded decimal's are one unit
// wider than its range, which leaves an exclusive bound out.
func (n *node) outOfBounds(v float64) bool {
	lo, hi, unit := n.bounds.lo, n.bounds.hi, 1.0
	if !n.intOnly {
		unit = float64(pow10(n.scale))
		if lo != noLo {
			lo--
		}
		if hi != noHi {
			hi++
		}
	}
	return lo != noLo && v < float64(lo)/unit || hi != noHi && v > float64(hi)/unit
}

// pow10 is 10^e, for e from 0 to 18.
func pow10(e int) uint64 {
	p := uint64(1)
	for range e {
		p *= 10
	}
	return p
}

// satMul is a·b, held at 2^62: past every bound, and the sum of two such still fits.
func satMul(a, b uint64) uint64 {
	const most = 1 << 62
	if a != 0 && b > most/a {
		return most
	}
	return min(a*b, most)
}
