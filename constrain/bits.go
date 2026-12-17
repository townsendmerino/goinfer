package constrain

import "math/bits"

// maxProps is the most properties one object, or one variant's alternatives between them, may declare: the width of
// bits256, the value-type mask a frame keeps over them so a mask step's frame copy allocates nothing.
const maxProps = 256

// bits256 is a set of indices below maxProps.
type bits256 [4]uint64

func (b bits256) with(i int) bits256 { b[i>>6] |= 1 << uint(i&63); return b }
func (b bits256) has(i int) bool     { return b[i>>6]&(1<<uint(i&63)) != 0 }
func (b bits256) isZero() bool       { return b[0]|b[1]|b[2]|b[3] == 0 }
func (b bits256) andNot(c bits256) bits256 {
	return bits256{b[0] &^ c[0], b[1] &^ c[1], b[2] &^ c[2], b[3] &^ c[3]}
}

// firstN is the set {0, ..., n-1}.
func firstN(n int) bits256 {
	var b bits256
	for w := range b {
		switch lo := w * 64; {
		case n >= lo+64:
			b[w] = ^uint64(0)
		case n > lo:
			b[w] = 1<<uint(n-lo) - 1
		}
	}
	return b
}

// each calls fn with every index in b, in order.
func (b bits256) each(fn func(i int)) {
	for w, word := range b {
		for ; word != 0; word &= word - 1 {
			fn(w*64 + bits.TrailingZeros64(word))
		}
	}
}
