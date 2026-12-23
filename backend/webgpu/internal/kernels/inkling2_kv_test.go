//go:build gpu

package kernels

import (
	"math"
	"math/rand"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
)

// halfRNE is the binary16 bit pattern nearest f, ties to even, computed in float64 so it shares nothing with the shader's bit arithmetic.
func halfRNE(f float32) uint16 {
	sign := uint16(math.Float32bits(f)>>16) & 0x8000
	a := math.Abs(float64(f))
	switch {
	case a >= 65520: // halfway between the largest binary16 and 2^16
		return sign | 0x7C00
	case a < 0x1p-14:
		return sign | uint16(math.RoundToEven(a*0x1p24)) // 1024 is the smallest normal's pattern
	}
	_, e := math.Frexp(a)
	return sign | (uint16(e+13)<<10 + uint16(math.RoundToEven(math.Ldexp(a, 11-e)))) // the significand's leading 1 (1024) adds one to the exponent
}

// TestInk2KVStoreF16_roundsToNearest holds the f16 store's K and V bits to halfRNE: ties, the overflow boundary, subnormals and random values
// over the binary16 range. An adapter whose pack2x16float truncates fails here if the store goes back to the builtin.
func TestInk2KVStoreF16_roundsToNearest(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()
	pl, ly, err := compileInk2Pipe(c, "ink2KVStoreF16", wgsl.Ink2KVStoreF16WGSL)
	if err != nil {
		t.Fatal(err)
	}
	k := []float32{
		0, 1, -1, 1 + 0x1p-11, 1 + 3*0x1p-11, -(1 + 0x1p-11), 1 + 0x1.8p-11, 2 - 0x1p-12, // ties to even both ways, above a tie, a carry into the exponent
		65504, 65519, 65520, 65536, 1e6, -1e6, // the largest half, below and at the overflow tie, past it
		0x1p-14, 0x1.ffcp-15, 0x1.ffep-15, 6e-5, 1e-6, 0x1p-24, 0x1p-25, 0x1.8p-25, 1e-9, -3e-8, // the normal boundary, subnormals, the underflow tie
	}
	rng := rand.New(rand.NewSource(16))
	for len(k) < 512 {
		k = append(k, float32(math.Ldexp(rng.NormFloat64(), rng.Intn(36)-22)))
	}
	n, pos := len(k), 1
	v := make([]float32, n)
	for i := range v {
		v[i] = -k[n-1-i]
	}
	kc, vc := c.zbuf((pos+1)*n/2), c.zbuf((pos+1)*n/2)
	if err := c.dispatchI8(pl, ly, (n/2+63)/64, []*wgpu.Buffer{c.sbuf(k), c.sbuf(v), kc, vc}, c.ubuf([]uint32{uint32(n), uint32(pos), 0, 0})); err != nil {
		t.Fatal(err)
	}
	for _, s := range []struct {
		name string
		in   []float32
		buf  *wgpu.Buffer
	}{{"K", k, kc}, {"V", v, vc}} {
		words := c.readWords(s.buf, (pos+1)*n/2)
		for i, w := range words[:pos*n/2] {
			if w != 0 {
				t.Fatalf("%s: word %d of the row before pos is %#x, want it untouched", s.name, i, w)
			}
		}
		bad := 0
		for i, f := range s.in {
			got, want := uint16(words[(pos*n+i)/2]>>(16*(i&1))), halfRNE(f)
			if got != want {
				if bad++; bad <= 5 {
					t.Errorf("%s[%d] = %g stored as %#04x (%g), want %#04x (%g)", s.name, i, f, got, f16to32(got), want, f16to32(want))
				}
			}
		}
		if bad > 0 {
			t.Errorf("%s: %d of %d values are not the nearest half", s.name, bad, n)
		}
	}
}
