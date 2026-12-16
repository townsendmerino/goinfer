//go:build gpu

package kernels

import (
	"fmt"
	"strings"
	"testing"
)

// TestModelWDecode_refusesQKNormPostRoPE checks that DecodeToken, DecodeTokenFused and DecodeTokenFusedBatched refuse a
// ModelW with QKNormPostRoPE set, before touching a weight: attnBlockInto applies QK-norm before RoPE and fusedLayer applies
// none, so either would run a Hunyuan model in the wrong order with no error.
func TestModelWDecode_refusesQKNormPostRoPE(t *testing.T) {
	c := newOrSkip(t)
	defer c.Close()
	const hidden, nH, nKV, hd, inter = 64, 4, 2, 16, 128
	m := ModelW{QKNormPostRoPE: true} // no weights: a refusal must come first
	x := make([]float32, hidden)
	for _, tc := range []struct {
		name string
		run  func() error
	}{
		{"DecodeToken", func() error {
			_, err := c.DecodeToken(x, m, hidden, nH, nKV, hd, inter, 0, 0, 1e-6, 0.25, false)
			return err
		}},
		{"DecodeTokenFused", func() error {
			_, err := c.DecodeTokenFused(x, m, hidden, nH, nKV, hd, inter, 0, 0, 1e-6, 0.25, false)
			return err
		}},
		{"DecodeTokenFusedBatched", func() error {
			_, err := c.DecodeTokenFusedBatched([][]float32{x, x}, m, hidden, nH, nKV, hd, inter, []int{0, 1}, 0, 1e-6, 0.25, false)
			return err
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := func() (err error) {
				defer func() {
					if r := recover(); r != nil {
						err = fmt.Errorf("panicked: %v", r)
					}
				}()
				return tc.run()
			}()
			if err == nil || !strings.Contains(err.Error(), "QKNormPostRoPE") {
				t.Errorf("%s on a QKNormPostRoPE model: err=%v, want a refusal naming QKNormPostRoPE", tc.name, err)
			}
		})
	}
}
