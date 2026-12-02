//go:build goinfer_testhooks

package decoder

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"
)

// TestKS9_prefillHash prints a SHA-256 over the bits of the last row's logits of a batched CPU prefill and of one
// decode step after it, which reads every KV row the prefill wrote, for each KS0_MODELS model at each K in KS0_K
// (default 512). It asserts nothing between builds: two binaries built on different aikits are bit-identical on
// this path when their lines agree.
func TestKS9_prefillHash(t *testing.T) {
	ks := ks0Ints(t, "KS0_K", []int{512})
	ks0Each(t, func(t *testing.T, name string, m *Model, prompt func(int) []int) {
		for _, k := range ks {
			ids := prompt(k)
			if !m.canBatchN(len(ids)) {
				t.Fatalf("%s K=%d: the prefill is not batched, so this hash would not cover the batched matmuls", name, k)
			}
			cache := m.NewCache(k + 1)
			pre, err := m.prefillLogits(context.Background(), ids, cache)
			if err != nil {
				t.Fatal(err)
			}
			h := sha256.New()
			add := func(v []float32) {
				var b [4]byte
				for _, x := range v {
					binary.LittleEndian.PutUint32(b[:], math.Float32bits(x))
					h.Write(b[:])
				}
			}
			add(pre)
			step, _, err := m.ForwardCapture(ids[0], cache, nil)
			if err != nil {
				t.Fatal(err)
			}
			add(step)
			fmt.Fprintf(os.Stderr, "KS9 HASH %s K=%d logits=%d %x\n", name, k, len(pre)+len(step), h.Sum(nil))
		}
	})
}
