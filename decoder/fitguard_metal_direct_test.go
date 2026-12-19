package decoder

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// directQ4KFile writes a one-layer llama .gguf with the type mix typeOf gives and returns its path and size.
func directQ4KFile(t *testing.T, typeOf func(layer int, name string) string) (string, int64) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "m.gguf")
	llamaGGUF(t, p, 1, 81, typeOf)
	st, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	return p, st.Size()
}

// TestFitGuard_metalDirectQ4KCountsEachByteOnce: a Metal load of a q4k .gguf straight from the file is priced with the Q4_K
// blocks it slices from the file counted once, as weights, and with the bytes Metal copies counted. The want is worked out here
// from the fixture's shapes. On a machine that reclaims released pages the source term holds no sliced block and stays as it is,
// and a load that is not a Metal resident straight from the file is priced as before.
func TestFitGuard_metalDirectQ4KCountsEachByteOnce(t *testing.T) {
	withFakeMetalCompiled(t)
	machine := &probe.Fake{Workers: 4}
	useProbe(t, machine)

	// llamaGGUF's shapes, as elements: q and o 256x256, k and v 128x256, the three FFN matrices 512x256, the head 64x256.
	const q, kv, ffn, head = 256 * 256, 128 * 256, 512 * 256, 64*256 + 4*64
	q4 := func(n int64) int64 { return n / 256 * 144 }
	q6 := func(n int64) int64 { return n / 256 * 210 }
	for _, c := range []struct {
		name            string
		typeOf          func(int, string) string
		inPlace, copied int64
	}{
		// llama's q and k are un-permuted into the heap, and the v beside them is uploaded with them.
		{"all Q4_K", func(int, string) string { return "Q4_K" }, q4(q + kv + 3*ffn), q4(q+2*kv) + head},
		{"ffn_down Q6_K", func(_ int, n string) string {
			if n == "ffn_down" {
				return "Q6_K"
			}
			return "Q4_K"
		}, q4(q + kv + 2*ffn), q4(q+2*kv) + q6(ffn) + head},
		{"attn_v Q8_0", func(_ int, n string) string {
			if n == "attn_v" {
				return "Q8_0"
			}
			return "Q4_K"
		}, q4(q + 3*ffn), q4(q+kv) + kv + 4*128 + head},
	} {
		t.Run(c.name, func(t *testing.T) {
			path, size := directQ4KFile(t, c.typeOf)
			opts := Options{Backend: "metal", Quant: "q4k", DirectLoad: true, ResidentContext: 64}
			price := func(o Options, reclaims bool) *fitCheck {
				machine.ReclaimsReleased = reclaims
				return fitCheckFor(path, "q4k", quantQ4K, o)
			}
			f := price(opts, false)
			if f.weightBytes <= 0 || f.kvBytes <= 0 {
				t.Fatalf("VOID: weights %d, KV %d", f.weightBytes, f.kvBytes)
			}
			if f.srcFileBytes != size-c.inPlace || f.deviceCopyBytes != c.copied {
				t.Errorf("file term %d, copy %d; want the file less its %d sliced bytes = %d, and %d", f.srcFileBytes, f.deviceCopyBytes, c.inPlace, size-c.inPlace, c.copied)
			}
			// A 64-position context is one pass of 64 rows: 2 bytes a float for two hidden rows, q|k|v, the attention output
			// and three feed-forward rows, and a 4-byte position.
			const prompt = 64 * (2*(2*256+(256+2*128)+256+3*512) + 4)
			if got, want := f.need(), f.weightBytes+f.weightBytes/100+f.kvBytes+prompt+size-c.inPlace+c.copied; got != want {
				t.Errorf("need %d, want %d", got, want)
			}

			inFlight := price(Options{Backend: "cpu", Quant: "q4k", DirectLoad: true, ResidentContext: 64}, true).srcFileBytes
			if f = price(opts, true); f.srcFileBytes != inFlight || f.deviceCopyBytes != c.copied {
				t.Errorf("where pages are reclaimed: file term %d, copy %d; want %d and %d", f.srcFileBytes, f.deviceCopyBytes, inFlight, c.copied)
			}
			sidecar, f32KV := opts, opts
			sidecar.SidecarFor = "metal"
			f32KV.KVPrecision, f32KV.KVQuant = "f32", "f32"
			if f = price(sidecar, false); f.srcFileBytes != size || f.deviceCopyBytes != 0 {
				t.Errorf("a sidecar build: file term %d, copy %d; want %d and 0", f.srcFileBytes, f.deviceCopyBytes, size)
			}
			if f = price(Options{Backend: "cpu", Quant: "q4k", DirectLoad: true}, false); f.srcFileBytes != size || f.deviceCopyBytes != 0 {
				t.Errorf("a CPU load: file term %d, copy %d; want %d and 0", f.srcFileBytes, f.deviceCopyBytes, size)
			}
			// The q4k lane declines an f32 KV: the load decodes on the CPU from the sliced blocks, with nothing copied.
			if f = price(f32KV, false); f.srcFileBytes != size-c.inPlace || f.deviceCopyBytes != 0 {
				t.Errorf("at --kv f32: file term %d, copy %d; want %d and 0", f.srcFileBytes, f.deviceCopyBytes, size-c.inPlace)
			}
		})
	}
}
