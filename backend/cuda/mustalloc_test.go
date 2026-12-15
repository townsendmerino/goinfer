//go:build cuda && goinfer_testhooks

package cuda

import (
	"os"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
)

// requireDeviceAndFixture skips a GPU parity test when it cannot run, so it never Fatals in an
// environment that is not a bug. It exists because the CI `cuda` job runs `-tags cuda` with NO
// device and the tiny fixtures are NOT committed (blanket *.safetensors gitignore), and
// crucially decoder.Load(Backend:"cuda") SUCCEEDS with no GPU — it declines residency
// gracefully — so a parity test that just loads and asserts would blow up on the missing
// fixture or the nil resident instead of skipping. The device check must come FIRST: it is the
// one that catches CI (no GPU), before the load can fail on an absent fixture.
func requireDeviceAndFixture(t *testing.T, dir string) {
	t.Helper()
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	// A GPU box that lacks the fixture (some are gitignored) should also skip, not Fatal. config.json is
	// the one file present whenever the fixture is; the weights sit beside it.
	if _, err := os.Stat(dir + "/config.json"); err != nil {
		t.Skipf("no fixture at %s (a fresh clone lacks the gitignored tiny checkpoints, and their skips are expected: docs/measurements/cuda-device-suite-2026-10-18/README.md, \"On a fresh clone\")", dir)
	}
}

// mustAlloc allocates device memory and FAILS THE TEST on error, instead of the
// `buf, _ := gc.Alloc[T](...)` that used to be the norm here.
//
// WHY THIS MATTERS MORE THAN IT LOOKS. A dropped alloc error is how an out-of-memory
// condition disguises itself as a numerics bug. gc.Alloc returns (nil, err) when the card
// is full; drop the err and the nil buffer reads back as ZEROS, so the assertion that
// fires is "cosine 0.000000 — layout/unpack mismatch" while the real cause is a VRAM leak
// saturating the card mid-suite (docs/code-notes/cuda.md#mustAlloc).
//
// The rule this encodes: a RESOURCE failure must say it is a resource failure. Tests may
// legitimately skip when a GPU is absent or too small — but they must never silently
// compute on nothing and report the result as a correctness verdict.
//
// The buffer is freed in a cleanup, which runs before the context's release only when the caller
// registered that release as a cleanup first (a deferred release runs earlier, and the free then fails).
func mustAlloc[T gc.Supported](t testing.TB, cx *gc.Context, n int) *gc.Buffer[T] {
	t.Helper()
	b, err := gc.Alloc[T](cx, n)
	if err != nil {
		t.Fatalf("gc.Alloc[%T](%d) failed: %v — this is a RESOURCE failure (GPU memory exhausted?), "+
			"NOT a kernel/parity bug. Check for stray processes holding the card and re-run.",
			*new(T), n, err)
	}
	if b == nil {
		t.Fatalf("gc.Alloc[%T](%d) returned a nil buffer with no error — reads would silently "+
			"return zeros and surface as a bogus cosine failure", *new(T), n)
	}
	t.Cleanup(func() {
		if err := b.Close(); err != nil {
			t.Logf("freeing a gc.Alloc[%T](%d) buffer: %v (a context released before this cleanup leaks it)", *new(T), n, err)
		}
	})
	return b
}

// mustStream creates a stream or fails loudly. A dropped error here surfaces later as
// "cuda: nil stream" from an unrelated launch, which reads as a kernel problem.
func mustStream(t testing.TB, cx *gc.Context) *gc.Stream {
	t.Helper()
	s, err := cx.NewStream()
	if err != nil {
		t.Fatalf("NewStream failed: %v — a RESOURCE/context failure, not a kernel bug", err)
	}
	return s
}
