//go:build darwin

package gpudev

import (
	"os"
	"path/filepath"
	"testing"
)

const archiveTestKernelA = `
#include <metal_stdlib>
using namespace metal;
kernel void scale_add(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * 3.0f + 1.5f;
}
`

const archiveTestKernelB = `
#include <metal_stdlib>
using namespace metal;
kernel void scale_add(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * 5.0f - 2.0f;
}
`

func TestArchiveKey_hashDeterminismAndInvalidation(t *testing.T) {
	base := ArchiveKey{
		DeviceName:      "Apple M1 Pro",
		OSVersion:       "Version 26.7.3 (Build 25G342)",
		LanguageVersion: MSL3_1,
		PreciseMath:     false,
		Macros:          map[string]string{"A": "1", "B": "2"},
		Source:          archiveTestKernelA,
	}
	h0 := base.Hash()
	if len(h0) != 64 {
		t.Fatalf("hash length = %d, want 64 hex chars", len(h0))
	}
	if h1 := base.Hash(); h1 != h0 {
		t.Fatalf("non-deterministic hash: %q vs %q", h0, h1)
	}

	variants := []struct {
		name string
		mod  func(*ArchiveKey)
	}{
		{"device", func(k *ArchiveKey) { k.DeviceName = "Apple M4 Max" }},
		{"os_version", func(k *ArchiveKey) { k.OSVersion = "Version 26.8.0 (Build 25H100)" }},
		{"lang_version", func(k *ArchiveKey) { k.LanguageVersion = (3 << 16) | 2 }},
		{"math_mode", func(k *ArchiveKey) { k.PreciseMath = true }},
		{"macro_val", func(k *ArchiveKey) { k.Macros = map[string]string{"A": "1", "B": "3"} }},
		{"macro_nil", func(k *ArchiveKey) { k.Macros = nil }},
		{"source", func(k *ArchiveKey) { k.Source = archiveTestKernelB }},
	}
	for _, tc := range variants {
		k := base
		tc.mod(&k)
		if got := k.Hash(); got == h0 {
			t.Errorf("changing %s did not change archive hash %q", tc.name, h0)
		}
	}
}

func TestBinaryArchive_roundTripAndExecute(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no Metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()

	if !BinaryArchivesSupported() {
		t.Skip("MTLBinaryArchive unavailable on this OS")
	}
	if v := OSVersionString(); v == "" {
		t.Fatal("OSVersionString returned empty string")
	}

	dir := t.TempDir()

	// Cold build: empty archive must miss, compile, mark dirty, and flush to disk.
	libCold, err := d.CompileLibrary(archiveTestKernelA, MSL3_1)
	if err != nil {
		t.Fatalf("CompileLibrary (cold): %v", err)
	}
	archCold := d.OpenLibraryArchiveIn(dir, archiveTestKernelA, MSL3_1, false)
	if archCold == nil {
		t.Skip("device declined MTLBinaryArchive creation")
	}
	defer archCold.Close()

	// Verify FailOnBinaryArchiveMiss genuinely errors on an empty archive.
	if _, err := d.newComputePipelineFromArchiveOnly(libCold, "scale_add", archCold); err == nil {
		t.Fatal("expected archive miss error on fresh empty archive, got nil")
	}

	pCold, err := d.NewComputePipelineCached(libCold, "scale_add", archCold)
	if err != nil {
		t.Fatalf("NewComputePipelineCached (cold): %v", err)
	}
	if archCold.Hits() != 0 || archCold.Misses() != 1 || !archCold.Dirty() {
		t.Fatalf("cold archive state = hits:%d misses:%d dirty:%v, want 0/1/true",
			archCold.Hits(), archCold.Misses(), archCold.Dirty())
	}
	if err := archCold.Flush(); err != nil {
		t.Fatalf("Flush: %v", err)
	}
	if archCold.Dirty() {
		t.Fatal("archive still dirty after Flush")
	}
	info, err := os.Stat(archCold.Path())
	if err != nil || info.Size() == 0 {
		t.Fatalf("serialized archive missing or empty: err=%v info=%v", err, info)
	}
	archCold.Close()

	// Warm build on a freshly compiled MTLLibrary (simulating a new process):
	// both strict FailOnBinaryArchiveMiss and NewComputePipelineCached must hit.
	libWarm, err := d.CompileLibrary(archiveTestKernelA, MSL3_1)
	if err != nil {
		t.Fatalf("CompileLibrary (warm): %v", err)
	}
	archWarm := d.OpenLibraryArchiveIn(dir, archiveTestKernelA, MSL3_1, false)
	if archWarm == nil {
		t.Fatal("OpenLibraryArchiveIn (warm) returned nil")
	}
	defer archWarm.Close()

	pStrict, err := d.newComputePipelineFromArchiveOnly(libWarm, "scale_add", archWarm)
	if err != nil {
		t.Fatalf("newComputePipelineFromArchiveOnly (warm) missed: %v", err)
	}
	pWarm, err := d.NewComputePipelineCached(libWarm, "scale_add", archWarm)
	if err != nil {
		t.Fatalf("NewComputePipelineCached (warm): %v", err)
	}
	if archWarm.Hits() != 2 || archWarm.Misses() != 0 || archWarm.Dirty() {
		t.Fatalf("warm archive state = hits:%d misses:%d dirty:%v, want 2/0/false",
			archWarm.Hits(), archWarm.Misses(), archWarm.Dirty())
	}

	// Execute cold, strict-archive-hit, and cached-warm pipelines on GPU and compare outputs.
	inData := []float32{-4.0, -0.5, 0.0, 1.25, 7.5, 16.0, 100.0, 0.125}
	inBuf := NewBufferOf(d, inData)
	q := d.NewCommandQueue()

	runAndCheck := func(label string, p Pipeline) {
		t.Helper()
		outBuf := d.NewBufferLen(len(inData))
		q.Run1D(p, len(inData), len(inData), inBuf, outBuf)
		got := outBuf.Floats()
		for i, x := range inData {
			want := x*3.0 + 1.5
			if got[i] != want {
				t.Errorf("%s out[%d] = %v, want %v", label, i, got[i], want)
			}
		}
	}
	runAndCheck("cold", pCold)
	runAndCheck("strict-hit", pStrict)
	runAndCheck("warm-cached", pWarm)
}

func TestBinaryArchive_invalidationSourceAndMathMode(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no Metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()

	if !BinaryArchivesSupported() {
		t.Skip("MTLBinaryArchive unavailable on this OS")
	}

	dir := t.TempDir()

	// Populate archive for KernelA (fast math).
	libA, err := d.CompileLibrary(archiveTestKernelA, MSL3_1)
	if err != nil {
		t.Fatal(err)
	}
	archA := d.OpenLibraryArchiveIn(dir, archiveTestKernelA, MSL3_1, false)
	if archA == nil {
		t.Skip("device declined MTLBinaryArchive creation")
	}
	if _, err := d.NewComputePipelineCached(libA, "scale_add", archA); err != nil {
		t.Fatal(err)
	}
	if err := archA.Flush(); err != nil {
		t.Fatal(err)
	}
	pathA := archA.Path()
	archA.Close()

	// Changed MSL source -> distinct cache path, clean miss and rebuild.
	libB, err := d.CompileLibrary(archiveTestKernelB, MSL3_1)
	if err != nil {
		t.Fatal(err)
	}
	archB := d.OpenLibraryArchiveIn(dir, archiveTestKernelB, MSL3_1, false)
	defer archB.Close()
	if archB.Path() == pathA {
		t.Fatalf("source change produced same archive path %q", pathA)
	}
	pB, err := d.NewComputePipelineCached(libB, "scale_add", archB)
	if err != nil {
		t.Fatalf("NewComputePipelineCached (source B): %v", err)
	}
	if archB.Hits() != 0 || archB.Misses() != 1 {
		t.Fatalf("source B archive hits/misses = %d/%d, want 0/1", archB.Hits(), archB.Misses())
	}
	inBuf := NewBufferOf(d, []float32{2.0, 4.0})
	outBuf := d.NewBufferLen(2)
	d.NewCommandQueue().Run1D(pB, 2, 2, inBuf, outBuf)
	got := outBuf.Floats()
	if got[0] != 8.0 || got[1] != 18.0 {
		t.Fatalf("source B output = %v, want [8 18]", got)
	}

	// Changed math mode (precise=true) -> distinct cache path, clean miss and rebuild.
	libAPrec, err := d.CompileLibraryPrecise(archiveTestKernelA, MSL3_1)
	if err != nil {
		t.Fatal(err)
	}
	archAPrec := d.OpenLibraryArchiveIn(dir, archiveTestKernelA, MSL3_1, true)
	defer archAPrec.Close()
	if archAPrec.Path() == pathA {
		t.Fatalf("math mode change produced same archive path %q", pathA)
	}
	if _, err := d.NewComputePipelineCached(libAPrec, "scale_add", archAPrec); err != nil {
		t.Fatalf("NewComputePipelineCached (precise): %v", err)
	}
	if archAPrec.Hits() != 0 || archAPrec.Misses() != 1 {
		t.Fatalf("precise archive hits/misses = %d/%d, want 0/1", archAPrec.Hits(), archAPrec.Misses())
	}
}

func TestBinaryArchive_corruptFileRecovery(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no Metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()

	if !BinaryArchivesSupported() {
		t.Skip("MTLBinaryArchive unavailable on this OS")
	}

	dir := t.TempDir()
	corruptPath := filepath.Join(dir, "corrupt.metallib")
	if err := os.WriteFile(corruptPath, []byte("not-a-valid-metallib-truncated-garbage"), 0o644); err != nil {
		t.Fatal(err)
	}

	lib, err := d.CompileLibrary(archiveTestKernelA, MSL3_1)
	if err != nil {
		t.Fatal(err)
	}

	arch := d.OpenBinaryArchive(corruptPath)
	if arch == nil {
		t.Skip("device declined MTLBinaryArchive creation")
	}
	defer arch.Close()

	p, err := d.NewComputePipelineCached(lib, "scale_add", arch)
	if err != nil {
		t.Fatalf("NewComputePipelineCached after corrupt archive: %v", err)
	}
	if arch.Hits() != 0 || arch.Misses() != 1 {
		t.Fatalf("after corrupt file: hits/misses = %d/%d, want 0/1", arch.Hits(), arch.Misses())
	}
	if err := arch.Flush(); err != nil {
		t.Fatalf("Flush over recovered archive: %v", err)
	}
	arch.Close()

	// Reopen the repaired file and confirm it now hits cleanly.
	arch2 := d.OpenBinaryArchive(corruptPath)
	if arch2 == nil {
		t.Fatal("reopen repaired archive returned nil")
	}
	defer arch2.Close()
	if _, err := d.newComputePipelineFromArchiveOnly(lib, "scale_add", arch2); err != nil {
		t.Fatalf("repaired archive failed strict hit: %v", err)
	}

	inBuf := NewBufferOf(d, []float32{2.0, -1.0})
	outBuf := d.NewBufferLen(2)
	d.NewCommandQueue().Run1D(p, 2, 2, inBuf, outBuf)
	got := outBuf.Floats()
	if got[0] != 7.5 || got[1] != -1.5 {
		t.Fatalf("output after corrupt recovery = %v, want [7.5 -1.5]", got)
	}
}

const archiveTestTwoKernels = `
#include <metal_stdlib>
using namespace metal;
kernel void k_add(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += 1.0f; }
kernel void k_mul(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] *= 2.0f; }
`

func TestBinaryArchive_incrementalAccumulationAndNoTempLeftover(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no Metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()

	if !BinaryArchivesSupported() {
		t.Skip("MTLBinaryArchive unavailable on this OS")
	}

	dir := t.TempDir()
	lib, err := d.CompileLibrary(archiveTestTwoKernels, MSL3_1)
	if err != nil {
		t.Fatal(err)
	}

	// Session 1: compile k_add only and flush.
	a1 := d.OpenLibraryArchiveIn(dir, archiveTestTwoKernels, MSL3_1, false)
	if a1 == nil {
		t.Skip("device declined MTLBinaryArchive creation")
	}
	if _, err := d.NewComputePipelineCached(lib, "k_add", a1); err != nil {
		t.Fatal(err)
	}
	if err := a1.Flush(); err != nil {
		t.Fatal(err)
	}
	a1.Close()

	// Session 2: k_add hits, k_mul misses and is added to the same archive, then flush.
	a2 := d.OpenLibraryArchiveIn(dir, archiveTestTwoKernels, MSL3_1, false)
	if _, err := d.NewComputePipelineCached(lib, "k_add", a2); err != nil {
		t.Fatal(err)
	}
	if _, err := d.NewComputePipelineCached(lib, "k_mul", a2); err != nil {
		t.Fatal(err)
	}
	if a2.Hits() != 1 || a2.Misses() != 1 || !a2.Dirty() {
		t.Fatalf("session 2 hits/misses/dirty = %d/%d/%v, want 1/1/true", a2.Hits(), a2.Misses(), a2.Dirty())
	}
	if err := a2.Flush(); err != nil {
		t.Fatal(err)
	}
	a2.Close()

	// Session 3: both k_add and k_mul satisfy strict FailOnBinaryArchiveMiss.
	a3 := d.OpenLibraryArchiveIn(dir, archiveTestTwoKernels, MSL3_1, false)
	defer a3.Close()
	for _, fn := range []string{"k_add", "k_mul"} {
		if _, err := d.newComputePipelineFromArchiveOnly(lib, fn, a3); err != nil {
			t.Fatalf("session 3 strict lookup %q failed: %v", fn, err)
		}
	}

	// Atomic rename must leave only the final .metallib file, with no temp files left behind.
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || filepath.Ext(entries[0].Name()) != ".metallib" {
		names := make([]string, len(entries))
		for i, e := range entries {
			names[i] = e.Name()
		}
		t.Fatalf("cache dir entries = %v, want single .metallib file", names)
	}
}

func TestBinaryArchive_ledgerAndRepeatedCreation(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no Metal device: %v", err)
	}
	if !BinaryArchivesSupported() {
		d.ReleaseObjects()
		t.Skip("MTLBinaryArchive unavailable on this OS")
	}

	dir := t.TempDir()
	lib, err := d.CompileLibrary(archiveTestKernelA, MSL3_1)
	if err != nil {
		d.ReleaseObjects()
		t.Fatal(err)
	}

	const reps = 8
	for range reps {
		arch := d.OpenLibraryArchiveIn(dir, archiveTestKernelA, MSL3_1, false)
		if _, err := d.NewComputePipelineCached(lib, "scale_add", arch); err != nil {
			arch.Close()
			d.ReleaseObjects()
			t.Fatal(err)
		}
		if err := arch.Flush(); err != nil {
			arch.Close()
			d.ReleaseObjects()
			t.Fatal(err)
		}
		arch.Close()
	}

	// Ledger tracks only the library + reps pipelines (not the closed BinaryArchive handles).
	if _, objs := d.LedgerLen(); objs != 1+reps {
		t.Errorf("LedgerLen objs = %d, want %d (1 library + %d pipelines)", objs, 1+reps, reps)
	}
	d.ReleaseAll()
	d.ReleaseObjects()
	if a, o := d.LedgerLen(); a != 0 || o != 0 {
		t.Errorf("after ReleaseObjects, LedgerLen = %d/%d, want 0/0", a, o)
	}
}

func TestBinaryArchive_nilFallback(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no Metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()

	lib, err := d.CompileLibrary(archiveTestKernelA, MSL3_1)
	if err != nil {
		t.Fatal(err)
	}
	var nilArch *BinaryArchive
	p, err := d.NewComputePipelineCached(lib, "scale_add", nilArch)
	if err != nil {
		t.Fatalf("nil archive fallback failed: %v", err)
	}
	if err := nilArch.Flush(); err != nil {
		t.Fatalf("nil Flush returned error: %v", err)
	}
	nilArch.Close()

	inBuf := NewBufferOf(d, []float32{1.0})
	outBuf := d.NewBufferLen(1)
	d.NewCommandQueue().Run1D(p, 1, 1, inBuf, outBuf)
	if got := outBuf.Floats()[0]; got != 4.5 {
		t.Fatalf("nil archive fallback output = %v, want 4.5", got)
	}
}
