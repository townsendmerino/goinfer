//go:build darwin

package gpudev

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	"github.com/ebitengine/purego/objc"
)

var (
	selSetURL                 = objc.RegisterName("setUrl:")
	selFileURLWithPath        = objc.RegisterName("fileURLWithPath:")
	selArrayWithObject        = objc.RegisterName("arrayWithObject:")
	selProcessInfo            = objc.RegisterName("processInfo")
	selOSVersionString        = objc.RegisterName("operatingSystemVersionString")
	selNewBinaryArchive       = objc.RegisterName("newBinaryArchiveWithDescriptor:error:")
	selAddComputePipelineDesc = objc.RegisterName("addComputePipelineFunctionsWithDescriptor:error:")
	selSerializeToURL         = objc.RegisterName("serializeToURL:error:")
	selSetComputeFunction     = objc.RegisterName("setComputeFunction:")
	selSetBinaryArchives      = objc.RegisterName("setBinaryArchives:")
	selNewPipelineDesc        = objc.RegisterName("newComputePipelineStateWithDescriptor:options:reflection:error:")
)

const (
	mtlPipelineOptionNone                    uintptr = 0
	mtlPipelineOptionFailOnBinaryArchiveMiss uintptr = 1 << 2
	archiveFormatVersion                             = "goinfer-metal-archive-v1"
)

var (
	osVersionOnce sync.Once
	osVersionStr  string
	archiveTmpSeq atomic.Uint64
)

// withAutoreleasePool runs fn on a pinned OS thread inside a local NSAutoreleasePool.
// Callers that already hold a pin and outer pool nest safely.
func withAutoreleasePool(fn func()) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := objc.ID(objc.GetClass("NSAutoreleasePool")).Send(selAlloc).Send(selInit)
	defer pool.Send(selDrain)
	fn()
}

// fileURL wraps a filesystem path as an autoreleased NSURL. Must be called inside an autorelease pool.
func fileURL(path string) objc.ID {
	if path == "" {
		return 0
	}
	cls := objc.GetClass("NSURL")
	if cls == 0 {
		return 0
	}
	return objc.ID(cls).Send(selFileURLWithPath, nsString(path))
}

// OSVersionString returns the host macOS version and build identifier used to key
// compiled Metal binary archives across OS and driver updates.
func OSVersionString() string {
	osVersionOnce.Do(func() {
		withAutoreleasePool(func() {
			if cls := objc.GetClass("NSProcessInfo"); cls != 0 {
				if pi := objc.ID(cls).Send(selProcessInfo); pi != 0 {
					osVersionStr = goString(pi.Send(selOSVersionString))
				}
			}
		})
		if osVersionStr == "" {
			if v, err := syscall.Sysctl("kern.osversion"); err == nil {
				osVersionStr = v
			}
		}
	})
	return osVersionStr
}

// BinaryArchivesSupported reports whether this OS exposes MTLBinaryArchive (macOS 11+).
func BinaryArchivesSupported() bool {
	loadMetal()
	return objc.GetClass("MTLBinaryArchiveDescriptor") != 0 &&
		objc.GetClass("MTLComputePipelineDescriptor") != 0
}

// DefaultArchiveDir returns the per-user cache directory for Metal binary archives.
func DefaultArchiveDir() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "goinfer", "metal-archives"), nil
}

// ArchiveKey identifies the compilation inputs that determine a binary archive's pipelines.
type ArchiveKey struct {
	DeviceName      string
	OSVersion       string
	LanguageVersion uint
	PreciseMath     bool
	Macros          map[string]string
	Source          string
}

// Hash returns the lowercase hex SHA-256 digest of all key fields and the archive format version.
func (k ArchiveKey) Hash() string {
	h := sha256.New()
	var buf [8]byte
	writeU64 := func(v uint64) {
		binary.BigEndian.PutUint64(buf[:], v)
		h.Write(buf[:])
	}
	writeStr := func(s string) {
		writeU64(uint64(len(s)))
		h.Write([]byte(s))
	}
	writeStr(archiveFormatVersion)
	writeStr(k.DeviceName)
	writeStr(k.OSVersion)
	writeU64(uint64(k.LanguageVersion))
	if k.PreciseMath {
		h.Write([]byte{1})
	} else {
		h.Write([]byte{0})
	}
	keys := slices.Sorted(maps.Keys(k.Macros))
	writeU64(uint64(len(keys)))
	for _, mk := range keys {
		writeStr(mk)
		writeStr(k.Macros[mk])
	}
	writeStr(k.Source)
	return hex.EncodeToString(h.Sum(nil))
}

// BinaryArchive wraps a +1-owned MTLBinaryArchive backed by a file on disk.
// A nil receiver is valid: Flush and Close are no-ops, and NewComputePipelineCached
// falls back to uncached compilation. Safe for concurrent use.
type BinaryArchive struct {
	mu     sync.Mutex
	d      *Device
	id     objc.ID
	path   string
	dirty  bool
	hits   int
	misses int
}

// OpenBinaryArchive loads an existing binary archive from path or creates an empty one
// targeted at path. A corrupt or incompatible file at path is removed and replaced with
// a fresh empty archive. Returns nil if binary archives are unavailable on this device.
// Callers own the returned archive and must call Close when pipeline creation finishes.
func (d *Device) OpenBinaryArchive(path string) *BinaryArchive {
	if d == nil || d.id == 0 || path == "" || !BinaryArchivesSupported() {
		return nil
	}
	var archID objc.ID
	withAutoreleasePool(func() {
		desc := objc.ID(objc.GetClass("MTLBinaryArchiveDescriptor")).Send(selAlloc).Send(selInit)
		if desc == 0 {
			return
		}
		defer desc.Send(selRelease)

		hasExisting := false
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() {
			if u := fileURL(path); u != 0 {
				desc.Send(selSetURL, u)
				hasExisting = true
			}
		}
		var nsErr objc.ID
		archID = d.id.Send(selNewBinaryArchive, desc, unsafe.Pointer(&nsErr))
		if archID == 0 && hasExisting {
			// Corrupt or stale archive on disk: discard it and start from an empty archive.
			_ = os.Remove(path)
			desc.Send(selSetURL, uintptr(0))
			nsErr = 0
			archID = d.id.Send(selNewBinaryArchive, desc, unsafe.Pointer(&nsErr))
		}
	})
	if archID == 0 {
		return nil
	}
	return &BinaryArchive{d: d, id: archID, path: path}
}

// OpenLibraryArchiveIn opens the binary archive for a compiled MSL source in dir.
// Returns nil if binary archives are unavailable on this device.
func (d *Device) OpenLibraryArchiveIn(dir, src string, ver uint, precise bool) *BinaryArchive {
	if d == nil || d.id == 0 || dir == "" || !BinaryArchivesSupported() {
		return nil
	}
	var devName string
	withAutoreleasePool(func() {
		devName = d.Name()
	})
	key := ArchiveKey{
		DeviceName:      devName,
		OSVersion:       OSVersionString(),
		LanguageVersion: ver,
		PreciseMath:     precise,
		Source:          src,
	}
	return d.OpenBinaryArchive(filepath.Join(dir, key.Hash()+".metallib"))
}

// OpenLibraryArchive opens the binary archive for a compiled MSL source in DefaultArchiveDir.
// Returns nil if the cache directory or binary archives are unavailable.
func (d *Device) OpenLibraryArchive(src string, ver uint, precise bool) *BinaryArchive {
	dir, err := DefaultArchiveDir()
	if err != nil {
		return nil
	}
	return d.OpenLibraryArchiveIn(dir, src, ver, precise)
}

// Path returns the on-disk archive path, or "" for a nil receiver.
func (a *BinaryArchive) Path() string {
	if a == nil {
		return ""
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.path
}

// Hits reports how many pipelines were satisfied directly from the archive.
func (a *BinaryArchive) Hits() int {
	if a == nil {
		return 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.hits
}

// Misses reports how many pipelines missed the archive and were compiled normally.
func (a *BinaryArchive) Misses() int {
	if a == nil {
		return 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.misses
}

// Dirty reports whether newly compiled pipelines have been added since open or the last Flush.
func (a *BinaryArchive) Dirty() bool {
	if a == nil {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.dirty
}

// Flush atomically serializes the archive to disk if any pipelines were added since open
// or the last Flush. Writes to a unique sibling temp file and renames into place so
// concurrent processes never observe a partial archive.
func (a *BinaryArchive) Flush() error {
	if a == nil {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.id == 0 || !a.dirty || a.path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(a.path), 0o755); err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.tmp.%d.%d", a.path, os.Getpid(), archiveTmpSeq.Add(1))
	var serErr error
	withAutoreleasePool(func() {
		u := fileURL(tmp)
		if u == 0 {
			serErr = errors.New("metal: binary archive: failed to construct file URL")
			return
		}
		var nsErr objc.ID
		ok := objc.Send[uintptr](a.id, selSerializeToURL, u, unsafe.Pointer(&nsErr))&0xff != 0
		if !ok {
			serErr = fmt.Errorf("metal: binary archive serialize: %s", goString(nsErr.Send(selLocalizedDesc)))
		}
	})
	if serErr != nil {
		_ = os.Remove(tmp)
		return serErr
	}
	if err := os.Rename(tmp, a.path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	a.dirty = false
	return nil
}

// Close releases the underlying MTLBinaryArchive. Idempotent and safe on a nil receiver.
func (a *BinaryArchive) Close() {
	if a == nil {
		return
	}
	a.mu.Lock()
	id := a.id
	a.id = 0
	a.mu.Unlock()
	if id != 0 {
		id.Send(selRelease)
	}
}

// newComputePipelineFromArchiveOnly builds fn's pipeline strictly from arch using
// MTLPipelineOptionFailOnBinaryArchiveMiss, returning an error on miss without compiling.
func (d *Device) newComputePipelineFromArchiveOnly(lib objc.ID, fn string, arch *BinaryArchive) (Pipeline, error) {
	if arch == nil {
		return Pipeline{}, errors.New("metal: nil binary archive")
	}
	arch.mu.Lock()
	defer arch.mu.Unlock()
	if arch.id == 0 {
		return Pipeline{}, errors.New("metal: binary archive is closed")
	}
	var pipeID objc.ID
	var buildErr error
	withAutoreleasePool(func() {
		f := lib.Send(selNewFunctionName, nsString(fn))
		if f == 0 {
			buildErr = fmt.Errorf("metal: no kernel %q in library", fn)
			return
		}
		defer f.Send(selRelease)

		pdesc := objc.ID(objc.GetClass("MTLComputePipelineDescriptor")).Send(selAlloc).Send(selInit)
		if pdesc == 0 {
			buildErr = errors.New("metal: alloc MTLComputePipelineDescriptor failed")
			return
		}
		defer pdesc.Send(selRelease)

		pdesc.Send(selSetComputeFunction, f)
		arr := objc.ID(objc.GetClass("NSArray")).Send(selArrayWithObject, arch.id)
		pdesc.Send(selSetBinaryArchives, arr)

		var nsErr objc.ID
		pipeID = d.id.Send(selNewPipelineDesc, pdesc, mtlPipelineOptionFailOnBinaryArchiveMiss, uintptr(0), unsafe.Pointer(&nsErr))
		if pipeID == 0 {
			buildErr = fmt.Errorf("metal: archive miss for %q: %s", fn, goString(nsErr.Send(selLocalizedDesc)))
		}
	})
	if buildErr != nil {
		return Pipeline{}, buildErr
	}
	arch.hits++
	d.TrackObj(pipeID)
	return Pipeline{id: pipeID}, nil
}

// NewComputePipelineCached builds fn's pipeline from arch on cache hit (using
// MTLPipelineOptionFailOnBinaryArchiveMiss), or compiles it normally on miss and adds
// it to arch for later Flush. Falls back to NewComputePipeline when arch is nil or closed.
func (d *Device) NewComputePipelineCached(lib objc.ID, fn string, arch *BinaryArchive) (Pipeline, error) {
	if arch == nil {
		return d.NewComputePipeline(lib, fn)
	}
	arch.mu.Lock()
	defer arch.mu.Unlock()
	if arch.id == 0 {
		return d.NewComputePipeline(lib, fn)
	}
	var pipeID objc.ID
	var buildErr error
	withAutoreleasePool(func() {
		f := lib.Send(selNewFunctionName, nsString(fn))
		if f == 0 {
			buildErr = fmt.Errorf("metal: no kernel %q in library", fn)
			return
		}
		defer f.Send(selRelease)

		pdesc := objc.ID(objc.GetClass("MTLComputePipelineDescriptor")).Send(selAlloc).Send(selInit)
		if pdesc == 0 {
			var nsErr objc.ID
			pipeID = d.id.Send(selNewPipelineFn, f, unsafe.Pointer(&nsErr))
			if pipeID == 0 {
				buildErr = fmt.Errorf("metal: pipeline %q: %s", fn, goString(nsErr.Send(selLocalizedDesc)))
			}
			return
		}
		defer pdesc.Send(selRelease)

		pdesc.Send(selSetComputeFunction, f)
		arr := objc.ID(objc.GetClass("NSArray")).Send(selArrayWithObject, arch.id)
		pdesc.Send(selSetBinaryArchives, arr)

		var nsErr objc.ID
		pipeID = d.id.Send(selNewPipelineDesc, pdesc, mtlPipelineOptionFailOnBinaryArchiveMiss, uintptr(0), unsafe.Pointer(&nsErr))
		if pipeID != 0 {
			arch.hits++
			return
		}

		// Cache miss: compile normally without binary archives, then record into the archive.
		pdesc.Send(selSetBinaryArchives, uintptr(0))
		nsErr = 0
		pipeID = d.id.Send(selNewPipelineDesc, pdesc, mtlPipelineOptionNone, uintptr(0), unsafe.Pointer(&nsErr))
		if pipeID == 0 {
			buildErr = fmt.Errorf("metal: pipeline %q: %s", fn, goString(nsErr.Send(selLocalizedDesc)))
			return
		}
		arch.misses++

		var addErr objc.ID
		if objc.Send[uintptr](arch.id, selAddComputePipelineDesc, pdesc, unsafe.Pointer(&addErr))&0xff != 0 {
			arch.dirty = true
		}
	})
	if buildErr != nil {
		return Pipeline{}, buildErr
	}
	d.TrackObj(pipeID)
	return Pipeline{id: pipeID}, nil
}
