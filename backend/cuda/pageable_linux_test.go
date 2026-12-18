//go:build cuda && goinfer_testhooks && linux

package cuda

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestMoEExpertsUnpinned_refusesMemoryBackedOrMissingDirs: the packed-experts file is refused on tmpfs (its pages would still be RAM) and with no
// model path (never the working directory), and a load with the flag whose model lives on tmpfs declines by name rather than holding the copy.
func TestMoEExpertsUnpinned_refusesMemoryBackedOrMissingDirs(t *testing.T) {
	if _, _, err := pageableStackSources("", 4096, 4096); err == nil || !strings.Contains(err.Error(), "no file path") {
		t.Errorf("no model path: %v", err)
	}
	var fs syscall.Statfs_t
	if err := syscall.Statfs("/dev/shm", &fs); err != nil || fs.Type != tmpfsMagic {
		t.Skipf("/dev/shm is not tmpfs here (%v)", err)
	}
	if _, _, err := pageableStackSources("/dev/shm", 4096, 4096); err == nil || !strings.Contains(err.Error(), "tmpfs") {
		t.Errorf("tmpfs: %v", err)
	}
	requireCUDADevice(t)
	dir, err := os.MkdirTemp("/dev/shm", "unpinned-")
	if err != nil {
		t.Skip(err)
	}
	defer os.RemoveAll(dir)
	src := "../../testdata/qwen3moe-tiny"
	ents, err := os.ReadDir(src)
	if err != nil {
		t.Skipf("no fixture: %v", err)
	}
	for _, e := range ents {
		b, err := os.ReadFile(filepath.Join(src, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, e.Name()), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", MoECacheExperts: true, MoEExpertsUnpinned: true, ResidentKVSlots: 1})
	if err != nil {
		if !strings.Contains(err.Error(), "tmpfs") {
			t.Fatalf("the load failed without naming tmpfs: %v", err)
		}
		return
	}
	defer m.Close()
	if r, ok := m.ResidentForwardForTest().(*cudaResident); ok && r != nil {
		t.Fatalf("a model on tmpfs built a resident with --moe-experts-unpinned (%d pageable stacks)", r.pageableStacks)
	}
	if why := m.ResidentDecline(); !strings.Contains(why, "tmpfs") {
		t.Errorf("the decline does not name tmpfs: %s", why)
	}
}
