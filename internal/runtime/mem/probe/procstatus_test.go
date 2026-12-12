package probe

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// procStatusSample is a /proc/<pid>/status as Linux 7.3 prints it, cut to the lines around the memory fields.
const procStatusSample = "Name:\tllama-server\nUmask:\t0022\nState:\tS (sleeping)\nTgid:\t1968\nPid:\t1968\nPPid:\t1957\n" +
	"VmPeak:\t 9482880 kB\nVmSize:\t 9482880 kB\nVmLck:\t       0 kB\nVmPin:\t       0 kB\nVmHWM:\t 1281476 kB\n" +
	"VmRSS:\t 1180200 kB\nRssAnon:\t  214096 kB\nRssFile:\t  966104 kB\nRssShmem:\t       0 kB\nVmData:\t  468000 kB\n" +
	"VmStk:\t     132 kB\nVmExe:\t      24 kB\nVmLib:\t    1660 kB\nVmPTE:\t      44 kB\nVmSwap:\t     512 kB\n" +
	"HugetlbPages:\t       0 kB\nCoreDumping:\t0\nTHP_enabled:\t1\nThreads:\t17\n"

// TestReadProcMemoryAt reads the sample from a process tree laid out under a temporary root: the high-water mark and not
// VmPeak or VmRSS beside it, and ok false for a pid the root does not hold.
func TestReadProcMemoryAt(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "1968"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "1968", "status"), []byte(procStatusSample), 0o644); err != nil {
		t.Fatal(err)
	}
	m, ok := ReadProcMemoryAt(root, 1968)
	if want := (ProcMemory{HWMKB: 1281476, RSSKB: 1180200, SwapKB: 512}); !ok || m != want {
		t.Errorf("ReadProcMemoryAt = %+v, %v; want %+v", m, ok, want)
	}
	if m, ok := ReadProcMemoryAt(root, 1969); ok {
		t.Errorf("read %+v for a pid the root does not hold", m)
	}
}

func TestParseProcMemory(t *testing.T) {
	got := parseProcMemory("Name:\tcuda.test\nVmHWM:\t 38000000 kB\nVmRSS:\t  1024 kB\nVmSwap:\t     149 kB\nThreads:\t12\n")
	if want := (ProcMemory{HWMKB: 38000000, RSSKB: 1024, SwapKB: 149}); got != want {
		t.Errorf("parseProcMemory = %+v, want %+v", got, want)
	}
	if got := parseProcMemory("Name:\tx\nVmHWM:\t12 MB\n"); got != (ProcMemory{}) {
		t.Errorf("a field in another unit was read: %+v", got)
	}
}

func TestReadProcMemory_self(t *testing.T) {
	m, ok := ReadProcMemory(os.Getpid())
	if runtime.GOOS != "linux" {
		if ok {
			t.Errorf("read %+v where there is no /proc", m)
		}
		return
	}
	if !ok || m.HWMKB <= 0 || m.RSSKB <= 0 || m.HWMKB < m.RSSKB {
		t.Errorf("ReadProcMemory(self) = %+v, %v", m, ok)
	}
}
