package probe

import (
	"io/fs"
	"maps"
	"runtime"
	"testing"
)

func TestParseLinuxPSI(t *testing.T) {
	sample := "some avg10=12.50 avg60=4.25 avg300=1.00 total=9876543\nfull avg10=3.10 avg60=1.20 avg300=0.40 total=123456\n"
	sa, fa, st, ft, ok := parseLinuxPSI(sample)
	if !ok || sa != 12.50 || fa != 3.10 || st != 9876543 || ft != 123456 {
		t.Fatalf("parseLinuxPSI = (%v, %v, %d, %d, %v)", sa, fa, st, ft, ok)
	}
	if _, _, _, _, ok := parseLinuxPSI("garbage\n"); ok {
		t.Error("garbage parsed as PSI")
	}
}

func TestParseLinuxVMStatSwapIO(t *testing.T) {
	sample := "nr_free_pages 1000\npswpin 256\npswpout 1024\npgfault 9999\n"
	inB, outB, ok := parseLinuxVMStatSwapIO(sample, 4096)
	if !ok || inB != 256*4096 || outB != 1024*4096 {
		t.Fatalf("parseLinuxVMStatSwapIO = (%d, %d, %v)", inB, outB, ok)
	}
	if _, _, ok := parseLinuxVMStatSwapIO("pswpin 10\n", 4096); ok {
		t.Error("missing pswpout reported ok")
	}
}

const (
	swapsHeader = "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
	swapsZram   = "/dev/zram0                              partition\t8388604\t\t4423396\t\t100\n"
	swapsPart   = "/dev/nvme0n1p4                          partition\t72368060\t70952\t\t-1\n"
	swapsWhole  = "/dev/dm-1                               partition\t8388604\t\t1024\t\t-2\n"
	swapsFile   = "/swapfile                               file\t\t8388604\t\t2048\t\t-2\n"
)

func TestParseLinuxSwaps(t *testing.T) {
	for _, tc := range []struct {
		name, text string
		ok         bool
		zramOnly   bool
		diskUsed   int64
	}{
		{"no swap", swapsHeader, true, false, 0},
		{"zram only", swapsHeader + swapsZram, true, true, 0},
		{"zram beside a partition", swapsHeader + swapsZram + swapsPart, true, false, 70952 << 10},
		{"zram beside a file and a partition", swapsHeader + swapsZram + swapsFile + swapsPart, true, false, 73000 << 10},
		{"a line that does not parse", swapsHeader + "/dev/sda2 partition 100\n", false, false, 0},
	} {
		devs, ok := parseLinuxSwaps(tc.text)
		if ok != tc.ok || linuxZramOnly(devs) != tc.zramOnly || linuxDiskSwapUsed(devs) != tc.diskUsed {
			t.Errorf("%s: ok %v, zram only %v, disk used %d; want %v, %v, %d", tc.name, ok, linuxZramOnly(devs), linuxDiskSwapUsed(devs), tc.ok, tc.zramOnly, tc.diskUsed)
		}
	}
}

// With zram active, only the disk partitions' own counters are read, and anything that cannot be told apart keeps the
// system-wide count (ok false).
func TestLinuxDiskSwapIO(t *testing.T) {
	const (
		part  = "/sys/class/block/nvme0n1p4"
		whole = "/sys/class/block/dm-1"
		stat  = "   80064        0   643870    10255   192639    75642 14639376  1805021        0    85548  1815276\n"
	)
	sys := map[string]string{part + "/partition": "4\n", part + "/../queue/iostats": "1\n", part + "/stat": stat,
		whole + "/queue/iostats": "1\n", whole + "/stat": "1 0 10 0 1 0 20 0 0 0 0\n"}
	with := func(k, v string) map[string]string {
		m := maps.Clone(sys)
		if m[k] = v; v == "" {
			delete(m, k)
		}
		return m
	}
	for _, tc := range []struct {
		name, swaps string
		files       map[string]string
		in, out     int64
		source      string
		ok          bool
	}{
		{"zram beside a partition", swapsZram + swapsPart, sys, 643870 * 512, 14639376 * 512, "nvme0n1p4", true},
		{"zram beside two devices", swapsZram + swapsPart + swapsWhole, sys, 643880 * 512, 14639396 * 512, "nvme0n1p4,dm-1", true},
		{"no zram", swapsPart, sys, 0, 0, "", false},
		{"zram only", swapsZram, sys, 0, 0, "", false},
		{"zram beside a swap file", swapsZram + swapsFile, sys, 0, 0, "", false},
		{"the disk keeps no statistics", swapsZram + swapsPart, with(part+"/../queue/iostats", "0\n"), 0, 0, "", false},
		{"the counters cannot be read", swapsZram + swapsPart, with(part+"/stat", ""), 0, 0, "", false},
	} {
		devs, _ := parseLinuxSwaps(swapsHeader + tc.swaps)
		in, out, source, ok := linuxDiskSwapIO(devs, func(p string) (string, error) {
			if v, ok := tc.files[p]; ok {
				return v, nil
			}
			return "", fs.ErrNotExist
		})
		if in != tc.in || out != tc.out || source != tc.source || ok != tc.ok {
			t.Errorf("%s: (%d, %d, %q, %v), want (%d, %d, %q, %v)", tc.name, in, out, source, ok, tc.in, tc.out, tc.source, tc.ok)
		}
	}
}

func TestClassifyLinuxPressure(t *testing.T) {
	for _, tc := range []struct {
		name       string
		some, full float64
		psiOK      bool
		swapOK     bool
		want       PressureLevel
	}{
		{"calm", 0.5, 0.0, true, true, PressureNormal},
		{"psi some warn", 12.0, 0.5, true, true, PressureWarn},
		{"psi full critical", 15.0, 11.0, true, true, PressureCritical},
		{"psi some critical swapless", 26.0, 0.0, true, true, PressureCritical},
		{"a full swap device is not a pressure level", 0, 0, true, true, PressureNormal},
		{"both unknown", 0, 0, false, false, PressureUnknown},
	} {
		if got := classifyLinuxPressure(tc.some, tc.full, tc.psiOK, tc.swapOK); got != tc.want {
			t.Errorf("%s: got %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestDarwinPressureLevel(t *testing.T) {
	if darwinPressureLevel(1) != PressureNormal || darwinPressureLevel(2) != PressureWarn || darwinPressureLevel(4) != PressureCritical || darwinPressureLevel(0) != PressureUnknown {
		t.Fatal("darwinPressureLevel mapping mismatch")
	}
}

func TestReadPressure_live(t *testing.T) {
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		t.Skip("live pressure probe only on darwin/linux")
	}
	s, ok := ReadPressure()
	if !ok {
		t.Fatal("ReadPressure reported not ok on supported OS")
	}
	if s.Level == PressureUnknown {
		t.Errorf("ReadPressure returned PressureUnknown: %+v", s)
	}
	if !s.SwapIOKnown || s.SwapInBytes < 0 || s.SwapOutBytes < 0 {
		t.Errorf("ReadPressure swap IO invalid: %+v", s)
	}
	inB, outB, ioOK := SwapIOBytes()
	if !ioOK || inB < 0 || outB < 0 {
		t.Errorf("SwapIOBytes = (%d, %d, %v)", inB, outB, ioOK)
	}
	t.Logf("live pressure: %+v", s)
}

func TestMergeCgroupPSI(t *testing.T) {
	psi := func(some, full string, total string) string {
		return "some avg10=" + some + " avg60=0.00 avg300=0.00 total=1\nfull avg10=" + full + " avg60=0.00 avg300=0.00 total=" + total + "\n"
	}
	for _, tc := range []struct {
		name, cgroup       string
		files              map[string]string
		wantSome, wantFull float64
		wantTotal          uint64
	}{
		{"container: the namespaced root is the container's cgroup", "0::/\n",
			map[string]string{"memory.pressure": psi("40.00", "15.00", "777")}, 40, 15, 777},
		{"a stalled leaf", "0::/user.slice/app.scope\n",
			map[string]string{"user.slice/app.scope/memory.pressure": psi("30.00", "12.00", "555")}, 30, 12, 555},
		{"a stalled ancestor over a quiet leaf", "0::/user.slice/app.scope\n",
			map[string]string{"user.slice/app.scope/memory.pressure": psi("1.00", "0.00", "5"), "user.slice/memory.pressure": psi("50.00", "20.00", "999")}, 50, 20, 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := PressureSample{PSIKnown: true, PSISomeAvg10: 0.5, PSIFullTotalUS: 123456}
			mergeCgroupPSI(&s, tc.cgroup, func(rel string) (string, error) {
				if v, ok := tc.files[rel]; ok {
					return v, nil
				}
				return "", fs.ErrNotExist
			})
			if s.PSISomeAvg10 != tc.wantSome || s.PSIFullAvg10 != tc.wantFull {
				t.Errorf("avg10 some/full = %v/%v, want %v/%v", s.PSISomeAvg10, s.PSIFullAvg10, tc.wantSome, tc.wantFull)
			}
			if !s.CgroupPSIKnown || s.CgroupPSIFullTotalUS != tc.wantTotal {
				t.Errorf("cgroup full total = %d (known %v), want %d", s.CgroupPSIFullTotalUS, s.CgroupPSIKnown, tc.wantTotal)
			}
			if s.PSIFullTotalUS != 123456 {
				t.Errorf("system full total became %d; want it untouched", s.PSIFullTotalUS)
			}
		})
	}
}
