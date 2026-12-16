package probe

import (
	"io/fs"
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

func TestParseLinuxSwapsZramOnly(t *testing.T) {
	zramOnly := "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n/dev/zram0                              partition\t8388604\t\t512000\t\t100\n"
	if z, has := parseLinuxSwapsZramOnly(zramOnly); !z || !has {
		t.Errorf("zram only = (%v, %v), want (true, true)", z, has)
	}
	mixed := zramOnly + "/swapfile                               file\t\t8388604\t\t0\t\t-2\n"
	if z, has := parseLinuxSwapsZramOnly(mixed); z || !has {
		t.Errorf("mixed zram+file = (%v, %v), want (false, true)", z, has)
	}
	none := "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
	if z, has := parseLinuxSwapsZramOnly(none); z || has {
		t.Errorf("no swap = (%v, %v), want (false, false)", z, has)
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
