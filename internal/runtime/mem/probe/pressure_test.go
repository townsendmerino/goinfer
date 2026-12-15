package probe

import (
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
	const gb = int64(1 << 30)
	for _, tc := range []struct {
		name                string
		some, full          float64
		psiOK               bool
		swapUsed, swapTotal int64
		swapOK              bool
		want                PressureLevel
	}{
		{"calm", 0.5, 0.0, true, 1 * gb, 8 * gb, true, PressureNormal},
		{"psi some warn", 12.0, 0.5, true, 0, 8 * gb, true, PressureWarn},
		{"psi full critical", 15.0, 11.0, true, 0, 0, true, PressureCritical},
		{"psi some critical swapless", 26.0, 0.0, true, 0, 0, true, PressureCritical},
		{"swap 80% warn", 0, 0, true, 8 * gb, 10 * gb, true, PressureWarn},
		{"swap 88% critical before oomd 90%", 0, 0, true, 88 * gb / 10, 10 * gb, true, PressureCritical},
		{"both unknown", 0, 0, false, 0, 0, false, PressureUnknown},
	} {
		if got := classifyLinuxPressure(tc.some, tc.full, tc.psiOK, tc.swapUsed, tc.swapTotal, tc.swapOK); got != tc.want {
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
