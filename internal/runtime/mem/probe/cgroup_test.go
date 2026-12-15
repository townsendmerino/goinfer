package probe

import (
	"errors"
	"testing"
)

func TestParseCgroupAvailable(t *testing.T) {
	const gb = int64(1 << 30)
	files := map[string]string{
		"user.slice/user-1000.slice/session.scope/memory.max":  "max\n",
		"user.slice/user-1000.slice/session.scope/memory.high": "max\n",
		"user.slice/user-1000.slice/memory.high":               "12884901888\n", // 12 GiB
		"user.slice/user-1000.slice/memory.max":                "17179869184\n", // 16 GiB
		"user.slice/user-1000.slice/memory.current":            "6442450944\n",  // 6 GiB
		"user.slice/user-1000.slice/memory.stat":               "anon 4294967296\ninactive_file 1073741824\nactive_file 1073741824\n",
		"user.slice/memory.max":                                "max\n",
	}
	read := func(rel string) (string, error) {
		v, ok := files[rel]
		if !ok {
			return "", errors.New("not found")
		}
		return v, nil
	}
	// Parent user-1000.slice sets memory.high = 12 GiB, current = 6 GiB with 2 GiB clean file cache -> net 4 GiB used -> 8 GiB available.
	got, ok := parseCgroupAvailable("0::/user.slice/user-1000.slice/session.scope\n", read)
	if !ok || got != 8*gb {
		t.Fatalf("parseCgroupAvailable = (%d, %v), want (%d, true)", got, ok, 8*gb)
	}
	// Unconstrained hierarchy returns ok=false.
	if v, ok := parseCgroupAvailable("0::/user.slice\n", read); ok || v != 0 {
		t.Errorf("unconstrained cgroup = (%d, %v), want (0, false)", v, ok)
	}
	// Non-v2 /proc/self/cgroup returns ok=false.
	if v, ok := parseCgroupAvailable("1:name=systemd:/user.slice\n", read); ok || v != 0 {
		t.Errorf("non-v2 cgroup = (%d, %v), want (0, false)", v, ok)
	}
}
