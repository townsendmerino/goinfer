package probe

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// MappedFileRSS is this process's resident bytes in every mapping of the file at path, summed from /proc/self/smaps' Rss
// lines: the file's pages this process has faulted in and not dropped, not the file's page cache. ok is false where smaps
// cannot be read (off Linux).
func MappedFileRSS(path string) (bytes int64, ok bool) {
	if p, err := filepath.EvalSymlinks(path); err == nil {
		path = p
	}
	b, err := os.ReadFile("/proc/self/smaps")
	if err != nil {
		return 0, false
	}
	in := false
	for line := range strings.Lines(string(b)) {
		f := strings.Fields(line)
		switch {
		case len(f) >= 5 && strings.Contains(f[0], "-") && !strings.HasSuffix(f[0], ":"):
			in = len(f) >= 6 && strings.Join(f[5:], " ") == path
		case in && len(f) >= 2 && f[0] == "Rss:":
			kib, _ := strconv.ParseInt(f[1], 10, 64)
			bytes += kib << 10
		}
	}
	return bytes, true
}
