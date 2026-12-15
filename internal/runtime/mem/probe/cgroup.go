package probe

import (
	"path"
	"strconv"
	"strings"
)

// parseCgroupPath extracts the unified cgroup v2 hierarchy path ("0::<path>") from /proc/self/cgroup text.
// Returns ("", false) when no v2 line is present.
func parseCgroupPath(cgroupText string) (string, bool) {
	for line := range strings.SplitSeq(cgroupText, "\n") {
		rest, ok := strings.CutPrefix(strings.TrimSpace(line), "0::")
		if !ok {
			continue
		}
		p := path.Clean("/" + strings.TrimSpace(rest))
		return p, true
	}
	return "", false
}

// parseCgroupLimit parses a cgroup v2 memory.max or memory.high file value.
// Returns (0, false) for "max", empty, or non-positive values.
func parseCgroupLimit(text string) (int64, bool) {
	s := strings.TrimSpace(text)
	if s == "" || s == "max" {
		return 0, false
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil || v <= 0 {
		return 0, false
	}
	return v, true
}

// parseCgroupReclaimableFile returns clean file-cache bytes (inactive_file + active_file) from cgroup v2 memory.stat.
func parseCgroupReclaimableFile(statText string) int64 {
	var total int64
	for line := range strings.SplitSeq(statText, "\n") {
		f := strings.Fields(line)
		if len(f) != 2 {
			continue
		}
		if f[0] == "inactive_file" || f[0] == "active_file" {
			if v, err := strconv.ParseInt(f[1], 10, 64); err == nil && v > 0 {
				total += v
			}
		}
	}
	return total
}

// parseCgroupAvailable walks the unified cgroup v2 hierarchy from the process's cgroup up to root and returns the
// tightest available memory budget imposed by any finite memory.high or memory.max limit. Reclaimable file cache
// (inactive_file + active_file from memory.stat) is credited back against memory.current.
// Returns (0, false) when no ancestor sets a finite limit.
func parseCgroupAvailable(cgroupText string, readFile func(relPath string) (string, error)) (int64, bool) {
	cgPath, ok := parseCgroupPath(cgroupText)
	if !ok {
		return 0, false
	}
	var best int64
	limited := false
	cur := cgPath
	for {
		dir := strings.TrimPrefix(cur, "/")
		join := func(name string) string {
			if dir == "" {
				return name
			}
			return dir + "/" + name
		}
		var lim int64
		hasLim := false
		for _, fname := range []string{"memory.high", "memory.max"} {
			if raw, err := readFile(join(fname)); err == nil {
				if v, ok := parseCgroupLimit(raw); ok {
					if !hasLim || v < lim {
						lim, hasLim = v, true
					}
				}
			}
		}
		if hasLim {
			if rawCur, err := readFile(join("memory.current")); err == nil {
				if used, err := strconv.ParseInt(strings.TrimSpace(rawCur), 10, 64); err == nil && used >= 0 {
					var fileCache int64
					if rawStat, err := readFile(join("memory.stat")); err == nil {
						fileCache = min(parseCgroupReclaimableFile(rawStat), used)
					}
					avail := max(lim-max(used-fileCache, 0), 0)
					if !limited || avail < best {
						best, limited = avail, true
					}
				}
			}
		}
		if cur == "/" || cur == "." || cur == "" {
			break
		}
		next := path.Dir(cur)
		if next == cur {
			break
		}
		cur = next
	}
	return best, limited
}
