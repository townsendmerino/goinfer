package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

var (
	jmServerRe    = regexp.MustCompile(`^goinfer-serve`)
	jmUserSliceRe = regexp.MustCompile(`^user-\d+\.slice$`)
)

var jmColumns = func() []string {
	cols := []string{"t", "servers"}
	cols = append(cols, probe.ProcMemFieldNames...)
	cols = append(cols, "sys_swap_used", "MemAvailable", "slice", "slice_current", "slice_high", "slice_max", "slice_oom")
	return cols
}()

func jmReadText(p string) string {
	b, err := os.ReadFile(p)
	if err != nil {
		return ""
	}
	return string(b)
}

func jmChildren(proc string) map[int][]int {
	kids := map[int][]int{}
	entries, err := os.ReadDir(proc)
	if err != nil {
		return kids
	}
	for _, e := range entries {
		pid, err := strconv.Atoi(e.Name())
		if err != nil {
			continue
		}
		st := jmReadText(filepath.Join(proc, e.Name(), "stat"))
		if idx := strings.LastIndexByte(st, ')'); idx >= 0 {
			fields := strings.Fields(st[idx+1:])
			if len(fields) >= 2 {
				if ppid, err := strconv.Atoi(fields[1]); err == nil {
					kids[ppid] = append(kids[ppid], pid)
				}
			}
		}
	}
	return kids
}

func jmTree(root int, kids map[int][]int) []int {
	var out []int
	todo := []int{root}
	for len(todo) > 0 {
		p := todo[len(todo)-1]
		todo = todo[:len(todo)-1]
		out = append(out, p)
		todo = append(todo, kids[p]...)
	}
	return out
}

func jmIsServer(pid int, proc string) bool {
	cmdline := jmReadText(filepath.Join(proc, strconv.Itoa(pid), "cmdline"))
	argv0, _, _ := strings.Cut(cmdline, "\x00")
	if argv0 != "" && jmServerRe.MatchString(filepath.Base(argv0)) {
		return true
	}
	comm := strings.TrimSpace(jmReadText(filepath.Join(proc, strconv.Itoa(pid), "comm")))
	return jmServerRe.MatchString(comm)
}

func jmSlice(cgroupLine string) string {
	_, after, ok := strings.Cut(strings.TrimSpace(cgroupLine), "::")
	if !ok {
		return ""
	}
	trimmed := strings.Trim(after, "/")
	if trimmed == "" {
		return after
	}
	parts := strings.Split(trimmed, "/")
	for i := len(parts) - 1; i >= 0; i-- {
		if jmUserSliceRe.MatchString(parts[i]) {
			return "/" + strings.Join(parts[:i+1], "/")
		}
	}
	return after
}

func jmSample(root int, proc, cgroupRoot, cgroupLine string) map[string]string {
	if proc == "" {
		proc = "/proc"
	}
	if cgroupRoot == "" {
		cgroupRoot = "/sys/fs/cgroup"
	}
	kids := jmChildren(proc)
	tree := jmTree(root, kids)
	var servers []int
	for _, p := range tree {
		if jmIsServer(p, proc) {
			servers = append(servers, p)
		}
	}
	sort.Ints(servers)
	covered := map[int]bool{}
	for _, s := range servers {
		for _, p := range jmTree(s, kids) {
			covered[p] = true
		}
	}
	var sum probe.ProcMemFields
	for p := range covered {
		f := probe.ReadProcMemFields(proc, p)
		sum.VmSwap += f.VmSwap
		sum.VmRSS += f.VmRSS
		sum.RssAnon += f.RssAnon
		sum.RssShmem += f.RssShmem
		sum.RssFile += f.RssFile
	}
	sysSwap, memAvail := probe.ReadMeminfoSwapAndAvail(proc)
	if cgroupLine == "" {
		for _, l := range strings.Split(jmReadText(filepath.Join(proc, strconv.Itoa(root), "cgroup")), "\n") {
			if strings.HasPrefix(l, "0::") {
				cgroupLine = l
				break
			}
		}
	}
	sl := jmSlice(cgroupLine)
	ev := map[string]string{}
	for _, l := range strings.Split(jmReadText(cgroupRoot+sl+"/memory.events"), "\n") {
		k, v, ok := strings.Cut(l, " ")
		if ok {
			v = strings.TrimSpace(v)
			if _, err := strconv.Atoi(v); err == nil {
				ev[k] = v
			}
		}
	}
	cur := strings.TrimSpace(jmReadText(cgroupRoot + sl + "/memory.current"))
	if _, err := strconv.Atoi(cur); err != nil {
		cur = ""
	}
	srvStrs := make([]string, len(servers))
	for i, s := range servers {
		srvStrs[i] = strconv.Itoa(s)
	}
	row := map[string]string{
		"t":             time.Now().Format("15:04:05"),
		"servers":       strings.Join(srvStrs, ","),
		"sys_swap_used": strconv.FormatInt(sysSwap, 10),
		"MemAvailable":  strconv.FormatInt(memAvail, 10),
		"slice":         sl,
		"slice_current": cur,
		"slice_high":    ev["high"],
		"slice_max":     ev["max"],
		"slice_oom":     ev["oom"],
	}
	vals := sum.Strings()
	for i, name := range probe.ProcMemFieldNames {
		row[name] = vals[i]
	}
	return row
}

type jmSampler struct {
	root     int
	path     string
	interval time.Duration
	stopCh   chan struct{}
	doneCh   chan struct{}
	once     sync.Once
}

func jmStart(root int, path string) *jmSampler {
	if runtime.GOOS != "linux" {
		return nil
	}
	intervalS := 1.0
	if v := os.Getenv("NIGHT_MEM_SAMPLE_S"); v != "" {
		if parsed, err := strconv.ParseFloat(v, 64); err == nil {
			intervalS = parsed
		}
	}
	if intervalS < 0.05 {
		intervalS = 0.05
	}
	s := &jmSampler{
		root:     root,
		path:     path,
		interval: time.Duration(intervalS * float64(time.Second)),
		stopCh:   make(chan struct{}),
		doneCh:   make(chan struct{}),
	}
	go s.run()
	return s
}

func (s *jmSampler) run() {
	defer close(s.doneCh)
	f, err := os.Create(s.path)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = fmt.Fprintln(f, strings.Join(jmColumns, "\t"))
	ticker := time.NewTicker(s.interval)
	defer ticker.Stop()
	writeOne := func() {
		r := jmSample(s.root, "/proc", "/sys/fs/cgroup", "")
		vals := make([]string, len(jmColumns))
		for i, c := range jmColumns {
			vals[i] = r[c]
		}
		_, _ = fmt.Fprintln(f, strings.Join(vals, "\t"))
		_ = f.Sync()
	}
	writeOne()
	for {
		select {
		case <-s.stopCh:
			return
		case <-ticker.C:
			writeOne()
		}
	}
}

func (s *jmSampler) Stop() {
	if s == nil {
		return
	}
	s.once.Do(func() { close(s.stopCh) })
	select {
	case <-s.doneCh:
	case <-time.After(10 * time.Second):
	}
}
