package main

import (
	"bytes"
	"cmp"
	"compress/zlib"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

const (
	mdPin        = "e42db592"
	mdChars      = 72000 // int(20000 * 3.6)
	mdPort       = 18297
	mdMiB        = 1 << 20
	mdRetryRC    = 75
	mdHeartbeatS = 30 * time.Second
)

var (
	mdSources = []string{
		"CLAUDE.md",
		"docs/tasks/task-kv-architecture-2026-10.md",
		"docs/completed/task-forward-architecture-2026-10.md",
		"RELEASING.md",
		"docs/server.md",
	}
	mdGuardRe    = regexp.MustCompile(`(?i)swap guard|^\s*fit:|^\s*KV plan:`)
	mdFloatRe    = regexp.MustCompile(`[\d.]+`)
	mdSwapUsedRe = regexp.MustCompile(`used = ([\d.]+)M`)
	mdPageSizeRe = regexp.MustCompile(`page size of (\d+) bytes`)
	mdTaskKVRe   = regexp.MustCompile(`(\w+) (\d+)`)
)

type mdCellSpec struct {
	model string
	extra []string
}

func mdCells() map[string]mdCellSpec {
	home, _ := os.UserHomeDir()
	return map[string]mdCellSpec{
		"cpu:1.5b":         {filepath.Join(home, "models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"), []string{"-ctx", "32768"}},
		"metal:1.5b":       {filepath.Join(home, "models/qwen2.5-coder-1.5b-instruct-q4_k_m.int4.metal.v19.giw"), []string{"-ctx", "32768"}},
		"metal:e2b":        {filepath.Join(home, "models/gemma-4-e2b-gguf/gemma-4-E2B_q4_0-it.int4.metal.v19.giw"), []string{"-ctx", "32768"}},
		"metal:7b":         {filepath.Join(home, "models/qwen2.5-7b-instruct-q4_k_m.int4.metal.v19.giw"), []string{"-ctx", "32768"}},
		"metal:qwen35-9b":  {filepath.Join(home, "models/Qwen3.5-9B-Q4_K_M.int4.metal.v19.giw"), []string{"-ctx", "32768"}},
		"tower:qwen3vl-2b": {filepath.Join(home, "models/qwen3-vl-2b-instruct"), []string{"-vision", filepath.Join(home, "models/qwen3-vl-2b-instruct")}},
	}
}

func mdStamp() string {
	return time.Now().Format("15:04:05")
}

func mdLog(out io.Writer, msg string) {
	fmt.Fprintf(out, "[%s] %s\n", mdStamp(), msg)
}

func mdRound1(v float64) float64 {
	return math.Round(v*10) / 10
}

// ---------------------------------------------------------------- parsing (pure)

func mdParseLoadavg(text string) []float64 {
	m := mdFloatRe.FindAllString(text, -1)
	if len(m) < 3 {
		return nil
	}
	out := make([]float64, 3)
	for i := 0; i < 3; i++ {
		v, err := strconv.ParseFloat(m[i], 64)
		if err != nil {
			return nil
		}
		out[i] = v
	}
	return out
}

func mdParseSwapUsedMiB(text string) *float64 {
	m := mdSwapUsedRe.FindStringSubmatch(text)
	if m == nil {
		return nil
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil {
		return nil
	}
	return &v
}

func mdParseVMStat(text string) map[string]float64 {
	ps := mdPageSizeRe.FindStringSubmatch(text)
	if ps == nil {
		return nil
	}
	pageSize, err := strconv.ParseFloat(ps[1], 64)
	if err != nil {
		return nil
	}
	keys := []struct{ field, label string }{
		{"wired_MiB", "Pages wired down"},
		{"file_backed_MiB", "File-backed pages"},
		{"free_MiB", "Pages free"},
		{"compressor_MiB", "Pages occupied by compressor"},
	}
	out := make(map[string]float64, len(keys))
	for _, k := range keys {
		re := regexp.MustCompile(regexp.QuoteMeta(k.label) + `:\s+(\d+)`)
		m := re.FindStringSubmatch(text)
		if m == nil {
			return nil
		}
		pages, err := strconv.ParseFloat(m[1], 64)
		if err != nil {
			return nil
		}
		out[k.field] = mdRound1(pages * pageSize / mdMiB)
	}
	return out
}

func mdParseTask(text string) map[string]int64 {
	out := make(map[string]int64)
	for _, m := range mdTaskKVRe.FindAllStringSubmatch(text, -1) {
		if v, err := strconv.ParseInt(m[2], 10, 64); err == nil {
			out[m[1]] = v
		}
	}
	return out
}

func mdIntOrNone(text string) *int64 {
	v, err := strconv.ParseInt(strings.TrimSpace(text), 10, 64)
	if err != nil {
		return nil
	}
	return &v
}

func mdGuardLines(lines []string) []string {
	var out []string
	for _, l := range lines {
		if mdGuardRe.MatchString(l) {
			out = append(out, strings.TrimRight(l, " \t\r\n"))
		}
	}
	return out
}

func mdDeltas(p, base map[string]any) map[string]any {
	out := make(map[string]any, 2)
	for _, k := range []string{"wired_MiB", "file_backed_MiB"} {
		dk := strings.Replace(k, "_MiB", "_delta_MiB", 1)
		a, okA := p[k].(float64)
		b, okB := base[k].(float64)
		if okA && okB {
			out[dk] = mdRound1(a - b)
		} else {
			out[dk] = nil
		}
	}
	return out
}

func mdSecondPrompt(text string) string {
	half := len(text) / 2
	return text[half:] + "\n\n" + text[:half]
}

func mdPNG(w, h, grid int) []byte {
	rows := make([]byte, 0, h*(1+3*w))
	for y := 0; y < h; y++ {
		rows = append(rows, 0)
		for x := 0; x < w; x++ {
			var g byte
			if x%grid < 3 || y%grid < 3 {
				g = 255
			}
			rows = append(rows, byte((x*255)/w), byte((y*255)/h), g)
		}
	}
	var zbuf bytes.Buffer
	zw, _ := zlib.NewWriterLevel(&zbuf, 6)
	_, _ = zw.Write(rows)
	_ = zw.Close()

	chunk := func(tag string, data []byte) []byte {
		var b bytes.Buffer
		_ = binary.Write(&b, binary.BigEndian, uint32(len(data)))
		b.WriteString(tag)
		b.Write(data)
		crc := crc32.ChecksumIEEE(append([]byte(tag), data...))
		_ = binary.Write(&b, binary.BigEndian, crc)
		return b.Bytes()
	}

	var ihdr bytes.Buffer
	_ = binary.Write(&ihdr, binary.BigEndian, uint32(w))
	_ = binary.Write(&ihdr, binary.BigEndian, uint32(h))
	ihdr.Write([]byte{8, 2, 0, 0, 0})

	var out bytes.Buffer
	out.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	out.Write(chunk("IHDR", ihdr.Bytes()))
	out.Write(chunk("IDAT", zbuf.Bytes()))
	out.Write(chunk("IEND", nil))
	return out.Bytes()
}

func mdMessages(cellName, text string, second bool) []map[string]any {
	if strings.HasPrefix(cellName, "tower:") {
		grid := 120
		if second {
			grid = 97
		}
		img := base64.StdEncoding.EncodeToString(mdPNG(1920, 1080, grid))
		return []map[string]any{{
			"role": "user",
			"content": []map[string]any{
				{"type": "image_url", "image_url": map[string]string{"url": "data:image/png;base64," + img}},
				{"type": "text", "text": "In one word, what is in this picture?"},
			},
		}}
	}
	sysContent := text
	userContent := "In one word, what is this document about?"
	if second {
		sysContent = mdSecondPrompt(text)
		userContent = "In one word, what is this text about?"
	}
	return []map[string]any{
		{"role": "system", "content": sysContent},
		{"role": "user", "content": userContent},
	}
}

// ---------------------------------------------------------------- machine

type mdBox interface {
	Loadavg() []float64
	SwapUsedMiB() *float64
	Pages() map[string]float64
	Hostmem(args ...string) string
}

type mdDarwinBox struct {
	hostmemBin string
}

func mdCmdOut(name string, args ...string) string {
	cmd := exec.Command(name, args...)
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return string(out)
}

func (b *mdDarwinBox) Loadavg() []float64 {
	return mdParseLoadavg(mdCmdOut("sysctl", "-n", "vm.loadavg"))
}

func (b *mdDarwinBox) SwapUsedMiB() *float64 {
	used, ok := probe.SwapUsed()
	if !ok {
		return nil
	}
	v := mdRound1(float64(used) / mdMiB)
	return &v
}

func (b *mdDarwinBox) Pages() map[string]float64 {
	if p := mdParseVMStat(mdCmdOut("vm_stat")); p != nil {
		return p
	}
	return map[string]float64{}
}

func (b *mdDarwinBox) Hostmem(args ...string) string {
	return strings.TrimSpace(mdCmdOut(b.hostmemBin, args...))
}

func mdPoint(box mdBox, label string, base map[string]any) map[string]any {
	p := map[string]any{
		"label":           label,
		"t":               mdStamp(),
		"loadavg":         box.Loadavg(),
		"swap_used_MiB":   box.SwapUsedMiB(),
		"hostmem_v":       box.Hostmem("-v"),
		"available_MiB":   mdIntOrNone(box.Hostmem("-mb")),
		"reclaimable_MiB": mdIntOrNone(box.Hostmem("-reclaimable", "-mb")),
	}
	for k, v := range box.Pages() {
		p[k] = v
	}
	if base != nil {
		for k, v := range mdDeltas(p, base) {
			p[k] = v
		}
	}
	return p
}

func mdStartRefusal(box mdBox, maxSwapMiB, maxLoad float64) string {
	sw := box.SwapUsedMiB()
	la := box.Loadavg()
	if maxSwapMiB >= 0 && (sw == nil || *sw > maxSwapMiB) {
		swStr := "None"
		if sw != nil {
			swStr = fmt.Sprintf("%g", *sw)
		}
		return fmt.Sprintf("system swap %s MiB over the start rule's %g", swStr, maxSwapMiB)
	}
	if maxLoad >= 0 && (len(la) == 0 || la[0] > maxLoad) {
		laStr := "None"
		if len(la) > 0 {
			laStr = fmt.Sprintf("%g", la[0])
		}
		return fmt.Sprintf("load1 %s over the start rule's %g", laStr, maxLoad)
	}
	return ""
}

// ---------------------------------------------------------------- server & sampler

type mdProcHandle struct {
	cmd    *exec.Cmd
	done   chan error
	mu     sync.Mutex
	exited bool
	rc     int
}

func mdStartProc(argv []string, logf *os.File) (*mdProcHandle, error) {
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Stdout = logf
	cmd.Stderr = logf
	setNewSession(cmd)
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	h := &mdProcHandle{cmd: cmd, done: make(chan error, 1)}
	go func() {
		err := cmd.Wait()
		rc := 0
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				rc = ee.ExitCode()
			} else {
				rc = 1
			}
		}
		h.mu.Lock()
		h.exited = true
		h.rc = rc
		h.mu.Unlock()
		h.done <- err
	}()
	return h, nil
}

func (h *mdProcHandle) poll() *int {
	h.mu.Lock()
	defer h.mu.Unlock()
	if !h.exited {
		return nil
	}
	v := h.rc
	return &v
}

func mdWaitReady(port int, proc *mdProcHandle, limit time.Duration) bool {
	deadline := time.Now().Add(limit)
	client := &http.Client{Timeout: 2 * time.Second}
	url := fmt.Sprintf("http://127.0.0.1:%d/v1/models", port)
	for time.Now().Before(deadline) {
		if proc.poll() != nil {
			return false
		}
		resp, err := client.Get(url)
		if err == nil {
			_, _ = io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode >= 200 && resp.StatusCode < 300 {
				return true
			}
		}
		time.Sleep(100 * time.Millisecond)
	}
	return false
}

func mdRequest(port int, msgs []map[string]any, timeout time.Duration, proc *mdProcHandle) map[string]any {
	body := map[string]any{
		"model":       "m",
		"max_tokens":  8,
		"temperature": 0,
		"messages":    msgs,
	}
	rawBody, _ := json.Marshal(body)
	url := fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", port)
	client := &http.Client{Timeout: timeout}
	t0 := time.Now()
	resp, err := client.Post(url, "application/json", bytes.NewReader(rawBody))
	if err != nil {
		return map[string]any{
			"status":      nil,
			"s":           mdRound1(time.Since(t0).Seconds()),
			"error":       err.Error(),
			"server_exit": proc.poll(),
		}
	}
	defer resp.Body.Close()
	respBytes, _ := io.ReadAll(resp.Body)
	elapsed := mdRound1(time.Since(t0).Seconds())
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		var parsed struct {
			Usage   any `json:"usage"`
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		_ = json.Unmarshal(respBytes, &parsed)
		txt := ""
		if len(parsed.Choices) > 0 {
			txt = parsed.Choices[0].Message.Content
		}
		return map[string]any{
			"status": resp.StatusCode,
			"s":      elapsed,
			"usage":  parsed.Usage,
			"text":   txt,
		}
	}
	s := string(respBytes)
	if len(s) > 500 {
		s = s[:500]
	}
	return map[string]any{
		"status": resp.StatusCode,
		"s":      elapsed,
		"body":   s,
	}
}

type mdSampler struct {
	box      mdBox
	pid      int
	logpath  string
	interval time.Duration
	out      io.Writer

	mu      sync.Mutex
	phase   string
	samples []map[string]any
	guard   []map[string]any
	seen    int

	stopCh chan struct{}
	doneCh chan struct{}
}

func newMDSampler(box mdBox, pid int, logpath string, interval time.Duration, initialPhase string, out io.Writer) *mdSampler {
	return &mdSampler{
		box:      box,
		pid:      pid,
		logpath:  logpath,
		interval: interval,
		out:      out,
		phase:    initialPhase,
		stopCh:   make(chan struct{}),
		doneCh:   make(chan struct{}),
	}
}

func (s *mdSampler) setPhase(p string) {
	s.mu.Lock()
	s.phase = p
	s.mu.Unlock()
}

func (s *mdSampler) readGuard() {
	raw, err := os.ReadFile(s.logpath)
	if err != nil {
		return
	}
	lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.seen < len(lines) {
		for _, l := range mdGuardLines(lines[s.seen:]) {
			s.guard = append(s.guard, map[string]any{"t": mdStamp(), "line": l})
		}
		s.seen = len(lines)
	}
}

func (s *mdSampler) sampleOnce() map[string]any {
	s.readGuard()
	s.mu.Lock()
	ph := s.phase
	s.mu.Unlock()

	rec := map[string]any{
		"t":             mdStamp(),
		"phase":         ph,
		"swap_used_MiB": s.box.SwapUsedMiB(),
	}
	for k, v := range mdParseTask(s.box.Hostmem("-pid", strconv.Itoa(s.pid))) {
		rec[k] = v
	}
	for k, v := range s.box.Pages() {
		rec[k] = v
	}
	s.mu.Lock()
	s.samples = append(s.samples, rec)
	s.mu.Unlock()
	return rec
}

func (s *mdSampler) start() {
	go func() {
		defer close(s.doneCh)
		last := time.Now()
		for {
			select {
			case <-s.stopCh:
				s.readGuard()
				return
			default:
			}
			sample := s.sampleOnce()
			if time.Since(last) >= mdHeartbeatS {
				last = time.Now()
				s.mu.Lock()
				ph, n := s.phase, len(s.samples)
				s.mu.Unlock()
				var fpStr any = nil
				if fp, ok := sample["phys_footprint"].(int64); ok && fp != 0 {
					fpStr = int64(math.Round(float64(fp) / mdMiB))
				}
				mdLog(s.out, fmt.Sprintf("  %s: %d samples, swap %v MiB, footprint %v MiB, wired %v MiB",
					ph, n, sample["swap_used_MiB"], fpStr, sample["wired_MiB"]))
			}
			select {
			case <-s.stopCh:
				s.readGuard()
				return
			case <-time.After(s.interval):
			}
		}
	}()
}

func (s *mdSampler) stop() {
	close(s.stopCh)
	<-s.doneCh
}

func mdPeaks(samples []map[string]any, before map[string]any) map[string]any {
	out := make(map[string]any)
	for _, k := range []string{"phys_footprint", "compressed", "compressed_peak", "resident"} {
		var maxV int64
		found := false
		for _, s := range samples {
			if v, ok := s[k].(int64); ok {
				if !found || v > maxV {
					maxV = v
					found = true
				}
			}
		}
		if found {
			out[k+"_MiB"] = int64(math.Round(float64(maxV) / mdMiB))
		} else {
			out[k+"_MiB"] = nil
		}
	}
	for _, k := range []string{"swap_used_MiB", "wired_MiB", "file_backed_MiB"} {
		var maxV float64
		found := false
		for _, s := range samples {
			if v, ok := mdAsFloat(s[k]); ok {
				if !found || v > maxV {
					maxV = v
					found = true
				}
			}
		}
		if found {
			out[k] = maxV
			if bv, ok := mdAsFloat(before[k]); ok {
				out[k+"_from_before"] = mdRound1(maxV - bv)
			} else {
				out[k+"_from_before"] = nil
			}
		} else {
			out[k] = nil
			out[k+"_from_before"] = nil
		}
	}
	return out
}

func mdAsFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case *float64:
		if x != nil {
			return *x, true
		}
	}
	return 0, false
}

type mdCellOpts struct {
	name       string
	serveCmd   []string
	box        mdBox
	text       string
	port       int
	outDir     string
	gap        time.Duration
	interval   time.Duration
	reqTimeout time.Duration
	// req2Timeout is request 2's client timeout; zero means reqTimeout.
	req2Timeout time.Duration
	settle      time.Duration
	modelPath   string
	extra       []string
	logOut      io.Writer
}

func mdRunCell(opts mdCellOpts) map[string]any {
	modelPath := opts.modelPath
	extra := append([]string(nil), opts.extra...)
	if modelPath == "" {
		spec := mdCells()[opts.name]
		modelPath = spec.model
		extra = append([]string(nil), spec.extra...)
	}
	backend := "metal"
	if strings.HasPrefix(opts.name, "cpu:") {
		backend = "cpu"
	}
	logpath := filepath.Join(opts.outDir, "serve-"+strings.ReplaceAll(opts.name, ":", "-")+".log")
	before := mdPoint(opts.box, "before", nil)
	points := []map[string]any{before}
	rec := map[string]any{
		"cell":    opts.name,
		"model":   modelPath,
		"backend": backend,
		"flags":   extra,
		"gap_s":   opts.gap.Seconds(),
		"points":  points,
	}
	logf, err := os.Create(logpath)
	if err != nil {
		rec["void"] = fmt.Sprintf("cannot open log: %v", err)
		return rec
	}
	tLoad := time.Now()
	mdLog(opts.logOut, fmt.Sprintf("cell %s: loading %s", opts.name, modelPath))
	argv := append(append([]string(nil), opts.serveCmd...), "-backend", backend, "-model", "m="+modelPath, "-addr", fmt.Sprintf("127.0.0.1:%d", opts.port))
	argv = append(argv, extra...)
	proc, err := mdStartProc(argv, logf)
	if err != nil {
		logf.Close()
		rec["void"] = fmt.Sprintf("failed to start serve: %v", err)
		return rec
	}

	var sampler *mdSampler
	defer func() {
		if sampler != nil {
			sampler.stop()
			rec["samples"] = sampler.samples
			rec["peaks"] = mdPeaks(sampler.samples, before)
			rec["guard_lines"] = sampler.guard
		}
		stopProcessGroup(proc.cmd, proc.done, 30*time.Second)
		logf.Close()
		raw, _ := os.ReadFile(logpath)
		lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
		if len(lines) > 0 && lines[len(lines)-1] == "" {
			lines = lines[:len(lines)-1]
		}
		if sampler == nil {
			var gl []map[string]any
			for _, l := range mdGuardLines(lines) {
				gl = append(gl, map[string]any{"t": nil, "line": l})
			}
			rec["guard_lines"] = gl
		}
		if _, isVoid := rec["void"]; isVoid {
			start := max(0, len(lines)-20)
			rec["log_tail"] = lines[start:]
		}
	}()

	if !mdWaitReady(opts.port, proc, 900*time.Second) {
		msg := "the server did not come up"
		if rc := proc.poll(); rc != nil {
			msg += fmt.Sprintf(" (exit %d)", *rc)
		}
		rec["void"] = msg
		return rec
	}
	rec["load_s"] = mdRound1(time.Since(tLoad).Seconds())
	time.Sleep(opts.settle)
	points = append(points, mdPoint(opts.box, "loaded", before))
	rec["points"] = points
	rec["task_loaded"] = mdParseTask(opts.box.Hostmem("-pid", strconv.Itoa(proc.cmd.Process.Pid)))

	sampler = newMDSampler(opts.box, proc.cmd.Process.Pid, logpath, opts.interval, "request 1", opts.logOut)
	sampler.start()

	mdLog(opts.logOut, fmt.Sprintf("cell %s: request 1", opts.name))
	req1 := mdRequest(opts.port, mdMessages(opts.name, opts.text, false), opts.reqTimeout, proc)
	rec["request1"] = req1
	points = append(points, mdPoint(opts.box, "after request 1", before))
	rec["points"] = points

	sampler.setPhase("gap")
	mdLog(opts.logOut, fmt.Sprintf("cell %s: request 1 %v in %v s; %g s gap", opts.name, req1["status"], req1["s"], opts.gap.Seconds()))
	time.Sleep(opts.gap)
	points = append(points, mdPoint(opts.box, fmt.Sprintf("%g s after request 1", opts.gap.Seconds()), before))
	rec["points"] = points

	sampler.setPhase("request 2")
	req2 := mdRequest(opts.port, mdMessages(opts.name, opts.text, true), cmp.Or(opts.req2Timeout, opts.reqTimeout), proc)
	rec["request2"] = req2
	mdLog(opts.logOut, fmt.Sprintf("cell %s: request 2 %v in %v s", opts.name, req2["status"], req2["s"]))
	rec["server_alive_after"] = proc.poll() == nil
	points = append(points, mdPoint(opts.box, "after request 2", before))
	rec["points"] = points
	return rec
}

func mdPreamble(repo string) (string, error) {
	var b strings.Builder
	for _, p := range mdSources {
		cmd := exec.Command("git", "-C", repo, "show", mdPin+":"+p)
		out, err := cmd.Output()
		if err != nil {
			return "", fmt.Errorf("git show %s:%s: %w", mdPin, p, err)
		}
		b.Write(out)
		if b.Len() >= mdChars {
			break
		}
	}
	s := b.String()
	if len(s) > mdChars {
		s = s[:mdChars]
	}
	return s, nil
}

func mdBuildHostmem(repo, outDir string) (string, error) {
	dst := filepath.Join(outDir, "hostmem")
	cmd := exec.Command("go", "build", "-o", dst, "./cmd/hostmem")
	cmd.Dir = repo
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("mem_darwin: go build ./cmd/hostmem failed in %s: %s", repo, strings.TrimSpace(string(out)))
	}
	return dst, nil
}

func runMemDarwin(args []string) int {
	return runMemDarwinWith(args, nil, os.Stdout, os.Stderr)
}

func runMemDarwinWith(args []string, box mdBox, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("mem-darwin", flag.ContinueOnError)
	fs.SetOutput(errOut)
	serve := fs.String("serve", "", "serve binary path (required)")
	outDir := fs.String("out", "", "output directory (required)")
	repo := fs.String("repo", "", "checkout holding PIN for the prompt text (required)")
	var cells stringSliceFlag
	fs.Var(&cells, "cell", "cell name (repeatable, required)")
	hostmemBin := fs.String("hostmem", "", "built cmd/hostmem binary (default: built into --out)")
	gapS := fs.Float64("gap", 60, "seconds between request 1's end and request 2")
	intervalS := fs.Float64("interval", 1.0, "seconds between samples")
	reqTimeoutS := fs.Float64("req-timeout", 900, "request timeout in seconds")
	maxSwapMiB := fs.Float64("max-swap-mib", 2048, "start rule: max system swap MiB (negative waives)")
	maxLoad := fs.Float64("max-load", 4, "start rule: max 1-minute load (negative waives)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *serve == "" || *outDir == "" || *repo == "" || len(cells) == 0 {
		fmt.Fprintln(errOut, "mem-darwin: --serve, --out, --repo, and at least one --cell are required")
		return 2
	}
	valid := mdCells()
	for _, c := range cells {
		if _, ok := valid[c]; !ok {
			var names []string
			for k := range valid {
				names = append(names, k)
			}
			sort.Strings(names)
			fmt.Fprintf(errOut, "mem-darwin: unknown --cell %q (choices: %s)\n", c, strings.Join(names, ", "))
			return 2
		}
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintf(errOut, "mem-darwin: mkdir %s: %v\n", *outDir, err)
		return 1
	}
	if box == nil {
		hm := *hostmemBin
		if hm == "" {
			var err error
			hm, err = mdBuildHostmem(ccRepoRoot(), *outDir)
			if err != nil {
				fmt.Fprintln(errOut, err)
				return 1
			}
		}
		box = &mdDarwinBox{hostmemBin: hm}
	}
	var text string
	hasText := false
	for i, name := range cells {
		recPath := filepath.Join(*outDir, "cell-"+strings.ReplaceAll(name, ":", "-")+".json")
		if why := mdStartRefusal(box, *maxSwapMiB, *maxLoad); why != "" {
			refused := map[string]any{
				"cell":       name,
				"refused":    why,
				"start_rule": map[string]float64{"max_swap_mib": *maxSwapMiB, "max_load": *maxLoad},
			}
			b, _ := json.MarshalIndent(refused, "", " ")
			_ = os.WriteFile(recPath, b, 0o644)
			mdLog(out, fmt.Sprintf("cell %s: REFUSED: %s", name, why))
			return mdRetryRC
		}
		if !hasText && !strings.HasPrefix(name, "tower:") {
			var err error
			text, err = mdPreamble(*repo)
			if err != nil {
				fmt.Fprintln(errOut, err)
				return 1
			}
			hasText = true
		}
		t0 := time.Now()
		rec := mdRunCell(mdCellOpts{
			name:       name,
			serveCmd:   []string{*serve},
			box:        box,
			text:       text,
			port:       mdPort + i,
			outDir:     *outDir,
			gap:        time.Duration(*gapS * float64(time.Second)),
			interval:   time.Duration(*intervalS * float64(time.Second)),
			reqTimeout: time.Duration(*reqTimeoutS * float64(time.Second)),
			settle:     3 * time.Second,
			logOut:     out,
		})
		rec["start_rule"] = map[string]float64{"max_swap_mib": *maxSwapMiB, "max_load": *maxLoad}
		rec["cell_wall_s"] = mdRound1(time.Since(t0).Seconds())
		b, _ := json.MarshalIndent(rec, "", " ")
		_ = os.WriteFile(recPath, b, 0o644)
		summary := make(map[string]any, len(rec))
		for k, v := range rec {
			if k != "samples" {
				summary[k] = v
			}
		}
		sb, _ := json.MarshalIndent(summary, "", " ")
		fmt.Fprintln(out, string(sb))
	}
	return 0
}
