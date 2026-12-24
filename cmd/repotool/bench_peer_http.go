package main

import (
	"bufio"
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"image"
	"image/draw"
	"image/png"
	"io"
	"math"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// ---- HTTP streaming & readiness ---------------------------------------------------------------

type bpStreamEvent struct {
	Text   string
	Count  *int
	EvalNS *int64
}

func bpWaitPort(port int, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	for time.Now().Before(deadline) {
		conn, err := net.DialTimeout("tcp", addr, time.Second)
		if err == nil {
			_ = conn.Close()
			return true
		}
		time.Sleep(500 * time.Millisecond)
	}
	return false
}

func bpWaitLlamaCppReady(port int, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	url := fmt.Sprintf("http://127.0.0.1:%d/health", port)
	client := &http.Client{Timeout: 2 * time.Second}
	for time.Now().Before(deadline) {
		resp, err := client.Get(url)
		if err == nil {
			var doc map[string]any
			_ = json.NewDecoder(resp.Body).Decode(&doc)
			_ = resp.Body.Close()
			if doc["status"] == "ok" {
				return true
			}
		}
		time.Sleep(500 * time.Millisecond)
	}
	return false
}

func bpParseOpenAI(line string) *bpStreamEvent {
	if !strings.HasPrefix(line, "data:") {
		return nil
	}
	body := strings.TrimSpace(line[5:])
	if body == "[DONE]" {
		return nil
	}
	var d map[string]any
	if err := json.Unmarshal([]byte(body), &d); err != nil {
		return nil
	}
	if u, ok := d["usage"].(map[string]any); ok {
		if ct, ok := u["completion_tokens"]; ok && ct != nil {
			if f, ok := vrNum(ct); ok {
				n := int(f)
				return &bpStreamEvent{Count: &n}
			}
		}
	}
	ch, _ := d["choices"].([]any)
	if len(ch) == 0 {
		return nil
	}
	c0, _ := ch[0].(map[string]any)
	if c0 == nil {
		return nil
	}
	if fr, ok := c0["finish_reason"]; ok && fr != nil {
		return nil
	}
	dl, _ := c0["delta"].(map[string]any)
	if dl == nil {
		return nil
	}
	content, _ := dl["content"].(string)
	if role, ok := dl["role"]; ok && role != nil && content == "" {
		return nil
	}
	return &bpStreamEvent{Text: content}
}

func bpParseOllama(line string) *bpStreamEvent {
	var d map[string]any
	if err := json.Unmarshal([]byte(line), &d); err != nil {
		return nil
	}
	if done, _ := d["done"].(bool); done {
		if ec, ok := d["eval_count"]; ok && ec != nil {
			if f, ok := vrNum(ec); ok {
				n := int(f)
				ev := &bpStreamEvent{Count: &n}
				if ed, ok := vrNum(d["eval_duration"]); ok {
					ns := int64(ed)
					ev.EvalNS = &ns
				}
				return ev
			}
		}
		return nil
	}
	msg, _ := d["message"].(map[string]any)
	text, _ := msg["content"].(string)
	return &bpStreamEvent{Text: text}
}

type bpStreamResult struct {
	Intervals int
	TSend     time.Time
	TFirst    time.Time
	TLast     time.Time
	HasFirst  bool
	HasLast   bool
	Chunks    int
	Reported  *int
}

func bpPostStream(url string, payload map[string]any, parse func(string) *bpStreamEvent) (bpStreamResult, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return bpStreamResult{}, err
	}
	client := &http.Client{Timeout: 600 * time.Second}
	tSend := time.Now()
	resp, err := client.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		return bpStreamResult{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return bpStreamResult{}, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	res := bpStreamResult{TSend: tSend}
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		ev := parse(line)
		if ev == nil {
			continue
		}
		if ev.Count != nil {
			res.Reported = ev.Count
			continue
		}
		if ev.Text != "" {
			res.Chunks++
		}
		now := time.Now()
		if !res.HasFirst {
			res.TFirst = now
			res.HasFirst = true
		} else {
			res.Intervals++
			res.TLast = now
			res.HasLast = true
		}
	}
	if err := sc.Err(); err != nil {
		return res, err
	}
	return res, nil
}

// ---- Embeddings & vision helpers --------------------------------------------------------------

func bpEmbedFillerText(approxTokens int) string {
	words := int(float64(approxTokens) / 1.3)
	if words < 4 {
		words = 4
	}
	parts := make([]string, words)
	for i := range parts {
		parts[i] = "the"
	}
	return strings.Join(parts, " ")
}

func bpEmbedPayloadGoinfer(texts []string) map[string]any {
	return map[string]any{"model": "bench", "input": texts}
}

func bpEmbedPayloadOllama(tag string, texts []string) map[string]any {
	return map[string]any{"model": tag, "input": texts}
}

func bpEmbedPost(url string, payload map[string]any) (*int, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	client := &http.Client{Timeout: 120 * time.Second}
	resp, err := client.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	var d map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&d); err != nil {
		return nil, err
	}
	if u, ok := d["usage"].(map[string]any); ok {
		if f, ok := vrNum(u["prompt_tokens"]); ok && f > 0 {
			n := int(f)
			return &n, nil
		}
		if f, ok := vrNum(u["total_tokens"]); ok && f > 0 {
			n := int(f)
			return &n, nil
		}
	}
	if f, ok := vrNum(d["prompt_eval_count"]); ok && f > 0 {
		n := int(f)
		return &n, nil
	}
	return nil, nil
}

// bpFreshImage loads basePath as PNG, XORs each pixel's red-channel LSB with a deterministic
// pseudorandom bit seeded by 1_000_003*(i+1), and returns the re-encoded PNG bytes.
func bpFreshImage(basePath string, i int) ([]byte, error) {
	f, err := os.Open(basePath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	src, _, err := image.Decode(f)
	if err != nil {
		return nil, err
	}
	b := src.Bounds()
	dst := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(dst, dst.Bounds(), src, b.Min, draw.Src)
	rng := rand.New(rand.NewSource(int64(1_000_003 * (i + 1))))
	for y := 0; y < b.Dy(); y++ {
		row := y * dst.Stride
		for x := 0; x < b.Dx(); x++ {
			off := row + x*4
			dst.Pix[off] ^= byte(rng.Intn(2))
		}
	}
	var out bytes.Buffer
	if err := png.Encode(&out, dst); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

func bpVisionPayloadGoinfer(b64 string) map[string]any {
	return map[string]any{
		"model":          "bench",
		"stream":         true,
		"max_tokens":     1,
		"stream_options": map[string]any{"include_usage": true},
		"messages": []map[string]any{{
			"role": "user",
			"content": []map[string]any{
				{"type": "text", "text": "Describe this image."},
				{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + b64}},
			},
		}},
	}
}

func bpVisionPayloadOllama(tag, b64 string) map[string]any {
	return map[string]any{
		"model":   tag,
		"stream":  true,
		"options": map[string]any{"num_gpu": 0},
		"messages": []map[string]any{{
			"role":    "user",
			"content": "Describe this image.",
			"images":  []string{b64},
		}},
	}
}

// ---- System probes & watchers -----------------------------------------------------------------

var (
	bpForeignRe       = regexp.MustCompile(`^(?:goinfer\S*|serve\S*|ollama|llama-server|\S+\.test)$`)
	bpTopIdleRe       = regexp.MustCompile(`CPU usage: [\d.]+% user, [\d.]+% sys, ([\d.]+)% idle`)
	bpVersionSemverRe = regexp.MustCompile(`\d+\.\d+\.\d+`)
	bpLlamaVerRe      = regexp.MustCompile(`version:\s*(.+)`)
	bpVMStatPageRe    = regexp.MustCompile(`page size of (\d+) bytes`)
	bpVMStatInRe      = regexp.MustCompile(`(?m)^Swapins:\s+(\d+)\.`)
	bpVMStatOutRe     = regexp.MustCompile(`(?m)^Swapouts:\s+(\d+)\.`)
)

func bpSh(args ...string) string {
	if len(args) == 0 {
		return ""
	}
	out, err := exec.Command(args[0], args[1:]...).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func bpProcStatCPU() (int64, int64, bool) {
	b, err := os.ReadFile("/proc/stat")
	if err != nil {
		return 0, 0, false
	}
	first, _, _ := strings.Cut(string(b), "\n")
	fields := strings.Fields(first)
	if len(fields) < 5 {
		return 0, 0, false
	}
	var vals []int64
	var total int64
	for _, s := range fields[1:] {
		v, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			return 0, 0, false
		}
		vals = append(vals, v)
		total += v
	}
	idle := vals[3]
	if len(vals) > 4 {
		idle += vals[4]
	}
	return total - idle, total, true
}

func bpCPUBusyPct(windowS float64) *float64 {
	if runtime.GOOS == "linux" {
		b0, t0, ok0 := bpProcStatCPU()
		if !ok0 {
			return nil
		}
		time.Sleep(time.Duration(windowS * float64(time.Second)))
		b1, t1, ok1 := bpProcStatCPU()
		if !ok1 {
			return nil
		}
		den := t1 - t0
		if den < 1 {
			den = 1
		}
		v := math.Round(1000.0*float64(b1-b0)/float64(den)) / 10.0
		return &v
	}
	if runtime.GOOS == "darwin" {
		sec := int(math.Round(windowS))
		if sec < 1 {
			sec = 1
		}
		out := bpSh("top", "-l", "2", "-s", strconv.Itoa(sec), "-n", "0")
		matches := bpTopIdleRe.FindAllStringSubmatch(out, -1)
		if len(matches) >= 2 {
			if idle, err := strconv.ParseFloat(matches[len(matches)-1][1], 64); err == nil {
				v := math.Round((100.0-idle)*10.0) / 10.0
				return &v
			}
		}
	}
	return nil
}

func bpCPUSeconds(t string) float64 {
	days := 0
	rest := t
	if d, r, ok := strings.Cut(t, "-"); ok {
		days, _ = strconv.Atoi(d)
		rest = r
	}
	secs := 0.0
	for _, part := range strings.Split(rest, ":") {
		v, _ := strconv.ParseFloat(part, 64)
		secs = secs*60 + v
	}
	return secs + float64(days)*86400
}

type bpWorkload struct {
	Name string
	CPU  float64
}

type bpActiveWorkload struct {
	PID  int
	Name string
	CPU  float64
}

func bpTimedWorkloads() map[int]bpWorkload {
	out := map[int]bpWorkload{}
	me := os.Getpid()
	if runtime.GOOS == "linux" {
		entries, err := os.ReadDir("/proc")
		if err != nil {
			return out
		}
		const tick = 100.0
		for _, e := range entries {
			pid, err := strconv.Atoi(e.Name())
			if err != nil || pid == me {
				continue
			}
			b, err := os.ReadFile(filepath.Join("/proc", e.Name(), "stat"))
			if err != nil {
				continue
			}
			raw := string(b)
			l := strings.IndexByte(raw, '(')
			r := strings.LastIndexByte(raw, ')')
			if l < 0 || r <= l || r+2 >= len(raw) {
				continue
			}
			name := raw[l+1 : r]
			if !bpForeignRe.MatchString(name) {
				continue
			}
			fields := strings.Fields(raw[r+2:])
			if len(fields) < 13 {
				continue
			}
			utime, err1 := strconv.ParseInt(fields[11], 10, 64)
			stime, err2 := strconv.ParseInt(fields[12], 10, 64)
			if err1 == nil && err2 == nil {
				out[pid] = bpWorkload{Name: name, CPU: float64(utime+stime) / tick}
			}
		}
		return out
	}
	for _, line := range strings.Split(bpSh("ps", "-Ao", "pid=,time=,comm="), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 3 {
			continue
		}
		pid, err := strconv.Atoi(fields[0])
		if err != nil || pid == me {
			continue
		}
		name := filepath.Base(strings.Join(fields[2:], " "))
		if bpForeignRe.MatchString(name) {
			out[pid] = bpWorkload{Name: name, CPU: bpCPUSeconds(fields[1])}
		}
	}
	return out
}

func bpInstantIdleSample(windowS float64) (*float64, []bpActiveWorkload) {
	before := bpTimedWorkloads()
	t0 := time.Now()
	busy := bpCPUBusyPct(windowS)
	span := time.Since(t0).Seconds()
	if span < 0.1 {
		span = 0.1
	}
	after := bpTimedWorkloads()
	var active []bpActiveWorkload
	for pid, aw := range after {
		if bw, ok := before[pid]; ok && aw.CPU-bw.CPU > 0.05*span {
			active = append(active, bpActiveWorkload{
				PID: pid, Name: aw.Name, CPU: math.Round((aw.CPU-bw.CPU)*100) / 100,
			})
		}
	}
	return busy, active
}

func bpThermalState() string {
	if runtime.GOOS != "darwin" {
		return ""
	}
	raw := bpSh("pmset", "-g", "therm")
	var parts []string
	for _, l := range strings.Split(raw, "\n") {
		if t := strings.TrimSpace(l); t != "" {
			parts = append(parts, t)
		}
	}
	return strings.Join(parts, " / ")
}

func bpGPUState() map[string]any {
	out := bpSh("nvidia-smi", "--query-gpu=driver_version,name,temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits")
	if out == "" {
		return nil
	}
	first, _, _ := strings.Cut(out, "\n")
	f := strings.Split(first, ",")
	if len(f) < 5 {
		return nil
	}
	parseInt := func(s string) any {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil {
			return nil
		}
		return n
	}
	return map[string]any{
		"driver":        strings.TrimSpace(f[0]),
		"name":          strings.TrimSpace(f[1]),
		"temp_c":        parseInt(f[2]),
		"mem_used_mib":  parseInt(f[3]),
		"mem_total_mib": parseInt(f[4]),
	}
}

func bpGPUComputeApps() []string {
	out := bpSh("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader")
	var apps []string
	for _, l := range strings.Split(out, "\n") {
		if t := strings.TrimSpace(l); t != "" {
			apps = append(apps, t)
		}
	}
	return apps
}

func bpOllamaVersion(bin string) any {
	m := bpVersionSemverRe.FindString(bpSh(bin, "--version"))
	if m == "" {
		return nil
	}
	return m
}

func bpLlamaCppVersion(bin string) any {
	cmd := exec.Command(bin, "--version")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil && stderr.Len() == 0 {
		return nil
	}
	out := stderr.String()
	if m := bpLlamaVerRe.FindStringSubmatch(out); m != nil {
		return strings.TrimSpace(m[1])
	}
	if t := strings.TrimSpace(out); t != "" {
		return t
	}
	return nil
}

func bpParseVMStat(text string) (*float64, *float64) {
	pm := bpVMStatPageRe.FindStringSubmatch(text)
	if pm == nil {
		return nil, nil
	}
	pageBytes, err := strconv.ParseFloat(pm[1], 64)
	if err != nil {
		return nil, nil
	}
	readField := func(re *regexp.Regexp) *float64 {
		m := re.FindStringSubmatch(text)
		if m == nil {
			return nil
		}
		v, err := strconv.ParseFloat(m[1], 64)
		if err != nil {
			return nil
		}
		mb := v * pageBytes / float64(1<<20)
		return &mb
	}
	return readField(bpVMStatInRe), readField(bpVMStatOutRe)
}

func bpGroupRSSKB(pgid int) *int {
	out := bpSh("ps", "-eo", "pgid,rss")
	total, seen := 0, false
	for _, line := range strings.Split(out, "\n") {
		parts := strings.Fields(line)
		if len(parts) != 2 {
			continue
		}
		pg, err1 := strconv.Atoi(parts[0])
		rss, err2 := strconv.Atoi(parts[1])
		if err1 != nil || err2 != nil {
			continue
		}
		if pg == pgid {
			total += rss
			seen = true
		}
	}
	if !seen {
		return nil
	}
	return &total
}

type bpRSSSampler struct {
	pgid   int
	mu     sync.Mutex
	peakKB *int
	stopCh chan struct{}
	doneCh chan struct{}
}

func newBPRSSSampler(pid int) *bpRSSSampler {
	return &bpRSSSampler{
		pgid:   bpGetPGID(pid),
		stopCh: make(chan struct{}),
		doneCh: make(chan struct{}),
	}
}

func (s *bpRSSSampler) Start() *bpRSSSampler {
	go func() {
		defer close(s.doneCh)
		for {
			if v := bpGroupRSSKB(s.pgid); v != nil {
				s.mu.Lock()
				if s.peakKB == nil || *v > *s.peakKB {
					val := *v
					s.peakKB = &val
				}
				s.mu.Unlock()
			}
			select {
			case <-s.stopCh:
				return
			case <-time.After(200 * time.Millisecond):
			}
		}
	}()
	return s
}

func (s *bpRSSSampler) Stop() *int {
	select {
	case <-s.stopCh:
	default:
		close(s.stopCh)
	}
	select {
	case <-s.doneCh:
	case <-time.After(2 * time.Second):
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.peakKB
}

// bpSwapWatch records system swap over one cell, as context: it voids nothing (vrServerSwap is the verdict). The one
// exception is its kill, BENCH_SWAP_KILL_MB, which stops the server, so that cell has no result to keep.
type bpSwapWatch struct {
	readUsed   func() *float64
	readIO     func() (*float64, *float64)
	killFn     func(pgid int)
	pollS      time.Duration
	base       *float64
	baseIn     *float64
	baseOut    *float64
	swapin     *float64
	swapout    *float64
	peak       float64
	peakAbs    *float64
	unreadable bool
	killed     string
	pgid       int
	killMB     *float64

	mu      sync.Mutex
	started bool
	stopped bool
	stopCh  chan struct{}
	doneCh  chan struct{}
}

func newBPSwapWatch(readUsed func() *float64, readIO func() (*float64, *float64), env map[string]string) *bpSwapWatch {
	if readUsed == nil {
		readUsed = vrSwapUsedMB
	}
	if readIO == nil {
		readIO = vrSwapIOMB
	}
	base := readUsed()
	baseIn, baseOut := readIO()
	var peakAbs *float64
	if base != nil {
		v := *base
		peakAbs = &v
	}
	var killMB *float64
	killStr := ""
	if env != nil {
		killStr = strings.TrimSpace(env["BENCH_SWAP_KILL_MB"])
	} else {
		killStr = strings.TrimSpace(os.Getenv("BENCH_SWAP_KILL_MB"))
	}
	if killStr != "" {
		if f, err := strconv.ParseFloat(killStr, 64); err == nil {
			killMB = &f
		}
	}
	return &bpSwapWatch{
		readUsed:   readUsed,
		readIO:     readIO,
		killFn:     func(pgid int) { bpKillPG(pgid, syscall.SIGKILL) },
		pollS:      time.Second,
		base:       base,
		baseIn:     baseIn,
		baseOut:    baseOut,
		peakAbs:    peakAbs,
		unreadable: base == nil,
		killMB:     killMB,
		stopCh:     make(chan struct{}),
		doneCh:     make(chan struct{}),
	}
}

func (w *bpSwapWatch) PollOnce() {
	now := w.readUsed()
	w.mu.Lock()
	defer w.mu.Unlock()
	if now == nil || w.base == nil {
		w.unreadable = true
		return
	}
	growth := *now - *w.base
	if growth > w.peak {
		w.peak = growth
	}
	if w.peakAbs == nil || *now > *w.peakAbs {
		v := *now
		w.peakAbs = &v
	}
	if w.killMB != nil && w.peak > *w.killMB && w.pgid > 0 && w.killed == "" {
		w.killed = fmt.Sprintf("swap grew +%.0f MB (> %.0f); server killed", w.peak, *w.killMB)
		w.killFn(w.pgid)
	}
}

func (w *bpSwapWatch) Start(pid int) *bpSwapWatch {
	w.mu.Lock()
	w.pgid = bpGetPGID(pid)
	w.started = true
	w.mu.Unlock()
	go func() {
		defer close(w.doneCh)
		for {
			w.PollOnce()
			select {
			case <-w.stopCh:
				return
			case <-time.After(w.pollS):
			}
		}
	}()
	return w
}

func (w *bpSwapWatch) VoidReason() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.killed
}

// bpStopSwapWatch ends a cell's swap watch and returns its record, with why the cell is void on swap, if it is, under
// swap_void: the watch's kill, or the server's own swap in the cell's memory record mem.
func bpStopSwapWatch(w *bpSwapWatch, mem map[string]any) (rec map[string]any, void string) {
	rec = w.Stop()
	if void = cmp.Or(w.VoidReason(), bpServerSwap(mem).Void()); void != "" {
		rec["swap_void"] = void
	}
	return rec, void
}

func (w *bpSwapWatch) Stop() map[string]any {
	w.mu.Lock()
	wasStarted := w.started
	alreadyStopped := w.stopped
	w.stopped = true
	w.mu.Unlock()
	if !alreadyStopped {
		close(w.stopCh)
		if wasStarted {
			select {
			case <-w.doneCh:
			case <-time.After(5 * time.Second):
			}
		}
		w.PollOnce()
		nowIn, nowOut := w.readIO()
		w.mu.Lock()
		if w.baseIn != nil && nowIn != nil {
			d := *nowIn - *w.baseIn
			w.swapin = &d
		}
		if w.baseOut != nil && nowOut != nil {
			d := *nowOut - *w.baseOut
			w.swapout = &d
		}
		w.mu.Unlock()
	}
	w.mu.Lock()
	unreadable := w.unreadable
	peak := w.peak
	peakAbs := w.peakAbs
	base := w.base
	killed := w.killed
	swapin := w.swapin
	swapout := w.swapout
	w.mu.Unlock()

	var growthOut, peakAbsOut any
	if !unreadable {
		growthOut = math.Round(peak*10000) / 10000
		if peakAbs != nil {
			peakAbsOut = *peakAbs
		}
	}
	var swapinOut, swapoutOut any
	if swapin != nil {
		swapinOut = math.Round(*swapin*10) / 10
	}
	if swapout != nil {
		swapoutOut = math.Round(*swapout*10) / 10
	}
	var killedOut any
	if killed != "" {
		killedOut = killed
	}
	var voidOut any
	if vr := w.VoidReason(); vr != "" {
		voidOut = vr
	}
	return map[string]any{
		"swap_base_mb":   vrFloatOrNil(base),
		"swap_growth_mb": growthOut,
		"swap_peak_mb":   peakAbsOut,
		"swap_killed":    killedOut,
		"swapin_mb":      swapinOut,
		"swapout_mb":     swapoutOut,
		"swap_void":      voidOut,
	}
}
