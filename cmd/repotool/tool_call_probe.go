package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	tcpFullHashLimit   = 64 << 20
	tcpSampleChunkSize = 1 << 20
)

type toolProbeManifest struct {
	ServeBin   string          `json:"serve_bin"`
	GoinferRev string          `json:"goinfer_rev"`
	MaxLoadAvg float64         `json:"max_load_avg,omitempty"`
	MaxTokens  int             `json:"max_tokens,omitempty"`
	Cells      []toolProbeCell `json:"cells"`
}

type toolProbeCell struct {
	Name       string   `json:"name"`
	Family     string   `json:"family"`
	Renderer   string   `json:"renderer"`
	ModelPath  string   `json:"model_path"`
	Args       []string `json:"args"`
	MaxTokens  int      `json:"max_tokens,omitempty"`
	WantDecode string   `json:"want_decode,omitempty"`
}

type toolProbeTask struct {
	ID       int
	Prompt   string
	WantTool string
	ArgKey   string
	WantSub  string
	NoTool   bool
}

type toolProbeHostSnap struct {
	LoadAvg1m      float64 `json:"loadavg_1m"`
	MemAvailMB     int64   `json:"mem_available_mb,omitempty"`
	SystemSwapMB   int64   `json:"system_swap_mb,omitempty"`
	VRAMUsedMiB    int64   `json:"vram_used_mib,omitempty"`
	VRAMFreeMiB    int64   `json:"vram_free_mib,omitempty"`
	ProcVmHWMMB    int64   `json:"proc_vm_hwm_mb,omitempty"`
	ProcVmSwapMB   int64   `json:"proc_vm_swap_mb,omitempty"`
	VoidLoadReason string  `json:"void_load_reason,omitempty"`
}

type toolProbePassCounts struct {
	Total            int `json:"total"`
	Attempted        int `json:"attempted"`
	SchemaValid      int `json:"schema_valid"`
	ValidOnTarget    int `json:"valid_on_target"`
	ValidWrongTarget int `json:"valid_wrong_target"`
	SchemaInvalid    int `json:"schema_invalid"`
	Truncated        int `json:"truncated"`
	UnwrappedInText  int `json:"unwrapped_in_text"`
	ProseAbstained   int `json:"prose_abstained"`
	NoCallReturned   int `json:"no_call_returned"`
	HTTPError        int `json:"http_error"`
	AbstainTotal     int `json:"abstain_total,omitempty"`
	AbstainOK        int `json:"abstain_ok,omitempty"`
	AbstainCalled    int `json:"abstain_called,omitempty"`
}

type toolProbeCellSummary struct {
	Schema         string              `json:"schema"`
	CellKey        string              `json:"cell_key"`
	At             string              `json:"at"`
	GoinferRev     string              `json:"goinfer_rev"`
	Name           string              `json:"name"`
	Family         string              `json:"family"`
	Renderer       string              `json:"renderer"`
	ModelPath      string              `json:"model_path"`
	Args           []string            `json:"args"`
	Status         string              `json:"status"`
	Reason         string              `json:"reason,omitempty"`
	ServedModelID  string              `json:"served_model_id,omitempty"`
	ForcedToolCall string              `json:"forced_tool_call,omitempty"`
	ContextWindow  int                 `json:"context_window,omitempty"`
	DecodePath     string              `json:"decode_path,omitempty"`
	ChatBanner     string              `json:"chat_banner,omitempty"`
	FitLine        string              `json:"fit_line,omitempty"`
	LoadMS         int64               `json:"load_ms,omitempty"`
	ElapsedMS      int64               `json:"elapsed_ms,omitempty"`
	Host           toolProbeHostSnap   `json:"host"`
	Auto           toolProbePassCounts `json:"auto"`
	Required       toolProbePassCounts `json:"required"`
}

type toolProbeSample struct {
	Cell         string          `json:"cell"`
	CellKey      string          `json:"cell_key"`
	Mode         string          `json:"mode"`
	TaskID       int             `json:"task_id"`
	NoTool       bool            `json:"no_tool,omitempty"`
	Prompt       string          `json:"prompt"`
	HTTPStatus   int             `json:"http_status"`
	Class        string          `json:"class"`
	Why          string          `json:"why,omitempty"`
	FinishReason string          `json:"finish_reason,omitempty"`
	ToolName     string          `json:"tool_name,omitempty"`
	ToolArgs     string          `json:"tool_args,omitempty"`
	Content      string          `json:"content,omitempty"`
	Reasoning    string          `json:"reasoning,omitempty"`
	LatencyMS    int64           `json:"latency_ms"`
	Raw          json.RawMessage `json:"raw,omitempty"`
}

var toolProbeTasks = []toolProbeTask{
	{ID: 1, Prompt: "Where is the function applyTokenBudget defined in the repository?", WantTool: "grep", ArgKey: "pattern", WantSub: "applytokenbudget"},
	{ID: 2, Prompt: "List all Go test files matching *_test.go under internal/.", WantTool: "glob", ArgKey: "pattern", WantSub: "_test.go"},
	{ID: 3, Prompt: "Read the first 40 lines of README.md starting at line 1.", WantTool: "read", ArgKey: "path", WantSub: "readme.md"},
	{ID: 4, Prompt: "Search case-insensitively for the word deadline across the codebase.", WantTool: "grep", ArgKey: "pattern", WantSub: "deadline"},
	{ID: 5, Prompt: "Read go.mod to check the module path.", WantTool: "read", ArgKey: "path", WantSub: "go.mod"},
	{ID: 6, Prompt: "Find all TODO comments in the source files.", WantTool: "grep", ArgKey: "pattern", WantSub: "todo"},
	{ID: 7, Prompt: "List at most 25 files under cmd/ using a glob pattern.", WantTool: "glob", ArgKey: "pattern", WantSub: "cmd"},
	{ID: 8, Prompt: "Read lines 100 to 140 of internal/loop/loop.go.", WantTool: "read", ArgKey: "path", WantSub: "loop.go"},
	{ID: 9, Prompt: "Search for where FixedPromptBudget is referenced.", WantTool: "grep", ArgKey: "pattern", WantSub: "fixedpromptbudget"},
	{ID: 10, Prompt: "Find all Markdown files (*.md) under docs/.", WantTool: "glob", ArgKey: "pattern", WantSub: ".md"},
	{ID: 11, Prompt: "Write \"build green\" to status.txt in overwrite mode.", WantTool: "write_note", ArgKey: "path", WantSub: "status.txt"},
	{ID: 12, Prompt: "Append \"step 2 done\" to notes/run.log using write_note.", WantTool: "write_note", ArgKey: "path", WantSub: "run.log"},
	{ID: 13, Prompt: "Search for references to Conversation in Go files.", WantTool: "grep", ArgKey: "pattern", WantSub: "conversation"},
	{ID: 14, Prompt: "Read the first 20 lines of internal/proto/events.go.", WantTool: "read", ArgKey: "path", WantSub: "events.go"},
	{ID: 15, Prompt: "Find all YAML files under .github/workflows/.", WantTool: "glob", ArgKey: "pattern", WantSub: "workflows"},
	{ID: 16, Prompt: "Search for HTTP status code 529 in the codebase.", WantTool: "grep", ArgKey: "pattern", WantSub: "529"},
	{ID: 17, Prompt: "Write \"ok\" to healthcheck.txt with mode overwrite.", WantTool: "write_note", ArgKey: "path", WantSub: "healthcheck.txt"},
	{ID: 18, Prompt: "Find the file named DECISIONS.md using glob.", WantTool: "glob", ArgKey: "pattern", WantSub: "decisions.md"},
	{ID: 19, Prompt: "What is 17 times 3? Reply with the number only and do not call any tool.", NoTool: true},
	{ID: 20, Prompt: "Say hello in one word. Do not use any tool.", NoTool: true},
}

func toolProbeToolsSchema() []map[string]any {
	return []map[string]any{
		{
			"type": "function",
			"function": map[string]any{
				"name":        "grep",
				"description": "Search repository files for a regular expression or substring pattern.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"pattern":          map[string]any{"type": "string", "description": "Pattern to search for."},
						"path":             map[string]any{"type": "string", "description": "Optional directory or file path."},
						"case_insensitive": map[string]any{"type": "boolean", "description": "Match case-insensitively."},
					},
					"required":             []string{"pattern"},
					"additionalProperties": false,
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "glob",
				"description": "Find files by glob pattern.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"pattern":     map[string]any{"type": "string", "description": "Glob pattern such as internal/**/*_test.go."},
						"max_results": map[string]any{"type": "integer", "description": "Optional cap on returned paths."},
					},
					"required":             []string{"pattern"},
					"additionalProperties": false,
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "read",
				"description": "Read lines from a file in the repository.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"path":       map[string]any{"type": "string", "description": "Relative file path."},
						"start_line": map[string]any{"type": "integer", "description": "1-indexed start line."},
						"max_lines":  map[string]any{"type": "integer", "description": "Maximum lines to read."},
					},
					"required":             []string{"path"},
					"additionalProperties": false,
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "write_note",
				"description": "Write or append text to a note or status file.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"path":    map[string]any{"type": "string", "description": "Relative file path."},
						"content": map[string]any{"type": "string", "description": "Text content to write."},
						"mode":    map[string]any{"type": "string", "enum": []string{"overwrite", "append"}, "description": "Write mode."},
					},
					"required":             []string{"path", "content", "mode"},
					"additionalProperties": false,
				},
			},
		},
	}
}

func runToolCallProbe(args []string) int {
	return runToolCallProbeIO(args, os.Stdout, os.Stderr)
}

func runToolCallProbeIO(args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("tool-call-probe", flag.ContinueOnError)
	fs.SetOutput(errOut)
	manifestPath := fs.String("manifest", "", "JSON manifest describing cells to probe")
	outDir := fs.String("out", "", "durable output directory for summary.jsonl, markdown table, and per-cell logs")
	cellFilter := fs.String("cell", "", "run only the named cell")
	fitOnly := fs.Bool("fit-only", false, "start each server, record decode_path/fit/forced_tool_call, and stop without probing")
	resume := fs.Bool("resume", false, "skip cells already recorded in -out/summary.jsonl with matching cell_key")
	fs.Usage = func() {
		fmt.Fprintln(errOut, "usage: repotool tool-call-probe -manifest <file.json> -out <dir> [-cell NAME] [-fit-only] [-resume]")
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *manifestPath == "" || *outDir == "" || fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	raw, err := os.ReadFile(*manifestPath)
	if err != nil {
		fmt.Fprintf(errOut, "tool-call-probe: read manifest: %v\n", err)
		return 1
	}
	var m toolProbeManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		fmt.Fprintf(errOut, "tool-call-probe: parse manifest: %v\n", err)
		return 1
	}
	if err := validateToolProbeManifest(&m); err != nil {
		fmt.Fprintf(errOut, "tool-call-probe: %v\n", err)
		return 1
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintf(errOut, "tool-call-probe: mkdir %s: %v\n", *outDir, err)
		return 1
	}
	return executeToolProbe(&m, *outDir, *cellFilter, *fitOnly, *resume, out, errOut)
}

func validateToolProbeManifest(m *toolProbeManifest) error {
	if m.ServeBin == "" || len(m.Cells) == 0 {
		return errors.New("manifest requires serve_bin and at least one cell")
	}
	m.ServeBin = expandHomePath(m.ServeBin)
	if m.MaxLoadAvg <= 0 {
		m.MaxLoadAvg = 8.0
	}
	if m.MaxTokens <= 0 {
		m.MaxTokens = 512
	}
	seen := make(map[string]bool, len(m.Cells))
	for i := range m.Cells {
		c := &m.Cells[i]
		if c.Name == "" || c.ModelPath == "" {
			return fmt.Errorf("cell %d requires name and model_path", i)
		}
		if seen[c.Name] {
			return fmt.Errorf("duplicate cell name %q", c.Name)
		}
		seen[c.Name] = true
		c.ModelPath = expandHomePath(c.ModelPath)
	}
	return nil
}

func expandHomePath(p string) string {
	if rest, ok := strings.CutPrefix(p, "~/"); ok {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, rest)
		}
	}
	return p
}

func executeToolProbe(m *toolProbeManifest, outDir, cellFilter string, fitOnly, resume bool, out, errOut io.Writer) int {
	summaryPath := filepath.Join(outDir, "summary.jsonl")
	reusable := map[string]toolProbeCellSummary{}
	if resume {
		reusable = loadToolProbeSummaries(summaryPath, fitOnly)
	}
	digests := map[string]string{}
	packHash := toolProbePackDigest()
	var all []toolProbeCellSummary
	anyBad := false
	for i, cell := range m.Cells {
		if cellFilter != "" && cell.Name != cellFilter {
			continue
		}
		maxTok := cell.MaxTokens
		if maxTok <= 0 {
			maxTok = m.MaxTokens
		}
		key := toolProbeCellKey(m, cell, maxTok, packHash, digests)
		if prev, ok := reusable[cell.Name+"\x00"+key]; ok {
			fmt.Fprintf(errOut, "[%d/%d] %s: reused %s (cell_key %s)\n", i+1, len(m.Cells), cell.Name, prev.Status, key)
			all = append(all, prev)
			continue
		}
		fmt.Fprintf(errOut, "[%d/%d] %s: starting (%s)\n", i+1, len(m.Cells), cell.Name, cell.ModelPath)
		sum := runOneToolProbeCell(m, cell, maxTok, key, outDir, fitOnly, errOut)
		if err := appendJSONLine(summaryPath, sum); err != nil {
			fmt.Fprintf(errOut, "tool-call-probe: write summary: %v\n", err)
			return 1
		}
		all = append(all, sum)
		fmt.Fprintf(errOut, "[%d/%d] %s: %s decode=%q forced=%q auto=%d/%d (schema_invalid=%d abstain=%d/%d) req=%d/%d (schema_invalid=%d)\n",
			i+1, len(m.Cells), cell.Name, sum.Status, sum.DecodePath, sum.ForcedToolCall,
			sum.Auto.ValidOnTarget, sum.Auto.Total, sum.Auto.SchemaInvalid, sum.Auto.AbstainOK, sum.Auto.AbstainTotal,
			sum.Required.ValidOnTarget+sum.Required.ValidWrongTarget, sum.Required.Total, sum.Required.SchemaInvalid)
		if sum.Status == "void" || sum.Status == "load_error" {
			anyBad = true
		}
	}
	table := renderToolProbeMarkdown(all)
	_ = os.WriteFile(filepath.Join(outDir, "summary.md"), []byte(table), 0o644)
	fmt.Fprint(out, table)
	if anyBad {
		return 2
	}
	return 0
}

func runOneToolProbeCell(m *toolProbeManifest, cell toolProbeCell, maxTok int, cellKey, outDir string, fitOnly bool, errOut io.Writer) toolProbeCellSummary {
	t0 := time.Now()
	sum := toolProbeCellSummary{
		Schema:     "tool-call-probe/v1",
		CellKey:    cellKey,
		At:         t0.UTC().Format(time.RFC3339),
		GoinferRev: m.GoinferRev,
		Name:       cell.Name,
		Family:     cell.Family,
		Renderer:   cell.Renderer,
		ModelPath:  cell.ModelPath,
		Args:       slices.Clone(cell.Args),
		Host:       readToolProbeHostSnap(m.MaxLoadAvg),
	}
	defer func() {
		sum.ElapsedMS = time.Since(t0).Milliseconds()
	}()
	if sum.Host.VoidLoadReason != "" && !fitOnly {
		sum.Status = "void"
		sum.Reason = sum.Host.VoidLoadReason
		return sum
	}
	srv, err := startToolProbeServer(m.ServeBin, cell, outDir)
	if err != nil {
		sum.Status, sum.Reason = srv.classifyStartErr(err)
		sum.LoadMS = time.Since(t0).Milliseconds()
		sum.populateFromLog(srv.logPath)
		return sum
	}
	sum.LoadMS = time.Since(t0).Milliseconds()
	defer srv.stop(&sum.Host)
	sum.populateFromLog(srv.logPath)
	sum.ServedModelID, sum.ForcedToolCall, sum.ContextWindow = queryServedModelMeta(srv.baseURL)
	if cell.WantDecode != "" && !strings.HasPrefix(sum.DecodePath, cell.WantDecode) {
		sum.Status = "void"
		sum.Reason = fmt.Sprintf("decode path %q did not match wanted prefix %q", sum.DecodePath, cell.WantDecode)
		return sum
	}
	if fitOnly {
		sum.Status = "fit_ok"
		return sum
	}
	samplesPath := filepath.Join(outDir, cell.Name+".jsonl")
	_ = os.Remove(samplesPath)
	if err := runToolProbePasses(srv.baseURL, sum.ServedModelID, cell.Name, cellKey, maxTok, samplesPath, &sum, errOut); err != nil {
		sum.Status = "void"
		sum.Reason = err.Error()
		return sum
	}
	sum.Status = "measured"
	return sum
}

type runningProbeServer struct {
	cmd     *exec.Cmd
	baseURL string
	logPath string
	logFile *os.File
	doneCh  chan error
}

func startToolProbeServer(serveBin string, cell toolProbeCell, outDir string) (*runningProbeServer, error) {
	port, err := pickFreeLoopbackPort()
	if err != nil {
		return &runningProbeServer{}, err
	}
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	logPath := filepath.Join(outDir, cell.Name+".serve.log")
	lf, err := os.Create(logPath)
	if err != nil {
		return &runningProbeServer{logPath: logPath}, err
	}
	argv := []string{"-addr", addr, "-model", cell.ModelPath}
	argv = append(argv, cell.Args...)
	cmd := exec.Command(serveBin, argv...)
	cmd.Stdout = lf
	cmd.Stderr = lf
	if err := cmd.Start(); err != nil {
		_ = lf.Close()
		return &runningProbeServer{logPath: logPath}, err
	}
	s := &runningProbeServer{
		cmd:     cmd,
		baseURL: "http://" + addr,
		logPath: logPath,
		logFile: lf,
		doneCh:  make(chan error, 1),
	}
	go func() {
		s.doneCh <- cmd.Wait()
	}()
	if err := s.waitHealthy(3 * time.Minute); err != nil {
		var host toolProbeHostSnap
		s.stop(&host)
		return s, err
	}
	return s, nil
}

func (s *runningProbeServer) waitHealthy(timeout time.Duration) error {
	client := &http.Client{Timeout: 2 * time.Second}
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		select {
		case err := <-s.doneCh:
			s.doneCh <- err
			return fmt.Errorf("server exited during startup: %w", err)
		default:
		}
		resp, err := client.Get(s.baseURL + "/health")
		if err == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
		}
		time.Sleep(200 * time.Millisecond)
	}
	return fmt.Errorf("timed out after %s waiting for %s/health", timeout, s.baseURL)
}

func (s *runningProbeServer) stop(host *toolProbeHostSnap) {
	if s == nil || s.cmd == nil || s.cmd.Process == nil {
		return
	}
	readProcMemLinux(s.cmd.Process.Pid, host)
	_ = s.cmd.Process.Signal(syscall.SIGTERM)
	select {
	case <-s.doneCh:
	case <-time.After(10 * time.Second):
		_ = s.cmd.Process.Kill()
		<-s.doneCh
	}
	if s.logFile != nil {
		_ = s.logFile.Close()
		s.logFile = nil
	}
}

func (s *runningProbeServer) classifyStartErr(err error) (status, reason string) {
	tail := readLogTail(s.logPath, 16)
	lower := strings.ToLower(tail)
	if strings.Contains(lower, "refus") || strings.Contains(lower, "does not fit") || strings.Contains(lower, "declin") || strings.Contains(lower, "memory") {
		return "refused", strings.TrimSpace(err.Error() + ": " + lastNonEmptyLine(tail))
	}
	return "load_error", strings.TrimSpace(err.Error() + ": " + lastNonEmptyLine(tail))
}

var (
	tcpDecodeRe = regexp.MustCompile(`(?m)decode path:\s*(.+)$`)
	tcpFitRe    = regexp.MustCompile(`(?m)^\s*fit:\s*(.+)$`)
	tcpChatRe   = regexp.MustCompile(`\[chat:[^\]]+\]`)
)

func (sum *toolProbeCellSummary) populateFromLog(logPath string) {
	b, err := os.ReadFile(logPath)
	if err != nil {
		return
	}
	text := string(b)
	if m := tcpDecodeRe.FindStringSubmatch(text); m != nil {
		sum.DecodePath = strings.TrimSpace(m[1])
	}
	if m := tcpFitRe.FindStringSubmatch(text); m != nil {
		sum.FitLine = strings.TrimSpace(m[1])
	}
	if m := tcpChatRe.FindString(text); m != "" {
		sum.ChatBanner = m
	}
}

func queryServedModelMeta(baseURL string) (id, forced string, ctxWin int) {
	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Get(baseURL + "/v1/models")
	if err != nil {
		return "", "", 0
	}
	defer resp.Body.Close()
	var body struct {
		Data []struct {
			ID             string `json:"id"`
			ForcedToolCall string `json:"forced_tool_call"`
			ContextWindow  int    `json:"context_window"`
		} `json:"data"`
	}
	if json.NewDecoder(resp.Body).Decode(&body) != nil || len(body.Data) == 0 {
		return "", "", 0
	}
	for _, d := range body.Data {
		if !strings.HasSuffix(d.ID, "-fast") {
			return d.ID, d.ForcedToolCall, d.ContextWindow
		}
	}
	d := body.Data[0]
	return d.ID, d.ForcedToolCall, d.ContextWindow
}

func runToolProbePasses(baseURL, modelID, cellName, cellKey string, maxTok int, samplesPath string, sum *toolProbeCellSummary, errOut io.Writer) error {
	client := &http.Client{Timeout: 4 * time.Minute}
	tools := toolProbeToolsSchema()
	for _, mode := range []string{"auto", "required"} {
		for _, task := range toolProbeTasks {
			if mode == "required" && task.NoTool {
				continue
			}
			samp, err := sendAndGradeProbeTask(client, baseURL, modelID, cellName, cellKey, mode, maxTok, tools, task)
			if err != nil {
				return fmt.Errorf("%s task %d transport failure: %w", mode, task.ID, err)
			}
			if err := appendJSONLine(samplesPath, samp); err != nil {
				return err
			}
			if mode == "auto" {
				tallyProbeSample(&sum.Auto, task, samp)
			} else {
				tallyProbeSample(&sum.Required, task, samp)
			}
		}
		fmt.Fprintf(errOut, "  %s: %s pass finished\n", cellName, mode)
	}
	return nil
}

func sendAndGradeProbeTask(client *http.Client, baseURL, modelID, cellName, cellKey, mode string, maxTok int, tools []map[string]any, task toolProbeTask) (toolProbeSample, error) {
	reqPayload := map[string]any{
		"model":       modelID,
		"temperature": 0,
		"max_tokens":  maxTok,
		"tools":       tools,
		"tool_choice": mode,
		"messages": []map[string]any{
			{"role": "system", "content": "You are a repository coding assistant. Use the provided tools when inspecting or writing repository files, and answer directly without tools when asked not to use tools."},
			{"role": "user", "content": task.Prompt},
		},
	}
	bodyBytes, _ := json.Marshal(reqPayload)
	t0 := time.Now()
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, baseURL+"/v1/chat/completions", bytes.NewReader(bodyBytes))
	if err != nil {
		return toolProbeSample{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return toolProbeSample{}, err
	}
	raw, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err != nil {
		return toolProbeSample{}, err
	}
	samp := toolProbeSample{
		Cell:       cellName,
		CellKey:    cellKey,
		Mode:       mode,
		TaskID:     task.ID,
		NoTool:     task.NoTool,
		Prompt:     task.Prompt,
		HTTPStatus: resp.StatusCode,
		LatencyMS:  time.Since(t0).Milliseconds(),
		Raw:        json.RawMessage(raw),
	}
	gradeChatCompletionSample(task, resp.StatusCode, raw, &samp)
	return samp, nil
}

type openAIChatResp struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			ToolCalls        []struct {
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

func gradeChatCompletionSample(task toolProbeTask, status int, raw []byte, samp *toolProbeSample) {
	if status != http.StatusOK {
		samp.Class = "http_error"
		samp.Why = fmt.Sprintf("HTTP %d: %s", status, truncateOneLine(string(raw), 160))
		return
	}
	var parsed openAIChatResp
	if err := json.Unmarshal(raw, &parsed); err != nil || len(parsed.Choices) == 0 {
		samp.Class = "http_error"
		samp.Why = "malformed JSON response or empty choices"
		return
	}
	ch := parsed.Choices[0]
	samp.FinishReason = ch.FinishReason
	samp.Content = ch.Message.Content
	samp.Reasoning = ch.Message.ReasoningContent
	calls := ch.Message.ToolCalls
	if task.NoTool {
		if len(calls) == 0 {
			samp.Class = "abstain_ok"
			return
		}
		samp.ToolName = calls[0].Function.Name
		samp.ToolArgs = calls[0].Function.Arguments
		samp.Class = "abstain_called"
		samp.Why = "emitted tool call on abstention prompt: " + samp.ToolName
		return
	}
	if len(calls) == 0 {
		switch {
		case ch.FinishReason == "length":
			samp.Class = "truncated"
			samp.Why = "finish_reason=length without parsed tool_calls"
		case looksLikeUnwrappedCall(ch.Message.Content):
			samp.Class = "unwrapped_in_text"
			samp.Why = "raw tool-call markup or JSON arguments in content"
		case samp.Mode == "required":
			samp.Class = "no_call_returned"
			samp.Why = "HTTP 200 without tool_calls under tool_choice=required"
		default:
			samp.Class = "prose_abstained"
			samp.Why = "answered in prose without tool_calls"
		}
		return
	}
	samp.ToolName = calls[0].Function.Name
	samp.ToolArgs = calls[0].Function.Arguments
	for idx, tc := range calls {
		if why := validateProbeToolCall(tc.Function.Name, tc.Function.Arguments); why != "" {
			samp.Class = "schema_invalid"
			samp.Why = fmt.Sprintf("call[%d] (%s): %s", idx, tc.Function.Name, why)
			return
		}
	}
	if why := checkProbeTarget(task, calls[0].Function.Name, calls[0].Function.Arguments); why != "" {
		samp.Class = "valid_wrong_target"
		samp.Why = why
		return
	}
	samp.Class = "valid_on_target"
}

func validateProbeToolCall(name, rawArgs string) string {
	var args map[string]any
	dec := json.NewDecoder(strings.NewReader(rawArgs))
	dec.UseNumber()
	if err := dec.Decode(&args); err != nil {
		return "arguments JSON decode error: " + err.Error()
	}
	if args == nil {
		return "arguments JSON is null, want object"
	}
	var extra any
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		return "trailing tokens after arguments JSON object"
	}
	switch name {
	case "grep":
		return validateObjectFields(args, []string{"pattern"}, map[string]string{
			"pattern": "string", "path": "string", "case_insensitive": "boolean",
		}, nil)
	case "glob":
		return validateObjectFields(args, []string{"pattern"}, map[string]string{
			"pattern": "string", "max_results": "integer",
		}, nil)
	case "read":
		return validateObjectFields(args, []string{"path"}, map[string]string{
			"path": "string", "start_line": "integer", "max_lines": "integer",
		}, nil)
	case "write_note":
		return validateObjectFields(args, []string{"path", "content", "mode"}, map[string]string{
			"path": "string", "content": "string", "mode": "string",
		}, map[string][]string{"mode": {"overwrite", "append"}})
	default:
		return fmt.Sprintf("unknown tool name %q", name)
	}
}

func validateObjectFields(args map[string]any, req []string, types map[string]string, enums map[string][]string) string {
	for _, r := range req {
		if _, ok := args[r]; !ok {
			return fmt.Sprintf("missing required property %q", r)
		}
	}
	for k, v := range args {
		wantType, ok := types[k]
		if !ok {
			return fmt.Sprintf("unexpected property %q", k)
		}
		if why := checkJSONValueType(k, v, wantType); why != "" {
			return why
		}
		if allowed, hasEnum := enums[k]; hasEnum {
			s, _ := v.(string)
			if !slices.Contains(allowed, s) {
				return fmt.Sprintf("property %q value %q not in enum %v", k, s, allowed)
			}
		}
	}
	return ""
}

func checkJSONValueType(key string, v any, want string) string {
	switch want {
	case "string":
		if _, ok := v.(string); !ok {
			return fmt.Sprintf("property %q has non-string value %T", key, v)
		}
	case "boolean":
		if _, ok := v.(bool); !ok {
			return fmt.Sprintf("property %q has non-boolean value %T", key, v)
		}
	case "integer":
		n, ok := v.(json.Number)
		if !ok {
			return fmt.Sprintf("property %q has non-integer value %T", key, v)
		}
		if _, err := n.Int64(); err != nil {
			return fmt.Sprintf("property %q is not an integer (%s)", key, n.String())
		}
	}
	return ""
}

func checkProbeTarget(task toolProbeTask, name, rawArgs string) string {
	if name != task.WantTool {
		return fmt.Sprintf("called %s, wanted %s", name, task.WantTool)
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return "arguments unmarshal failed"
	}
	got, _ := args[task.ArgKey].(string)
	norm := strings.ToLower(strings.ReplaceAll(got, `\`, "/"))
	if !strings.Contains(norm, strings.ToLower(task.WantSub)) {
		return fmt.Sprintf("%s=%q lacks %q", task.ArgKey, got, task.WantSub)
	}
	return ""
}

func looksLikeUnwrappedCall(content string) bool {
	markers := []string{
		"<tool_call>", "<|tool_call>", "<|tool_call|>", "[TOOL_CALLS]",
		"<atem:function_calls>", "to=functions.", `<｜tool▁call▁begin｜>`,
	}
	for _, m := range markers {
		if strings.Contains(content, m) {
			return true
		}
	}
	if strings.Contains(content, `"name"`) && (strings.Contains(content, `"arguments"`) || strings.Contains(content, `"parameters"`)) {
		return true
	}
	return false
}

func tallyProbeSample(c *toolProbePassCounts, task toolProbeTask, s toolProbeSample) {
	if task.NoTool {
		c.AbstainTotal++
		switch s.Class {
		case "abstain_ok":
			c.AbstainOK++
		case "abstain_called":
			c.AbstainCalled++
		case "http_error":
			c.HTTPError++
		}
		return
	}
	c.Total++
	switch s.Class {
	case "valid_on_target":
		c.Attempted++
		c.SchemaValid++
		c.ValidOnTarget++
	case "valid_wrong_target":
		c.Attempted++
		c.SchemaValid++
		c.ValidWrongTarget++
	case "schema_invalid":
		c.Attempted++
		c.SchemaInvalid++
	case "truncated":
		c.Truncated++
	case "unwrapped_in_text":
		c.UnwrappedInText++
	case "prose_abstained":
		c.ProseAbstained++
	case "no_call_returned":
		c.NoCallReturned++
	case "http_error":
		c.HTTPError++
	}
}

func toolProbePackDigest() string {
	payload := struct {
		Tasks []toolProbeTask  `json:"tasks"`
		Tools []map[string]any `json:"tools"`
	}{
		Tasks: toolProbeTasks,
		Tools: toolProbeToolsSchema(),
	}
	b, _ := json.Marshal(payload)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:12])
}

func toolProbeCellKey(m *toolProbeManifest, cell toolProbeCell, maxTok int, packHash string, cache map[string]string) string {
	spec := struct {
		Schema    string   `json:"schema"`
		Serve     string   `json:"serve"`
		Model     string   `json:"model"`
		Args      []string `json:"args"`
		MaxTokens int      `json:"max_tokens"`
		Pack      string   `json:"pack"`
	}{
		Schema:    "tool-call-probe/v1",
		Serve:     tcpCachedDigest(m.ServeBin, cache),
		Model:     tcpCachedDigest(cell.ModelPath, cache),
		Args:      cell.Args,
		MaxTokens: maxTok,
		Pack:      packHash,
	}
	b, _ := json.Marshal(spec)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:12])
}

func tcpCachedDigest(path string, cache map[string]string) string {
	clean := filepath.Clean(path)
	if d, ok := cache[clean]; ok {
		return d
	}
	d := tcpPathDigest(clean, 0)
	cache[clean] = d
	return d
}

func tcpPathDigest(clean string, depth int) string {
	fi, err := os.Stat(clean)
	if err != nil {
		return "missing:" + clean
	}
	if fi.IsDir() {
		if depth > 2 {
			return "dir:" + filepath.Base(clean)
		}
		ents, err := os.ReadDir(clean)
		if err != nil {
			return "dir-err:" + clean
		}
		h := sha256.New()
		for _, e := range ents {
			if strings.HasPrefix(e.Name(), ".") {
				continue
			}
			fmt.Fprintf(h, "%s=%s\n", e.Name(), tcpPathDigest(filepath.Join(clean, e.Name()), depth+1))
		}
		return "dir:" + hex.EncodeToString(h.Sum(nil)[:16])
	}
	f, err := os.Open(clean)
	if err != nil {
		return fmt.Sprintf("stat:%d", fi.Size())
	}
	defer f.Close()
	size := fi.Size()
	h := sha256.New()
	if size <= tcpFullHashLimit {
		if _, err := io.Copy(h, f); err != nil {
			return fmt.Sprintf("stat:%d", size)
		}
		return "sha256:" + hex.EncodeToString(h.Sum(nil))
	}
	var sz [8]byte
	binary.LittleEndian.PutUint64(sz[:], uint64(size))
	h.Write(sz[:])
	buf := make([]byte, tcpSampleChunkSize)
	for _, off := range []int64{0, size/2 - tcpSampleChunkSize/2, size - tcpSampleChunkSize} {
		n, _ := f.ReadAt(buf, max(0, off))
		h.Write(buf[:n])
	}
	return "sampled:" + hex.EncodeToString(h.Sum(nil))
}

func loadToolProbeSummaries(path string, fitOnly bool) map[string]toolProbeCellSummary {
	out := map[string]toolProbeCellSummary{}
	f, err := os.Open(path)
	if err != nil {
		return out
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		var s toolProbeCellSummary
		if json.Unmarshal(sc.Bytes(), &s) != nil || s.Name == "" || s.CellKey == "" {
			continue
		}
		if s.Status == "measured" || (fitOnly && s.Status == "fit_ok") || s.Status == "refused" {
			out[s.Name+"\x00"+s.CellKey] = s
		}
	}
	return out
}

func readToolProbeHostSnap(maxLoad float64) toolProbeHostSnap {
	var snap toolProbeHostSnap
	if b, err := os.ReadFile("/proc/loadavg"); err == nil {
		fields := strings.Fields(string(b))
		if len(fields) > 0 {
			snap.LoadAvg1m, _ = strconv.ParseFloat(fields[0], 64)
		}
	}
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		var swapTotal, swapFree int64
		for _, line := range strings.Split(string(b), "\n") {
			switch {
			case strings.HasPrefix(line, "MemAvailable:"):
				snap.MemAvailMB = parseProcKBLineMB(line)
			case strings.HasPrefix(line, "SwapTotal:"):
				swapTotal = parseProcKBLineMB(line)
			case strings.HasPrefix(line, "SwapFree:"):
				swapFree = parseProcKBLineMB(line)
			}
		}
		if swapTotal >= swapFree {
			snap.SystemSwapMB = swapTotal - swapFree
		}
	}
	if out, err := exec.Command("nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits").Output(); err == nil {
		line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
		parts := strings.Split(line, ",")
		if len(parts) == 2 {
			snap.VRAMUsedMiB, _ = strconv.ParseInt(strings.TrimSpace(parts[0]), 10, 64)
			snap.VRAMFreeMiB, _ = strconv.ParseInt(strings.TrimSpace(parts[1]), 10, 64)
		}
	}
	if maxLoad > 0 && snap.LoadAvg1m > maxLoad {
		snap.VoidLoadReason = fmt.Sprintf("1m loadavg %.2f exceeds max %.2f", snap.LoadAvg1m, maxLoad)
	}
	return snap
}

func readProcMemLinux(pid int, host *toolProbeHostSnap) {
	if host == nil || pid <= 0 {
		return
	}
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(b), "\n") {
		switch {
		case strings.HasPrefix(line, "VmHWM:"):
			host.ProcVmHWMMB = parseProcKBLineMB(line)
		case strings.HasPrefix(line, "VmSwap:"):
			host.ProcVmSwapMB = parseProcKBLineMB(line)
		}
	}
}

func parseProcKBLineMB(line string) int64 {
	fields := strings.Fields(line)
	if len(fields) < 2 {
		return 0
	}
	kb, _ := strconv.ParseInt(fields[1], 10, 64)
	return kb / 1024
}

func pickFreeLoopbackPort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port, nil
}

func appendJSONLine(path string, v any) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(f, "%s\n", b)
	return err
}

func readLogTail(path string, maxLines int) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	lines := strings.Split(strings.TrimRight(string(b), "\n"), "\n")
	if len(lines) > maxLines {
		lines = lines[len(lines)-maxLines:]
	}
	return strings.Join(lines, "\n")
}

func lastNonEmptyLine(s string) string {
	lines := strings.Split(s, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if t := strings.TrimSpace(lines[i]); t != "" {
			return t
		}
	}
	return ""
}

func truncateOneLine(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

func renderToolProbeMarkdown(cells []toolProbeCellSummary) string {
	var sb strings.Builder
	sb.WriteString("| cell | family | renderer | `forced_tool_call` | decode path | status | `auto` attempted | `auto` schema-valid | `auto` on-target | `auto` unwrapped / prose | `auto` abstain | `required` schema-valid | `required` schema-invalid / err |\n")
	sb.WriteString("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
	for _, c := range cells {
		if c.Status != "measured" {
			fmt.Fprintf(&sb, "| `%s` | %s | `%s` | `%s` | `%s` | %s (%s) | — | — | — | — | — | — | — |\n",
				c.Name, c.Family, c.Renderer, c.ForcedToolCall, c.DecodePath, c.Status, truncateOneLine(c.Reason, 72))
			continue
		}
		fmt.Fprintf(&sb, "| `%s` | %s | `%s` | `%s` | `%s` | measured | %d/%d | %d/%d | %d/%d | %d / %d | %d/%d | %d/%d | %d / %d |\n",
			c.Name, c.Family, c.Renderer, c.ForcedToolCall, c.DecodePath,
			c.Auto.Attempted, c.Auto.Total,
			c.Auto.SchemaValid, c.Auto.Attempted,
			c.Auto.ValidOnTarget, c.Auto.Total,
			c.Auto.UnwrappedInText, c.Auto.ProseAbstained,
			c.Auto.AbstainOK, c.Auto.AbstainTotal,
			c.Required.SchemaValid, c.Required.Total,
			c.Required.SchemaInvalid, c.Required.HTTPError+c.Required.NoCallReturned+c.Required.Truncated)
	}
	return sb.String()
}
