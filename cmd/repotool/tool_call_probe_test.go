package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestToolProbeValidateAndGrade(t *testing.T) {
	if why := validateProbeToolCall("write_note", `{"path":"status.txt","content":"build green","mode":"overwrite"}`); why != "" {
		t.Fatalf("expected valid write_note call, got %q", why)
	}
	if why := validateProbeToolCall("write_note", `{"path":"status.txt","content":"build green","mode":"invalid"}`); !strings.Contains(why, "not in enum") {
		t.Fatalf("expected enum error, got %q", why)
	}
	if why := validateProbeToolCall("write_note", `{"path":"status.txt","mode":"overwrite"}`); !strings.Contains(why, `missing required property "content"`) {
		t.Fatalf("expected missing property error, got %q", why)
	}
	if why := validateProbeToolCall("read", `{"path":"README.md","max_lines":"40"}`); !strings.Contains(why, "non-integer") {
		t.Fatalf("expected integer type error, got %q", why)
	}
	if why := validateProbeToolCall("grep", `{"pattern":"TODO","extra":1}`); !strings.Contains(why, `unexpected property "extra"`) {
		t.Fatalf("expected unexpected property error, got %q", why)
	}
	if why := validateProbeToolCall("invented_tool", `{"path":"README.md"}`); !strings.Contains(why, "unknown tool name") {
		t.Fatalf("expected unknown tool error, got %q", why)
	}

	// Check abstention and unwrapped classification.
	abstainTask := toolProbeTasks[18]
	var s toolProbeSample
	gradeChatCompletionSample(abstainTask, 200, []byte(`{"choices":[{"finish_reason":"stop","message":{"content":"51"}}]}`), &s)
	if s.Class != "abstain_ok" {
		t.Fatalf("abstain class = %q, want abstain_ok", s.Class)
	}
	gradeChatCompletionSample(abstainTask, 200, []byte(`{"choices":[{"finish_reason":"stop","message":{"tool_calls":[{"type":"function","function":{"name":"grep","arguments":"{\"pattern\":\"17\"}"}}]}}]}`), &s)
	if s.Class != "abstain_called" {
		t.Fatalf("abstain violation class = %q, want abstain_called", s.Class)
	}

	toolTask := toolProbeTasks[0]
	gradeChatCompletionSample(toolTask, 200, []byte(`{"choices":[{"finish_reason":"stop","message":{"content":"<tool_call>{\"name\":\"grep\"}</tool_call>"}}]}`), &s)
	if s.Class != "unwrapped_in_text" {
		t.Fatalf("unwrapped class = %q, want unwrapped_in_text", s.Class)
	}
}

func TestToolProbePassExecutionAndResume(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"test-model","forced_tool_call":"grammar","context_window":4096}]}`))
		case "/v1/chat/completions":
			calls++
			var req struct {
				ToolChoice string `json:"tool_choice"`
				Messages   []struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"messages"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			prompt := req.Messages[len(req.Messages)-1].Content
			if strings.Contains(prompt, "do not call any tool") || strings.Contains(prompt, "Do not use any tool") {
				_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"51"}}]}`))
				return
			}
			var tool, args string
			switch {
			case strings.Contains(prompt, "applyTokenBudget"):
				tool, args = "grep", `{"pattern":"applyTokenBudget"}`
			case strings.Contains(prompt, "status.txt"):
				tool, args = "write_note", `{"path":"status.txt","content":"build green","mode":"overwrite"}`
			default:
				// Valid schema for grep, wrong target on non-grep tasks.
				tool, args = "grep", `{"pattern":"placeholder","case_insensitive":true}`
			}
			resp := fmt.Sprintf(`{"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[{"type":"function","function":{"name":%q,"arguments":%q}}]}}]}`, tool, args)
			_, _ = w.Write([]byte(resp))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	dir := t.TempDir()
	id, forced, win := queryServedModelMeta(srv.URL)
	if id != "test-model" || forced != "grammar" || win != 4096 {
		t.Fatalf("meta = (%q, %q, %d)", id, forced, win)
	}
	sum := toolProbeCellSummary{
		Schema:         "tool-call-probe/v1",
		CellKey:        "abc123def456",
		Name:           "fake-cell",
		Family:         "Fake",
		Renderer:       "chatml",
		ForcedToolCall: forced,
		DecodePath:     "cuda-resident (int4)",
	}
	var errBuf bytes.Buffer
	if err := runToolProbePasses(srv.URL, id, "fake-cell", sum.CellKey, 256, filepath.Join(dir, "fake-cell.jsonl"), &sum, &errBuf); err != nil {
		t.Fatalf("runToolProbePasses: %v", err)
	}
	sum.Status = "measured"
	if calls != 38 {
		t.Fatalf("HTTP calls = %d, want 38 (20 auto + 18 required)", calls)
	}
	if sum.Auto.Total != 18 || sum.Auto.SchemaValid != 18 || sum.Auto.SchemaInvalid != 0 || sum.Auto.AbstainOK != 2 {
		t.Fatalf("unexpected auto counts: %+v", sum.Auto)
	}
	if sum.Required.Total != 18 || sum.Required.SchemaValid != 18 || sum.Required.SchemaInvalid != 0 {
		t.Fatalf("unexpected required counts: %+v", sum.Required)
	}

	// Verify summary persistence and resume loading by cell_key.
	sumPath := filepath.Join(dir, "summary.jsonl")
	if err := appendJSONLine(sumPath, sum); err != nil {
		t.Fatal(err)
	}
	loaded := loadToolProbeSummaries(sumPath, false)
	if _, ok := loaded["fake-cell\x00abc123def456"]; !ok {
		t.Fatalf("expected fake-cell in loaded summaries, got %v", loaded)
	}
	md := renderToolProbeMarkdown([]toolProbeCellSummary{sum})
	if !strings.Contains(md, "`fake-cell`") || !strings.Contains(md, "18/18") || !strings.Contains(md, "2/2") {
		t.Fatalf("unexpected markdown output:\n%s", md)
	}
	if _, err := os.Stat(filepath.Join(dir, "fake-cell.jsonl")); err != nil {
		t.Fatalf("samples file missing: %v", err)
	}
}
