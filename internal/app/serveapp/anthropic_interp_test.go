package serveapp

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/engine"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/jobs"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/stores"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// greedyGrammarEngine drives serveapp's constrained LogitProcessor / LogitProcessorGate on deterministic
// synthetic logits without loading a decoder checkpoint, keeping serveapp's decoder-import ratchet untouched.
type greedyGrammarEngine struct {
	vocab   int
	lowBias map[int]bool
}

func (g greedyGrammarEngine) Start(_ context.Context, req engine.Request) *engine.Stream {
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 64
	}
	var out []int
	logits := make([]float32, g.vocab)
	for range maxTok {
		for id := range logits {
			logits[id] = float32((id*17+3)%19) * 0.05
			if g.lowBias[id] {
				logits[id] = -25
			}
		}
		if req.Sampling.LogitProcessor != nil && (req.Sampling.LogitProcessorGate == nil || req.Sampling.LogitProcessorGate(out)) {
			req.Sampling.LogitProcessor(out, logits)
		}
		bestID := -1
		bestVal := float32(math.Inf(-1))
		for id, v := range logits {
			if v > bestVal {
				bestVal = v
				bestID = id
			}
		}
		if bestID < 0 || math.IsInf(float64(bestVal), -1) {
			break
		}
		out = append(out, bestID)
		if slices.Contains(req.Sampling.StopIDs, bestID) {
			break
		}
	}
	ch := make(chan int, len(out))
	for _, id := range out {
		ch <- id
	}
	close(ch)
	return engine.NewStream(ch, nil, nil)
}

func tinyAnthropicInterpServer(t *testing.T) *httptest.Server {
	t.Helper()
	tk, err := tokenizer.Load("../../../tokenizer/testdata/qwen2-0.5b-coder-meta.gguf")
	if err != nil {
		t.Fatalf("tokenizer.Load: %v", err)
	}
	vocab := tk.Size()
	lowBias := map[int]bool{}
	for id := range vocab {
		if s, err := tk.Decode([]int{id}); err == nil && s != "" && strings.TrimSpace(s) == "" {
			lowBias[id] = true
		}
	}
	js, err := jobs.NewStore("", 16)
	if err != nil {
		t.Fatal(err)
	}
	srv := &server{
		serverStores: serverStores{gens: stores.NewGenerationRegistry(), jobs: js},
	}
	tm := srv.cfg.tuneTemplate(mellum21Template(t))
	var stops []int
	for _, s := range tm.Stops().Strings {
		if id, ok := tk.TokenID(s); ok {
			stops = append(stops, id)
			lowBias[id] = true
		}
	}
	alphaIDs, _ := tk.Encode("alpha", false)
	var focusTok int
	if len(alphaIDs) > 0 {
		focusTok = alphaIDs[0]
	}
	lm := &loadedModel{
		modelIdentity: modelIdentity{
			tk:      tk,
			vocab:   vocab,
			stopIDs: stops,
			name:    "tiny",
			fp:      "tiny",
		},
		modelScriptedSeam: modelScriptedSeam{
			fakeEngine: greedyGrammarEngine{vocab: vocab, lowBias: lowBias},
			fakeSalience: func(promptIDs []int, _ int) ([]float32, int, int) {
				if len(promptIDs) == 0 {
					return nil, 4, 16
				}
				sal := make([]float32, len(promptIDs))
				for i, id := range promptIDs {
					sal[i] = 0.001
					if focusTok > 0 && id == focusTok {
						sal[i] = 0.50
					}
				}
				return sal, 4, 16
			},
		},
	}
	lm.tmpl = tm
	lm.setConcurrency(config{maxConcurrent: 1})
	srv.models = map[string]*loadedModel{"tiny": lm}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/messages", srv.handleMessages)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return ts
}

type testInterpWire struct {
	ToolVote []struct {
		Tool         string             `json:"tool"`
		Confidence   float64            `json:"confidence"`
		Distribution map[string]float64 `json:"distribution"`
	} `json:"tool_vote"`
	AttnLayersCovered int `json:"attn_layers_covered"`
	TotalLayers       int `json:"total_layers"`
	BlockSalience     []struct {
		MsgIndex   int     `json:"msg_idx"`
		BlockIndex int     `json:"block_idx"`
		Type       string  `json:"type"`
		ToolUseID  string  `json:"tool_use_id"`
		UTF16Lo    int     `json:"utf16_lo"`
		UTF16Hi    int     `json:"utf16_hi"`
		Tokens     int     `json:"tokens"`
		Salience   float64 `json:"salience"`
	} `json:"block_salience"`
	TopSpans []struct {
		MsgIndex   int     `json:"msg_idx"`
		BlockIndex int     `json:"block_idx"`
		UTF16Lo    int     `json:"utf16_lo"`
		UTF16Hi    int     `json:"utf16_hi"`
		Salience   float64 `json:"salience"`
	} `json:"top_spans"`
}

func TestAnthropicInterp_omittedWhenUnarmedAndPopulatedStreamAndNonStream(t *testing.T) {
	ts := tinyAnthropicInterpServer(t)

	toolsJSON := `[
		{"name":"read","description":"read file","input_schema":{"type":"object","properties":{"path":{"type":"string","enum":["a.go"]}},"required":["path"],"additionalProperties":false}},
		{"name":"done","description":"finish","input_schema":{"type":"object","properties":{},"additionalProperties":false}}
	]`
	msgsJSON := `[
		{"role":"user","content":[{"type":"text","text":"Hello 😀 "},{"type":"text","text":"check a.go"}]},
		{"role":"assistant","content":[
			{"type":"tool_use","id":"toolu_1","name":"read","input":{"path":"a.go"}},
			{"type":"tool_use","id":"toolu_2","name":"done","input":{}}
		]},
		{"role":"user","content":[
			{"type":"tool_result","tool_use_id":"toolu_1","content":"line 1: 😀 alpha\nline 2: beta\n"},
			{"type":"tool_result","tool_use_id":"toolu_2","content":"ok\n"}
		]}
	]`

	// 1. Unarmed request must omit "interp" completely.
	unarmedBody := `{"model":"tiny","max_tokens":128,"temperature":0,"thinking":{"type":"disabled"},"system":"Be concise.","tools":` + toolsJSON +
		`,"tool_choice":{"type":"any"},"messages":` + msgsJSON + `}`
	if st, raw := postStatus(t, ts.URL+"/v1/messages", mustJSONMap(t, unarmedBody)); st != 200 {
		t.Fatalf("unarmed /v1/messages status=%d body=%s", st, raw)
	}
	objs := turnObjects(t, ts, "/v1/messages", mustJSONMap(t, unarmedBody))
	if len(objs) != 1 {
		t.Fatalf("unarmed non-stream objects = %d, want 1", len(objs))
	}
	if _, has := objs[0]["interp"]; has {
		t.Fatalf("unarmed response unexpectedly included interp: %v", objs[0]["interp"])
	}

	// 2. Armed non-streamed request with tool_vote + block_salience + top_spans + multi-tool & emoji UTF-16 spans.
	armedBody := `{"model":"tiny","max_tokens":128,"temperature":0,"thinking":{"type":"disabled"},"system":"Be concise.","tools":` + toolsJSON +
		`,"tool_choice":{"type":"any"},"goinfer_interp":{"tool_vote":true,"block_salience":true,"top_spans":2},"messages":` + msgsJSON + `}`
	objs = turnObjects(t, ts, "/v1/messages", mustJSONMap(t, armedBody))
	if len(objs) != 1 {
		t.Fatalf("armed non-stream objects = %d, want 1", len(objs))
	}
	interp := decodeInterpField(t, objs[0]["interp"])
	if interp.AttnLayersCovered != 4 || interp.TotalLayers != 16 {
		t.Fatalf("unexpected layer coverage: %+v", interp)
	}
	if len(interp.ToolVote) != 1 {
		t.Fatalf("len(tool_vote) = %d, want 1 (msg=%+v): %+v", len(interp.ToolVote), objs[0], interp.ToolVote)
	}
	tv := interp.ToolVote[0]
	sumDist := tv.Distribution["read"] + tv.Distribution["done"]
	if math.Abs(sumDist-1.0) > 1e-4 {
		t.Fatalf("tool_vote distribution sum = %v, want 1.0: %+v", sumDist, tv)
	}
	// Verify UTF-16 length on astral-plane emoji block ("Hello 😀 ": 6 BMP + 2 surrogate + 1 space = 9)
	// and tool_use_id provenance on toolu_1.
	sawEmojiBlock, sawToolResult := false, false
	for _, b := range interp.BlockSalience {
		if b.MsgIndex == 0 && b.BlockIndex == 0 {
			sawEmojiBlock = true
			if b.UTF16Hi != 9 {
				t.Fatalf("msg 0 block 0 UTF16Hi = %d, want 9: %+v", b.UTF16Hi, b)
			}
		}
		if b.MsgIndex == 2 && b.BlockIndex == 0 && b.ToolUseID == "toolu_1" && b.Tokens > 0 {
			sawToolResult = true
		}
	}
	if !sawEmojiBlock || !sawToolResult {
		t.Fatalf("missing expected provenance blocks (emoji=%v toolu_1=%v): %+v", sawEmojiBlock, sawToolResult, interp.BlockSalience)
	}
	if len(interp.TopSpans) == 0 || interp.TopSpans[0].MsgIndex != 2 || interp.TopSpans[0].BlockIndex != 0 {
		t.Fatalf("top_spans = %+v, want peak inside msg 2 block 0 (toolu_1)", interp.TopSpans)
	}

	// 3. Armed SSE-streamed request carries "interp" on message_delta and excludes banned tool call.
	streamBody := `{"model":"tiny","max_tokens":128,"temperature":0,"thinking":{"type":"disabled"},"stream":true,"system":"Be concise.","tools":` + toolsJSON +
		`,"tool_choice":{"type":"any"},"goinfer_interp":{"tool_vote":true,"exclude_tool_calls":[{"name":` + mustQuote(tv.Tool) + `,"input":` + firstCallInputJSON(t, objs[0]) + `}]},"messages":` + msgsJSON + `}`
	sObjs := turnObjects(t, ts, "/v1/messages", mustJSONMap(t, streamBody))
	var md map[string]any
	var streamedTool string
	for _, o := range sObjs {
		if o["type"] == "content_block_start" {
			if cb, _ := o["content_block"].(map[string]any); cb != nil && cb["type"] == "tool_use" {
				streamedTool, _ = cb["name"].(string)
			}
		}
		if o["type"] == "message_delta" {
			md = o
		}
	}
	if md == nil {
		t.Fatalf("missing message_delta in SSE stream: %+v", sObjs)
	}
	sInterp := decodeInterpField(t, md["interp"])
	if len(sInterp.ToolVote) != 1 {
		t.Fatalf("streamed tool_vote = %+v, want 1 entry", sInterp.ToolVote)
	}
	if streamedTool == tv.Tool {
		t.Fatalf("exclude_tool_calls failed: banned %q was still emitted on retry", tv.Tool)
	}

	// 3b. exclude_tools bans the tool name at token 1 while keeping the rendered prompt byte-identical (same input_tokens).
	exToolBody := `{"model":"tiny","max_tokens":128,"temperature":0,"thinking":{"type":"disabled"},"system":"Be concise.","tools":` + toolsJSON +
		`,"tool_choice":{"type":"any"},"goinfer_interp":{"tool_vote":true,"exclude_tools":[` + mustQuote(tv.Tool) + `]},"messages":` + msgsJSON + `}`
	exObjs := turnObjects(t, ts, "/v1/messages", mustJSONMap(t, exToolBody))
	if len(exObjs) != 1 {
		t.Fatalf("exclude_tools objects = %d, want 1", len(exObjs))
	}
	exInterp := decodeInterpField(t, exObjs[0]["interp"])
	if len(exInterp.ToolVote) != 1 || exInterp.ToolVote[0].Tool == tv.Tool {
		t.Fatalf("exclude_tools did not switch away from %q: %+v", tv.Tool, exInterp.ToolVote)
	}
	u1, _ := objs[0]["usage"].(map[string]any)
	u2, _ := exObjs[0]["usage"].(map[string]any)
	if u1["input_tokens"] != u2["input_tokens"] {
		t.Fatalf("exclude_tools changed prompt input_tokens: %v -> %v", u1["input_tokens"], u2["input_tokens"])
	}

	// 4. Invalid goinfer_interp returns 400 invalid_request_error.
	badResp, err := http.Post(ts.URL+"/v1/messages", "application/json", strings.NewReader(
		`{"model":"tiny","max_tokens":16,"goinfer_interp":{"top_spans":-1},"messages":[{"role":"user","content":"hi"}]}`,
	))
	if err != nil {
		t.Fatalf("POST invalid goinfer_interp: %v", err)
	}
	defer badResp.Body.Close()
	if badResp.StatusCode != http.StatusBadRequest {
		t.Fatalf("invalid goinfer_interp status = %d, want 400", badResp.StatusCode)
	}
}

func mustJSONMap(t *testing.T, s string) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(s), &m); err != nil {
		t.Fatalf("Unmarshal %s: %v", s, err)
	}
	return m
}

func mustQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

func firstCallInputJSON(t *testing.T, msg map[string]any) string {
	t.Helper()
	content, _ := msg["content"].([]any)
	for _, item := range content {
		bl, _ := item.(map[string]any)
		if bl != nil && bl["type"] == "tool_use" {
			b, err := json.Marshal(bl["input"])
			if err != nil {
				t.Fatal(err)
			}
			return string(b)
		}
	}
	t.Fatalf("no tool_use block in %+v", msg)
	return "{}"
}

func decodeInterpField(t *testing.T, v any) testInterpWire {
	t.Helper()
	if v == nil {
		t.Fatal("missing interp field")
	}
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var out testInterpWire
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("Unmarshal testInterpWire %s: %v", string(b), err)
	}
	return out
}
