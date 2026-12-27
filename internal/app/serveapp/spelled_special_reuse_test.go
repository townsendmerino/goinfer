package serveapp

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// spelledSpecialTokenizer is a byte-level BPE tokenizer whose added tokens include the Qwen3/Qwen3.5 markers
// (<|im_start|>, <|im_end|>, <think>, </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>)
// alongside ordinary byte tokens so a reply can spell "<tool_call>" out as plain text.
func spelledSpecialTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	vocab := map[string]int{}
	add := func(tok string) {
		if _, ok := vocab[tok]; !ok {
			vocab[tok] = len(vocab)
		}
	}
	for b := range 256 {
		add(string(byteLevelRune(byte(b))))
	}
	add("ĊĊ")
	var added []map[string]any
	for _, sp := range []string{
		"<|im_start|>", "<|im_end|>",
		"<think>", "</think>",
		"<tool_call>", "</tool_call>",
		"<tool_response>", "</tool_response>",
	} {
		add(sp)
		added = append(added, map[string]any{"id": vocab[sp], "content": sp, "special": true})
	}
	raw, _ := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"Ċ Ċ"}},
		"added_tokens":  added,
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false},
		"decoder":       map[string]any{"type": "ByteLevel"},
	})
	tk, err := tokenizer.LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	return tk
}

func thinkModeTemplate(t *testing.T, checkpoint string) *chat.Template {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("../../../testdata/chat_think_goldens/think_modes.json"))
	if err != nil {
		t.Fatal(err)
	}
	var gs []struct {
		Checkpoint   string `json:"checkpoint"`
		ChatTemplate string `json:"chat_template"`
	}
	if err := json.Unmarshal(raw, &gs); err != nil {
		t.Fatal(err)
	}
	for _, g := range gs {
		if g.Checkpoint == checkpoint {
			tm, err := chat.Detect(chat.Meta{ChatTemplate: g.ChatTemplate})
			if err != nil {
				t.Fatal(err)
			}
			return tm
		}
	}
	t.Fatalf("think_modes.json has no %q entry", checkpoint)
	return nil
}

type spelledHarness struct {
	ts       *httptest.Server
	srv      *server
	lm       *loadedModel
	tk       *tokenizer.Tokenizer
	prompts  *[][]int
	scopes   *[]kvScope
	reqLog   *bytes.Buffer
	tokenLog string
}

func newSpelledHarness(t *testing.T, checkpoint string, recurrent, carryIDs bool) *spelledHarness {
	t.Helper()
	tk := spelledSpecialTokenizer(t)
	logPath := filepath.Join(t.TempDir(), "ids.jsonl")
	tl, err := openTokenIDLog(logPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		tl.mu.Lock()
		_ = tl.f.Close()
		tl.mu.Unlock()
	})
	s := &server{tokenLog: tl}
	if carryIDs {
		s.idsKey = newIDsKey([]byte("spelled-special-reuse-test-key!!"))
	}
	lm := &loadedModel{
		modelIdentity:     modelIdentity{tk: tk, name: "m", fp: "spelled-test|1|0|f32"},
		modelScriptedSeam: modelScriptedSeam{scriptedRecurrent: recurrent},
	}
	lm.fakeEngine = scriptedEngine{lm}
	lm.tmpl = s.cfg.tuneTemplate(thinkModeTemplate(t, checkpoint))
	var prompts [][]int
	var scopes []kvScope
	lm.onScripted = func(p []int) { prompts = append(prompts, slices.Clone(p)) }
	lm.onScriptedScope = func(sc kvScope) { scopes = append(scopes, sc) }
	s.models = map[string]*loadedModel{"m": lm}
	var reqLog bytes.Buffer
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.traceRequests(&reqLog, s.handleChat))
	mux.HandleFunc("POST /v1/responses", s.traceRequests(&reqLog, s.handleResponses))
	mux.HandleFunc("POST /v1/messages", s.traceRequests(&reqLog, s.handleMessages))
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return &spelledHarness{
		ts: ts, srv: s, lm: lm, tk: tk,
		prompts: &prompts, scopes: &scopes,
		reqLog: &reqLog, tokenLog: logPath,
	}
}

func (h *spelledHarness) setScriptedPlain(t *testing.T, text string) []int {
	t.Helper()
	ids, err := h.tk.EncodeSegments([]chat.Segment{{Text: text, Special: false}}, false)
	if err != nil {
		t.Fatal(err)
	}
	h.lm.scripted = ids
	return ids
}

func (h *spelledHarness) setScriptedSegments(t *testing.T, segs []chat.Segment) []int {
	t.Helper()
	ids, err := h.tk.EncodeSegments(segs, false)
	if err != nil {
		t.Fatal(err)
	}
	h.lm.scripted = ids
	return ids
}

func (h *spelledHarness) readTokenLog(t *testing.T) []map[string]any {
	t.Helper()
	raw, err := os.ReadFile(h.tokenLog)
	if err != nil {
		t.Fatal(err)
	}
	var out []map[string]any
	for line := range strings.SplitSeq(strings.TrimSpace(string(raw)), "\n") {
		if line == "" {
			continue
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("token log line %q: %v", line, err)
		}
		out = append(out, m)
	}
	return out
}

func openaiExecTool() []map[string]any {
	return []map[string]any{{
		"type": "function",
		"function": map[string]any{
			"name":        execTool.Name,
			"description": execTool.Description,
			"parameters":  json.RawMessage(execTool.Parameters),
		},
	}}
}

// TestSpelledSpecial_chatCanonAndMultiTurnReuse verifies that when a model spells "<tool_call>" out as
// plain-text tokens:
//  1. -log-token-ids and -log-requests report canon=0 for that reply;
//  2. Turn 2 reuses the entire Turn 1 prompt + spelled-out reply in the KV slot;
//  3. Turn 3 continues reusing Turn 2's prompt + reply (no Turn 3 regression).
func TestSpelledSpecial_chatCanonAndMultiTurnReuse(t *testing.T) {
	h := newSpelledHarness(t, "qwen3-4b", false, false)

	// Turn 1: model spells "<tool_call>" as plain text, then emits normal "</tool_call>" marker.
	spelledReply := h.setScriptedSegments(t, []chat.Segment{
		{Text: "<tool_call>\n{\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls\"}}\n", Special: false},
		{Text: "</tool_call>", Special: true},
	})
	tcID, ok := h.tk.TokenID("<tool_call>")
	if !ok {
		t.Fatal("tokenizer missing <tool_call>")
	}
	if slices.Contains(spelledReply, tcID) {
		t.Fatalf("test setup error: spelled reply unexpectedly contains special <tool_call> id %d", tcID)
	}

	msgs := []map[string]any{{"role": "user", "content": "List the files."}}
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model":      "m",
		"messages":   msgs,
		"tools":      openaiExecTool(),
		"max_tokens": 128,
	})
	if len(*h.prompts) != 1 {
		t.Fatalf("turn 1: got %d prompts, want 1", len(*h.prompts))
	}
	p1 := (*h.prompts)[0]
	slot1 := slices.Concat(p1, spelledReply)

	// Gate 1: canon=0 in both -log-token-ids and -log-requests.
	tlog := h.readTokenLog(t)
	if len(tlog) != 1 {
		t.Fatalf("token log has %d lines, want 1", len(tlog))
	}
	if got := int(tlog[0]["canon"].(float64)); got != 0 {
		t.Errorf("turn 1 token log canon=%d, want 0 for spelled-out <tool_call>", got)
	}
	if !strings.Contains(h.reqLog.String(), "canon=0") {
		t.Errorf("turn 1 request log %q missing canon=0", h.reqLog.String())
	}

	// Simulate the KV slot holding Turn 1's prompt + spelled-out reply.
	slots := kvmgr.NewSlots(1)
	root := kvmgr.Root{Model: "qwen3"}
	slots.Acquired(0, 0, p1)
	slots.Commit(0, root, slot1, nil, len(p1), kvmgr.ClassMap{})

	// Turn 2: client echoes the parsed tool call and tool result; model answers normally.
	reply2 := h.setScriptedPlain(t, "The files are a.go and b.go.")
	msgs = append(msgs,
		map[string]any{
			"role": "assistant",
			"tool_calls": []map[string]any{{
				"id":   "call_1",
				"type": "function",
				"function": map[string]any{
					"name":      "exec_command",
					"arguments": `{"cmd": "ls"}`,
				},
			}},
		},
		map[string]any{
			"role":         "tool",
			"tool_call_id": "call_1",
			"content":      "a.go\nb.go",
		},
	)
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model":      "m",
		"messages":   msgs,
		"tools":      openaiExecTool(),
		"max_tokens": 128,
	})
	if len(*h.prompts) != 2 {
		t.Fatalf("turn 2: got %d prompts, want 2", len(*h.prompts))
	}
	p2 := (*h.prompts)[1]
	if got := slots.Score(0, kvmgr.Request{Root: root, Tokens: p2}, false); got != len(slot1) {
		t.Fatalf("turn 2 KV reuse = %d, want full slot1 %d (p1=%d, reply1=%d)", got, len(slot1), len(p1), len(spelledReply))
	}
	if !slices.Equal(p2[:len(slot1)], slot1) {
		t.Fatalf("turn 2 prompt does not start with turn 1 prompt + spelled reply")
	}

	// Commit Turn 2 to the KV slot, then send Turn 3 (a follow-up user question).
	slot2 := slices.Concat(p2, reply2)
	slots.Acquired(0, len(slot1), p2)
	slots.Commit(0, root, slot2, nil, len(p2), kvmgr.ClassMap{})

	h.setScriptedPlain(t, "Done.")
	msgs = append(msgs,
		map[string]any{"role": "assistant", "content": "The files are a.go and b.go."},
		map[string]any{"role": "user", "content": "Thanks, anything else?"},
	)
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model":      "m",
		"messages":   msgs,
		"tools":      openaiExecTool(),
		"max_tokens": 128,
	})
	if len(*h.prompts) != 3 {
		t.Fatalf("turn 3: got %d prompts, want 3", len(*h.prompts))
	}
	p3 := (*h.prompts)[2]
	if got := slots.Score(0, kvmgr.Request{Root: root, Tokens: p3}, false); got != len(slot2) {
		t.Fatalf("turn 3 KV reuse = %d, want full slot2 %d (Turn 3 regressed on earlier spelled-out Turn 1 reply)", got, len(slot2))
	}
}

// TestSpelledSpecial_editedTextDoesNotReuse verifies the negative case: if the echoed assistant turn's text
// differs from what the model generated, the cached spelled-out IDs must not be reused.
func TestSpelledSpecial_editedTextDoesNotReuse(t *testing.T) {
	h := newSpelledHarness(t, "qwen3-4b", false, false)

	spelledReply := h.setScriptedSegments(t, []chat.Segment{
		{Text: "<tool_call>\n{\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls\"}}\n", Special: false},
		{Text: "</tool_call>", Special: true},
	})
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model":      "m",
		"messages":   []map[string]any{{"role": "user", "content": "List the files."}},
		"tools":      openaiExecTool(),
		"max_tokens": 128,
	})
	p1 := (*h.prompts)[0]
	slot1 := slices.Concat(p1, spelledReply)

	// Turn 2 echoes an EDITED tool call ("pwd" instead of "ls").
	h.setScriptedPlain(t, "Ok.")
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model": "m",
		"messages": []map[string]any{
			{"role": "user", "content": "List the files."},
			{
				"role": "assistant",
				"tool_calls": []map[string]any{{
					"id":   "call_1",
					"type": "function",
					"function": map[string]any{
						"name":      "exec_command",
						"arguments": `{"cmd": "pwd"}`,
					},
				}},
			},
			{"role": "tool", "tool_call_id": "call_1", "content": "/tmp"},
		},
		"tools":      openaiExecTool(),
		"max_tokens": 128,
	})
	p2 := (*h.prompts)[1]
	tcID, _ := h.tk.TokenID("<tool_call>")
	// Match must stop at p1 (not inside the edited reply), and p2 must carry the canonical <tool_call> special token.
	if slices.Equal(p2[:min(len(p2), len(slot1))], slot1) {
		t.Fatalf("edited reply reused turn 1's spelled-out ids")
	}
	if !slices.Contains(p2[len(p1):], tcID) {
		t.Errorf("edited reply did not encode <tool_call> canonically as special id %d", tcID)
	}
}

// TestSpelledSpecial_otherConversationDoesNotInherit verifies that another conversation whose Turn 1 prompt
// differs does not inherit a different conversation's cached spelled-out IDs even for an identical tool call.
func TestSpelledSpecial_otherConversationDoesNotInherit(t *testing.T) {
	h := newSpelledHarness(t, "qwen3-4b", false, false)

	h.setScriptedSegments(t, []chat.Segment{
		{Text: "<tool_call>\n{\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls\"}}\n", Special: false},
		{Text: "</tool_call>", Special: true},
	})
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model":      "m",
		"messages":   []map[string]any{{"role": "user", "content": "Conversation A."}},
		"tools":      openaiExecTool(),
		"max_tokens": 128,
	})

	// Conversation B has a different user prompt, echoing the same tool call.
	h.setScriptedPlain(t, "Ok.")
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model": "m",
		"messages": []map[string]any{
			{"role": "user", "content": "Conversation B."},
			{
				"role": "assistant",
				"tool_calls": []map[string]any{{
					"id":   "call_1",
					"type": "function",
					"function": map[string]any{
						"name":      "exec_command",
						"arguments": `{"cmd": "ls"}`,
					},
				}},
			},
			{"role": "tool", "tool_call_id": "call_1", "content": "x"},
		},
		"tools":      openaiExecTool(),
		"max_tokens": 128,
	})
	pB := (*h.prompts)[1]
	tcID, _ := h.tk.TokenID("<tool_call>")
	if !slices.Contains(pB, tcID) {
		t.Errorf("conversation B inherited conversation A's spelled-out <tool_call>; want canonical special id %d", tcID)
	}
}

// TestSpelledSpecial_recurrentStrictExtensionAndBounds checks a DeltaNet/recurrent model (Qwen3.5):
// Turn 2 is a strict extension of Turn 1's slot (reusing both KV and live recurrent state),
// and KVScope.Keep and KVScope.MsgBoundary stay aligned with Turn 2's rewritten prompt.
func TestSpelledSpecial_recurrentStrictExtensionAndBounds(t *testing.T) {
	h := newSpelledHarness(t, "qwen3.5-9b", true, false)

	// Two declared tools so tool_choice=auto stays unconstrained and thinking remains enabled on Turn 1.
	twoTools := append(openaiExecTool(), map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        "read_file",
			"description": "Reads a file",
			"parameters":  json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`),
		},
	})

	// Qwen3.5 thinking on: Turn 1 prompt ends with "<|im_start|>assistant\n<think>\n",
	// and the model generates reasoning, </think>, then spells <tool_call> out as plain text.
	spelledReply := h.setScriptedSegments(t, []chat.Segment{
		{Text: "Let me check.\n", Special: false},
		{Text: "</think>", Special: true},
		{Text: "\n\n<tool_call>\n{\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls\"}}\n", Special: false},
		{Text: "</tool_call>", Special: true},
	})
	msgs := []map[string]any{{"role": "user", "content": "List the files."}}
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model":                "m",
		"messages":             msgs,
		"tools":                twoTools,
		"max_tokens":           128,
		"chat_template_kwargs": map[string]any{"enable_thinking": true},
	})
	p1 := (*h.prompts)[0]
	slot1 := slices.Concat(p1, spelledReply)

	slots := kvmgr.NewSlots(1)
	root := kvmgr.Root{Model: "qwen3.5"}
	slots.Acquired(0, 0, p1)
	slots.Commit(0, root, slot1, nil, len(p1), kvmgr.ClassMap{})
	slots.SetCheckpoint(0, len(p1), nil)

	// Turn 2: echo reasoning + tool_calls + tool result.
	h.setScriptedSegments(t, []chat.Segment{
		{Text: "Done.\n", Special: false},
		{Text: "</think>", Special: true},
		{Text: "\n\na.go", Special: false},
	})
	msgs = append(msgs,
		map[string]any{
			"role":              "assistant",
			"reasoning_content": "Let me check.",
			"tool_calls": []map[string]any{{
				"id":   "call_1",
				"type": "function",
				"function": map[string]any{
					"name":      "exec_command",
					"arguments": `{"cmd": "ls"}`,
				},
			}},
		},
		map[string]any{
			"role":         "tool",
			"tool_call_id": "call_1",
			"content":      "a.go",
		},
	)
	postScripted(t, h.ts.URL+"/v1/chat/completions", map[string]any{
		"model":                "m",
		"messages":             msgs,
		"tools":                twoTools,
		"max_tokens":           128,
		"chat_template_kwargs": map[string]any{"enable_thinking": true},
	})
	p2 := (*h.prompts)[1]
	sc2 := (*h.scopes)[1]

	// Recurrent strict extension must reuse all of slot1 (not fall back to checkpoint at len(p1)).
	if got := slots.Score(0, kvmgr.Request{Root: root, Tokens: p2, Checkpoint: true}, true); got != len(slot1) {
		lcp := 0
		for lcp < len(slot1) && lcp < len(p2) && slot1[lcp] == p2[lcp] {
			lcp++
		}
		d1, _ := h.tk.Decode(slot1[max(0, lcp-10):min(len(slot1), lcp+30)])
		d2, _ := h.tk.Decode(p2[max(0, lcp-10):min(len(p2), lcp+30)])
		t.Fatalf("recurrent turn 2 score = %d, want full strict extension %d (ckpt=%d, lcp=%d, slot1=%q, p2=%q)", got, len(slot1), len(p1), lcp, d1, d2)
	}
	// MsgBoundary must point right before the last turn's content (after slot1), not 0.
	if sc2.MsgBoundary <= len(slot1) || sc2.MsgBoundary >= len(p2) {
		t.Fatalf("turn 2 MsgBoundary = %d, want in (%d, %d)", sc2.MsgBoundary, len(slot1), len(p2))
	}
	if head, _ := h.tk.Decode(p2[:sc2.MsgBoundary]); !strings.HasSuffix(head, "<|im_end|>\n<|im_start|>user\n<tool_response>") {
		t.Errorf("turn 2 MsgBoundary prefix ends with %q, want <|im_end|>\\n<|im_start|>user\\n<tool_response>", head[max(0, len(head)-60):])
	}
	if rest, _ := h.tk.Decode(p2[sc2.MsgBoundary:]); !strings.HasPrefix(rest, "\na.go") {
		t.Errorf("turn 2 MsgBoundary suffix starts with %q, want \\na.go", rest[:min(len(rest), 20)])
	}
	// Keep must be past slot1 (or 0 if nothing is rewritten), never falsely truncated at len(p1).
	if sc2.Keep > 0 && sc2.Keep <= len(slot1) {
		t.Errorf("turn 2 Keep = %d <= slot1 (%d); RecurrentKeep falsely diverged at the substituted reply", sc2.Keep, len(slot1))
	}
}

// TestSpelledSpecial_messagesAndResponsesRoutes verifies /v1/messages (without carrier) and
// /v1/responses (with and without -carry-ids) reuse spelled-out <tool_call> replies.
func TestSpelledSpecial_messagesAndResponsesRoutes(t *testing.T) {
	t.Run("messages_no_carrier", func(t *testing.T) {
		h := newSpelledHarness(t, "qwen3-4b", false, false)
		spelledReply := h.setScriptedSegments(t, []chat.Segment{
			{Text: "<tool_call>\n{\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls\"}}\n", Special: false},
			{Text: "</tool_call>", Special: true},
		})
		tools := []map[string]any{{
			"name":         execTool.Name,
			"description":  execTool.Description,
			"input_schema": json.RawMessage(execTool.Parameters),
		}}
		postScripted(t, h.ts.URL+"/v1/messages", map[string]any{
			"model":      "m",
			"max_tokens": 128,
			"tools":      tools,
			"messages":   []map[string]any{{"role": "user", "content": "List files."}},
		})
		p1 := (*h.prompts)[0]
		slot1 := slices.Concat(p1, spelledReply)

		h.setScriptedPlain(t, "Done.")
		postScripted(t, h.ts.URL+"/v1/messages", map[string]any{
			"model":      "m",
			"max_tokens": 128,
			"tools":      tools,
			"messages": []map[string]any{
				{"role": "user", "content": "List files."},
				{"role": "assistant", "content": []map[string]any{{
					"type":  "tool_use",
					"id":    "toolu_1",
					"name":  "exec_command",
					"input": map[string]any{"cmd": "ls"},
				}}},
				{"role": "user", "content": []map[string]any{{
					"type":        "tool_result",
					"tool_use_id": "toolu_1",
					"content":     "a.go",
				}}},
			},
		})
		p2 := (*h.prompts)[1]
		if !slices.Equal(p2[:min(len(p2), len(slot1))], slot1) {
			t.Fatalf("/v1/messages turn 2 did not reuse turn 1 prompt + spelled reply")
		}
	})

	t.Run("responses_no_carrier", func(t *testing.T) {
		h := newSpelledHarness(t, "qwen3-4b", false, false)
		spelledReply := h.setScriptedSegments(t, []chat.Segment{
			{Text: "<tool_call>\n{\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls\"}}\n", Special: false},
			{Text: "</tool_call>", Special: true},
		})
		tools := []map[string]any{{
			"type":        "function",
			"name":        execTool.Name,
			"description": execTool.Description,
			"parameters":  json.RawMessage(execTool.Parameters),
		}}
		evs := postScripted(t, h.ts.URL+"/v1/responses", map[string]any{
			"model":             "m",
			"max_output_tokens": 128,
			"tools":             tools,
			"input":             []map[string]any{{"role": "user", "content": "List files."}},
		})
		p1 := (*h.prompts)[0]
		slot1 := slices.Concat(p1, spelledReply)
		outItems, _ := evs[0]["output"].([]any)
		var echo []any
		echo = append(echo, map[string]any{"role": "user", "content": "List files."})
		for _, raw := range outItems {
			m := raw.(map[string]any)
			cp := map[string]any{}
			for k, v := range m {
				if k != "status" {
					cp[k] = v
				}
			}
			echo = append(echo, cp)
		}
		echo = append(echo, map[string]any{
			"type":    "function_call_output",
			"call_id": outItems[len(outItems)-1].(map[string]any)["call_id"],
			"output":  "a.go",
		})

		h.setScriptedPlain(t, "Done.")
		postScripted(t, h.ts.URL+"/v1/responses", map[string]any{
			"model":             "m",
			"max_output_tokens": 128,
			"tools":             tools,
			"input":             echo,
		})
		p2 := (*h.prompts)[1]
		if !slices.Equal(p2[:min(len(p2), len(slot1))], slot1) {
			t.Fatalf("/v1/responses turn 2 without carrier did not reuse turn 1 prompt + spelled reply")
		}
	})

	// Client-carried blobs keep their strict special-segment alignment check (no loosening of -carry-ids).
	t.Run("responses_carried_blob_stays_strict", func(t *testing.T) {
		h := newSpelledHarness(t, "qwen3-4b", false, true)
		h.setScriptedSegments(t, []chat.Segment{
			{Text: "<tool_call>\n{\"name\": \"exec_command\", \"arguments\": {\"cmd\": \"ls\"}}\n", Special: false},
			{Text: "</tool_call>", Special: true},
		})
		tools := []map[string]any{{
			"type":        "function",
			"name":        execTool.Name,
			"description": execTool.Description,
			"parameters":  json.RawMessage(execTool.Parameters),
		}}
		evs := postScripted(t, h.ts.URL+"/v1/responses", map[string]any{
			"model":             "m",
			"max_output_tokens": 128,
			"tools":             tools,
			"include":           []string{"reasoning.encrypted_content"},
			"input":             []map[string]any{{"role": "user", "content": "List files."}},
		})
		outItems, _ := evs[0]["output"].([]any)
		var echo []any
		echo = append(echo, map[string]any{"role": "user", "content": "List files."})
		for _, raw := range outItems {
			m := raw.(map[string]any)
			cp := map[string]any{}
			for k, v := range m {
				if k != "status" {
					cp[k] = v
				}
			}
			echo = append(echo, cp)
		}
		echo = append(echo, map[string]any{
			"type":    "function_call_output",
			"call_id": outItems[len(outItems)-1].(map[string]any)["call_id"],
			"output":  "a.go",
		})

		h.setScriptedPlain(t, "Done.")
		postScripted(t, h.ts.URL+"/v1/responses", map[string]any{
			"model":             "m",
			"max_output_tokens": 128,
			"tools":             tools,
			"include":           []string{"reasoning.encrypted_content"},
			"input":             echo,
		})
		if !strings.Contains(h.reqLog.String(), "ids_fallback=special") {
			t.Errorf("request log %q missing ids_fallback=special; client-carried blob alignment was loosened", h.reqLog.String())
		}
	})
}

// TestFormattedToolReply_messagesThinkingOffRecurrentReuse reproduces tack's /v1/messages flow on a recurrent
// Qwen3.5/Qwen3.6 model with thinking disabled (no wire carrier):
//  1. Turn 1 step 1 emits prose + "\n\n<tool_call>" (using the special <tool_call> token) + spaced JSON arguments
//     containing literal '<', '>', and '&', which Go's json.Marshal compacts and HTML-escapes on echo;
//  2. Turn 1 step 2 reuses 100% of step 1's prompt + generated tokens (not falling back to checkpoint len(p1))
//     and ends the turn in prose;
//  3. Turn 2 appends a new user message ("stand-alone exercise") and reuses 100% of Turn 1's accumulated slot;
//  4. Editing an argument value still invalidates the cached reply IDs.
func TestFormattedToolReply_messagesThinkingOffRecurrentReuse(t *testing.T) {
	h := newSpelledHarness(t, "qwen3.5-9b", true, true)

	writeSchema := json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}`)
	tools := []map[string]any{{
		"name":         "write",
		"description":  "Write a file",
		"input_schema": writeSchema,
	}}
	thinkingOff := map[string]any{"type": "disabled"}

	// Step 1: model uses the real <tool_call> special token, two newlines after prose, spaces in JSON, and < > & in Go code.
	reply1 := h.setScriptedSegments(t, []chat.Segment{
		{Text: "Now the encoder — the heart of the exercise.\n\n", Special: false},
		{Text: "<tool_call>", Special: true},
		{Text: "\n{\"name\": \"write\", \"arguments\": {\"path\": \"internal/lz4/encode.go\", \"content\": \"if s < len(src) && matchLen >= 4 { return }\"}}\n", Special: false},
		{Text: "</tool_call>", Special: true},
	})

	msgs := []map[string]any{
		{"role": "user", "content": []map[string]any{{"type": "text", "text": "Build an LZ4 compressor."}}},
	}
	req1Body, err := json.Marshal(map[string]any{
		"model":      "m",
		"max_tokens": 256,
		"thinking":   thinkingOff,
		"tools":      tools,
		"messages":   msgs,
	})
	if err != nil {
		t.Fatal(err)
	}
	resp1, err := http.Post(h.ts.URL+"/v1/messages", "application/json", bytes.NewReader(req1Body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp1.Body.Close()
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("step 1 status = %d", resp1.StatusCode)
	}
	type wireBlock struct {
		Type  string          `json:"type"`
		Text  string          `json:"text,omitempty"`
		ID    string          `json:"id,omitempty"`
		Name  string          `json:"name,omitempty"`
		Input json.RawMessage `json:"input,omitempty"`
	}
	var parsedResp1 struct {
		Content []wireBlock `json:"content"`
	}
	if err := json.NewDecoder(resp1.Body).Decode(&parsedResp1); err != nil {
		t.Fatal(err)
	}
	echoedBlocks1 := parsedResp1.Content
	if len(echoedBlocks1) != 2 || echoedBlocks1[0].Type != "text" || echoedBlocks1[1].Type != "tool_use" {
		t.Fatalf("step 1 blocks = %+v, want [text, tool_use]", echoedBlocks1)
	}
	p1 := (*h.prompts)[0]
	slot1 := slices.Concat(p1, reply1)

	slots := kvmgr.NewSlots(1)
	root := kvmgr.Root{Model: "qwen3.6"}
	slots.Acquired(0, 0, p1)
	slots.Commit(0, root, slot1, nil, len(p1), kvmgr.ClassMap{})
	slots.SetCheckpoint(0, len(p1), nil)

	// Step 2: tool_result appended inside Turn 1; model answers with end_turn prose.
	reply2 := h.setScriptedPlain(t, "Should this be integrated or a stand-alone exercise?")
	msgs = append(msgs,
		map[string]any{"role": "assistant", "content": echoedBlocks1},
		map[string]any{"role": "user", "content": []map[string]any{{
			"type":        "tool_result",
			"tool_use_id": echoedBlocks1[1].ID,
			"content":     "wrote internal/lz4/encode.go",
		}}},
	)
	postScripted(t, h.ts.URL+"/v1/messages", map[string]any{
		"model":      "m",
		"max_tokens": 256,
		"thinking":   thinkingOff,
		"tools":      tools,
		"messages":   msgs,
	})
	p2 := (*h.prompts)[1]
	sc2 := (*h.scopes)[1]
	if got := slots.Score(0, kvmgr.Request{Root: root, Tokens: p2, Checkpoint: true}, true); got != len(slot1) {
		t.Fatalf("step 2 recurrent score = %d, want full slot1 %d (fell back to checkpoint %d)", got, len(slot1), len(p1))
	}
	if sc2.MsgBoundary <= len(slot1) || sc2.MsgBoundary >= len(p2) {
		t.Errorf("step 2 MsgBoundary = %d, want in (%d, %d)", sc2.MsgBoundary, len(slot1), len(p2))
	}

	slot2 := slices.Concat(p2, reply2)
	slots.Acquired(0, len(slot1), p2)
	slots.Commit(0, root, slot2, nil, len(p2), kvmgr.ClassMap{})
	slots.SetCheckpoint(0, len(p2), nil)

	// Step 3 (Turn 2): new user message appended ("stand-alone exercise"); must extend slot2 without losing Turn 1.
	h.setScriptedPlain(t, "Great, building it as a stand-alone package.")
	msgs = append(msgs,
		map[string]any{"role": "assistant", "content": []map[string]any{{"type": "text", "text": "Should this be integrated or a stand-alone exercise?"}}},
		map[string]any{"role": "user", "content": []map[string]any{{"type": "text", "text": "stand-alone exercise"}}},
	)
	postScripted(t, h.ts.URL+"/v1/messages", map[string]any{
		"model":      "m",
		"max_tokens": 256,
		"thinking":   thinkingOff,
		"tools":      tools,
		"messages":   msgs,
	})
	p3 := (*h.prompts)[2]
	if got := slots.Score(0, kvmgr.Request{Root: root, Tokens: p3, Checkpoint: true}, true); got != len(slot2) {
		t.Fatalf("turn 2 new user message recurrent score = %d, want full slot2 %d", got, len(slot2))
	}

	// Negative check: editing the tool argument content must NOT reuse reply1's cached IDs.
	editedBlocks := slices.Clone(echoedBlocks1)
	editedBlocks[1].Input = json.RawMessage(`{"path":"internal/lz4/encode.go","content":"if s < len(src) && matchLen >= 8 { return }"}`)
	postScripted(t, h.ts.URL+"/v1/messages", map[string]any{
		"model":      "m",
		"max_tokens": 256,
		"thinking":   thinkingOff,
		"tools":      tools,
		"messages": []map[string]any{
			{"role": "user", "content": []map[string]any{{"type": "text", "text": "Build an LZ4 compressor."}}},
			{"role": "assistant", "content": editedBlocks},
			{"role": "user", "content": []map[string]any{{
				"type":        "tool_result",
				"tool_use_id": editedBlocks[1].ID,
				"content":     "wrote internal/lz4/encode.go",
			}}},
		},
	})
	pEdited := (*h.prompts)[3]
	if len(pEdited) >= len(slot1) && slices.Equal(pEdited[:len(slot1)], slot1) {
		t.Fatalf("edited tool argument falsely reused cached reply1 IDs")
	}
}
