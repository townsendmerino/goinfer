package constrain

import (
	"encoding/json"
	"math"
	"testing"
)

func TestExcludeToolCalls_prunesZeroArgOptionalArgAndClosedObjectWithoutDeadEnds(t *testing.T) {
	specs := []ToolSpec{
		{
			Name:       "done",
			Parameters: []byte(`{"type":"object","properties":{},"additionalProperties":false}`),
		},
		{
			Name: "read",
			Parameters: []byte(`{
				"type":"object",
				"properties":{
					"path":{"type":"string"},
					"offset":{"type":"integer"},
					"limit":{"type":"integer"}
				},
				"required":["path"],
				"additionalProperties":false
			}`),
		},
		{
			Name: "only_req",
			Parameters: []byte(`{
				"type":"object",
				"properties":{"pattern":{"type":"string"}},
				"required":["pattern"],
				"additionalProperties":false
			}`),
		},
	}

	base, err := ToolCallsGrammar("<tool_call>\n", "\n</tool_call>", "arguments", false, specs)
	if err != nil {
		t.Fatalf("ToolCallsGrammar: %v", err)
	}
	g := ExcludeToolCalls(base, "arguments", []ExcludedToolCall{
		{Name: "done", Input: json.RawMessage(`{}`)},
		{Name: "read", Input: json.RawMessage(`{"path": "foo.go"}`)},
		{Name: "only_req", Input: json.RawMessage(`{ "pattern" : "*.go" }`)},
	})

	// 1. Zero-arg "done" is statically pruned at the tool name.
	if g.TryBytes([]byte("<tool_call>\n{\"name\":\"done\"")) {
		t.Fatalf("expected zero-arg excluded tool 'done' to be rejected at tool name")
	}

	// 2. "read" with {"path":"foo.go"} cannot close arguments immediately,
	//    even with different JSON spacing, but CAN continue with optional "offset"
	//    OR read a different path.
	readPrefix := []byte("<tool_call>\n{ \"arguments\" : { \"path\" : \"foo.go\"")
	if !g.TryBytes(readPrefix) {
		t.Fatalf("expected prefix %q to remain open because optional offset/limit or longer path exist", readPrefix)
	}
	cRead := g.Clone()
	cRead.Commit(readPrefix)
	if cRead.TryBytes([]byte(" }")) || cRead.TryBytes([]byte("}")) {
		t.Fatalf("expected closing '}' on banned read(path=foo.go) to be rejected")
	}
	if !cRead.TryBytes([]byte(`, "offset": 40 }, "name": "read" }`)) {
		t.Fatalf("expected narrowed read(path=foo.go, offset=40) to be accepted")
	}
	if !g.TryBytes([]byte("<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"foo.go\",\"limit\":20}}\n</tool_call>")) {
		t.Fatalf("expected name-first narrowed read(path=foo.go, limit=20) to be accepted")
	}
	if g.TryBytes([]byte("<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"foo.go\"}}\n</tool_call>")) {
		t.Fatalf("expected name-first exact banned read(path=foo.go) to be rejected")
	}
	if !g.TryBytes([]byte("<tool_call>\n{\"arguments\":{\"path\":\"bar.go\"},\"name\":\"read\"}\n</tool_call>")) {
		t.Fatalf("expected read(path=bar.go) to be accepted")
	}

	// 3. Closed 1-arg tool "only_req" with {"pattern":"*.go"} rejects the closing quote of "*.go"
	//    before entering a dead-end state where only "}}\n</tool_call>" would remain.
	reqOpen := []byte("<tool_call>\n{\"arguments\":{\"pattern\":\"*.go")
	if !g.TryBytes(reqOpen) {
		t.Fatalf("expected unclosed string prefix %q to remain open for longer patterns like *.go.tmpl", reqOpen)
	}
	cReq := g.Clone()
	cReq.Commit(reqOpen)
	if cReq.TryBytes([]byte(`"`)) {
		t.Fatalf("expected closing quote of banned closed-object call only_req(pattern=*.go) to be pruned before dead end")
	}
	if !cReq.TryBytes([]byte(`.tmpl"},"name":"only_req"}` + "\n</tool_call>")) {
		t.Fatalf("expected longer pattern *.go.tmpl to be accepted")
	}
}

func TestExcludeToolCalls_preservesMaskerToolVotes(t *testing.T) {
	specs := []ToolSpec{
		{
			Name:       "done",
			Parameters: []byte(`{"type":"object","properties":{},"additionalProperties":false}`),
		},
		{
			Name:       "read",
			Parameters: []byte(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}`),
		},
		{
			Name:       "edit",
			Parameters: []byte(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}`),
		},
	}
	base, err := ToolCallsGrammar("<tool_call>\n", "\n</tool_call>", "arguments", false, specs)
	if err != nil {
		t.Fatalf("ToolCallsGrammar: %v", err)
	}
	g := ExcludeToolCalls(base, "arguments", []ExcludedToolCall{
		{Name: "done"},
	})
	tokens := [][]byte{
		[]byte("<EOS>"),
		[]byte("<tool_call>\n{\"arguments\":{\"path\":\"a.go\"},\"name\":\""),
		[]byte("done"),
		[]byte("read"),
		[]byte("edit"),
		[]byte("\"}\n</tool_call>"),
	}
	m := NewMasker(g, tokens, []int{0}).StopWhenComplete().CaptureConfidence(ConfidenceOptions{})

	var gen []int
	step := func(logits []float32, pick int) {
		m.Process(gen, logits)
		if math.IsInf(float64(logits[pick]), -1) {
			t.Fatalf("picked token %d (%q) was masked out", pick, tokens[pick])
		}
		gen = append(gen, pick)
	}
	step([]float32{0, 5, 0, 0, 0, 0}, 1)
	// At tool-name step, token 2 ("done") must be masked to -Inf, leaving "read" and "edit".
	logits := []float32{0, 0, 10, 2, 1, 0}
	m.Process(gen, logits)
	if !math.IsInf(float64(logits[2]), -1) {
		t.Fatalf("expected banned 'done' token logit to be -Inf, got %v", logits[2])
	}
	gen = append(gen, 3) // pick "read"
	step([]float32{0, 0, 0, 0, 0, 5}, 5)

	votes, err := m.ToolVotes(gen)
	if err != nil {
		t.Fatalf("ToolVotes: %v", err)
	}
	if len(votes) != 1 || votes[0].Tool != "read" {
		t.Fatalf("unexpected ToolVotes: %+v", votes)
	}
	if votes[0].Distribution["edit"] <= 0.20 {
		t.Fatalf("expected runner-up edit mass > 0.20, got %+v", votes[0].Distribution)
	}
}
