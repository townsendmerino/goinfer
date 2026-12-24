package constrain

import (
	"math"
	"testing"
)

func runScriptedMasker(t *testing.T, tokVocab []string, eos []int, g Grammar, chosen []int, logitsAt func(step int) []float32) *Masker {
	t.Helper()
	tb := make([][]byte, len(tokVocab))
	for i, s := range tokVocab {
		tb[i] = []byte(s)
	}
	m := NewMasker(g, tb, eos).StopWhenComplete().CaptureConfidence(ConfidenceOptions{})
	var gen []int
	for step, id := range chosen {
		row := append([]float32(nil), logitsAt(step)...)
		m.Process(gen, row)
		if math.IsInf(float64(row[id]), -1) {
			t.Fatalf("step %d: chosen token %d (%q) was masked out by grammar", step, id, tokVocab[id])
		}
		gen = append(gen, id)
	}
	return m
}

func TestToolVotes_sevenToolUnionAndArgConfidence(t *testing.T) {
	t.Parallel()
	tools := []ToolSpec{
		{Name: "read", Parameters: []byte(`{"type":"object","required":["path"],"additionalProperties":false,"properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}`)},
		{Name: "glob", Parameters: []byte(`{"type":"object","required":["pattern"],"additionalProperties":false,"properties":{"pattern":{"type":"string"}}}`)},
		{Name: "grep", Parameters: []byte(`{"type":"object","required":["pattern"],"additionalProperties":false,"properties":{"pattern":{"type":"string"}}}`)},
		{Name: "edit", Parameters: []byte(`{"type":"object","required":["path","replace_all"],"additionalProperties":false,"properties":{"path":{"type":"string"},"replace_all":{"type":"boolean"}}}`)},
		{Name: "write", Parameters: []byte(`{"type":"object","required":["path"],"additionalProperties":false,"properties":{"path":{"type":"string"}}}`)},
		{Name: "bash", Parameters: []byte(`{"type":"object","required":["command"],"additionalProperties":false,"properties":{"command":{"type":"string"}}}`)},
		{Name: "done", Parameters: []byte(`{"type":"object","additionalProperties":false,"properties":{}}`)},
	}
	g, err := ToolCallsGrammar("<tool_call>\n", "\n</tool_call>", "arguments", false, tools)
	if err != nil {
		t.Fatalf("ToolCallsGrammar: %v", err)
	}

	vocab := []string{
		"<eos>",                        // 0
		"<tool_call>\n{\"arguments\":", // 1 - wait: properties are sorted alphabetically ("arguments", then "name")!
		"<tool_call>\n",                // 2
		"{\"arguments\":",              // 3
		"{\"name\":\"",                 // 4
		"read\"",                       // 5
		"edit\"",                       // 6
		"grep\"",                       // 7
		"done\"",                       // 8
		",\"arguments\":{\"path\":\"a.go\",\"replace_all\":", // 9
		"true",             // 10
		"false",            // 11
		"}}\n</tool_call>", // 12
	}
	chosen := []int{2, 4, 6, 9, 10, 12}

	m := runScriptedMasker(t, vocab, []int{0}, g, chosen, func(step int) []float32 {
		row := make([]float32, len(vocab))
		switch step {
		case 2: // deciding tool name: read=1.0, edit=2.0, grep=0.0, done=-1.0
			for i := range row {
				row[i] = -50
			}
			row[5] = 1.0  // read"
			row[6] = 2.0  // edit"
			row[7] = 0.0  // grep"
			row[8] = -1.0 // done"
		case 4: // deciding replace_all boolean: true=1.5, false=0.5
			row[10] = 1.5
			row[11] = 0.5
		}
		return row
	})

	votes, err := m.ToolVotes(chosen)
	if err != nil {
		t.Fatalf("ToolVotes: %v", err)
	}
	if len(votes) != 1 {
		t.Fatalf("len(votes) = %d, want 1", len(votes))
	}
	v := votes[0]
	if v.Tool != "edit" {
		t.Fatalf("Tool = %q, want edit", v.Tool)
	}
	if v.DecidingToken != 2 {
		t.Errorf("DecidingToken = %d, want 2", v.DecidingToken)
	}
	z := math.Exp(1.0) + math.Exp(2.0) + math.Exp(0.0) + math.Exp(-1.0)
	wantEdit := math.Exp(2.0) / z
	wantRead := math.Exp(1.0) / z
	if math.Abs(v.Confidence-wantEdit) > 1e-5 {
		t.Errorf("Confidence = %g, want %g", v.Confidence, wantEdit)
	}
	if math.Abs(v.Distribution["read"]-wantRead) > 1e-5 {
		t.Errorf("Distribution[read] = %g, want %g", v.Distribution["read"], wantRead)
	}
	var sum float64
	for _, p := range v.Distribution {
		sum += p
	}
	if math.Abs(sum-1.0) > 1e-5 {
		t.Errorf("distribution sum = %g, want 1.0 (%v)", sum, v.Distribution)
	}

	if len(v.Fields) != 1 || v.Fields[0].Path != "arguments.replace_all" {
		t.Fatalf("Fields = %+v, want [arguments.replace_all]", v.Fields)
	}
	wantTrue := math.Exp(1.5) / (math.Exp(1.5) + math.Exp(0.5))
	if math.Abs(v.Fields[0].Confidence-wantTrue) > 1e-5 {
		t.Errorf("replace_all confidence = %g, want %g", v.Fields[0].Confidence, wantTrue)
	}
}

func TestToolVotes_prefixSharingToolsPreserveEliminatedMass(t *testing.T) {
	t.Parallel()
	// Models tack's interactive-v1 tool set where "read" is a prefix of "read_output".
	tools := []ToolSpec{
		{Name: "read", Parameters: []byte(`{"type":"object","additionalProperties":false,"properties":{}}`)},
		{Name: "read_output", Parameters: []byte(`{"type":"object","additionalProperties":false,"properties":{}}`)},
		{Name: "edit", Parameters: []byte(`{"type":"object","additionalProperties":false,"properties":{}}`)},
		{Name: "grep", Parameters: []byte(`{"type":"object","additionalProperties":false,"properties":{}}`)},
	}
	g, err := ToolCallsGrammar("<tool_call>", "</tool_call>", "arguments", false, tools)
	if err != nil {
		t.Fatalf("ToolCallsGrammar: %v", err)
	}
	vocab := []string{
		"<eos>",                          // 0
		"<tool_call>{\"name\":\"",        // 1
		"read",                           // 2 (leaves both "read" and "read_output" live!)
		"edit\"",                         // 3 (uniquely selects "edit")
		"grep\"",                         // 4 (uniquely selects "grep")
		"\"",                             // 5 (uniquely resolves "read")
		"_output\"",                      // 6 (uniquely resolves "read_output")
		",\"arguments\":{}}</tool_call>", // 7
	}
	chosen := []int{1, 2, 5, 7}
	// Step 1: p("read" group)=0.50, p("edit")=0.40, p("grep")=0.10.
	// Step 2: inside {"read", "read_output"}, p("\"")=0.80, p("_output\"")=0.20.
	// Exact chain-rule mass: read=0.40, read_output=0.10, edit=0.40, grep=0.10.
	m := runScriptedMasker(t, vocab, []int{0}, g, chosen, func(step int) []float32 {
		row := make([]float32, len(vocab))
		for i := range row {
			row[i] = -60
		}
		switch step {
		case 0:
			row[1] = 0
		case 1:
			row[2] = float32(math.Log(0.50))
			row[3] = float32(math.Log(0.40))
			row[4] = float32(math.Log(0.10))
		case 2:
			row[5] = float32(math.Log(0.80))
			row[6] = float32(math.Log(0.20))
		default:
			row[7] = 0
		}
		return row
	})

	votes, err := m.ToolVotes(chosen)
	if err != nil {
		t.Fatalf("ToolVotes: %v", err)
	}
	if len(votes) != 1 {
		t.Fatalf("len(votes) = %d, want 1", len(votes))
	}
	v := votes[0]
	if v.Tool != "read" || v.DecidingToken != 1 {
		t.Fatalf("got Tool=%q DecidingToken=%d, want read at 1", v.Tool, v.DecidingToken)
	}
	want := map[string]float64{"read": 0.40, "read_output": 0.10, "edit": 0.40, "grep": 0.10}
	for name, wp := range want {
		if got := v.Distribution[name]; math.Abs(got-wp) > 1e-5 {
			t.Errorf("Distribution[%s] = %g, want %g (full=%v)", name, got, wp, v.Distribution)
		}
	}
}

func TestLazyMasker_ToolVotesAfterProse(t *testing.T) {
	t.Parallel()
	tools := []ToolSpec{
		{Name: "grep", Parameters: []byte(`{"type":"object","additionalProperties":false,"properties":{}}`)},
		{Name: "done", Parameters: []byte(`{"type":"object","additionalProperties":false,"properties":{}}`)},
	}
	g, err := ToolCallsGrammar("<tool_call>", "</tool_call>", "arguments", false, tools)
	if err != nil {
		t.Fatalf("ToolCallsGrammar: %v", err)
	}
	vocab := []string{
		"<eos>",                          // 0
		"Let me check first.\n",          // 1 (unarmed prose)
		"<tool_call>",                    // 2 (trigger)
		"{\"name\":\"",                   // 3
		"grep\"",                         // 4
		"done\"",                         // 5
		",\"arguments\":{}}</tool_call>", // 6
	}
	tb := make([][]byte, len(vocab))
	for i, s := range vocab {
		tb[i] = []byte(s)
	}
	lm := NewLazyMasker(NewMasker(g, tb, []int{0}), "<tool_call>").CaptureConfidence(ConfidenceOptions{})

	chosen := []int{1, 2, 3, 4, 6}
	var gen []int
	for step, id := range chosen {
		if lm.Gate(gen) {
			row := make([]float32, len(vocab))
			if step == 3 {
				for i := range row {
					row[i] = -50
				}
				row[4] = float32(math.Log(0.75))
				row[5] = float32(math.Log(0.25))
			}
			lm.Process(gen, row)
		}
		gen = append(gen, id)
	}

	votes, err := lm.ToolVotes(chosen)
	if err != nil {
		t.Fatalf("LazyMasker.ToolVotes: %v", err)
	}
	if len(votes) != 1 {
		t.Fatalf("len(votes) = %d, want 1", len(votes))
	}
	if votes[0].Tool != "grep" || math.Abs(votes[0].Distribution["grep"]-0.75) > 1e-5 || math.Abs(votes[0].Distribution["done"]-0.25) > 1e-5 {
		t.Fatalf("unexpected lazy ToolVote: %+v", votes[0])
	}
}
