package clairic

import (
	"context"
	"encoding/json"
	"path/filepath"
	"testing"
)

func TestIsStuttering(t *testing.T) {
	if !IsStuttering("SUN CO COFF CO CO") {
		t.Error("expected stutter detection on repeated tokens")
	}
	if !IsStuttering("hello hello") {
		t.Error("expected stutter detection on consecutive duplicate")
	}
	if IsStuttering("Sunrise Coffee Co.") {
		t.Error("false positive stutter on normal merchant name")
	}
	if IsStuttering("Northwind Traders LLC") {
		t.Error("false positive stutter on normal vendor name")
	}
}

func TestFieldJSONSchema(t *testing.T) {
	for name, spec := range map[string]FieldSpec{
		"bool": {Type: "boolean"},
		"enum": {Type: "enum", Enum: []any{"paid", "pending", "void"}},
		"obj": {Type: "object", Properties: map[string]FieldSpec{
			"name":  {Type: "text"},
			"count": {Type: "number", Integer: true},
		}},
	} {
		raw, err := FieldJSONSchema(spec)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatalf("%s: invalid JSON schema %s: %v", name, raw, err)
		}
	}
}

type fakeBackboneAR struct{ hidden int }

func (f fakeBackboneAR) HiddenSize() int { return f.hidden }
func (f fakeBackboneAR) PromptHiddenAll(_ context.Context, ids []int) ([][]float32, error) {
	rows := make([][]float32, len(ids))
	for i := range ids {
		row := make([]float32, f.hidden)
		for j := range f.hidden {
			row[j] = float32((i+j)%7-3) * 0.1
		}
		rows[i] = row
	}
	return rows, nil
}

func TestExtract_arFieldsBooleanEnumObject(t *testing.T) {
	head, err := LoadHead(filepath.Join("testdata", "tiny-head"))
	if err != nil {
		t.Fatalf("LoadHead: %v", err)
	}
	cm, err := NewModel(fakeBackboneAR{hidden: head.Cfg.HiddenSize}, head, runeTok{}, 4096)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	arReplies := map[int]string{0: "true", 1: `"paid"`, 2: `{"city":"Austin"}`}
	call := 0
	cm.SetVLHooks(&VLHooks{
		GenerateJSON: func(_ context.Context, _ []int, _ []VLSpan, _ []float32, _ [][3]int, _, _ int, _ []byte, _ int) (string, int, error) {
			out := arReplies[call]
			call++
			return out, 4, nil
		},
	})
	req, err := ParseRequestJSON([]byte(`{
		"state": "Invoice paid in Austin.",
		"fields": {
			"is_paid": {"type": "boolean"},
			"status": {"type": "enum", "enum": ["paid", "unpaid"]},
			"location": {"type": "object", "properties": {"city": {"type": "text"}}}
		}
	}`))
	if err != nil {
		t.Fatalf("ParseRequestJSON: %v", err)
	}
	res, err := cm.Extract(context.Background(), req)
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if res.Answers["is_paid"]["value"] != true || res.Answers["status"]["value"] != "paid" {
		t.Fatalf("unexpected AR answers: %+v", res.Answers)
	}
	if res.Usage.Passes != 3 || res.Usage.OutputTokens != 12 {
		t.Fatalf("unexpected usage: %+v", res.Usage)
	}
}
