package wirecore

import (
	"encoding/json"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

// TestBuildToolMasker_ownCallForm: on DeepSeek-V3, whose call is its own markup, a required, a named and an auto
// tool_choice are each constrained by the family's call grammar, and the model reports grammar enforcement; on
// GLM-4.5, whose calls are XML, a required choice is post-checked and a named one refused.
func TestBuildToolMasker_ownCallForm(t *testing.T) {
	tools := []chat.Tool{{Name: "get_weather", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)}}
	tokens := func() [][]byte { return [][]byte{[]byte("<｜tool▁calls▁begin｜>"), []byte("x"), []byte("</s>")} }
	eos := []int{2}
	ds := chat.DeepSeekV3()
	if got := ForcedCallEnforcement(ds, true); got != "grammar" {
		t.Errorf("deepseek enforcement %q, want grammar", got)
	}
	m, lazy, post, err := BuildToolMasker(ds, nil, false, "required", tools, true, true, tokens, eos)
	if err != nil || m == nil || lazy != nil || post {
		t.Errorf("deepseek required: masker %v lazy %v post %v err %v", m != nil, lazy != nil, post, err)
	}
	m, _, _, err = BuildToolMasker(ds, &tools[0], true, "", tools, true, true, tokens, eos)
	if err != nil || m == nil {
		t.Errorf("deepseek named: masker %v err %v", m != nil, err)
	}
	_, lazy, _, err = BuildToolMasker(ds, nil, false, "auto", tools, true, true, tokens, eos)
	if err != nil || lazy == nil {
		t.Errorf("deepseek auto: lazy %v err %v", lazy != nil, err)
	}
	glm := chat.Glm45()
	if got := ForcedCallEnforcement(glm, true); got != "post-check" {
		t.Errorf("glm45 enforcement %q, want post-check", got)
	}
	if m, _, post, err := BuildToolMasker(glm, nil, false, "required", tools, true, true, tokens, eos); m != nil || !post || err != nil {
		t.Errorf("glm45 required: masker %v post %v err %v", m != nil, post, err)
	}
	if _, _, _, err := BuildToolMasker(glm, &tools[0], true, "", tools, true, true, tokens, eos); err == nil {
		t.Error("glm45 named: no error")
	}
}
