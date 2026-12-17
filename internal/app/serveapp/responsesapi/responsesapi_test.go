package responsesapi

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

func TestInputToMessagesAndToolOutputs(t *testing.T) {
	msgs, err := InputToMessages(json.RawMessage(`[
		{"role":"user","content":"weather?"},
		{"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{\"city\":\"Paris\"}"},
		{"type":"function_call_output","call_id":"c1","output":{"temp":18}}
	]`))
	if err != nil || len(msgs) != 3 {
		t.Fatalf("InputToMessages = %+v, %v", msgs, err)
	}
	if msgs[1].Role != "assistant" || len(msgs[1].ToolCalls) != 1 || msgs[1].ToolCalls[0].ID != "c1" {
		t.Fatalf("assistant tool call = %+v", msgs[1])
	}
	if msgs[2].Role != "tool" || msgs[2].Text() != `{"temp":18}` {
		t.Fatalf("tool output = %+v", msgs[2])
	}

	out, calls := BuildToolOutputs("resp_1", []chat.ToolCall{{Name: "ping", Arguments: json.RawMessage(`{}`)}}, "", "checking", nil, func() string { return "gen1" })
	if len(out) != 2 || len(calls) != 1 || calls[0].ID != "call_gen1" {
		t.Fatalf("BuildToolOutputs = %+v, %+v", out, calls)
	}
}

func TestReqFastAndStatus(t *testing.T) {
	n := 64
	r := Req{
		MaxOutputTokens: &n,
		Reasoning: &struct {
			Effort string `json:"effort"`
		}{Effort: "high"},
	}
	r.ApplyFast()
	if tr := r.ThinkRequest(); tr.ReasoningEffort != "none" {
		t.Fatalf("ThinkRequest after ApplyFast = %+v", tr)
	}
	sm := r.SamplingSettings()
	if sm.MaxTokens == nil || *sm.MaxTokens != 64 || !sm.OutputByWindow {
		t.Fatalf("SamplingSettings = %+v", sm)
	}
	if Status("length") != "incomplete" || Status("cancelled") != "cancelled" || Status("stop") != "completed" {
		t.Fatalf("unexpected Status mapping")
	}
	obj := WithCachedTokens(Object("resp_1", "m", 10, "incomplete", []any{}, 5, 3), 2)
	if obj["incomplete_details"] == nil {
		t.Fatalf("missing incomplete_details on incomplete response: %+v", obj)
	}
}

// TestContent_inputAudio: a Responses input_audio part becomes chat's input_audio part, in its place among the text
// parts, from either documented shape: nested input_audio {data, format} (the SDK's ResponseInputAudioParam) or a flat
// audio_url data: URI with an optional format object. file_id, a remote audio_url and a part with no audio are refused
// by name.
func TestContent_inputAudio(t *testing.T) {
	type chatAudio struct {
		Type       string `json:"type"`
		Text       string `json:"text"`
		InputAudio *struct {
			Data   string `json:"data"`
			Format string `json:"format"`
		} `json:"input_audio"`
	}
	for name, c := range map[string]struct {
		part, data, format string
	}{
		"nested":           {`{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}}`, "UklGRg==", "wav"},
		"flat, format":     {`{"type":"input_audio","audio_url":"data:audio/wav;base64,UklGRg==","format":{"type":"audio/wav"}}`, "data:audio/wav;base64,UklGRg==", "wav"},
		"flat, mpeg":       {`{"type":"input_audio","audio_url":"data:audio/mpeg;base64,SUQz","format":{"type":"audio/mpeg"}}`, "data:audio/mpeg;base64,SUQz", "mp3"},
		"flat, no format":  {`{"type":"input_audio","audio_url":"data:audio/wav;base64,UklGRg=="}`, "data:audio/wav;base64,UklGRg==", ""},
		"flat, string fmt": {`{"type":"input_audio","audio_url":"data:audio/wav;base64,UklGRg==","format":"wav"}`, "data:audio/wav;base64,UklGRg==", "wav"},
	} {
		raw, err := Content(json.RawMessage(`[{"type":"input_text","text":"Transcribe: "},` + c.part + `]`))
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		var parts []chatAudio
		if err := json.Unmarshal(raw, &parts); err != nil || len(parts) != 2 {
			t.Errorf("%s: content %s (%v)", name, raw, err)
			continue
		}
		if parts[0].Type != "text" || parts[0].Text != "Transcribe: " {
			t.Errorf("%s: first part %+v, want the text", name, parts[0])
		}
		if a := parts[1]; a.Type != "input_audio" || a.InputAudio == nil || a.InputAudio.Data != c.data || a.InputAudio.Format != c.format {
			t.Errorf("%s: audio part %s, want input_audio {data %q, format %q}", name, raw, c.data, c.format)
		}
	}
	for name, part := range map[string]string{
		"file_id":    `{"type":"input_audio","file_id":"file-1"}`,
		"remote url": `{"type":"input_audio","audio_url":"https://example.com/a.wav"}`,
		"no audio":   `{"type":"input_audio"}`,
	} {
		if _, err := Content(json.RawMessage(`[` + part + `]`)); err == nil || !strings.Contains(err.Error(), "input_audio") {
			t.Errorf("%s: want an input_audio error, got %v", name, err)
		}
	}
}
