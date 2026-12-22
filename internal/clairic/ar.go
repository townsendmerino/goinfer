package clairic

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// IsARField reports whether a field spec is answered via grammar-constrained autoregressive generation
// rather than the neural ClairicHead.
func IsARField(s FieldSpec) bool {
	return s.Type == "boolean" || s.Type == "enum" || s.Type == "object"
}

// FieldJSONSchema constructs a JSON Schema constraining the autoregressive output for s.
func FieldJSONSchema(s FieldSpec) ([]byte, error) {
	nullable := s.Nullable == nil || *s.Nullable
	sch := buildFieldSchemaMap(s, nullable)
	return json.Marshal(sch)
}

func buildFieldSchemaMap(s FieldSpec, nullable bool) map[string]any {
	switch s.Type {
	case "boolean":
		if nullable {
			return map[string]any{"type": []string{"boolean", "null"}}
		}
		return map[string]any{"type": "boolean"}
	case "enum":
		vals := slices.Clone(s.Enum)
		if nullable && !slices.ContainsFunc(vals, func(v any) bool { return v == nil }) {
			vals = append(vals, nil)
		}
		return map[string]any{"enum": vals}
	case "number", "duration":
		t := "number"
		if s.Integer {
			t = "integer"
		}
		if nullable {
			return map[string]any{"type": []string{t, "null"}}
		}
		return map[string]any{"type": t}
	case "object":
		props := make(map[string]any, len(s.Properties))
		req := make([]string, 0, len(s.Properties))
		for k, child := range s.Properties {
			childNull := child.Nullable == nil || *child.Nullable
			props[k] = buildFieldSchemaMap(child, childNull)
			req = append(req, k)
		}
		slices.Sort(req)
		m := map[string]any{
			"properties":           props,
			"required":             req,
			"additionalProperties": false,
		}
		if nullable {
			m["type"] = []string{"object", "null"}
		} else {
			m["type"] = "object"
		}
		return m
	default: // "text" and fallback scalar strings
		if nullable {
			return map[string]any{"type": []string{"string", "null"}}
		}
		return map[string]any{"type": "string"}
	}
}

// IsStuttering detects parallel answer-slot token stutter (e.g. "SUN CO COFF CO CO") that should fall back to AR.
func IsStuttering(s string) bool {
	words := strings.Fields(strings.ToLower(s))
	if len(words) < 2 {
		return false
	}
	for i := 1; i < len(words); i++ {
		if len(words[i]) >= 2 && words[i] == words[i-1] {
			return true
		}
	}
	if len(words) >= 4 {
		seen := make(map[string]struct{}, len(words))
		for _, w := range words {
			seen[w] = struct{}{}
		}
		if float64(len(seen))/float64(len(words)) <= 0.6 {
			return true
		}
	}
	return false
}

// ARPrompt encodes a concise Qwen3.5 prompt requesting a single JSON-formatted field value.
// Returns the full token sequence and the mediaStart offset where mediaIDs were inserted.
func ARPrompt(tok Tokenizer, state, name string, spec FieldSpec, mediaIDs []int) ([]int, int) {
	sys := "<|im_start|>system\nExtract the requested field from the supplied input and reply with only the JSON value (or null if not stated).\n" +
		"Field: " + formatFieldLine(name, spec, true) + "\n<|im_end|>\n<|im_start|>user\n"
	ids := append([]int(nil), encTok(tok, sys)...)
	mediaStart := len(ids)
	ids = append(ids, mediaIDs...)
	if strings.TrimSpace(state) != "" {
		ids = append(ids, encTok(tok, state)...)
	} else if len(mediaIDs) > 0 {
		ids = append(ids, encTok(tok, "\n")...)
	}
	ids = append(ids, encTok(tok, assistSuffix)...)
	return ids, mediaStart
}

func parseARValue(raw string) (any, error) {
	var val any
	if err := json.Unmarshal([]byte(strings.TrimSpace(raw)), &val); err != nil {
		return nil, fmt.Errorf("clairic: parse AR JSON %q: %w", raw, err)
	}
	return val, nil
}
