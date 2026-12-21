package clairic

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

// Backbone is the narrow decoder interface clairic.Model requires.
type Backbone interface {
	PromptHiddenAll(ctx context.Context, ids []int) ([][]float32, error)
	HiddenSize() int
}

// RequestError marks a client-invalid extraction request (HTTP 422).
type RequestError struct {
	Msg string
}

func (e *RequestError) Error() string { return e.Msg }

// ExtractOptions mirrors Clairic's PredictOptions.
type ExtractOptions struct {
	IncludeQuantiles bool `json:"include_quantiles"`
	ReturnStateText  bool `json:"return_state_text"`
}

// ExtractRequest holds a parsed System One: Extract request.
type ExtractRequest struct {
	Model         string
	State         string
	FieldNames    []string
	Fields        map[string]FieldSpec
	ReferenceDate string
	Options       ExtractOptions
}

// ExtractUsage reports token and pass counts matching Clairic's wire schema.
type ExtractUsage struct {
	StateTokens  int `json:"state_tokens"`
	ImageTokens  int `json:"image_tokens"`
	SchemaTokens int `json:"schema_tokens"`
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	Passes       int `json:"passes"`
}

// ExtractResult holds decoded field answers and usage metadata.
type ExtractResult struct {
	Answers   map[string]map[string]any
	Truncated bool
	StateText string
	Usage     ExtractUsage
}

// Model pairs a backbone, tokenizer, and Clairic extraction head.
type Model struct {
	Head     *Head
	backbone Backbone
	tok      Tokenizer
	maxLen   int
}

// NewModel validates dimensions and returns a ready Clairic extraction Model.
func NewModel(backbone Backbone, head *Head, tok Tokenizer, maxLen int) (*Model, error) {
	if backbone == nil || head == nil || tok == nil {
		return nil, fmt.Errorf("clairic: backbone, head, and tokenizer are required")
	}
	if backbone.HiddenSize() != head.Cfg.HiddenSize {
		return nil, fmt.Errorf("clairic: backbone hidden_size %d != head hidden_size %d", backbone.HiddenSize(), head.Cfg.HiddenSize)
	}
	if maxLen <= 0 {
		maxLen = 8192
	}
	return &Model{Head: head, backbone: backbone, tok: tok, maxLen: maxLen}, nil
}

// ParseRequestJSON parses a Clairic System One: Extract JSON body, preserving field declaration order.
func ParseRequestJSON(body []byte) (*ExtractRequest, error) {
	var raw struct {
		Model         string          `json:"model"`
		State         json.RawMessage `json:"state"`
		Fields        json.RawMessage `json:"fields"`
		ReferenceDate string          `json:"reference_date"`
		Options       ExtractOptions  `json:"options"`
	}
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, &RequestError{Msg: "invalid JSON body: " + err.Error()}
	}
	stateStr, err := parseStateString(raw.State)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(stateStr) == "" {
		return nil, &RequestError{Msg: "state must be non-empty"}
	}
	names, fields, err := parseOrderedFields(raw.Fields)
	if err != nil {
		return nil, err
	}
	if len(names) == 0 {
		return nil, &RequestError{Msg: "fields must declare at least one field"}
	}
	return &ExtractRequest{
		Model:         raw.Model,
		State:         stateStr,
		FieldNames:    names,
		Fields:        fields,
		ReferenceDate: raw.ReferenceDate,
		Options:       raw.Options,
	}, nil
}

func parseStateString(raw json.RawMessage) (string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "", nil
	}
	if trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return "", &RequestError{Msg: "invalid state string: " + err.Error()}
		}
		return s, nil
	}
	return string(trimmed), nil
}

func parseOrderedFields(raw json.RawMessage) ([]string, map[string]FieldSpec, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil, &RequestError{Msg: "fields must declare at least one field"}
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	tok, err := dec.Token()
	if err != nil || tok != json.Delim('{') {
		return nil, nil, &RequestError{Msg: "fields must be a JSON object"}
	}
	var names []string
	fields := make(map[string]FieldSpec)
	for dec.More() {
		kTok, err := dec.Token()
		if err != nil {
			return nil, nil, &RequestError{Msg: "invalid fields object: " + err.Error()}
		}
		name, ok := kTok.(string)
		if !ok {
			return nil, nil, &RequestError{Msg: "field key must be a string"}
		}
		var spec FieldSpec
		if err := dec.Decode(&spec); err != nil {
			return nil, nil, &RequestError{Msg: fmt.Sprintf("field %q: %v", name, err)}
		}
		if err := validateFieldSpec(name, spec); err != nil {
			return nil, nil, err
		}
		if _, dup := fields[name]; !dup {
			names = append(names, name)
		}
		fields[name] = spec
	}
	return names, fields, nil
}

func validateFieldSpec(name string, s FieldSpec) error {
	switch s.Type {
	case "text", "number", "date", "time", "datetime", "duration":
		return nil
	case "estimate":
		if s.Min == nil || s.Max == nil || *s.Max <= *s.Min {
			return &RequestError{Msg: fmt.Sprintf("field %q: estimate requires min < max", name)}
		}
		return nil
	case "list":
		if s.Items != "text" && s.Items != "number" && s.Items != "date" {
			return &RequestError{Msg: fmt.Sprintf("field %q: list items must be text, number, or date", name)}
		}
		return nil
	default:
		return &RequestError{Msg: fmt.Sprintf("field %q: unsupported type %q", name, s.Type)}
	}
}

// Extract runs the backbone and Clairic head for one request and decodes every requested field.
func (m *Model) Extract(ctx context.Context, req *ExtractRequest) (*ExtractResult, error) {
	ep, err := EncodePrompt(m.tok, req.State, req.FieldNames, req.Fields, req.ReferenceDate, nil, m.maxLen, false)
	if err != nil {
		return nil, &RequestError{Msg: err.Error()}
	}
	hidden, err := m.backbone.PromptHiddenAll(ctx, ep.InputIDs)
	if err != nil {
		return nil, err
	}
	out, err := m.Head.ForwardStates(hidden, ep.InputStart, ep.InputStop, ep.Views)
	if err != nil {
		return nil, err
	}
	answers := decodeAllFields(out, ep, req.Options.IncludeQuantiles)
	stateToks := ep.InputStop - ep.InputStart
	return &ExtractResult{
		Answers:   answers,
		Truncated: ep.Truncated,
		StateText: ep.Text,
		Usage: ExtractUsage{
			StateTokens:  stateToks,
			SchemaTokens: len(ep.InputIDs) - stateToks,
			InputTokens:  len(ep.InputIDs),
			Passes:       1,
		},
	}, nil
}

func decodeAllFields(out *HeadOutput, ep *EncodedPrompt, includeQuantiles bool) map[string]map[string]any {
	idxText, idxTags, idxNum, idxDate, idxTime, idxEst, idxNumList, idxDateList := 0, 0, 0, 0, 0, 0, 0, 0
	answers := make(map[string]map[string]any, len(ep.Fields))
	for pos, f := range ep.Fields {
		pNull := float64(sigmoidf(out.Null[pos]))
		switch f.Kind {
		case "estimate":
			est := decodeEstimateField(out, idxEst, f.Spec, includeQuantiles)
			idxEst++
			answers[f.Name] = est
		case "text_list":
			vals, spans, conf := DecodeTagSpans(out.Tags[idxTags], out.Trim, ep.Text, ep.Offsets)
			idxTags++
			answers[f.Name] = map[string]any{"value": vals, "spans": spans, "confidence": conf}
		case "number_list":
			answers[f.Name] = decodeNumberListField(out, idxNumList, f.Spec)
			idxNumList++
		case "date_list":
			answers[f.Name] = decodeDateListField(out, idxDateList)
			idxDateList++
		default:
			pred := map[string]any{"p_null": pNull}
			var val any
			var conf float64
			switch f.Kind {
			case "text":
				txt, sp, c := DecodeTextSpan(out.Text[idxText], out.Trim, ep.Text, ep.Offsets)
				idxText++
				val, conf = txt, c
				pred["span"] = []int{sp[0], sp[1]}
			case "number":
				var grp *[NumberGroups][GroupClasses]float32
				if len(out.NumberGroups) > idxNum {
					grp = &out.NumberGroups[idxNum]
				}
				dn := DecodeNumber(out.Number[idxNum], f.Spec.AllowedDecimals(), grp)
				idxNum++
				if dn.IsInt {
					val = dn.IntValue
				} else {
					val = dn.Value
				}
				conf = dn.Confidence
				if f.Spec.Type == "duration" {
					u := f.Spec.Unit
					if u == "" {
						u = "seconds"
					}
					pred["unit"] = u
				}
			case "date":
				val, conf = DecodeDate(out.Date[idxDate])
				idxDate++
			case "time":
				val, conf = DecodeTime(out.Time[idxTime])
				idxTime++
			case "datetime":
				d, dc := DecodeDate(out.Date[idxDate])
				t, tc := DecodeTime(out.Time[idxTime])
				idxDate++
				idxTime++
				val, conf = d+"T"+t, dc*tc
			}
			pred["guess"] = val
			pred["confidence"] = conf
			if pNull >= f.Spec.EffectiveNullThreshold() {
				pred["value"] = nil
			} else {
				pred["value"] = val
			}
			answers[f.Name] = pred
		}
	}
	return answers
}

func decodeEstimateField(out *HeadOutput, row int, spec FieldSpec, includeQuantiles bool) map[string]any {
	var step float64
	if spec.Step != nil {
		step = *spec.Step
	}
	est := DecodeEstimate(out.Estimate[row], out.EstimateOffset[row], out.EstimateOverflow[row], *spec.Min, *spec.Max, spec.Scale, step)
	m := map[string]any{
		"value":   est.Value,
		"mean":    est.Mean,
		"median":  est.Median,
		"p10":     est.P10,
		"p90":     est.P90,
		"p_below": est.PBelow,
		"p_above": est.PAbove,
	}
	if includeQuantiles {
		m["quantiles"] = est.Quantiles
	}
	return m
}

func decodeNumberListField(out *HeadOutput, row int, spec FieldSpec) map[string]any {
	ends := out.NumberListEnd[row]
	vals := make([]any, 0)
	confs := make([]float64, 0)
	logProb := 0.0
	for slot, endLogit := range ends {
		pEnd := float64(sigmoidf(endLogit))
		if pEnd >= 0.5 {
			logProb += math.Log(max(pEnd, 1e-12))
			break
		}
		logProb += math.Log(max(1.0-pEnd, 1e-12))
		var grp *[NumberGroups][GroupClasses]float32
		if len(out.NumberListGroups) > row && len(out.NumberListGroups[row]) > slot {
			grp = &out.NumberListGroups[row][slot]
		}
		dn := DecodeNumber(out.NumberList[row][slot], spec.AllowedDecimals(), grp)
		if dn.IsInt {
			vals = append(vals, dn.IntValue)
		} else {
			vals = append(vals, dn.Value)
		}
		confs = append(confs, dn.Confidence)
		logProb += math.Log(max(dn.Confidence, 1e-12))
	}
	return map[string]any{"value": vals, "confidences": confs, "confidence": math.Exp(logProb)}
}

func decodeDateListField(out *HeadOutput, row int) map[string]any {
	ends := out.DateListEnd[row]
	vals := make([]string, 0)
	confs := make([]float64, 0)
	logProb := 0.0
	for slot, endLogit := range ends {
		pEnd := float64(sigmoidf(endLogit))
		if pEnd >= 0.5 {
			logProb += math.Log(max(pEnd, 1e-12))
			break
		}
		logProb += math.Log(max(1.0-pEnd, 1e-12))
		d, c := DecodeDate(out.DateList[row][slot])
		vals = append(vals, d)
		confs = append(confs, c)
		logProb += math.Log(max(c, 1e-12))
	}
	return map[string]any{"value": vals, "confidences": confs, "confidence": math.Exp(logProb)}
}
