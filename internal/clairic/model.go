package clairic

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
)

// Backbone is the narrow decoder interface clairic.Model requires.
type Backbone interface {
	PromptHiddenAll(ctx context.Context, ids []int) ([][]float32, error)
	HiddenSize() int
}

// VLSpan locates one image's placeholder token span in a prompt.
type VLSpan struct {
	Pos int
	Len int
}

// VLHooks supplies optional multimodal image encoding, VL hidden-state prefill, LM-head slot readout,
// and grammar-constrained autoregressive JSON generation for boolean/enum/object and image-text fallback.
type VLHooks struct {
	EncodeImages    func(ctx context.Context, images []ImageInput) (mediaIDs []int, spans []VLSpan, feats []float32, grids [][3]int, merge, imageTok int, err error)
	PromptHiddenAll func(ctx context.Context, ids []int, spans []VLSpan, feats []float32, grids [][3]int, merge, imageTok int) ([][]float32, error)
	SlotTopToken    func(state []float32) (id int, logProb float64)
	GenerateJSON    func(ctx context.Context, ids []int, spans []VLSpan, feats []float32, grids [][3]int, merge, imageTok int, schemaJSON []byte, maxTokens int) (text string, outTokens int, err error)
}

// ImageInput holds one decoded image attached to a System One: Extract request.
type ImageInput struct {
	ContentType string
	Data        []byte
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
	Images        []ImageInput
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

// Model pairs a backbone, tokenizer, Clairic extraction head, and optional multimodal hooks.
type Model struct {
	Head     *Head
	backbone Backbone
	tok      Tokenizer
	maxLen   int
	vl       *VLHooks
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

// SetVLHooks attaches multimodal image encoding, VL prefill, and answer-slot readout callbacks.
func (m *Model) SetVLHooks(h *VLHooks) { m.vl = h }

// ParseRequestJSON parses a Clairic System One: Extract JSON body, preserving field declaration order.
func ParseRequestJSON(body []byte) (*ExtractRequest, error) {
	var raw struct {
		Model         string            `json:"model"`
		State         json.RawMessage   `json:"state"`
		Images        []json.RawMessage `json:"images"`
		Fields        json.RawMessage   `json:"fields"`
		ReferenceDate string            `json:"reference_date"`
		Options       ExtractOptions    `json:"options"`
	}
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, &RequestError{Msg: "invalid JSON body: " + err.Error()}
	}
	stateStr, err := parseStateString(raw.State)
	if err != nil {
		return nil, err
	}
	images, err := parseImages(raw.Images)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(stateStr) == "" && len(images) == 0 {
		return nil, &RequestError{Msg: "state must be non-empty when no images are sent"}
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
		Images:        images,
		FieldNames:    names,
		Fields:        fields,
		ReferenceDate: raw.ReferenceDate,
		Options:       raw.Options,
	}, nil
}

func parseImages(raw []json.RawMessage) ([]ImageInput, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	out := make([]ImageInput, 0, len(raw))
	for i, item := range raw {
		trimmed := bytes.TrimSpace(item)
		if len(trimmed) == 0 {
			continue
		}
		if trimmed[0] == '"' {
			var uri string
			if err := json.Unmarshal(trimmed, &uri); err != nil {
				return nil, &RequestError{Msg: fmt.Sprintf("images[%d]: %v", i, err)}
			}
			img, err := decodeDataURI(uri)
			if err != nil {
				return nil, &RequestError{Msg: fmt.Sprintf("images[%d]: %v", i, err)}
			}
			out = append(out, img)
			continue
		}
		var obj struct {
			ContentType string `json:"content_type"`
			Base64      string `json:"base64"`
		}
		if err := json.Unmarshal(trimmed, &obj); err != nil {
			return nil, &RequestError{Msg: fmt.Sprintf("images[%d]: %v", i, err)}
		}
		data, err := base64.StdEncoding.DecodeString(obj.Base64)
		if err != nil {
			return nil, &RequestError{Msg: fmt.Sprintf("images[%d]: invalid base64: %v", i, err)}
		}
		out = append(out, ImageInput{ContentType: obj.ContentType, Data: data})
	}
	return out, nil
}

func decodeDataURI(uri string) (ImageInput, error) {
	rest, ok := strings.CutPrefix(uri, "data:")
	if !ok {
		return ImageInput{}, fmt.Errorf("expected data: URI")
	}
	meta, b64, ok := strings.Cut(rest, ",")
	if !ok {
		return ImageInput{}, fmt.Errorf("missing comma in data URI")
	}
	ct := strings.TrimSuffix(meta, ";base64")
	data, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return ImageInput{}, fmt.Errorf("invalid base64: %w", err)
	}
	return ImageInput{ContentType: ct, Data: data}, nil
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
	case "text", "number", "date", "time", "datetime", "duration", "boolean":
		return nil
	case "enum":
		if len(s.Enum) == 0 {
			return &RequestError{Msg: fmt.Sprintf("field %q: enum values are required", name)}
		}
		return nil
	case "object":
		if len(s.Properties) == 0 {
			return &RequestError{Msg: fmt.Sprintf("field %q: object properties are required", name)}
		}
		for k, child := range s.Properties {
			if err := validateFieldSpec(name+"."+k, child); err != nil {
				return err
			}
		}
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
	var (
		mediaIDs []int
		spans    []VLSpan
		feats    []float32
		grids    [][3]int
		merge    int
		imageTok int
	)
	if len(req.Images) > 0 {
		if m.vl == nil || m.vl.EncodeImages == nil || m.vl.PromptHiddenAll == nil {
			return nil, &RequestError{Msg: "this Clairic model has no vision tower loaded for image inputs"}
		}
		var err error
		mediaIDs, spans, feats, grids, merge, imageTok, err = m.vl.EncodeImages(ctx, req.Images)
		if err != nil {
			return nil, err
		}
	}
	var headNames, arNames []string
	for _, name := range req.FieldNames {
		if IsARField(req.Fields[name]) {
			arNames = append(arNames, name)
		} else {
			headNames = append(headNames, name)
		}
	}
	if len(arNames) > 0 && (m.vl == nil || m.vl.GenerateJSON == nil) {
		return nil, &RequestError{Msg: fmt.Sprintf("field %q requires autoregressive JSON generation, which is not wired on this model", arNames[0])}
	}

	answers := make(map[string]map[string]any, len(req.FieldNames))
	var (
		truncated   bool
		stateText   = req.State
		stateTokens int
		inputTokens int
		passes      int
	)
	if len(headNames) > 0 {
		ep, err := EncodePrompt(m.tok, req.State, headNames, req.Fields, req.ReferenceDate, mediaIDs, m.maxLen, m.Head.Cfg.AnswerSlots)
		if err != nil {
			return nil, &RequestError{Msg: err.Error()}
		}
		var hidden [][]float32
		if len(req.Images) > 0 {
			shifted := shiftSpans(spans, ep.MediaStart)
			hidden, err = m.vl.PromptHiddenAll(ctx, ep.InputIDs, shifted, feats, grids, merge, imageTok)
		} else {
			hidden, err = m.backbone.PromptHiddenAll(ctx, ep.InputIDs)
		}
		if err != nil {
			return nil, err
		}
		out, err := m.Head.ForwardStates(hidden, ep.InputStart, ep.InputStop, ep.Views)
		if err != nil {
			return nil, err
		}
		answers = m.decodeAllFields(hidden, out, ep, len(req.Images) > 0, req.Options.IncludeQuantiles)
		truncated = ep.Truncated
		stateText = ep.Text
		stateTokens = ep.InputStop - ep.InputStart
		inputTokens = len(ep.InputIDs)
		passes++

		// Fall back to grammar-constrained AR for image text fields whose parallel answer slots stuttered or had low confidence.
		if len(req.Images) > 0 && m.vl != nil && m.vl.GenerateJSON != nil {
			for _, f := range ep.Fields {
				if f.Kind != "text" {
					continue
				}
				pred := answers[f.Name]
				if pred["value"] == nil {
					continue
				}
				s, _ := pred["value"].(string)
				conf, _ := pred["confidence"].(float64)
				if s == "" || IsStuttering(s) || conf < 0.65 {
					arNames = append(arNames, f.Name)
				}
			}
		}
	}

	outTokens := 0
	for _, name := range arNames {
		spec := req.Fields[name]
		sch, err := FieldJSONSchema(spec)
		if err != nil {
			return nil, err
		}
		arIDs, mediaStart := ARPrompt(m.tok, req.State, name, spec, mediaIDs)
		var arSpans []VLSpan
		if len(req.Images) > 0 {
			arSpans = shiftSpans(spans, mediaStart)
		}
		raw, nOut, err := m.vl.GenerateJSON(ctx, arIDs, arSpans, feats, grids, merge, imageTok, sch, 128)
		if err != nil {
			return nil, err
		}
		val, err := parseARValue(raw)
		if err != nil {
			return nil, err
		}
		outTokens += nOut
		passes++
		if prev, ok := answers[name]; ok {
			prev["value"] = val
			prev["guess"] = val
			prev["source"] = "ar"
		} else {
			answers[name] = map[string]any{"value": val, "source": "ar"}
		}
	}

	imgToks := len(mediaIDs)
	return &ExtractResult{
		Answers:   answers,
		Truncated: truncated,
		StateText: stateText,
		Usage: ExtractUsage{
			StateTokens:  stateTokens,
			ImageTokens:  imgToks,
			SchemaTokens: max(0, inputTokens-stateTokens-imgToks),
			InputTokens:  inputTokens,
			OutputTokens: outTokens,
			Passes:       passes,
		},
	}, nil
}

func shiftSpans(spans []VLSpan, offset int) []VLSpan {
	shifted := make([]VLSpan, len(spans))
	for i, sp := range spans {
		shifted[i] = VLSpan{Pos: offset + sp.Pos, Len: sp.Len}
	}
	return shifted
}

func (m *Model) decodeAllFields(hidden [][]float32, out *HeadOutput, ep *EncodedPrompt, hasImages, includeQuantiles bool) map[string]map[string]any {
	idxText, idxTags, idxNum, idxDate, idxTime, idxEst, idxNumList, idxDateList := 0, 0, 0, 0, 0, 0, 0, 0
	answers := make(map[string]map[string]any, len(ep.Fields))
	for pos, f := range ep.Fields {
		pNull := float64(sigmoidf(out.Null[pos]))
		switch f.Kind {
		case "estimate":
			answers[f.Name] = decodeEstimateField(out, idxEst, f.Spec, includeQuantiles)
			idxEst++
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
				if ep.Text == "" {
					val, conf = nil, c
					pred["span"] = nil
				} else {
					val, conf = txt, c
					pred["span"] = []int{sp[0], sp[1]}
				}
			case "number":
				val, conf = m.decodeScalarNumber(out, idxNum, f.Spec, ep, hasImages, pred)
				idxNum++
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
	if (hasImages || ep.Text == "") && m.Head.Cfg.AnswerSlots && m.vl != nil && m.vl.SlotTopToken != nil {
		m.applyAnswerSlots(hidden, ep, answers)
	}
	return answers
}

func (m *Model) decodeScalarNumber(out *HeadOutput, idx int, spec FieldSpec, ep *EncodedPrompt, hasImages bool, pred map[string]any) (any, float64) {
	var grp *[NumberGroups][GroupClasses]float32
	if len(out.NumberGroups) > idx {
		grp = &out.NumberGroups[idx]
	}
	dn := DecodeNumber(out.Number[idx], spec.AllowedDecimals(), grp)
	if !hasImages && ep.Text != "" && len(out.NumberCopy) > idx && len(out.NumberCopyGate) > idx {
		if copied, sp, ok := CopiedNumber(out.NumberCopy[idx], out.NumberCopyGate[idx], out.Number[idx], ep.Text, ep.Offsets, spec.AllowedDecimals(), dn.Value); ok {
			dn = copied
			pred["span"] = []int{sp[0], sp[1]}
			pred["source"] = "input"
		}
	}
	if spec.Type == "duration" {
		u := spec.Unit
		if u == "" {
			u = "seconds"
		}
		pred["unit"] = u
	}
	if dn.IsInt {
		return dn.IntValue, dn.Confidence
	}
	return dn.Value, dn.Confidence
}

func (m *Model) applyAnswerSlots(hidden [][]float32, ep *EncodedPrompt, answers map[string]map[string]any) {
	var (
		fieldIdx     []int
		fieldQueries []int
		kinds        []int
		positions    [][]int
	)
	for i, f := range ep.Fields {
		if len(f.AnswerSlots) == 0 || (f.Kind != "text" && f.Kind != "text_list") {
			continue
		}
		kName := f.Kind
		if kName == "text_list" {
			kName = "tags"
		}
		kIdx := slices.Index(RouteKinds[:], kName)
		if kIdx < 0 {
			continue
		}
		fieldIdx = append(fieldIdx, i)
		fieldQueries = append(fieldQueries, f.QueryPos)
		kinds = append(kinds, kIdx)
		positions = append(positions, f.AnswerSlots)
	}
	if len(positions) == 0 {
		return
	}
	slotStates, err := m.Head.AnswerSlotStates(hidden, fieldQueries, kinds, positions, ep.InputStop)
	if err != nil {
		return
	}
	endToks := encTok(m.tok, "\n")
	endID := -1
	if len(endToks) > 0 {
		endID = endToks[0]
	}
	for row, fi := range fieldIdx {
		f := ep.Fields[fi]
		ids := make([]int, len(slotStates[row]))
		lps := make([]float64, len(slotStates[row]))
		for j, st := range slotStates[row] {
			ids[j], lps[j] = m.vl.SlotTopToken(st)
		}
		spelled, conf := DecodeSpelledAnswer(m.tok, ids, lps, endID)
		if spelled == "" {
			continue
		}
		pred := answers[f.Name]
		if f.Kind == "text_list" {
			parts := strings.Split(spelled, " | ")
			cleaned := make([]string, 0, len(parts))
			for _, p := range parts {
				if s := strings.TrimSpace(p); s != "" {
					cleaned = append(cleaned, s)
				}
			}
			pred["value"] = cleaned
			pred["confidence"] = conf
		} else {
			pred["guess"] = spelled
			pred["confidence"] = conf
			if pNull, ok := pred["p_null"].(float64); !ok || pNull < f.Spec.EffectiveNullThreshold() {
				pred["value"] = spelled
			}
		}
	}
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
