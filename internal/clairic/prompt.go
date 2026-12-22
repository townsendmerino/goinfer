package clairic

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

const (
	systemPreamble         = "Fill each field from the input with a value of its type. Text copies a span of the input. Numbers, dates, times, datetimes, and durations are read from the input or worked out from it. A list holds every matching value in input order. A field is not stated when the input does not determine it. Estimates predict a value inside the declared range."
	evidenceSystemPreamble = "Fill each field with a value of its type, following its instructions and the question's scope. For document-specific extraction, use the supplied input and return not stated when the requested information is missing. Preserve exact text, names and numbers unless normalization or a derived answer is requested. General factual questions may use reliable prior knowledge unless the instructions restrict answers to the supplied evidence; return not stated when the answer cannot be determined reliably. A list holds every matching item in the requested order, including repeated items. Estimates and forecasts predict distributions over the declared range and supported below-range or above-range outcomes. Follow the requested units, time intervals and horizons."
	systemPrefix           = "<|im_start|>system\n" + systemPreamble + "\nFields:\n"
	evidenceSystemPrefix   = "<|im_start|>system\n" + evidenceSystemPreamble + "\nFields:\n"
	userPrefix             = "<|im_end|>\n<|im_start|>user\n"
	assistSuffix           = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
	answerCue              = "\nAnswer:"
	slotText               = "_"
	queryTokensCap         = 256
	slotCueCap             = 32
	minInputTokens         = 16
)

var slotCounts = map[string]int{
	"text":      80,
	"text_list": 64,
	"number":    32,
}

// FieldSpec describes one typed field requested in a System One: Extract call.
type FieldSpec struct {
	Type          string               `json:"type"`
	Items         string               `json:"items,omitempty"`
	Instructions  string               `json:"instructions,omitempty"`
	Unit          string               `json:"unit,omitempty"`
	Integer       bool                 `json:"integer,omitempty"`
	Decimals      *int                 `json:"decimals,omitempty"`
	Nullable      *bool                `json:"nullable,omitempty"`
	NullThreshold *float64             `json:"null_threshold,omitempty"`
	Min           *float64             `json:"min,omitempty"`
	Max           *float64             `json:"max,omitempty"`
	Scale         string               `json:"scale,omitempty"`
	Step          *float64             `json:"step,omitempty"`
	Enum          []any                `json:"enum,omitempty"`
	Properties    map[string]FieldSpec `json:"properties,omitempty"`
}

// HeadKind returns the internal Clairic head kind for this field spec.
func (s FieldSpec) HeadKind() string {
	switch s.Type {
	case "duration":
		return "number"
	case "list":
		return s.Items + "_list"
	default:
		return s.Type
	}
}

// AllowedDecimals returns the decimal precision constraint for a numeric field, or nil if unconstrained.
func (s FieldSpec) AllowedDecimals() *int {
	if s.Integer {
		z := 0
		return &z
	}
	return s.Decimals
}

// EffectiveNullThreshold returns the configured null threshold, defaulting to 0.5.
func (s FieldSpec) EffectiveNullThreshold() float64 {
	if s.NullThreshold != nil {
		return *s.NullThreshold
	}
	return 0.5
}

// FormatFieldLine formats the schema/query description line matching clairic_runtime/schema.py:field_line.
func FormatFieldLine(name string, s FieldSpec) string {
	return formatFieldLine(name, s, false)
}

func formatFieldLine(name string, s FieldSpec, preserveInstructions bool) string {
	unit := strings.TrimSpace(s.Unit)
	var head string
	switch s.Type {
	case "estimate":
		scale := s.Scale
		if scale == "" {
			scale = "linear"
		}
		var lo, hi float64
		if s.Min != nil {
			lo = *s.Min
		}
		if s.Max != nil {
			hi = *s.Max
		}
		unitPart := ""
		if unit != "" {
			unitPart = " " + unit
		}
		head = fmt.Sprintf("estimate%s, %s to %s, %s scale", unitPart, formatBound(lo), formatBound(hi), scale)
		if s.Step != nil && *s.Step != 0 {
			head += ", step " + formatBound(*s.Step)
		}
	case "list":
		head = "list of " + s.Items + numberOpts(s) + unitParen(unit)
	case "duration":
		u := unit
		if u == "" {
			u = "seconds"
		}
		head = "duration in " + u + numberOpts(s)
	default:
		opts := ""
		if s.Type == "number" {
			opts = numberOpts(s)
		}
		head = s.Type + opts + unitParen(unit)
	}
	instr := s.Instructions
	if !preserveInstructions {
		instr = strings.Join(strings.Fields(instr), " ")
	}
	if instr != "" {
		return fmt.Sprintf("%s: %s. %s", name, head, instr)
	}
	return fmt.Sprintf("%s: %s.", name, head)
}

func formatBound(v float64) string {
	if math.Trunc(v) == v && math.Abs(v) < 1e15 {
		return strconv.FormatInt(int64(v), 10)
	}
	return strconv.FormatFloat(v, 'g', 6, 64)
}

func numberOpts(s FieldSpec) string {
	if s.Integer {
		return ", integer"
	}
	if s.Decimals != nil {
		return fmt.Sprintf(", %d decimals", *s.Decimals)
	}
	return ""
}

func unitParen(unit string) string {
	if unit == "" {
		return ""
	}
	return " (" + unit + ")"
}

// Tokenizer is the narrow interface EncodePrompt needs from a tokenizer.
type Tokenizer interface {
	Encode(text string, addSpecial bool) ([]int, error)
	Decode(ids []int) (string, error)
}

func encTok(tok Tokenizer, text string) []int {
	ids, _ := tok.Encode(text, false)
	return ids
}

// EncodedField records the prompt position metadata for one field.
type EncodedField struct {
	Name        string
	Spec        FieldSpec
	Kind        string
	QueryPos    int
	ItemPos     []int
	AnswerSlots []int
}

// EncodedPrompt holds the full token sequence, evidence bounds, offsets, and head Views.
type EncodedPrompt struct {
	InputIDs   []int
	InputStart int
	InputStop  int
	MediaStart int
	Text       string
	Offsets    [][2]int
	Fields     []EncodedField
	Views      Views
	Truncated  bool
}

// EncodePrompt encodes a Clairic extraction prompt and builds Views for Head.ForwardStates.
// When answerSlots is true, uses evidence-v1 construction (EVIDENCE_SYSTEM_PREAMBLE + text_answer_slots).
// mediaIDs may be nil for text-only requests; when non-empty, mediaIDs are inserted before the input text.
func EncodePrompt(tok Tokenizer, state string, fieldNames []string, fields map[string]FieldSpec, refDate string, mediaIDs []int, maxLength int, answerSlots bool) (*EncodedPrompt, error) {
	if len(fieldNames) == 0 {
		return nil, fmt.Errorf("clairic: at least one field is required")
	}
	if maxLength <= 0 {
		maxLength = 8192
	}
	completeField := answerSlots
	prefix := systemPrefix
	if completeField {
		prefix = evidenceSystemPrefix
	}
	ids := append([]int(nil), encTok(tok, prefix)...)
	for _, name := range fieldNames {
		spec := fields[name]
		ids = append(ids, encTok(tok, "- "+formatFieldLine(name, spec, completeField)+"\n")...)
	}
	if refDate != "" {
		ids = append(ids, encTok(tok, "Reference date: "+refDate+"\n")...)
	}
	ids = append(ids, encTok(tok, userPrefix)...)
	mediaStart := len(ids)
	ids = append(ids, mediaIDs...)
	inputStart := len(ids)

	suffix := encTok(tok, assistSuffix)

	type qBlock struct {
		ids   []int
		query int
		items []int
	}
	blocks := make([]qBlock, len(fieldNames))
	qTotal := 0
	for i, name := range fieldNames {
		spec := fields[name]
		line := encTok(tok, "\n"+formatFieldLine(name, spec, completeField))
		if !completeField && len(line) > queryTokensCap {
			line = line[:queryTokensCap]
		}
		b := append([]int(nil), line...)
		b = append(b, encTok(tok, answerCue)...)
		qPos := len(b) - 1
		var items []int
		hk := spec.HeadKind()
		if hk == "number_list" || hk == "date_list" {
			items = make([]int, ListSlots)
			for idx := range ListSlots {
				b = append(b, encTok(tok, fmt.Sprintf("\n%d.", idx+1))...)
				items[idx] = len(b) - 1
			}
		}
		blocks[i] = qBlock{ids: b, query: qPos, items: items}
		qTotal += len(b)
	}

	var slotBlocks [][]int
	slotTotal := 0
	if answerSlots {
		slotID := encTok(tok, slotText)
		if len(slotID) != 1 {
			return nil, fmt.Errorf("clairic: answer slot token %q encoded to %d ids, want 1", slotText, len(slotID))
		}
		slotBlocks = make([][]int, len(fieldNames))
		for i, name := range fieldNames {
			hk := fields[name].HeadKind()
			cnt, ok := slotCounts[hk]
			if !ok {
				continue
			}
			cue := encTok(tok, "\n"+name+":")
			if !completeField && len(cue) > slotCueCap {
				cue = cue[:slotCueCap]
			}
			sb := make([]int, 0, len(cue)+cnt)
			sb = append(sb, cue...)
			for range cnt {
				sb = append(sb, slotID[0])
			}
			slotBlocks[i] = sb
			slotTotal += len(sb)
		}
	}

	budget := maxLength - len(ids) - len(suffix) - qTotal - slotTotal
	if budget < minInputTokens {
		return nil, fmt.Errorf("clairic: prompt exceeds max_length %d (remaining input budget %d)", maxLength, budget)
	}

	var inputIDs []int
	var offsets [][2]int
	text := state
	truncated := false
	if len(mediaIDs) > 0 && strings.TrimSpace(text) == "" {
		text = ""
		inputIDs = encTok(tok, "\n")
		offsets = [][2]int{{0, 0}}
	} else {
		inputIDs, offsets = encodeWithOffsets(tok, text)
		if len(inputIDs) > budget {
			truncated = true
			inputIDs = inputIDs[:budget]
			offsets = offsets[:budget]
			text = runeSlice(text, 0, offsets[len(offsets)-1][1])
		}
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("clairic: empty input tokens")
	}

	ids = append(ids, inputIDs...)
	inputStop := len(ids)
	ids = append(ids, suffix...)

	encFields := make([]EncodedField, len(fieldNames))
	for i, name := range fieldNames {
		base := len(ids)
		ids = append(ids, blocks[i].ids...)
		itemPos := slices.Clone(blocks[i].items)
		for j := range itemPos {
			itemPos[j] += base
		}
		encFields[i] = EncodedField{
			Name:     name,
			Spec:     fields[name],
			Kind:     fields[name].HeadKind(),
			QueryPos: base + blocks[i].query,
			ItemPos:  itemPos,
		}
	}
	for i, sb := range slotBlocks {
		if len(sb) == 0 {
			continue
		}
		ids = append(ids, sb...)
		cnt := slotCounts[encFields[i].Kind]
		pos := make([]int, cnt)
		startPos := len(ids) - cnt
		for j := range cnt {
			pos[j] = startPos + j
		}
		encFields[i].AnswerSlots = pos
	}

	views := buildViews(encFields)
	return &EncodedPrompt{
		InputIDs:   ids,
		InputStart: inputStart,
		InputStop:  inputStop,
		MediaStart: mediaStart,
		Text:       text,
		Offsets:    offsets,
		Fields:     encFields,
		Views:      views,
		Truncated:  truncated,
	}, nil
}

func encodeWithOffsets(tok Tokenizer, text string) ([]int, [][2]int) {
	ids := encTok(tok, text)
	offsets := make([][2]int, len(ids))
	cursor := 0
	totalRunes := len([]rune(text))
	for i, id := range ids {
		piece, _ := tok.Decode([]int{id})
		n := len([]rune(piece))
		end := min(cursor+n, totalRunes)
		offsets[i] = [2]int{cursor, end}
		cursor = end
	}
	return ids, offsets
}

func buildViews(fields []EncodedField) Views {
	v := Views{QueryPositions: make([]int, len(fields))}
	for i, f := range fields {
		v.QueryPositions[i] = f.QueryPos
		switch f.Kind {
		case "text":
			v.TextRows = append(v.TextRows, i)
		case "text_list":
			v.TagsRows = append(v.TagsRows, i)
		case "number":
			v.NumberRows = append(v.NumberRows, i)
		case "date":
			v.DateRows = append(v.DateRows, i)
		case "time":
			v.TimeRows = append(v.TimeRows, i)
		case "datetime":
			v.DateRows = append(v.DateRows, i)
			v.TimeRows = append(v.TimeRows, i)
		case "estimate":
			v.EstimateRows = append(v.EstimateRows, i)
		case "number_list":
			v.NumberListRows = append(v.NumberListRows, i)
			v.NumberListItems = append(v.NumberListItems, f.ItemPos)
		case "date_list":
			v.DateListRows = append(v.DateListRows, i)
			v.DateListItems = append(v.DateListItems, f.ItemPos)
		}
	}
	return v
}
