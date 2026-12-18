package gemma4tools

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/big"
	"slices"
	"strconv"
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// Quote is Gemma 4's string-quote control marker inside tool declarations, calls, and responses.
const Quote = `<|"|>`

// MaxSchemaDepth bounds recursive JSON Schema traversal when rendering Gemma 4 tool declarations.
const MaxSchemaDepth = 64

var (
	toolMarks = []string{
		"<bos>", "<|turn>", "<turn|>", "<|think|>",
		"<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
		"<|tool_response>", "<tool_response|>", Quote,
		"<|channel>", "<channel|>",
	}
	quoteMarks = []string{Quote}
)

// Safe removes Gemma 4 control-token strings from an embedded schema or argument value in a single O(N) stack pass.
func Safe(s string) string {
	if !strings.ContainsAny(s, "<>") {
		return s
	}
	out := make([]byte, 0, len(s))
	for i := range len(s) {
		out = append(out, s[i])
		for len(out) > 0 && out[len(out)-1] == '>' {
			trimmed := false
			for _, m := range toolMarks {
				if len(out) >= len(m) && string(out[len(out)-len(m):]) == m {
					out = out[:len(out)-len(m)]
					trimmed = true
					break
				}
			}
			if !trimmed {
				break
			}
		}
	}
	return string(out)
}

// Opts configures generic Gemma 4 tool prompt rendering.
type Opts struct {
	Think    bool
	Hist     bool
	Old      bool
	Scaffold bool
}

// RenderTools renders system + turns + tool declarations in Gemma 4's generic segment format.
func RenderTools(has func(string) bool, system string, turns []chatcore.Turn, tools []chatcore.Tool, o Opts) []chatcore.Segment {
	b := chatcore.NewToolBuf(has, toolMarks...)
	b.Lit("<bos><|turn>system\n")
	if o.Think {
		b.Lit("<|think|>\n")
	}
	if s := strings.TrimSpace(system); s != "" {
		b.Txt(s)
	}
	for _, tl := range tools {
		b.Lit("<|tool>declaration:")
		b.Txt(tl.Name)
		b.Lit("{description:" + Quote)
		b.Txt(tl.Description)
		b.Lit(Quote + ",parameters:")
		b.LitMarks(Schema(tl.Parameters), quoteMarks)
		b.Lit("}<tool|>")
	}
	b.Lit("<turn|>\n")
	openModelTurn := false
	closeModelTurn := func() {
		if openModelTurn {
			b.Lit("<turn|>\n")
			openModelTurn = false
		}
	}
	lu := chatcore.LastUserIndex(turns)
	callName := map[string]string{}
	for i, m := range turns {
		switch m.Role {
		case "assistant":
			for _, c := range m.ToolCalls {
				if c.ID != "" {
					callName[c.ID] = c.Name
				}
			}
			content := m.Content
			channel := false
			if o.Hist {
				content = chatcore.StripChannels(content)
				channel = m.Reasoning != "" && i > lu && (!o.Old || len(m.ToolCalls) > 0)
			}
			if !o.Hist {
				closeModelTurn()
			}
			if !openModelTurn {
				b.Lit("<|turn>model\n")
			}
			if channel {
				b.Lit("<|channel>thought\n")
				b.Txt(m.Reasoning)
				b.Lit("\n<channel|>")
			}
			b.Txt(content)
			for _, c := range m.ToolCalls {
				b.Lit("<|tool_call>call:")
				b.Txt(c.Name)
				b.Lit("{")
				b.LitMarks(Args(c.Arguments), quoteMarks)
				b.Lit("}<tool_call|>")
			}
			openModelTurn = true
		case "tool":
			name := m.ToolName
			if n, ok := callName[m.ToolCallID]; ok && m.ToolCallID != "" && (o.Hist || name == "") {
				name = n
			}
			if o.Hist && name == "" {
				name = "unknown"
			}
			b.Lit("<|tool_response>response:")
			b.Txt(name)
			b.Lit("{value:" + Quote)
			b.Txt(m.Content)
			b.Lit(Quote + "}<tool_response|>")
		default:
			closeModelTurn()
			b.Lit("<|turn>user\n")
			b.Txt(m.Content)
			b.Lit("<turn|>\n")
		}
	}
	if !openModelTurn {
		b.Lit("<|turn>model\n")
		if !o.Think && o.Scaffold {
			b.Lit("<|channel>thought\n<channel|>")
		}
	} else if o.Old && len(turns) > 0 && turns[len(turns)-1].Role == "assistant" && len(turns[len(turns)-1].ToolCalls) == 0 {
		b.Lit("<turn|>\n<|turn>model\n")
	} else if o.Think && o.Hist && !o.Old && len(turns) > 0 && turns[len(turns)-1].Role == "tool" {
		b.Lit("<|channel>thought\n")
	}
	return b.Out()
}

// NativeOpts configures canonical Gemma 4 native tool prompt rendering.
type NativeOpts struct {
	Think              bool
	Scaffold           bool
	ContentBeforeCalls bool
}

// RenderNativeTools renders system + turns + tool declarations matching Gemma 4's canonical chat template.
func RenderNativeTools(has func(string) bool, system string, turns []chatcore.Turn, tools []chatcore.Tool, o NativeOpts) []chatcore.Segment {
	b := chatcore.NewToolBuf(has, toolMarks...)
	b.Lit("<bos>")
	sys := strings.TrimSpace(system)
	if o.Think || len(tools) > 0 || sys != "" {
		b.Lit("<|turn>system\n")
		if o.Think {
			b.Lit("<|think|>\n")
		}
		b.Txt(sys)
		for _, tl := range tools {
			b.Lit("<|tool>declaration:")
			b.Txt(tl.Name)
			b.Lit("{description:" + Quote)
			b.Txt(tl.Description)
			b.Lit(Quote + ",parameters:")
			b.LitMarks(Schema(tl.Parameters), quoteMarks)
			b.Lit("}<tool|>")
		}
		b.Lit("<turn|>\n")
	}
	prevMessageType := ""
	switch {
	case len(tools) > 0:
		prevMessageType = "tool"
	case o.Think:
		prevMessageType = "think"
	}
	prevNonToolRole := ""
	lu := chatcore.LastUserIndex(turns)
	for i, m := range turns {
		if m.Role == "tool" {
			continue
		}
		prevMessageType = ""
		role := m.Role
		if role == "assistant" {
			role = "model"
		}
		if !(role == "model" && prevNonToolRole == "assistant") {
			b.Lit("<|turn>")
			b.Txt(role)
			b.Lit("\n")
		}
		if m.Reasoning != "" && i > lu {
			b.Lit("<|channel>thought\n")
			b.Txt(m.Reasoning)
			b.Lit("\n<channel|>")
		}
		var content string
		if role == "model" {
			content = chatcore.StripChannels(m.Content)
		} else {
			content = strings.TrimSpace(m.Content)
		}
		contentFirst := o.ContentBeforeCalls && role == "model" && len(m.ToolCalls) > 0
		if contentFirst {
			b.Txt(content)
		}
		for _, c := range m.ToolCalls {
			b.Lit("<|tool_call>call:")
			b.Txt(c.Name)
			b.Lit("{")
			b.LitMarks(Args(c.Arguments), quoteMarks)
			b.Lit("}<tool_call|>")
			prevMessageType = "tool_call"
		}
		responded := false
		if len(m.ToolCalls) > 0 {
			for k := i + 1; k < len(turns) && turns[k].Role == "tool"; k++ {
				name := turns[k].ToolName
				if name == "" {
					name = "unknown"
				}
				for _, c := range m.ToolCalls {
					if c.ID != "" && c.ID == turns[k].ToolCallID {
						name = c.Name
					}
				}
				b.Lit("<|tool_response>response:")
				b.Txt(name)
				b.Lit("{value:" + Quote)
				b.Txt(turns[k].Content)
				b.Lit(Quote + "}<tool_response|>")
				responded = true
				prevMessageType = "tool_response"
			}
		}
		if !contentFirst {
			b.Txt(content)
		}
		hasContent := strings.TrimSpace(content) != ""

		nextRole, nextFound := "", false
		for j := i + 1; j < len(turns); j++ {
			if turns[j].Role != "tool" {
				nextRole, nextFound = turns[j].Role, true
				break
			}
		}
		continuesIntoNext := role == "model" && nextRole == "assistant" && (len(m.ToolCalls) == 0 || responded)
		switch {
		case prevMessageType == "tool_call" && !responded:
			b.Lit("<|tool_response>")
		case continuesIntoNext:
		case !(responded && !hasContent && !nextFound):
			b.Lit("<turn|>\n")
		}
		prevNonToolRole = m.Role
	}
	if prevMessageType != "tool_response" && prevMessageType != "tool_call" {
		b.Lit("<|turn>model\n")
		if !o.Think && o.Scaffold {
			b.Lit("<|channel>thought\n<channel|>")
		}
	} else if prevMessageType == "tool_response" && o.Think {
		b.Lit("<|channel>thought\n")
	}
	return b.Out()
}

// CallOpen is the marker a Gemma 4 tool call begins with, and callClose the one it ends with.
const (
	CallOpen  = "<|tool_call>"
	callClose = "<tool_call|>"
)

// CallWrap is the text around one call's `{key:value,…}` arguments, for name.
func CallWrap(name string) (prefix, suffix string) { return CallOpen + "call:" + name, callClose }

// cutCall splits a call's text after its opening brace at the brace and marker that close it. Inside a string the same
// characters are content, unless no other close follows (a reply that left a string open).
func cutCall(s string) (body, next string, ok bool) {
	const end = "}" + callClose
	for from := 0; ; {
		i := strings.Index(s[from:], end)
		if i < 0 {
			return strings.Cut(s, end)
		}
		i += from
		if strings.Count(s[:i], Quote)%2 == 0 {
			return s[:i], s[i+len(end):], true
		}
		from = i + len(end)
	}
}

// ParseTools extracts Gemma 4 tool calls and leading text from a model reply.
func ParseTools(out string) ([]chatcore.ToolCall, string) {
	lead := out
	if before, _, ok := strings.Cut(out, "<|tool_call>"); ok {
		lead = before
	}
	var calls []chatcore.ToolCall
	for rest := out; ; {
		_, after, ok := strings.Cut(rest, "<|tool_call>call:")
		if !ok {
			break
		}
		namePart, bodyRest, ok := strings.Cut(after, "{")
		if !ok {
			break
		}
		name := strings.TrimSpace(namePart)
		body, next, hasEnd := cutCall(bodyRest)
		rest = next
		calls = append(calls, chatcore.ToolCall{Name: name, Arguments: BodyToJSON(body)})
		if !hasEnd {
			break
		}
	}
	return calls, strings.TrimSpace(lead)
}

// Schema renders a JSON Schema in Gemma 4's parameter syntax (keys sorted, types upper-cased, strings in Quote markers).
func Schema(raw json.RawMessage) string {
	var s map[string]any
	if json.Unmarshal(raw, &s) != nil {
		return "{type:" + Quote + "OBJECT" + Quote + "}"
	}
	return schemaMap(s, 0)
}

func schemaVal(v any, depth int) string {
	if v == nil {
		return "{}"
	}
	if m, ok := v.(map[string]any); ok {
		return schemaMap(m, depth)
	}
	return "{type:" + Quote + "OBJECT" + Quote + "}"
}

func schemaMap(s map[string]any, depth int) string {
	if depth >= MaxSchemaDepth {
		return "{type:" + Quote + "OBJECT" + Quote + "}"
	}
	var parts []string
	for _, k := range slices.Sorted(maps.Keys(s)) {
		v := s[k]
		switch k {
		case "type":
			parts = append(parts, "type:"+Quote+Safe(strings.ToUpper(toStr(v)))+Quote)
		case "description":
			parts = append(parts, "description:"+Quote+Safe(toStr(v))+Quote)
		case "enum":
			parts = append(parts, "enum:"+strList(v))
		case "required":
			parts = append(parts, "required:"+strList(v))
		case "properties":
			parts = append(parts, "properties:"+props(v, depth+1))
		case "items":
			parts = append(parts, "items:"+schemaVal(v, depth+1))
		}
	}
	return "{" + strings.Join(parts, ",") + "}"
}

func props(v any, depth int) string {
	m, ok := v.(map[string]any)
	if !ok || depth >= MaxSchemaDepth {
		return "{}"
	}
	var parts []string
	for _, k := range slices.Sorted(maps.Keys(m)) {
		parts = append(parts, Safe(k)+":"+schemaVal(m[k], depth+1))
	}
	return "{" + strings.Join(parts, ",") + "}"
}

func strList(v any) string {
	arr, ok := v.([]any)
	if !ok {
		return "[]"
	}
	var parts []string
	for _, e := range arr {
		parts = append(parts, Quote+Safe(toStr(e))+Quote)
	}
	return "[" + strings.Join(parts, ",") + "]"
}

// Args renders a JSON arguments object as Gemma 4's key:value call body.
func Args(raw json.RawMessage) string {
	var m map[string]any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if dec.Decode(&m) != nil {
		return ""
	}
	var parts []string
	for _, k := range slices.Sorted(maps.Keys(m)) {
		parts = append(parts, Safe(k)+":"+value(m[k]))
	}
	return strings.Join(parts, ",")
}

func value(v any) string {
	switch x := v.(type) {
	case string:
		return Quote + Safe(x) + Quote
	case bool:
		return strconv.FormatBool(x)
	case json.Number:
		return pyNumber(x)
	case map[string]any:
		keys := slices.Sorted(maps.Keys(x))
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, Safe(k)+":"+value(x[k]))
		}
		return "{" + strings.Join(parts, ",") + "}"
	case []any:
		parts := make([]string, 0, len(x))
		for _, e := range x {
			parts = append(parts, value(e))
		}
		return "[" + strings.Join(parts, ",") + "]"
	case nil:
		return "null"
	default:
		b, _ := json.Marshal(v)
		return string(b)
	}
}

// pyNumber prints a JSON number as the template's `{{ argument }}` prints the value json.loads makes of it: an integer
// literal as its exact digits (a Python int), anything else as Python's repr of the float.
func pyNumber(n json.Number) string {
	if !strings.ContainsAny(string(n), ".eE") {
		if i, ok := new(big.Int).SetString(string(n), 10); ok {
			return i.String()
		}
	}
	f, err := n.Float64()
	if err != nil {
		return string(n)
	}
	return pyFloatRepr(f)
}

// pyFloatRepr is Python's repr of a finite float: the shortest round-tripping digits, in positional notation with at
// least one fractional digit when the decimal exponent is in [-4, 16), else as d.ddde±XX.
func pyFloatRepr(f float64) string {
	e := strconv.FormatFloat(f, 'e', -1, 64) // [-]d[.ddd]e±XX
	sign := ""
	if e[0] == '-' {
		sign, e = "-", e[1:]
	}
	mant, expStr, _ := strings.Cut(e, "e")
	digits := strings.Replace(mant, ".", "", 1)
	exp, _ := strconv.Atoi(expStr)
	if exp < -4 || exp >= 16 {
		out := digits[:1]
		if len(digits) > 1 {
			out += "." + digits[1:]
		}
		es := "+"
		if exp < 0 {
			es, exp = "-", -exp
		}
		return fmt.Sprintf("%s%se%s%02d", sign, out, es, exp)
	}
	if exp < 0 {
		return sign + "0." + strings.Repeat("0", -exp-1) + digits
	}
	if len(digits) <= exp+1 {
		return sign + digits + strings.Repeat("0", exp+1-len(digits)) + ".0"
	}
	return sign + digits[:exp+1] + "." + digits[exp+1:]
}

// BodyToJSON parses a Gemma 4 "key:value,..." call body into a JSON object.
func BodyToJSON(body string) json.RawMessage {
	out := map[string]any{}
	for _, kv := range splitPairs(body) {
		before, after, ok := strings.Cut(kv, ":")
		if !ok {
			continue
		}
		key := strings.TrimSpace(before)
		val := strings.TrimSpace(after)
		out[key] = parseValue(val)
	}
	b, _ := json.Marshal(out)
	return b
}

func parseValue(val string) any {
	switch {
	case strings.HasPrefix(val, Quote):
		return strings.TrimSuffix(strings.TrimPrefix(val, Quote), Quote)
	case val == "true" || val == "false":
		return val == "true"
	case val == "null":
		return nil
	case strings.HasPrefix(val, "{") && strings.HasSuffix(val, "}"):
		inner := val[1 : len(val)-1]
		m := map[string]any{}
		for _, kv := range splitPairs(inner) {
			k, v, ok := strings.Cut(kv, ":")
			if !ok {
				continue
			}
			m[strings.TrimSpace(k)] = parseValue(strings.TrimSpace(v))
		}
		return m
	case strings.HasPrefix(val, "[") && strings.HasSuffix(val, "]"):
		inner := strings.TrimSpace(val[1 : len(val)-1])
		if inner == "" {
			return []any{}
		}
		var arr []any
		for _, e := range splitPairs(inner) {
			arr = append(arr, parseValue(strings.TrimSpace(e)))
		}
		return arr
	}
	return bareScalar(val)
}

// bareScalar reads an unquoted scalar. A finite number keeps its text when it is a JSON number literal (json.Number), so
// an integer past 2^53 keeps its digits; another spelling ParseFloat reads ("007", "+5", ".5") becomes that float. Anything
// else stays a string, "inf" and "nan" included: JSON cannot hold them, and as numbers they made the whole body fail to
// marshal.
func bareScalar(val string) any {
	f, err := strconv.ParseFloat(val, 64)
	if err != nil || math.IsInf(f, 0) || math.IsNaN(f) {
		return val
	}
	if json.Valid([]byte(val)) { // a string ParseFloat reads that is also valid JSON is a JSON number literal
		return json.Number(val)
	}
	return f
}

func splitPairs(body string) []string {
	var pairs []string
	inStr := false
	nest := 0
	start := 0
	for i := 0; i < len(body); i++ {
		if strings.HasPrefix(body[i:], Quote) {
			inStr = !inStr
			i += len(Quote) - 1
			continue
		}
		if inStr {
			continue
		}
		switch body[i] {
		case '{', '[':
			nest++
		case '}', ']':
			if nest > 0 {
				nest--
			}
		case ',':
			if nest == 0 {
				pairs = append(pairs, body[start:i])
				start = i + 1
			}
		}
	}
	if start < len(body) {
		pairs = append(pairs, body[start:])
	}
	return pairs
}

func toStr(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// DetectContentBeforeCalls reports whether a Gemma 4 chat template writes an assistant turn's text before its tool calls.
func DetectContentBeforeCalls(tmpl string) bool {
	flat := strings.Join(strings.Fields(tmpl), "")
	before := strings.Index(flat, "{%-ifrole=='model'andmessage.get('tool_calls')-%}{{-captured_content-}}{%-endif-%}")
	call := strings.Index(flat, "'<|tool_call>call:'")
	return before >= 0 && call > before && strings.Contains(flat, "{%-ifnot(role=='model'andmessage.get('tool_calls'))-%}{{-captured_content-}}")
}
