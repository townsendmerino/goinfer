package anthropicapi

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode/utf16"
	"unicode/utf8"

	"github.com/townsendmerino/goinfer/chat"
)

// InterpReq configures opt-in interpretability readouts and deterministic call exclusions
// on an Anthropic /v1/messages request ("goinfer_interp").
type InterpReq struct {
	ToolVote         bool             `json:"tool_vote,omitempty"`
	BlockSalience    bool             `json:"block_salience,omitempty"`
	TopSpans         int              `json:"top_spans,omitempty"`
	MaxAttnLayers    int              `json:"max_attn_layers,omitempty"`
	ExcludeToolCalls []ExcludedCallIn `json:"exclude_tool_calls,omitempty"`
	ExcludeTools     []string         `json:"exclude_tools,omitempty"`
}

// Validate checks bounds and JSON structure on an incoming "goinfer_interp" block.
func (ir *InterpReq) Validate() *APIErr {
	if ir == nil {
		return nil
	}
	if ir.TopSpans < 0 || ir.TopSpans > 64 {
		return BadReq("goinfer_interp.top_spans must be between 0 and 64")
	}
	if ir.MaxAttnLayers < 0 || ir.MaxAttnLayers > 128 {
		return BadReq("goinfer_interp.max_attn_layers must be between 0 and 128")
	}
	for i, c := range ir.ExcludeToolCalls {
		if strings.TrimSpace(c.Name) == "" {
			return BadReq("goinfer_interp.exclude_tool_calls[%d].name must not be empty", i)
		}
		if trimmed := bytes.TrimSpace(c.Input); len(trimmed) > 0 {
			var obj map[string]any
			if json.Unmarshal(trimmed, &obj) != nil {
				return BadReq("goinfer_interp.exclude_tool_calls[%d].input must be a JSON object", i)
			}
		}
	}
	for i, name := range ir.ExcludeTools {
		if strings.TrimSpace(name) == "" {
			return BadReq("goinfer_interp.exclude_tools[%d] must not be empty", i)
		}
	}
	return nil
}

// ToolVoteOut reports the normalized probability distribution across legal tool names
// at one constrained tool-call decision boundary.
type ToolVoteOut struct {
	Tool         string             `json:"tool"`
	Confidence   float64            `json:"confidence"`
	Distribution map[string]float64 `json:"distribution"`
	Undecided    float64            `json:"undecided,omitempty"`
	Positions    []int              `json:"positions,omitempty"`
}

// InterpOut is the "interp" payload emitted on /v1/messages when "goinfer_interp" is sent.
type InterpOut struct {
	ToolVote          []ToolVoteOut      `json:"tool_vote,omitempty"`
	AttnLayersCovered int                `json:"attn_layers_covered"`
	TotalLayers       int                `json:"total_layers"`
	BlockSalience     []BlockSalienceOut `json:"block_salience,omitempty"`
	TopSpans          []SpanSalienceOut  `json:"top_spans,omitempty"`
}

// ExcludedCallIn names one tool invocation to forbid in constrained decoding on this turn.
type ExcludedCallIn struct {
	Name  string          `json:"name"`
	Input json.RawMessage `json:"input,omitempty"`
}

// BlockOrigin identifies one content block of an Anthropic /v1/messages request
// (MsgIndex == -1 for system blocks; 0..len(Messages)-1 for message blocks) and its
// full UTF-16 code-unit length, together with its exact byte range inside the rendered prompt.
type BlockOrigin struct {
	MsgIndex     int    `json:"msg_idx"`
	BlockIndex   int    `json:"block_idx"`
	Type         string `json:"type"`
	ToolName     string `json:"tool_name,omitempty"`
	ToolUseID    string `json:"tool_use_id,omitempty"`
	Text         string `json:"-"`
	Verbatim     bool   `json:"-"`
	UTF16Len     int    `json:"utf16_hi"`
	PromptByteLo int    `json:"-"`
	PromptByteHi int    `json:"-"`
}

// BlockSalienceOut reports causal full-attention salience aggregated over one Anthropic
// request block, with exact (msg_idx, block_idx, utf16_lo, utf16_hi) coordinates.
type BlockSalienceOut struct {
	MsgIndex   int     `json:"msg_idx"`
	BlockIndex int     `json:"block_idx"`
	Type       string  `json:"type"`
	ToolName   string  `json:"tool_name,omitempty"`
	ToolUseID  string  `json:"tool_use_id,omitempty"`
	UTF16Lo    int     `json:"utf16_lo"`
	UTF16Hi    int     `json:"utf16_hi"`
	TokenLo    int     `json:"token_lo"`
	TokenHi    int     `json:"token_hi"`
	TokenCount int     `json:"tokens"`
	Salience   float64 `json:"salience"`
}

// SpanSalienceOut reports a sub-block or token-run salience peak mapped back to exact
// UTF-16 code-unit offsets [utf16_lo, utf16_hi) inside (msg_idx, block_idx).
type SpanSalienceOut struct {
	MsgIndex   int     `json:"msg_idx"`
	BlockIndex int     `json:"block_idx"`
	Type       string  `json:"type"`
	UTF16Lo    int     `json:"utf16_lo"`
	UTF16Hi    int     `json:"utf16_hi"`
	TokenLo    int     `json:"token_lo"`
	TokenHi    int     `json:"token_hi"`
	Salience   float64 `json:"salience"`
}

type rawFieldSlice struct {
	msgIdx    int
	blockIdx  int
	blockType string
	toolName  string
	toolUseID string
	text      string
	lo, hi    int // byte range within the turn's Content or Reasoning
	callIdx   int // >= 0 for ToolCalls[callIdx]
}

type rawTurnMeta struct {
	turn          chat.Turn
	contentSlices []rawFieldSlice
	reasonSlices  []rawFieldSlice
	callSlices    []rawFieldSlice
}

// LocateRequestBlocks maps every content block in req.System and req.Messages onto its
// exact byte interval [PromptByteLo, PromptByteHi) in the prompt rendered by tm for
// (system, mergedTurns, tools). Blocks dropped by the template (such as pre-last-user
// thinking blocks under Mellum's history rule) are omitted.
func LocateRequestBlocks(req *Req, tm *chat.Template, system string, mergedTurns []chat.Turn, tools []chat.Tool) []BlockOrigin {
	if req == nil || tm == nil {
		return nil
	}
	_, sysSpan, sysOK, sysVerb, turnSpans := tm.LocateTurnSpans(system, mergedTurns, tools)
	out := locateSystemBlocks(req.System, system, sysSpan, sysOK, sysVerb)
	raw := collectRawTurnMeta(req)
	return append(out, mergeTurnBlockOrigins(raw, turnSpans)...)
}

func locateSystemBlocks(rawSys json.RawMessage, system string, sysSpan [2]int, sysOK, sysVerb bool) []BlockOrigin {
	if !sysOK {
		return nil
	}
	sysBlocks := parseSystemBlocks(rawSys)
	var out []BlockOrigin
	if sysVerb {
		off := 0
		for _, sb := range sysBlocks {
			if sb.text == "" {
				continue
			}
			out = append(out, BlockOrigin{
				MsgIndex:     -1,
				BlockIndex:   sb.blockIdx,
				Type:         "system",
				Text:         sb.text,
				Verbatim:     true,
				UTF16Len:     UTF16Len(sb.text),
				PromptByteLo: sysSpan[0] + off,
				PromptByteHi: sysSpan[0] + off + len(sb.text),
			})
			off += len(sb.text)
		}
		return out
	}
	if len(sysBlocks) > 0 {
		out = append(out, BlockOrigin{
			MsgIndex:     -1,
			BlockIndex:   0,
			Type:         "system",
			Text:         system,
			Verbatim:     false,
			UTF16Len:     UTF16Len(system),
			PromptByteLo: sysSpan[0],
			PromptByteHi: sysSpan[1],
		})
	}
	return out
}

func collectRawTurnMeta(req *Req) []rawTurnMeta {
	var raw []rawTurnMeta
	toolNames := map[string]string{}

	for mi, m := range req.Messages {
		if m.Role == "system" && mi > 0 {
			if s := Text(m.Content); s != "" {
				raw = append(raw, rawTurnMeta{
					turn: chat.Turn{Role: "user", Content: s, ToolLoop: true},
					contentSlices: []rawFieldSlice{{
						msgIdx: mi, blockIdx: 0, blockType: "text", text: s, lo: 0, hi: len(s), callIdx: -1,
					}},
				})
			}
			continue
		}
		if m.Role != "user" && m.Role != "assistant" {
			continue
		}
		var s string
		if json.Unmarshal(m.Content, &s) == nil {
			raw = append(raw, rawTurnMeta{
				turn: chat.Turn{Role: wireRole(m.Role), Content: s},
				contentSlices: []rawFieldSlice{{
					msgIdx: mi, blockIdx: 0, blockType: "text", text: s, lo: 0, hi: len(s), callIdx: -1,
				}},
			})
			continue
		}
		var blocks []Block
		if json.Unmarshal(m.Content, &blocks) != nil {
			continue
		}
		var (
			text, reasoning strings.Builder
			calls           []chat.ToolCall
			cSlices         []rawFieldSlice
			rSlices         []rawFieldSlice
			callSlices      []rawFieldSlice
			sawToolResult   bool
			sawImage        bool
		)
		for bi, bl := range blocks {
			switch bl.Type {
			case "text":
				lo := text.Len()
				text.WriteString(bl.Text)
				cSlices = append(cSlices, rawFieldSlice{
					msgIdx: mi, blockIdx: bi, blockType: "text", text: bl.Text, lo: lo, hi: text.Len(), callIdx: -1,
				})
			case "thinking", "redacted_thinking":
				enc := bl.Signature
				if bl.Type == "redacted_thinking" {
					enc = bl.Data
				}
				t, _ := Carrier(enc, bl.Thinking)
				lo := reasoning.Len()
				reasoning.WriteString(t)
				rSlices = append(rSlices, rawFieldSlice{
					msgIdx: mi, blockIdx: bi, blockType: bl.Type, text: t, lo: lo, hi: reasoning.Len(), callIdx: -1,
				})
			case "tool_use":
				args := defaultObj(bl.Input)
				ci := len(calls)
				calls = append(calls, chat.ToolCall{ID: bl.ID, Name: bl.Name, Arguments: args})
				if bl.ID != "" {
					toolNames[bl.ID] = bl.Name
				}
				callSlices = append(callSlices, rawFieldSlice{
					msgIdx: mi, blockIdx: bi, blockType: "tool_use", toolName: bl.Name, toolUseID: bl.ID,
					text: string(args), callIdx: ci,
				})
			case "tool_result":
				sawToolResult = true
				resText := Text(bl.Content)
				tname := toolNames[bl.ToolUseID]
				raw = append(raw, rawTurnMeta{
					turn: chat.Turn{Role: "tool", Content: resText, ToolName: tname, ToolCallID: bl.ToolUseID},
					contentSlices: []rawFieldSlice{{
						msgIdx: mi, blockIdx: bi, blockType: "tool_result", toolName: tname, toolUseID: bl.ToolUseID,
						text: resText, lo: 0, hi: len(resText), callIdx: -1,
					}},
				})
			case "image":
				sawImage = true
			}
		}
		if m.Role == "assistant" {
			if text.Len() > 0 || len(calls) > 0 {
				raw = append(raw, rawTurnMeta{
					turn:          chat.Turn{Role: "assistant", Content: text.String(), ToolCalls: calls, Reasoning: reasoning.String()},
					contentSlices: cSlices,
					reasonSlices:  rSlices,
					callSlices:    callSlices,
				})
			}
		} else if text.Len() > 0 || sawImage {
			raw = append(raw, rawTurnMeta{
				turn:          chat.Turn{Role: "user", Content: text.String(), ToolLoop: sawToolResult},
				contentSlices: cSlices,
			})
		}
	}
	return raw
}

func mergeTurnBlockOrigins(raw []rawTurnMeta, turnSpans []chat.TurnSpan) []BlockOrigin {
	rawTurns := make([]chat.Turn, len(raw))
	for i := range raw {
		rawTurns[i] = raw[i].turn
	}
	_, from := MergeAdjacentFrom(rawTurns)
	if len(from) != len(turnSpans) {
		return nil
	}
	var out []BlockOrigin
	for ti, ks := range from {
		ts := turnSpans[ti]
		contentOff := 0
		hasContent := false
		reasonOff := 0
		hasReason := false
		callBase := 0

		for _, k := range ks {
			rm := raw[k]
			if rm.turn.Content != "" {
				if hasContent {
					contentOff++
				}
				if ts.ContentPresent {
					out = appendFieldOrigins(out, rm.contentSlices, ts.Content, contentOff, ts.ContentVerbatim)
				}
				contentOff += len(rm.turn.Content)
				hasContent = true
			}
			if rm.turn.Reasoning != "" {
				if hasReason {
					reasonOff++
				}
				if ts.ReasonPresent {
					out = appendFieldOrigins(out, rm.reasonSlices, ts.Reasoning, reasonOff, ts.ReasonVerbatim)
				}
				reasonOff += len(rm.turn.Reasoning)
				hasReason = true
			}
			for _, sl := range rm.callSlices {
				ci := callBase + sl.callIdx
				if ci >= 0 && ci < len(ts.ToolCalls) {
					sp := ts.ToolCalls[ci]
					if sp[1] > sp[0] {
						out = append(out, BlockOrigin{
							MsgIndex:     sl.msgIdx,
							BlockIndex:   sl.blockIdx,
							Type:         "tool_use",
							ToolName:     sl.toolName,
							ToolUseID:    sl.toolUseID,
							Text:         sl.text,
							Verbatim:     false,
							UTF16Len:     UTF16Len(sl.text),
							PromptByteLo: sp[0],
							PromptByteHi: sp[1],
						})
					}
				}
			}
			callBase += len(rm.turn.ToolCalls)
		}
	}
	return out
}

func appendFieldOrigins(out []BlockOrigin, slices []rawFieldSlice, base [2]int, fieldOff int, verbatim bool) []BlockOrigin {
	for _, sl := range slices {
		if sl.hi <= sl.lo {
			continue
		}
		pLo, pHi := base[0], base[1]
		if verbatim {
			pLo = base[0] + fieldOff + sl.lo
			pHi = base[0] + fieldOff + sl.hi
		}
		out = append(out, BlockOrigin{
			MsgIndex:     sl.msgIdx,
			BlockIndex:   sl.blockIdx,
			Type:         sl.blockType,
			ToolName:     sl.toolName,
			ToolUseID:    sl.toolUseID,
			Text:         sl.text,
			Verbatim:     verbatim,
			UTF16Len:     UTF16Len(sl.text),
			PromptByteLo: pLo,
			PromptByteHi: pHi,
		})
	}
	return out
}

// AggregateBlockSalience maps per-token byte offsets and causal salience weights onto
// provenance-tagged Anthropic request blocks, plus up to topK fine-grained token-window
// spans with exact UTF-16 coordinates inside verbatim blocks.
func AggregateBlockSalience(blocks []BlockOrigin, tokenOffsets [][2]int, salience []float32, topK int) ([]BlockSalienceOut, []SpanSalienceOut) {
	if len(blocks) == 0 || len(tokenOffsets) == 0 || len(salience) < len(tokenOffsets) {
		return nil, nil
	}
	nTok := len(tokenOffsets)
	out := make([]BlockSalienceOut, 0, len(blocks))

	type windowCand struct {
		bi       int
		tokLo    int
		tokHi    int
		utf16Lo  int
		utf16Hi  int
		salience float64
	}
	var cands []windowCand

	for bi, b := range blocks {
		if b.PromptByteHi <= b.PromptByteLo {
			continue
		}
		tokLo, tokHi := -1, -1
		var sum float64
		for t := range nTok {
			sp := tokenOffsets[t]
			// Attribute token t to block b when its midpoint (or non-empty overlap) lies inside [PromptByteLo, PromptByteHi).
			ovLo := max(sp[0], b.PromptByteLo)
			ovHi := min(sp[1], b.PromptByteHi)
			if ovHi <= ovLo {
				continue
			}
			w := float64(salience[t])
			if spanLen := sp[1] - sp[0]; spanLen > (ovHi - ovLo) {
				w *= float64(ovHi-ovLo) / float64(spanLen)
			}
			sum += w
			if tokLo < 0 {
				tokLo = t
			}
			tokHi = t + 1
		}
		if tokLo < 0 {
			continue
		}
		out = append(out, BlockSalienceOut{
			MsgIndex:   b.MsgIndex,
			BlockIndex: b.BlockIndex,
			Type:       b.Type,
			ToolName:   b.ToolName,
			ToolUseID:  b.ToolUseID,
			UTF16Lo:    0,
			UTF16Hi:    b.UTF16Len,
			TokenLo:    tokLo,
			TokenHi:    tokHi,
			TokenCount: tokHi - tokLo,
			Salience:   sum,
		})

		if topK > 0 && b.Verbatim && len(b.Text) > 0 {
			// Find peak non-overlapping 8-token windows inside verbatim block b.
			const win = 8
			bestT, bestSum := -1, 0.0
			for t := tokLo; t < tokHi; t++ {
				endT := min(t+win, tokHi)
				var wsum float64
				for j := t; j < endT; j++ {
					ovLo := max(tokenOffsets[j][0], b.PromptByteLo)
					ovHi := min(tokenOffsets[j][1], b.PromptByteHi)
					if ovHi > ovLo {
						wsum += float64(salience[j])
					}
				}
				if wsum > bestSum {
					bestSum, bestT = wsum, t
				}
			}
			if bestT >= 0 && bestSum > 0 {
				endT := min(bestT+win, tokHi)
				relLo := max(0, tokenOffsets[bestT][0]-b.PromptByteLo)
				relHi := min(len(b.Text), max(relLo, tokenOffsets[endT-1][1]-b.PromptByteLo))
				uLo, uHi := ByteSpanToUTF16(b.Text, relLo, relHi)
				cands = append(cands, windowCand{
					bi: bi, tokLo: bestT, tokHi: endT, utf16Lo: uLo, utf16Hi: uHi, salience: bestSum,
				})
			}
		}
	}

	var topSpans []SpanSalienceOut
	if topK > 0 && len(cands) > 0 {
		// Partial selection sort for small topK.
		limit := min(topK, len(cands))
		for i := range limit {
			best := i
			for j := i + 1; j < len(cands); j++ {
				if cands[j].salience > cands[best].salience {
					best = j
				}
			}
			cands[i], cands[best] = cands[best], cands[i]
			b := blocks[cands[i].bi]
			topSpans = append(topSpans, SpanSalienceOut{
				MsgIndex:   b.MsgIndex,
				BlockIndex: b.BlockIndex,
				Type:       b.Type,
				UTF16Lo:    cands[i].utf16Lo,
				UTF16Hi:    cands[i].utf16Hi,
				TokenLo:    cands[i].tokLo,
				TokenHi:    cands[i].tokHi,
				Salience:   cands[i].salience,
			})
		}
	}
	return out, topSpans
}

// TokenBlockProvenance resolves a single prompt token's byte range [byteLo, byteHi)
// to its enclosing BlockOrigin and exact UTF-16 code-unit interval [utf16Lo, utf16Hi).
// Returns ok == false when the token lies solely inside template framing markers.
func TokenBlockProvenance(blocks []BlockOrigin, byteLo, byteHi int) (b BlockOrigin, utf16Lo, utf16Hi int, ok bool) {
	bestIdx, bestOv := -1, 0
	for i, blk := range blocks {
		ov := min(byteHi, blk.PromptByteHi) - max(byteLo, blk.PromptByteLo)
		if ov > bestOv {
			bestOv, bestIdx = ov, i
		}
	}
	if bestIdx < 0 {
		return BlockOrigin{}, 0, 0, false
	}
	blk := blocks[bestIdx]
	if !blk.Verbatim || len(blk.Text) == 0 {
		return blk, 0, blk.UTF16Len, true
	}
	relLo := min(len(blk.Text), max(0, byteLo-blk.PromptByteLo))
	relHi := min(len(blk.Text), max(relLo, byteHi-blk.PromptByteLo))
	uLo, uHi := ByteSpanToUTF16(blk.Text, relLo, relHi)
	return blk, uLo, uHi, true
}

// UTF16Len returns the length of s in UTF-16 code units.
func UTF16Len(s string) int {
	n := 0
	for _, r := range s {
		if n16 := utf16.RuneLen(r); n16 > 0 {
			n += n16
		} else {
			n++
		}
	}
	return n
}

// ByteSpanToUTF16 converts a UTF-8 byte interval [byteLo, byteHi) inside s into UTF-16
// code-unit offsets [utf16Lo, utf16Hi), snapping mid-rune byte boundaries (from byte-level
// BPE tokens splitting a multi-byte character) to whole UTF-8 runes so surrogate pairs
// are never split.
func ByteSpanToUTF16(s string, byteLo, byteHi int) (int, int) {
	byteLo = min(len(s), max(0, byteLo))
	byteHi = min(len(s), max(byteLo, byteHi))
	for byteLo > 0 && !utf8.RuneStart(s[byteLo]) {
		byteLo--
	}
	for byteHi < len(s) && !utf8.RuneStart(s[byteHi]) {
		byteHi++
	}
	uLo := UTF16Len(s[:byteLo])
	uHi := uLo + UTF16Len(s[byteLo:byteHi])
	return uLo, uHi
}

type sysBlockPart struct {
	blockIdx int
	text     string
}

func parseSystemBlocks(raw json.RawMessage) []sysBlockPart {
	if len(raw) == 0 {
		return nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		if s == "" {
			return nil
		}
		return []sysBlockPart{{blockIdx: 0, text: s}}
	}
	var blocks []Block
	if json.Unmarshal(raw, &blocks) != nil {
		return nil
	}
	var out []sysBlockPart
	for i, bl := range blocks {
		if bl.Type == "text" && bl.Text != "" {
			out = append(out, sysBlockPart{blockIdx: i, text: bl.Text})
		}
	}
	return out
}
