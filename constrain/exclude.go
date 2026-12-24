package constrain

import (
	"bytes"
	"encoding/json"
	"slices"
)

// ExcludedToolCall names a single tool call (tool Name and JSON Input object) that
// ExcludeToolCalls forbids from being emitted again. An empty or nil Input matches {}.
type ExcludedToolCall struct {
	Name  string          `json:"name"`
	Input json.RawMessage `json:"input,omitempty"`
}

// ExcludeToolCalls wraps m's underlying tool grammar with ExcludeToolCalls and resets m.
func (m *Masker) ExcludeToolCalls(argsKey string, calls []ExcludedToolCall) *Masker {
	if m == nil || len(calls) == 0 {
		return m
	}
	m.g = ExcludeToolCalls(m.g, argsKey, calls)
	m.committed = 0
	return m
}

// ExcludeToolCalls wraps l's underlying tool grammar with ExcludeToolCalls.
func (l *LazyMasker) ExcludeToolCalls(argsKey string, calls []ExcludedToolCall) *LazyMasker {
	if l == nil || l.m == nil || len(calls) == 0 {
		return l
	}
	l.m.ExcludeToolCalls(argsKey, calls)
	return l
}

// ExcludeToolCalls wraps g (a ToolCallGrammar, ToolCallsGrammar, or NamedToolCallsGrammar)
// so any branch whose tool Name and canonical JSON arguments match an entry in calls is
// rejected as soon as the remaining non-whitespace continuation of that branch is uniquely
// forced to the excluded call. Other tools and different arguments for the same tool remain
// legal without altering tool schemas in the prompt.
func ExcludeToolCalls(g Grammar, argsKey string, calls []ExcludedToolCall) Grammar {
	if g == nil || len(calls) == 0 {
		return g
	}
	byTool := make(map[string][]string)
	for _, c := range calls {
		if c.Name == "" {
			continue
		}
		canon, ok := canonicalJSONBytes(c.Input)
		if !ok {
			continue
		}
		if !slices.Contains(byTool[c.Name], canon) {
			byTool[c.Name] = append(byTool[c.Name], canon)
		}
	}
	if len(byTool) == 0 {
		return g
	}
	if argsKey == "" {
		argsKey = "arguments"
	}
	switch v := g.(type) {
	case *toolGrammar:
		banned := byTool[v.toolName]
		if len(banned) == 0 {
			return g
		}
		eg := &excludedToolGrammar{tg: v.Clone().(*toolGrammar), argsKey: argsKey, banned: banned}
		eg.Reset()
		return eg
	case *unionGrammar:
		var branches []Grammar
		changed := false
		for _, br := range v.all {
			tg, ok := br.(*toolGrammar)
			if !ok {
				branches = append(branches, br.Clone())
				continue
			}
			banned := byTool[tg.toolName]
			if len(banned) == 0 {
				branches = append(branches, tg.Clone())
				continue
			}
			eg := &excludedToolGrammar{tg: tg.Clone().(*toolGrammar), argsKey: argsKey, banned: banned}
			eg.Reset()
			branches = append(branches, eg)
			changed = true
		}
		if !changed {
			return g
		}
		// If every branch of the union is statically dead at start (e.g. a lone 0-arg tool excluded),
		// keep the unwrapped grammar rather than leaving a 0-token dead end.
		anyAlive := false
		for _, br := range branches {
			if eg, ok := br.(*excludedToolGrammar); ok {
				if !eg.forcedToBanned() {
					anyAlive = true
				}
			} else {
				anyAlive = true
			}
		}
		if !anyAlive {
			return g
		}
		var live []Grammar
		for _, br := range branches {
			if eg, ok := br.(*excludedToolGrammar); ok && eg.forcedToBanned() {
				continue
			}
			live = append(live, br)
		}
		u := &unionGrammar{all: live}
		u.Reset()
		return u
	default:
		return g
	}
}

type excludedToolGrammar struct {
	tg      *toolGrammar
	argsKey string
	banned  []string
	jsonBuf []byte
}

func (e *excludedToolGrammar) Reset() {
	e.tg.Reset()
	e.jsonBuf = e.jsonBuf[:0]
}

func (e *excludedToolGrammar) Clone() Grammar {
	return e.cloneVal()
}

func (e *excludedToolGrammar) cloneVal() *excludedToolGrammar {
	return &excludedToolGrammar{
		tg:      e.tg.Clone().(*toolGrammar),
		argsKey: e.argsKey,
		banned:  e.banned,
		jsonBuf: slices.Clone(e.jsonBuf),
	}
}

func (e *excludedToolGrammar) CanEnd() bool {
	return e.tg.CanEnd() && !e.matchesBanned()
}

// InPlainString returns false so Masker always runs TryBytes on an active excluded-tool branch
// rather than bypassing lookahead via the plain-string bitmap.
func (e *excludedToolGrammar) InPlainString() bool {
	return false
}

func (e *excludedToolGrammar) TryBytes(bs []byte) bool {
	if !e.tg.TryBytes(bs) {
		return false
	}
	c := e.cloneVal()
	c.commitRaw(bs)
	return !c.forcedToBanned()
}

func (e *excludedToolGrammar) Commit(bs []byte) {
	e.commitRaw(bs)
}

func (e *excludedToolGrammar) commitRaw(bs []byte) {
	for _, b := range bs {
		wasPhase := e.tg.phase
		e.tg.step(b)
		// Record bytes consumed inside phase 1 (the JSON body). When step transitions 0->1,
		// b was the last byte of prefix; when step transitions 1->2, b was the first byte of suffix.
		if (wasPhase == 1 && e.tg.phase == 1) || (wasPhase == 0 && e.tg.phase == 1 && len(e.tg.prefix) == 0) {
			e.jsonBuf = append(e.jsonBuf, b)
		}
	}
}

const maxForcedLookahead = 96

// forcedToBanned reports whether e's JSON body is either already complete and equal to a
// banned input, or has only a single deterministic non-whitespace continuation to completion
// that equals a banned input.
func (e *excludedToolGrammar) forcedToBanned() bool {
	if e.tg.phase >= 2 || (e.tg.phase == 1 && e.tg.inner.CanEnd()) {
		// If the JSON object can already end here, check whether an alternative non-whitespace
		// extension (such as ',' for optional properties) is still open. Wait: if phase >= 2
		// (already stepped into suffix) or suffix == "" and no non-whitespace byte extends phase 1,
		// the JSON body is sealed.
		if e.tg.phase >= 2 || !hasPhase1NonWSContinuation(e.tg) {
			return e.matchesBanned()
		}
		return false
	}
	// Inside an open unconstrained JSON string, two distinct ASCII letters are both legal,
	// proving in two single-byte probes that the branch is not yet forced to one value.
	if e.tg.InPlainString() && e.tg.TryBytes(singleBytes['a']) && e.tg.TryBytes(singleBytes['b']) {
		return false
	}

	w := e.cloneVal()
	for range maxForcedLookahead {
		if w.tg.phase >= 2 {
			return w.matchesBanned()
		}
		if w.tg.phase == 1 && w.tg.inner.CanEnd() {
			if !hasPhase1NonWSContinuation(w.tg) {
				return w.matchesBanned()
			}
			return false
		}
		if w.tg.InPlainString() && w.tg.TryBytes(singleBytes['a']) && w.tg.TryBytes(singleBytes['b']) {
			return false
		}
		only, count := nextNonWSByte(w.tg)
		if count != 1 {
			return false
		}
		w.commitRaw(singleBytes[only])
	}
	return false
}

func hasPhase1NonWSContinuation(tg *toolGrammar) bool {
	if tg.phase != 1 {
		return false
	}
	for b := range 256 {
		c := byte(b)
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
			continue
		}
		if len(tg.suffix) > 0 && c == tg.suffix[0] {
			// Check inner directly so suffix[0] is not mistaken for a JSON extension.
			ic := tg.inner.Clone().(stepGrammar)
			if ic.step(c) {
				return true
			}
			continue
		}
		if tg.TryBytes(singleBytes[c]) {
			return true
		}
	}
	return false
}

func nextNonWSByte(tg *toolGrammar) (only byte, count int) {
	for b := range 256 {
		c := byte(b)
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
			continue
		}
		if tg.TryBytes(singleBytes[c]) {
			only = c
			count++
			if count > 1 {
				return 0, count
			}
		}
	}
	return only, count
}

func (e *excludedToolGrammar) matchesBanned() bool {
	argsRaw, ok := extractArgsJSON(e.jsonBuf, e.argsKey)
	if !ok {
		return false
	}
	canon, ok := canonicalJSONBytes(argsRaw)
	if !ok {
		return false
	}
	return slices.Contains(e.banned, canon)
}

func extractArgsJSON(raw []byte, argsKey string) (json.RawMessage, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, false
	}
	if trimmed[0] == '[' {
		var arr []json.RawMessage
		if json.Unmarshal(trimmed, &arr) != nil || len(arr) != 1 {
			return nil, false
		}
		trimmed = bytes.TrimSpace(arr[0])
	}
	var obj map[string]json.RawMessage
	if json.Unmarshal(trimmed, &obj) != nil {
		return nil, false
	}
	// Wrapped ToolCallsGrammar object {"name": "...", "<argsKey>": {...}} vs bare NamedToolCallsGrammar {...}.
	if _, hasName := obj["name"]; hasName {
		if args, ok := obj[argsKey]; ok && len(obj) == 2 {
			return args, true
		}
	}
	return trimmed, true
}

func canonicalJSONBytes(raw json.RawMessage) (string, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return "{}", true
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return "", false
	}
	b, err := json.Marshal(v)
	if err != nil {
		return "", false
	}
	return string(b), true
}
