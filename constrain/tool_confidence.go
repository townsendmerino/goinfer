package constrain

import (
	"errors"
	"math"
	"slices"
	"strings"
)

// ToolVote reports the model's probability distribution over offered tools for one
// grammar-constrained tool call, alongside per-field confidence for any enum, boolean,
// or integer parameters of the chosen tool.
type ToolVote struct {
	Tool          string             `json:"tool"`
	Confidence    float64            `json:"confidence"`
	Distribution  map[string]float64 `json:"distribution,omitempty"`
	Undecided     float64            `json:"undecided,omitempty"`
	DecidingToken int                `json:"deciding_token"`
	Calibrated    bool               `json:"calibrated"`
	Fields        []FieldConfidence  `json:"fields,omitempty"`
}

// ToolVotes returns one ToolVote per constrained tool call in generated.
// For a full-turn Masker (tool_choice "any" / "required" or forced tool), at most one
// ToolVote is returned. CaptureConfidence must have been enabled before generation.
func (m *Masker) ToolVotes(generated []int) ([]ToolVote, error) {
	if m.conf == nil {
		return nil, errors.New("constrain: ToolVotes needs CaptureConfidence to have been on")
	}
	v, ok, err := m.toolVoteSpan(m.g, generated, 0, nil)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, nil
	}
	return []ToolVote{v}, nil
}

// ToolVotes returns one ToolVote per armed tool call in generated for an auto-mode LazyMasker.
// CaptureConfidence must have been enabled before generation.
func (l *LazyMasker) ToolVotes(generated []int) ([]ToolVote, error) {
	if l.m.conf == nil {
		return nil, errors.New("constrain: ToolVotes needs CaptureConfidence to have been on")
	}
	var out []ToolVote
	var window, head []byte
	var armed, decided bool
	var callStart int
	var initBytes []byte
	var work Grammar

	disarm := func(endTok int) error {
		if work != nil && endTok >= callStart {
			v, ok, err := l.m.toolVoteSpan(l.m.g, generated[:endTok], callStart, initBytes)
			if err != nil {
				return err
			}
			if ok {
				out = append(out, v)
			}
		}
		armed = false
		window = window[:0]
		work = nil
		initBytes = nil
		return nil
	}

	firstTrig := func(w []byte) (int, bool) {
		best := -1
		for _, t := range l.triggers {
			if i := strings.Index(string(w), string(t)); i >= 0 && (best < 0 || i < best) {
				best = i
			}
		}
		return best, best >= 0
	}

	for ti, id := range generated {
		if l.m.eosAt(id) {
			break
		}
		b := l.m.tokenBytes(id)
		if armed {
			if !work.TryBytes(b) {
				armed = false
				window = window[:0]
				work = nil
				continue
			}
			work.Commit(b)
			if work.CanEnd() {
				if err := disarm(ti + 1); err != nil {
					return nil, err
				}
			}
			continue
		}
		if l.anchored {
			if decided {
				continue
			}
			head = append(head, b...)
			start, st := matchCallKey(head, l.skip)
			switch st {
			case anchorMore:
				continue
			case anchorNever:
				decided, head = true, nil
				continue
			}
			decided = true
			pending := slices.Clone(head[start:])
			head = nil
			work = l.m.g.Clone()
			work.Reset()
			if !work.TryBytes(pending) {
				work = nil
				continue
			}
			work.Commit(pending)
			armed = true
			callStart = ti + 1
			initBytes = pending
			if work.CanEnd() {
				if err := disarm(ti + 1); err != nil {
					return nil, err
				}
			}
			continue
		}
		window = append(window, b...)
		for {
			i, ok := firstTrig(window)
			if !ok {
				break
			}
			pending := slices.Clone(window[i:])
			work = l.m.g.Clone()
			work.Reset()
			if work.TryBytes(pending) {
				work.Commit(pending)
				armed = true
				window = window[:0]
				callStart = ti + 1
				initBytes = pending
				if work.CanEnd() {
					if err := disarm(ti + 1); err != nil {
						return nil, err
					}
				}
				break
			}
			window = window[i+1:]
		}
		if !armed {
			if keep := max(l.maxTrig-1, 0); len(window) > keep {
				window = append(window[:0], window[len(window)-keep:]...)
			}
		}
	}
	if armed {
		if err := disarm(len(generated)); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func branchToolName(g Grammar) (string, *toolGrammar, bool) {
	switch tg := g.(type) {
	case *toolGrammar:
		return tg.toolName, tg, true
	case *excludedToolGrammar:
		return tg.tg.toolName, tg.tg, true
	default:
		return "", nil, false
	}
}

func liveToolList(branches []Grammar) []string {
	var names []string
	for _, br := range branches {
		name, _, ok := branchToolName(br)
		if !ok || name == "" {
			continue
		}
		if !slices.Contains(names, name) {
			names = append(names, name)
		}
	}
	return names
}

func acceptingTools(branches []Grammar, tok []byte) []string {
	var names []string
	for _, br := range branches {
		name, _, ok := branchToolName(br)
		if !ok || name == "" {
			continue
		}
		if br.TryBytes(tok) && !slices.Contains(names, name) {
			names = append(names, name)
		}
	}
	return names
}

// toolVoteSpan replays generated[startTok:] (after optional initBytes committed when a LazyMasker armed)
// over a clone of baseGrammar to extract tool-choice probabilities and winning-tool argument confidences.
func (m *Masker) toolVoteSpan(baseGrammar Grammar, generated []int, startTok int, initBytes []byte) (ToolVote, bool, error) {
	switch g := baseGrammar.(type) {
	case *toolGrammar:
		if g.toolName == "" {
			return ToolVote{}, false, errors.New("constrain: ToolVotes requires a ToolCallGrammar, ToolCallsGrammar, NamedToolCallsGrammar, or BareKeyToolCallsGrammar")
		}
		fields := m.toolArgFieldConfidence(g, generated, startTok, initBytes)
		return ToolVote{
			Tool:          g.toolName,
			Confidence:    1.0,
			DecidingToken: -1,
			Fields:        fields,
		}, true, nil

	case *unionGrammar:
		u := g.Clone().(*unionGrammar)
		u.Reset()
		allTools := liveToolList(u.all)
		if len(allTools) == 0 {
			return ToolVote{}, false, errors.New("constrain: union grammar holds no named tool branches")
		}
		if len(initBytes) > 0 {
			if !u.TryBytes(initBytes) {
				return ToolVote{}, false, nil
			}
			u.Commit(initBytes)
		}

		dist := make(map[string]float64, len(allTools))
		for _, name := range allTools {
			dist[name] = 0
		}
		activeMass := 1.0
		var undecided float64
		decidingTok := -1
		calibrated := false
		temp := m.conf.opts.EnumTemperature

		// If initBytes already narrowed to 1 tool (e.g. an auto trigger token contained the tool name),
		// there was no masked free token inside the union for the tool name itself.
		for ti := startTok; ti < len(generated); ti++ {
			id := generated[ti]
			if m.eosAt(id) {
				break
			}
			liveBefore := liveToolList(u.live)
			tokBytes := m.tokenBytes(id)
			if len(liveBefore) > 1 && ti < len(m.conf.pos) && m.conf.pos[ti].read {
				chosenSet := acceptingTools(u.live, tokBytes)
				// Check whether any legal token at ti narrows liveBefore.
				p := &m.conf.pos[ti]
				branchesHere := len(chosenSet) < len(liveBefore)
				if !branchesHere {
					for _, candID := range p.ids {
						if s := acceptingTools(u.live, m.tokenBytes(int(candID))); len(s) > 0 && len(s) < len(liveBefore) {
							branchesHere = true
							break
						}
					}
				}
				if branchesHere && len(chosenSet) > 0 {
					if decidingTok < 0 {
						decidingTok = ti
					}
					lse, t := p.lse, 1.0
					if temp > 0 && p.complete {
						t = temp
						calibrated = true
						mx := math.Inf(-1)
						for _, v := range p.logits {
							mx = max(mx, float64(v)/t)
						}
						var z float64
						for _, v := range p.logits {
							z += math.Exp(float64(v)/t - mx)
						}
						lse = mx + math.Log(z)
					}
					var chosenGroupMass, totalLegalMass float64
					// Track single-tool mass and chosen-subset mass across all recorded legal tokens.
					var singleMass = make(map[string]float64, len(liveBefore))
					var otherMultiMass float64
					for k, candID := range p.ids {
						pa := math.Exp(float64(p.logits[k])/t - lse)
						acc := acceptingTools(u.live, m.tokenBytes(int(candID)))
						if len(acc) == 0 {
							continue
						}
						totalLegalMass += pa
						sameAsChosen := len(acc) == len(chosenSet) && slices.Equal(acc, chosenSet)
						if len(acc) == 1 {
							singleMass[acc[0]] += pa
							if sameAsChosen {
								chosenGroupMass += pa
							}
						} else if sameAsChosen {
							chosenGroupMass += pa
						} else {
							otherMultiMass += pa
						}
					}
					if totalLegalMass > 0 {
						for name, sm := range singleMass {
							dist[name] += activeMass * (sm / totalLegalMass)
						}
						if len(chosenSet) > 1 {
							undecided += activeMass * (otherMultiMass / totalLegalMass)
							activeMass *= chosenGroupMass / totalLegalMass
						} else {
							undecided += activeMass * (otherMultiMass / totalLegalMass)
							activeMass = 0
						}
					}
				}
			}
			if !u.TryBytes(tokBytes) {
				break
			}
			u.Commit(tokBytes)
		}

		finalTools := liveToolList(u.live)
		if len(finalTools) != 1 {
			return ToolVote{}, false, nil
		}
		winnerName := finalTools[0]
		var winnerBranch *toolGrammar
		for _, br := range g.all {
			if name, tg, ok := branchToolName(br); ok && name == winnerName {
				// Pick the branch variant that actually matches the full generated sequence.
				probe := tg.Clone().(*toolGrammar)
				probe.Reset()
				okSeq := true
				if len(initBytes) > 0 {
					if !probe.TryBytes(initBytes) {
						okSeq = false
					} else {
						probe.Commit(initBytes)
					}
				}
				for ti := startTok; okSeq && ti < len(generated) && !m.eosAt(generated[ti]); ti++ {
					tb := m.tokenBytes(generated[ti])
					if !probe.TryBytes(tb) {
						okSeq = false
						break
					}
					probe.Commit(tb)
				}
				if okSeq {
					winnerBranch = tg
					break
				}
			}
		}

		var decidedSum float64
		for _, v := range dist {
			decidedSum += v
		}
		conf := 1.0
		var normDist map[string]float64
		if decidingTok >= 0 && decidedSum > 0 {
			normDist = make(map[string]float64, len(dist))
			for k, v := range dist {
				normDist[k] = v / decidedSum
			}
			conf = normDist[winnerName]
		}

		var fields []FieldConfidence
		if winnerBranch != nil {
			fields = m.toolArgFieldConfidence(winnerBranch, generated, startTok, initBytes)
		}
		return ToolVote{
			Tool:          winnerName,
			Confidence:    conf,
			Distribution:  normDist,
			Undecided:     undecided,
			DecidingToken: decidingTok,
			Calibrated:    calibrated,
			Fields:        fields,
		}, true, nil

	default:
		return ToolVote{}, false, errors.New("constrain: ToolVotes requires a tool grammar")
	}
}

// toolArgFieldConfidence extracts per-field confidence for enum, boolean, and integer arguments
// inside a single resolved *toolGrammar branch, omitting the synthetic fixed "name" property.
func (m *Masker) toolArgFieldConfidence(tg *toolGrammar, generated []int, startTok int, initBytes []byte) []FieldConfidence {
	if _, ok := tg.inner.(*schemaGrammar); !ok {
		return nil
	}
	clone := tg.Clone().(*toolGrammar)
	clone.Reset()
	inner := clone.inner.(*schemaGrammar)

	var jsonOut []byte
	var order []string
	fields := map[string]*confField{}
	lastStruct := 0
	var probe [1]byte

	stepByte := func(c byte, checkForced bool) (forcedByte bool, owner *confField) {
		forcedByte = true
		if checkForced && clone.phase == 1 {
			n := 0
			for x := 0; x < 256 && n < 2; x++ {
				if isWS(byte(x)) {
					continue
				}
				probe[0] = byte(x)
				if clone.TryBytes(probe[:]) {
					n++
				}
			}
			forcedByte = n <= 1
		}
		wasJSON := clone.phase == 1
		before := len(inner.stack)
		var beforePath string
		var beforeNode *node
		if wasJSON {
			if top := scalarTop(inner); top != nil && top.state == fsStr {
				beforePath, beforeNode = stackPath(inner), top.n
			}
		}
		clone.step(c)
		// Only bytes consumed during phase 1 (before transitioning into suffix phase 2) belong to JSON.
		if !wasJSON || (clone.phase >= 2 && clone.spos > 0) {
			return forcedByte, nil
		}
		jsonOut = append(jsonOut, c)
		pos := len(jsonOut) - 1
		var path string
		var nd *node
		switch top := scalarTop(inner); {
		case top != nil && top.state != fsValue:
			path, nd = stackPath(inner), top.n
		case beforeNode != nil && len(inner.stack) < before:
			path, nd = beforePath, beforeNode
		}
		if nd == nil {
			if c == ':' || c == ',' || c == '[' {
				lastStruct = pos + 1
			}
			return forcedByte, nil
		}
		f := fields[path]
		if f == nil {
			f = &confField{path: path, n: nd, opts: inner.options(nd), start: pos, boundary: lastStruct}
			fields[path] = f
			order = append(order, path)
		}
		f.end = pos + 1
		return forcedByte, f
	}

	for _, c := range initBytes {
		stepByte(c, false)
	}
	for ti := startTok; ti < len(generated); ti++ {
		id := generated[ti]
		if m.eosAt(id) {
			break
		}
		b := m.tokenBytes(id)
		tokStart := len(jsonOut)
		forced := true
		var owner *confField
		for _, c := range b {
			fb, ow := stepByte(c, forced)
			if !fb {
				forced = false
			}
			if owner == nil && ow != nil {
				owner = ow
			}
		}
		if owner != nil {
			owner.tokens = append(owner.tokens, ti)
			owner.free = append(owner.free, !forced)
			owner.firstTokStart = append(owner.firstTokStart, tokStart)
		}
	}

	var res []FieldConfidence
	for _, path := range order {
		if path == "name" || path == "[0].name" {
			continue
		}
		f := fields[path]
		kind := fieldKind(f.n, f.opts)
		if kind == "" {
			continue
		}
		nfree := 0
		for _, fr := range f.free {
			if fr {
				nfree++
			}
		}
		if nfree == 0 {
			continue
		}
		fc := FieldConfidence{Path: path, Kind: kind, Value: slices.Clone(jsonOut[f.start:f.end]), FreeTokens: nfree}
		switch kind {
		case "integer":
			minp, any := 1.0, false
			for j, ti := range f.tokens {
				if !f.free[j] || ti >= len(m.conf.pos) || !m.conf.pos[ti].read {
					continue
				}
				if lg, ok := m.conf.pos[ti].logitOf(generated[ti]); ok {
					minp, any = min(minp, math.Exp(float64(lg)-m.conf.pos[ti].lse)), true
				}
			}
			if !any {
				continue
			}
			fc.Confidence = minp
		default:
			// Prefix jsonOut at tokStart: tokens crossing the tool prefix->JSON boundary start at negative jsonOut offset,
			// handled by shifting f.boundary and firstTokStart when non-negative.
			temp := m.conf.opts.EnumTemperature
			if kind == "boolean" {
				temp = m.conf.opts.BooleanTemperature
			}
			if !m.decide(&fc, f, jsonOut, generated, temp) {
				continue
			}
		}
		res = append(res, fc)
	}
	return res
}
