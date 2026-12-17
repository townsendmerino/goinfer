package constrain

import (
	"encoding/binary"
	"fmt"
	"regexp/syntax"
	"slices"
	"strconv"
	"unicode"
	"unicode/utf8"
)

// strRule is what a string schema asks beyond its type: a length in runes and a pattern. A string held to one takes
// the short escapes only (\" \\ \/ \b \f \n \r \t), never \u: a character outside them is written as itself, so each
// escape decodes to one byte the pattern steps and every byte written keeps a completion in reach.
type strRule struct {
	minLen, maxLen int // runes; maxLen < 0 is unbounded
	pattern        string
	dfa            *byteDFA // nil without a pattern

	// reach, with a pattern and a length, is per DFA state the rune counts k ≤ reachK for which a string of k more
	// runes takes the state to the end of a match (bit k of reach[s]).
	reach  [][]uint64
	reachK int
}

// maxPatternStates bounds a pattern's DFA, and maxReachWork the table a pattern beside a length needs: a pattern
// past either is refused, not followed loosely.
const (
	maxPatternStates = 1024
	maxPatternWork   = 8 << 20
	maxPatternNodes  = 1 << 16
	maxReachWork     = 8 << 20
)

// compileStrRule reads minLength, maxLength and pattern; nil when s has none of them.
func compileStrRule(s map[string]any) (*strRule, error) {
	r := &strRule{maxLen: -1}
	found := false
	if v, present, err := intKeyword(s, "minLength"); err != nil {
		return nil, err
	} else if present {
		r.minLen, found = v, true
	}
	if v, present, err := intKeyword(s, "maxLength"); err != nil {
		return nil, err
	} else if present {
		if v < r.minLen {
			return nil, fmt.Errorf("constrain: maxLength %d < minLength %d (unsatisfiable)", v, r.minLen)
		}
		r.maxLen, found = v, true
	}
	if raw, present := s["pattern"]; present {
		p, ok := raw.(string)
		if !ok {
			return nil, fmt.Errorf("constrain: pattern must be a string")
		}
		d, err := compilePattern(p)
		if err != nil {
			return nil, err
		}
		r.pattern, r.dfa, found = p, d, true
	}
	if !found {
		return nil, nil
	}
	if r.dfa != nil && (r.minLen > 0 || r.maxLen >= 0) {
		if err := r.buildReach(); err != nil {
			return nil, err
		}
	}
	if !r.feasible(dfaStart, 0) {
		return nil, fmt.Errorf("constrain: no string of length %d..%s matches pattern %q", r.minLen, maxLenText(r.maxLen), r.pattern)
	}
	return r, nil
}

func maxLenText(n int) string {
	if n < 0 {
		return "∞"
	}
	return strconv.Itoa(n)
}

// feasible reports that from DFA state st, after runes runes, some string of writable bytes still ends inside the
// rule: its length in range and, with a pattern, a match.
func (r *strRule) feasible(st, runes int) bool {
	if r.maxLen >= 0 && runes > r.maxLen {
		return false
	}
	if r.dfa == nil {
		return true // a rune can always be added, up to maxLen ≥ minLen
	}
	if r.reach == nil {
		return r.dfa.live[st]
	}
	lo, hi := max(r.minLen-runes, 0), r.reachK
	if r.maxLen >= 0 {
		hi = min(hi, r.maxLen-runes)
	}
	return anyBit(r.reach[st], lo, hi)
}

// canClose reports that the string may end at DFA state st after runes runes.
func (r *strRule) canClose(st, runes int) bool {
	return runes >= r.minLen && (r.maxLen < 0 || runes <= r.maxLen) && (r.dfa == nil || r.dfa.acceptEnd[st])
}

// cstr is a held string's position: DFA state, runes so far, and the UTF-8 continuation bytes still due with the
// range the next must fall in (utf8Next). A frame keeps them in num, count, pos and sel.
type cstr struct{ st, runes, pend, lim int }

func loadCstr(f *frame) cstr  { return cstr{f.num, f.count, f.pos, f.sel} }
func (c cstr) store(f *frame) { f.num, f.count, f.pos, f.sel = c.st, c.runes, c.pend, c.lim }

// advance is the position after the decoded byte d; ok is false when d is not valid UTF-8 there or leaves no
// completion. A held string is valid UTF-8, so its rune count is the one a decoder reads.
func (r *strRule) advance(c cstr, d byte) (cstr, bool) {
	var ok bool
	if c.pend, c.lim, ok = utf8Next(c.pend, c.lim, d); !ok {
		return c, false
	}
	if d&0xC0 != 0x80 {
		c.runes++
	}
	if r.dfa != nil {
		if c.st = r.dfa.next(c.st, d); c.st < 0 {
			return c, false
		}
	}
	return c, r.feasible(c.st, c.runes)
}

// utf8Next steps a UTF-8 validator: pend continuation bytes are due, the next in the range lim names (0: 80-BF,
// 1: A0-BF, 2: 80-9F, 3: 90-BF, 4: 80-8F), which refuses overlong forms, surrogates and runes past U+10FFFF.
func utf8Next(pend, lim int, b byte) (int, int, bool) {
	if pend > 0 {
		lo, hi := [5]byte{0x80, 0xA0, 0x80, 0x90, 0x80}[lim], [5]byte{0xBF, 0xBF, 0x9F, 0xBF, 0x8F}[lim]
		return pend - 1, 0, b >= lo && b <= hi
	}
	switch {
	case b < 0x80:
		return 0, 0, true
	case b >= 0xC2 && b <= 0xDF:
		return 1, 0, true
	case b == 0xE0:
		return 2, 1, true
	case b == 0xED:
		return 2, 2, true
	case b >= 0xE1 && b <= 0xEF:
		return 2, 0, true
	case b == 0xF0:
		return 3, 3, true
	case b >= 0xF1 && b <= 0xF3:
		return 3, 0, true
	case b == 0xF4:
		return 3, 4, true
	}
	return 0, 0, false
}

// shortEscapes maps the byte after a backslash to the byte it decodes to, for the escapes a held string takes.
var shortEscapes = map[byte]byte{'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t'}

// cstrStep advances a string held to a strRule.
func (g *schemaGrammar) cstrStep(f *frame, b byte) bool {
	r, c := f.n.str, loadCstr(f)
	if f.state == fsCStrEsc {
		d, ok := shortEscapes[b]
		if !ok {
			return false
		}
		if c, ok = r.advance(c, d); !ok {
			return false
		}
		c.store(f)
		f.state = fsCStr
		return true
	}
	switch {
	case b == '"':
		if c.pend > 0 || !r.canClose(c.st, c.runes) {
			return false
		}
		g.complete()
		return true
	case b == '\\':
		for _, d := range shortEscapes {
			if _, ok := r.advance(c, d); ok {
				f.state = fsCStrEsc
				return true
			}
		}
		return false
	case b < 0x20:
		return false
	}
	c, ok := r.advance(c, b)
	if ok {
		c.store(f)
	}
	return ok
}

// writable reports that a held string can carry the decoded byte d: as itself, or by a short escape.
func writable(d byte) bool {
	return d >= 0x20 || d == '\b' || d == '\t' || d == '\n' || d == '\f' || d == '\r'
}

// dfaMatched is the DFA state after a match has ended, and dfaStart the state before any byte.
const (
	dfaMatched = 0
	dfaStart   = 1
)

// byteDFA is a pattern as a DFA over the UTF-8 bytes of a decoded string, with JSON Schema's search semantics: the
// pattern may match anywhere, and once a match has ended the string matches whatever follows.
type byteDFA struct {
	class     [256]uint8
	nclass    int
	trans     []int32 // state*nclass + class → state; -1 for no completion
	acceptEnd []bool  // the string may end here
	live      []bool  // some writable continuation reaches acceptEnd
}

func (d *byteDFA) next(st int, b byte) int { return int(d.trans[st*d.nclass+int(d.class[b])]) }

// byteNFA is a regexp program over runes rewritten over bytes: node i < len(prog.Inst) is instruction i, and a rune
// instruction's UTF-8 sequences run through nodes after them.
type byteNFA struct {
	prog  *syntax.Prog
	edges [][]byteEdge // per node: byte-range transitions
	work  int          // steps spent building the DFA, against maxPatternWork
}

type byteEdge struct {
	lo, hi byte
	to     int
}

// compilePattern builds the DFA of a JSON Schema pattern; nil for a pattern every string matches. ECMA-262 and RE2 agree on the syntax a schema commonly
// uses; what RE2 refuses (backreferences, lookaround) and what this DFA does not follow (word boundaries, multi-line
// anchors) is refused here with the reason.
func compilePattern(p string) (*byteDFA, error) {
	re, err := syntax.Parse(p, syntax.Perl)
	if err != nil {
		return nil, fmt.Errorf("constrain: pattern %q: %v", p, err)
	}
	prog, err := syntax.Compile(re.Simplify())
	if err != nil {
		return nil, fmt.Errorf("constrain: pattern %q: %v", p, err)
	}
	n := &byteNFA{prog: prog, edges: make([][]byteEdge, len(prog.Inst))}
	for i, inst := range prog.Inst {
		switch inst.Op {
		case syntax.InstEmptyWidth:
			if e := syntax.EmptyOp(inst.Arg); e != syntax.EmptyBeginText && e != syntax.EmptyEndText {
				return nil, fmt.Errorf("constrain: pattern %q: word boundaries and multi-line anchors are not supported", p)
			}
		case syntax.InstRune, syntax.InstRune1, syntax.InstRuneAny, syntax.InstRuneAnyNotNL:
			ranges, err := runeRanges(inst)
			if err != nil {
				return nil, fmt.Errorf("constrain: pattern %q: %v", p, err)
			}
			for k := 0; k+1 < len(ranges); k += 2 {
				for _, seq := range utf8Sequences(ranges[k], ranges[k+1]) {
					n.addSeq(i, seq, int(inst.Out))
				}
			}
			if len(n.edges) > maxPatternNodes {
				return nil, fmt.Errorf("constrain: pattern %q is too complex to follow (its character classes are too large to unfold)", p)
			}
		}
	}
	if len(prog.Inst) > maxPatternNodes {
		return nil, fmt.Errorf("constrain: pattern %q is too complex to follow", p)
	}
	return n.determinize(p)
}

// runeRanges is the runes a rune instruction takes, as lo, hi pairs.
func runeRanges(inst syntax.Inst) ([]rune, error) {
	switch inst.Op {
	case syntax.InstRuneAny:
		return []rune{0, unicode.MaxRune}, nil
	case syntax.InstRuneAnyNotNL:
		return []rune{0, '\n' - 1, '\n' + 1, unicode.MaxRune}, nil
	}
	if syntax.Flags(inst.Arg)&syntax.FoldCase == 0 {
		if len(inst.Rune) == 1 {
			return []rune{inst.Rune[0], inst.Rune[0]}, nil
		}
		return inst.Rune, nil
	}
	if len(inst.Rune) != 1 {
		return nil, fmt.Errorf("case folding over a class is not supported")
	}
	var out []rune
	r0 := inst.Rune[0]
	for r := r0; ; {
		out = append(out, r, r)
		if r = unicode.SimpleFold(r); r == r0 {
			return out, nil
		}
	}
}

// addSeq adds a path of byte ranges from node from to node to.
func (n *byteNFA) addSeq(from int, seq [][2]byte, to int) {
	cur := from
	for j, br := range seq {
		next := to
		if j < len(seq)-1 {
			next = len(n.edges)
			n.edges = append(n.edges, nil)
		}
		n.edges[cur] = append(n.edges[cur], byteEdge{br[0], br[1], next})
		cur = next
	}
}

// utf8Sequences splits [lo, hi] into ranges whose UTF-8 encodings are a byte range per position, surrogates left out.
func utf8Sequences(lo, hi rune) [][][2]byte {
	if lo > hi {
		return nil
	}
	if lo < 0xD800 && hi > 0xDFFF {
		return append(utf8Sequences(lo, 0xD7FF), utf8Sequences(0xE000, hi)...)
	}
	if lo >= 0xD800 && lo <= 0xDFFF {
		return utf8Sequences(0xE000, hi)
	}
	if hi >= 0xD800 && hi <= 0xDFFF {
		return utf8Sequences(lo, 0xD7FF)
	}
	for _, edge := range [...]rune{0x7F, 0x7FF, 0xFFFF} {
		if lo <= edge && hi > edge {
			return append(utf8Sequences(lo, edge), utf8Sequences(edge+1, hi)...)
		}
	}
	if hi < 0x80 {
		return [][][2]byte{{{byte(lo), byte(hi)}}}
	}
	for i := 1; i < 4; i++ {
		m := rune(1)<<(6*i) - 1
		if lo&^m != hi&^m {
			if lo&m != 0 {
				return append(utf8Sequences(lo, lo|m), utf8Sequences((lo|m)+1, hi)...)
			}
			if hi&m != m {
				return append(utf8Sequences(lo, hi&^m-1), utf8Sequences(hi&^m, hi)...)
			}
		}
	}
	var a, b [4]byte
	la := utf8.EncodeRune(a[:], lo)
	utf8.EncodeRune(b[:], hi)
	seq := make([][2]byte, la)
	for j := range la {
		seq[j] = [2]byte{a[j], b[j]}
	}
	return [][][2]byte{seq}
}

// nodeSet is a set of NFA nodes: its members in insertion order, and a stamp per node marking membership.
type nodeSet struct {
	members []int32
	stamp   []uint32
	gen     uint32
}

func (s *nodeSet) reset() {
	s.members = s.members[:0]
	s.gen++
}

// closure adds to s the nodes reachable from node without a byte, following a begin anchor at the start only and
// an end anchor at the end only; it reports that a match was reached. Every node it visits counts against work.
func (n *byteNFA) closure(s *nodeSet, node int, atStart, atEnd bool) bool {
	if s.stamp[node] == s.gen {
		return false
	}
	s.stamp[node] = s.gen
	s.members = append(s.members, int32(node))
	n.work++
	if node >= len(n.prog.Inst) {
		return false
	}
	inst := n.prog.Inst[node]
	switch inst.Op {
	case syntax.InstMatch:
		return true
	case syntax.InstAlt, syntax.InstAltMatch:
		a := n.closure(s, int(inst.Out), atStart, atEnd)
		return n.closure(s, int(inst.Arg), atStart, atEnd) || a
	case syntax.InstCapture, syntax.InstNop:
		return n.closure(s, int(inst.Out), atStart, atEnd)
	case syntax.InstEmptyWidth:
		e := syntax.EmptyOp(inst.Arg)
		if (e == syntax.EmptyBeginText && atStart) || (e == syntax.EmptyEndText && atEnd) {
			return n.closure(s, int(inst.Out), atStart, atEnd)
		}
	}
	return false
}

// determinize runs the subset construction. A DFA state is a node set, the start state marked; a set holding a match
// is the one matched state, which every byte keeps. A pattern whose construction passes maxPatternStates or
// maxPatternWork is refused.
func (n *byteNFA) determinize(p string) (*byteDFA, error) {
	d := &byteDFA{}
	d.classes(n)
	size := len(n.edges)
	tooBig := fmt.Errorf("constrain: pattern %q is too complex to follow (more than %d DFA states, or too much work to build them)", p, maxPatternStates)
	var sets [][]int32
	var starts []bool
	index := map[string]int{dfaMatchedKey: dfaMatched}
	add := func(members []int32, start bool) (int, error) {
		m := slices.Clone(members)
		slices.Sort(m)
		k := make([]byte, 0, 1+4*len(m))
		if start {
			k = append(k, '^')
		}
		for _, x := range m {
			k = binary.AppendUvarint(k, uint64(x))
		}
		n.work += len(m)
		if id, ok := index[string(k)]; ok {
			return id, nil
		}
		if len(sets) >= maxPatternStates {
			return 0, tooBig
		}
		index[string(k)] = len(sets)
		sets, starts = append(sets, m), append(starts, start)
		return len(sets) - 1, nil
	}
	sets, starts = append(sets, nil), append(starts, false) // the matched state
	s := &nodeSet{stamp: make([]uint32, size)}
	s.reset()
	if n.closure(s, int(n.prog.Start), true, false) {
		return nil, nil // the pattern matches the empty prefix, so every string
	}
	if _, err := add(s.members, true); err != nil {
		return nil, err
	}
	targets := make([][]int32, d.nclass) // per class: the nodes this state's edges reach on it
	d.trans = make([]int32, d.nclass)    // the matched state's row: every byte keeps it
	for st := 1; st < len(sets); st++ {
		for cl := range targets {
			targets[cl] = targets[cl][:0]
		}
		for _, node := range sets[st] {
			for _, e := range n.edges[node] {
				for cl := d.class[e.lo]; ; cl++ {
					targets[cl] = append(targets[cl], int32(e.to))
					n.work++
					if cl == d.class[e.hi] {
						break
					}
				}
			}
		}
		for cl := range d.nclass {
			s.reset()
			hit := n.closure(s, int(n.prog.Start), false, false)
			for _, to := range targets[cl] {
				hit = n.closure(s, int(to), false, false) || hit
			}
			to := dfaMatched
			if !hit {
				id, err := add(s.members, false)
				if err != nil {
					return nil, err
				}
				to = id
			}
			if n.work > maxPatternWork {
				return nil, tooBig
			}
			d.trans = append(d.trans, int32(to))
		}
	}
	d.acceptEnd = make([]bool, len(sets))
	d.acceptEnd[dfaMatched] = true
	for st := 1; st < len(sets); st++ {
		s.reset()
		for _, node := range sets[st] {
			if n.closure(s, int(node), starts[st], true) {
				d.acceptEnd[st] = true
				break
			}
		}
		if n.work > maxPatternWork {
			return nil, tooBig
		}
	}
	d.markLive()
	return d, nil
}

// dfaMatchedKey is the matched state's key in determinize's index; no node set encodes to it.
const dfaMatchedKey = "\x00matched"

// classes splits the bytes where an edge range, a UTF-8 lead/continuation boundary or a writable boundary begins or
// ends, so every byte of a class steps alike, costs alike in runes and is writable alike.
func (d *byteDFA) classes(n *byteNFA) {
	var cut [257]bool
	for _, b := range [...]int{0, 0x08, 0x09, 0x0B, 0x0C, 0x0E, 0x20, 0x80, 0xC0, 256} {
		cut[b] = true
	}
	cut[0x0A], cut[0x0D] = true, true
	for _, es := range n.edges {
		for _, e := range es {
			cut[e.lo], cut[int(e.hi)+1] = true, true
		}
	}
	c := -1
	for b := range 256 {
		if cut[b] {
			c++
		}
		d.class[b] = uint8(c)
	}
	d.nclass = c + 1
}

// rep is a byte of class cl.
func (d *byteDFA) rep(cl int) byte {
	return byte(slices.Index(d.class[:], uint8(cl)))
}

// dfaStep is one distinct transition a state has on writable bytes: to the state to, costing runes 0 (a UTF-8
// continuation byte) or 1.
type dfaStep struct {
	to    int32
	runes uint8
}

// steps is per state its distinct writable transitions.
func (d *byteDFA) steps() [][]dfaStep {
	out := make([][]dfaStep, len(d.acceptEnd))
	for st := range out {
		for cl := range d.nclass {
			b := d.rep(cl)
			to := d.trans[st*d.nclass+cl]
			if to < 0 || !writable(b) {
				continue
			}
			s := dfaStep{to, 1}
			if b&0xC0 == 0x80 {
				s.runes = 0
			}
			if !slices.Contains(out[st], s) {
				out[st] = append(out[st], s)
			}
		}
	}
	return out
}

// markLive marks the states from which writable bytes reach acceptEnd, and cuts every transition to another.
func (d *byteDFA) markLive() {
	into := make([][]int32, len(d.acceptEnd)) // per state: the states with a step into it
	for st, ss := range d.steps() {
		for _, s := range ss {
			into[s.to] = append(into[s.to], int32(st))
		}
	}
	d.live = slices.Clone(d.acceptEnd)
	var queue []int32
	for st, ok := range d.live {
		if ok {
			queue = append(queue, int32(st))
		}
	}
	for len(queue) > 0 {
		st := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		for _, from := range into[st] {
			if !d.live[from] {
				d.live[from] = true
				queue = append(queue, from)
			}
		}
	}
	for i, to := range d.trans {
		if to >= 0 && !d.live[to] {
			d.trans[i] = -1
		}
	}
}

// buildReach fills reach for a pattern beside a length. Rune counts past minLength plus the state count add no
// completion a shorter one lacks (a cycle is at most that many runes), so the table stops there, or at maxLength.
func (r *strRule) buildReach() error {
	d := r.dfa
	steps := d.steps()
	edges := 0
	for _, ss := range steps {
		edges += len(ss)
	}
	r.reachK = r.minLen + len(steps)
	if r.maxLen >= 0 {
		r.reachK = r.maxLen
	}
	if (r.reachK+1)*(edges+len(steps)) > maxReachWork {
		return fmt.Errorf("constrain: pattern %q beside minLength/maxLength %d/%s is too large to follow", r.pattern, r.minLen, maxLenText(r.maxLen))
	}
	words := r.reachK/64 + 1
	r.reach = make([][]uint64, len(steps))
	for st := range r.reach {
		r.reach[st] = make([]uint64, words)
	}
	has := func(st, k int) bool { return r.reach[st][k/64]&(1<<uint(k%64)) != 0 }
	for k := 0; k <= r.reachK; k++ {
		// A rune-costing step reads row k-1, done; a continuation step reads row k, so row k repeats until it
		// settles (a run of continuation bytes is at most three long).
		for changed := true; changed; {
			changed = false
			for st, ss := range steps {
				if has(st, k) {
					continue
				}
				ok := k == 0 && d.acceptEnd[st]
				for _, s := range ss {
					if ok {
						break
					}
					ok = (s.runes == 1 && k > 0 && has(int(s.to), k-1)) || (s.runes == 0 && has(int(s.to), k))
				}
				if ok {
					r.reach[st][k/64] |= 1 << uint(k%64)
					changed = true
				}
			}
		}
	}
	return nil
}

// anyBit reports that some bit in [lo, hi] of set is 1.
func anyBit(set []uint64, lo, hi int) bool {
	for k := lo; k <= hi; {
		w := set[k/64] >> uint(k%64)
		if span := min(64-k%64, hi-k+1); span < 64 {
			w &= 1<<uint(span) - 1
		}
		if w != 0 {
			return true
		}
		k += 64 - k%64
	}
	return false
}
