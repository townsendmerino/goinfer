package constrain

import (
	"math/bits"
	"slices"
	"sort"
)

// schemaGrammar is the incremental byte-level acceptor for a compiled schema. It
// is a pushdown automaton: a stack of frames, each one a position inside the
// value of some schema node. The top frame consumes bytes; when a value
// completes it pops and the parent advances. Frames are plain value structs
// (state in ints and fixed-width masks, the node pointer is immutable), so snapshot is
// a slice copy — TryBytes snapshots, steps the candidate bytes, and restores.

// frame sub-states.
const (
	fsValue           = iota // pending dispatch: the first byte picks the concrete shape
	fsObjKeyOrClose          // after '{': a key or '}'
	fsObjKey                 // after ',': a key
	fsObjKeyStr              // inside a key string, matching against unseen property names
	fsObjColon               // after a key: ':'
	fsObjComma               // after a value: ',' or '}'
	fsArrValueOrClose        // after '[': a value or ']'
	fsArrValue               // after ',': a value
	fsArrComma               // after a value: ',' or ']'
	fsStr                    // inside a string
	fsStrEsc                 // inside a string, after '\'
	fsStrU                   // inside a string, reading \uXXXX (num = hex left)
	fsNum                    // inside a number (num = sub-state)
	fsEnum                   // matching a fixed literal set (cand mask, pos)
	fsFreeKey                // a free object's key string (anyObjNode): any string, then ':'
	fsFreeKeyEsc             // a free key, after '\'
	fsFreeKeyU               // a free key, reading \uXXXX (num = hex left)
	fsFmt                    // inside a string held to a format (schema_format.go)
	fsVarKeyOrClose          // a variant's object states (schema_variant.go): after '{'
	fsVarKey                 // after ','
	fsVarKeyStr              // inside a key string
	fsVarColon               // after a key
	fsVarComma               // after a value
	fsTagEnum                // matching a tagged enum's literals (cand mask, pos)
	fsCStr                   // inside a string held to a strRule (schema_pattern.go): DFA state in num, runes in count
	fsCStrEsc                // a held string, after '\'
)

// number sub-states (held in frame.num while state == fsNum).
const (
	snNeg = iota
	snZero
	snInt
	snDot
	snFrac
	snExpSign
	snExpDigit
	snExp
)

func snTerminal(n int) bool { return n == snZero || n == snInt || n == snFrac || n == snExp }

type frame struct {
	n     *node
	state int
	seen  uint64 // object: properties already parsed (bit per props index); see objMasks
	cand  uint64 // tagged enum: candidate literals; object-key: candidate property names
	pos   int    // enum/key: bytes matched so far
	count int    // array: items parsed; variant: the live alternatives, low half (frame.live); enum: candidates' end
	sel   int    // object: the property index selected by the current key; enum: candidates' start
	num   int    // number sub-state; string: \u hex digits remaining; variant: the live alternatives, high half;
	// object with more than 64 properties: its slot in schemaGrammar.wide, plus one
}

// objMasks is an object's seen and candidate-key sets. An object of at most 64 properties keeps them in its frame's
// seen and cand; a larger one in a slot of schemaGrammar.wide, so a frame stays 64 bytes for the stack copy every
// mask step makes per candidate token.
type objMasks struct{ seen, cand bits256 }

// wideObject reports that n's frames keep their masks in schemaGrammar.wide.
func (n *node) wideObject() bool { return n.kind == kObject && len(n.props) > 64 }

type schemaGrammar struct {
	root  *node
	stack []frame
	wide  []objMasks // the masks of the open objects with more than 64 properties, outermost first
	done  bool       // the root value is complete (closing delimiter consumed)

	// ws counts the consecutive structural whitespace bytes just committed (see maxStructuralWS);
	// any other byte resets it. String content is not structural, so a string's own spaces never count.
	ws int

	// snapshot buffers reused by TryBytes (no per-trial allocation).
	sStack []frame
	sWide  []objMasks
	sDone  bool
	sWS    int
}

func (g *schemaGrammar) Reset() {
	g.stack = append(g.stack[:0], frame{n: g.root, state: fsValue})
	g.wide = g.wide[:0]
	g.done = false
	g.ws = 0
}

// Clone returns an independent copy at the current state. root is the immutable
// shared schema tree; the frame stack is value-copied (its *node fields point into
// that shared, read-only tree). Snapshot scratch is left fresh.
func (g *schemaGrammar) Clone() Grammar {
	c := *g
	c.stack = slices.Clone(g.stack)
	c.wide = slices.Clone(g.wide)
	c.sStack, c.sWide = nil, nil
	return &c
}

// CanEnd reports whether the committed output is a complete document: the root
// value finished, or we're sitting on a complete top-level scalar (a number or enum
// literal has no closing delimiter, so it is complete as soon as what has been
// committed is ITSELF a legal value).
//
// MAY-end, not MUST-end: `1` satisfies this and `12` is still reachable. Extension is the
// caller's business; Masker.maskID keeps any token that genuinely extends the value, so
// StopWhenComplete does not truncate a top-level number.
func (g *schemaGrammar) CanEnd() bool {
	if g.done {
		return true
	}
	if len(g.stack) != 1 {
		return false
	}
	f := &g.stack[0]
	switch {
	case f.state == fsNum && numDone(f):
		return true
	case f.state == fsEnum && g.enumTerminal(f):
		return true
	}
	return false
}

// InPlainString reports that the top frame is inside a JSON string with no pending escape,
// where a token containing no '"', '\\' or control byte is legal and leaves the state alone.
// See constrain/plainstring.go.
func (g *schemaGrammar) InPlainString() bool {
	return !g.done && len(g.stack) > 0 && g.stack[len(g.stack)-1].state == fsStr
}

// awaitsKey reports that an object key, or the brace closing an object that may still be empty, comes next.
func (g *schemaGrammar) awaitsKey() bool {
	if len(g.stack) == 0 {
		return false
	}
	switch g.stack[len(g.stack)-1].state {
	case fsObjKeyOrClose, fsObjKey, fsVarKeyOrClose, fsVarKey:
		return true
	}
	return false
}

func (g *schemaGrammar) TryBytes(bs []byte) bool {
	g.snapshot()
	ok := true
	for _, b := range bs {
		if !g.step(b) {
			ok = false
			break
		}
	}
	g.restore()
	return ok
}

func (g *schemaGrammar) Commit(bs []byte) {
	for _, b := range bs {
		g.step(b)
	}
}

func (g *schemaGrammar) snapshot() {
	g.sStack = append(g.sStack[:0], g.stack...)
	g.sWide = append(g.sWide[:0], g.wide...)
	g.sDone = g.done
	g.sWS = g.ws
}

func (g *schemaGrammar) restore() {
	g.stack = append(g.stack[:0], g.sStack...)
	g.wide = append(g.wide[:0], g.sWide...)
	g.done = g.sDone
	g.ws = g.sWS
}

// wsStep accepts one structural whitespace byte unless it would be the (maxStructuralWS+1)th in a row.
func (g *schemaGrammar) wsStep() bool {
	g.ws++
	return g.ws <= maxStructuralWS
}

// step advances over one byte, returning false if it isn't a legal next byte.
// A loop lets a lazily-completing scalar (number/enum) finish and re-feed the
// byte that ended it to the parent frame. Plain string content stays inline:
// it is most of a document's bytes.
func (g *schemaGrammar) step(b byte) bool {
	if !isWS(b) {
		g.ws = 0
	}
	for {
		if len(g.stack) == 0 {
			return isWS(b) && g.wsStep() // document complete; only (bounded) trailing whitespace
		}
		f := &g.stack[len(g.stack)-1]
		switch f.state {
		case fsValue:
			if isWS(b) {
				return g.wsStep() && g.ws <= maxValueWS
			}
			return g.dispatch(f, b)

		case fsObjKeyOrClose, fsObjKey, fsObjColon, fsObjComma:
			return g.objStep(f, b)

		case fsObjKeyStr:
			return g.keyStep(f, b)

		case fsFreeKey, fsFreeKeyEsc, fsFreeKeyU:
			return freeKeyStep(f, b)

		case fsArrValueOrClose, fsArrValue, fsArrComma:
			ok, refeed := g.arrStep(f, b)
			if refeed {
				continue // re-feed b to the new child value frame
			}
			return ok

		case fsStr:
			switch {
			case b == '"':
				g.complete()
				return true
			case b == '\\':
				f.state = fsStrEsc
				return true
			case b < 0x20:
				return false
			default:
				return true
			}

		case fsFmt, fsStrEsc, fsStrU:
			return g.strStep(f, b)

		case fsCStr, fsCStrEsc:
			return g.cstrStep(f, b)

		case fsNum:
			if numStepSchema(f, b) {
				return true
			}
			if !numDone(f) {
				return false
			}
			g.complete()
			continue // number ended; re-feed b to the parent

		case fsEnum:
			if g.enumStep(f, b) {
				return true
			}
			if !g.enumTerminal(f) {
				return false
			}
			g.complete()
			continue

		case fsVarKeyOrClose, fsVarKey, fsVarColon, fsVarComma:
			return g.varStep(f, b)

		case fsVarKeyStr:
			return g.varKeyStep(f, b)

		case fsTagEnum:
			if g.enumStep(f, b) {
				return true
			}
			if !g.tagEnumClose(f) {
				return false
			}
			continue // the literal ended; re-feed b to the variant
		}
		return false
	}
}

// objStep advances an object frame between its members: a key's opening quote, the colon, the comma or the closing brace.
func (g *schemaGrammar) objStep(f *frame, b byte) bool {
	if isWS(b) {
		return g.wsStep()
	}
	switch {
	case b == '}' && (f.state == fsObjKeyOrClose || f.state == fsObjComma):
		if !g.objCanClose(f) {
			return false
		}
		g.complete()
		return true
	case b == '"' && (f.state == fsObjKeyOrClose || f.state == fsObjKey) && (f.n.free || g.objHasUnseen(f)):
		g.enterKey(f)
		return true
	case b == ',' && f.state == fsObjComma && (f.n.free || g.objHasUnseen(f)):
		f.state = fsObjKey
		return true
	case b == ':' && f.state == fsObjColon:
		child := anyNode
		if !f.n.free {
			child = f.n.props[f.sel].schema
		}
		f.state = fsObjComma
		g.push(child)
		return true
	}
	return false
}

// freeKeyStep advances a free object's key string (anyObjNode): any JSON string, then the colon state.
func freeKeyStep(f *frame, b byte) bool {
	switch f.state {
	case fsFreeKey:
		switch {
		case b == '"':
			f.state = fsObjColon
		case b == '\\':
			f.state = fsFreeKeyEsc
		case b < 0x20:
			return false
		}
		return true
	case fsFreeKeyEsc:
		switch b {
		case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			f.state = fsFreeKey
			return true
		case 'u':
			f.state, f.num = fsFreeKeyU, 4
			return true
		}
		return false
	}
	if !isHex(b) { // fsFreeKeyU
		return false
	}
	if f.num--; f.num == 0 {
		f.state = fsFreeKey
	}
	return true
}

// arrStep advances an array frame between its items. refeed reports that it pushed the next item's frame, which b begins;
// the caller feeds b again, to that frame.
func (g *schemaGrammar) arrStep(f *frame, b byte) (ok, refeed bool) {
	if isWS(b) {
		return g.wsStep(), false
	}
	if b == ']' && f.state != fsArrValue {
		if f.count < f.n.minItems {
			return false, false
		}
		g.complete()
		return true, false
	}
	if f.state == fsArrComma {
		if b == ',' && (f.n.maxItems < 0 || f.count < f.n.maxItems) {
			f.state = fsArrValue
			return true, false
		}
		return false, false
	}
	if f.n.maxItems >= 0 && f.count >= f.n.maxItems {
		return false, false
	}
	f.state = fsArrComma
	f.count++
	g.push(f.n.items)
	return true, true
}

// strStep advances a string frame held to a format, or one inside an escape.
func (g *schemaGrammar) strStep(f *frame, b byte) bool {
	switch f.state {
	case fsFmt:
		if b == '"' {
			if !fmtTerminal(f) {
				return false
			}
			g.complete()
			return true
		}
		return fmtStep(f, b)
	case fsStrEsc:
		switch b {
		case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			f.state = fsStr
			return true
		case 'u':
			f.state, f.num = fsStrU, 4
			return true
		}
		return false
	}
	if !isHex(b) { // fsStrU
		return false
	}
	f.num--
	if f.num == 0 {
		f.state = fsStr
	}
	return true
}

// dispatch picks the concrete shape on the first byte of a pending value.
func (g *schemaGrammar) dispatch(f *frame, b byte) bool {
	switch f.n.kind {
	case kObject:
		if b == '{' {
			if f.n.wideObject() {
				g.wide = append(g.wide, objMasks{})
				f.num = len(g.wide)
			}
			f.state = fsObjKeyOrClose
			return true
		}
	case kArray:
		if b == '[' {
			f.state = fsArrValueOrClose
			return true
		}
	case kString:
		if b == '"' {
			f.state = fsStr
			if f.n.str != nil {
				f.state = fsCStr
				cstr{st: dfaStart}.store(f)
				return true
			}
			if f.n.format != fmtNone {
				f.state = fsFmt
				fmtStart(f)
			}
			return true
		}
	case kNumber:
		if numStartSchema(f, b) {
			f.state = fsNum
			return true
		}
	case kAny: // the first byte picks the shape, and the frame continues as that shape
		if (b == '{' || b == '[') && len(g.stack) > maxSchemaDepth {
			return false // free nesting is bounded as a schema's is: deeper output would make each mask step's stack copy unbounded
		}
		switch {
		case b == '{':
			f.n = anyObjNode
		case b == '[':
			f.n = anyArrNode
		case b == '"':
			f.n = anyStrNode
		case b == 't' || b == 'f' || b == 'n':
			f.n = anyLitNode
		default:
			f.n = anyNumNode
		}
		return g.dispatch(f, b)
	case kEnum:
		if lo, hi := narrowEnum(f.n.enum, 0, len(f.n.enum), 0, b); lo < hi {
			f.sel, f.count, f.pos, f.state = lo, hi, 1, fsEnum
			return true
		}
	case kUnion: // no two alternatives begin with the same byte, and the frame continues as the one b begins
		u := f.n
		for i, alt := range u.alts {
			if u.tags != nil && u.tags[i]&g.enclosingLive() == 0 {
				continue // it belongs to alternatives of the enclosing variant that are no longer live
			}
			f.n = alt
			if g.dispatch(f, b) {
				if u.tags != nil {
					g.narrowEnclosing(u.tags[i])
				}
				return true
			}
		}
		f.n = u
	case kVariant:
		return g.variantOpen(f, b)
	case kTagEnum:
		return g.tagEnumOpen(f, b)
	}
	return false
}

// complete pops the finished top frame; emptying the stack means the whole
// document is done. Parent frames were advanced to their post-value state before
// their child was pushed, so the parent resumes correctly.
func (g *schemaGrammar) complete() {
	if f := &g.stack[len(g.stack)-1]; f.n.wideObject() {
		g.wide = g.wide[:f.num-1]
	}
	g.stack = g.stack[:len(g.stack)-1]
	if len(g.stack) == 0 {
		g.done = true
	}
}

func (g *schemaGrammar) push(n *node) {
	g.stack = append(g.stack, frame{n: n, state: fsValue})
}

// masks is f's object masks, wherever the frame keeps them.
func (g *schemaGrammar) masks(f *frame) objMasks {
	if f.n.wideObject() {
		return g.wide[f.num-1]
	}
	return objMasks{bits256{f.seen}, bits256{f.cand}}
}

func (g *schemaGrammar) setMasks(f *frame, m objMasks) {
	if f.n.wideObject() {
		g.wide[f.num-1] = m
		return
	}
	f.seen, f.cand = m.seen[0], m.cand[0]
}

func (g *schemaGrammar) objCanClose(f *frame) bool {
	return f.n.requiredMask.andNot(g.masks(f).seen).isZero()
}

// objHasUnseen reports whether any declared property hasn't been parsed yet — so
// a key (or the comma before one) is only allowed while there's room for it.
func (g *schemaGrammar) objHasUnseen(f *frame) bool {
	return !firstN(len(f.n.props)).andNot(g.masks(f).seen).isZero()
}

// enterKey begins matching an object key against the property names not yet seen.
func (g *schemaGrammar) enterKey(f *frame) {
	if f.n.free {
		f.state = fsFreeKey
		return
	}
	m := g.masks(f)
	m.cand = firstN(len(f.n.props)).andNot(m.seen)
	g.setMasks(f, m)
	f.pos = 0
	f.state = fsObjKeyStr
}

// keyStep matches one byte of an object key against the candidate property
// names; on the closing quote it selects a fully-matched, unseen property.
func (g *schemaGrammar) keyStep(f *frame, b byte) bool {
	if f.n.kind == kVariant {
		return keyStep64(f, b)
	}
	m := g.masks(f)
	switch {
	case b == '"':
		for i := range f.n.props {
			if m.cand.has(i) && len(f.n.props[i].name) == f.pos {
				f.sel = i
				m.seen = m.seen.with(i)
				g.setMasks(f, m)
				f.state = fsObjColon
				return true
			}
		}
		return false
	case b == '\\' || b < 0x20:
		return false // simple key names only (no escapes) — the supported subset
	default:
		var next bits256
		m.cand.each(func(i int) {
			if name := f.n.props[i].name; len(name) > f.pos && name[f.pos] == b {
				next = next.with(i)
			}
		})
		if next.isZero() {
			return false
		}
		m.cand, f.pos = next, f.pos+1
		g.setMasks(f, m)
		return true
	}
}

// keyStep64 narrows a variant's candidate keys, which its frame's cand holds (a variant declares at most 64), by one
// byte of a key.
func keyStep64(f *frame, b byte) bool {
	if b == '\\' || b < 0x20 {
		return false
	}
	var next uint64
	for c := f.cand; c != 0; c &= c - 1 {
		i := bits.TrailingZeros64(c)
		if name := f.n.props[i].name; len(name) > f.pos && name[f.pos] == b {
			next |= 1 << uint(i)
		}
	}
	if next == 0 {
		return false
	}
	f.cand, f.pos = next, f.pos+1
	return true
}

// enumStep advances the candidate literals by one byte; false if none extend. A kEnum's candidates are the range
// enum[sel:count] of its sorted literals, a tagged enum's the set cand.
func (g *schemaGrammar) enumStep(f *frame, b byte) bool {
	if f.n.kind == kEnum {
		lo, hi := narrowEnum(f.n.enum, f.sel, f.count, f.pos, b)
		if lo == hi {
			return false
		}
		f.sel, f.count, f.pos = lo, hi, f.pos+1
		return true
	}
	var next uint64
	for c := f.cand; c != 0; c &= c - 1 {
		i := bits.TrailingZeros64(c)
		if e := f.n.enum[i]; len(e) > f.pos && e[f.pos] == b {
			next |= 1 << uint(i)
		}
	}
	if next == 0 {
		return false
	}
	f.cand, f.pos = next, f.pos+1
	return true
}

// narrowEnum is the range of sorted literals in lits[lo:hi], all sharing their first pos bytes, whose next byte is b.
func narrowEnum(lits [][]byte, lo, hi, pos int, b byte) (int, int) {
	key := func(i int) int { // a literal that ends at pos sorts first, as -1
		if len(lits[i]) <= pos {
			return -1
		}
		return int(lits[i][pos])
	}
	first := lo + sort.Search(hi-lo, func(i int) bool { return key(lo+i) >= int(b) })
	last := first + sort.Search(hi-first, func(i int) bool { return key(first+i) > int(b) })
	return first, last
}

// enumTerminal reports whether a candidate literal is exactly matched (so the
// value is complete). A kEnum's range starts with such a literal when it holds one.
func (g *schemaGrammar) enumTerminal(f *frame) bool {
	if f.n.kind == kEnum {
		return f.sel < f.count && len(f.n.enum[f.sel]) == f.pos
	}
	for c := f.cand; c != 0; c &= c - 1 {
		if len(f.n.enum[bits.TrailingZeros64(c)]) == f.pos {
			return true
		}
	}
	return false
}

// numStartSchema sets the initial number sub-state from the first byte.
func numStartSchema(f *frame, b byte) bool {
	switch {
	case b == '-':
		if f.n.nonNeg {
			return false // minimum:0 — an unsigned field cannot open with a sign
		}
		f.num = snNeg
	case b == '0':
		f.num = snZero
	case b >= '1' && b <= '9':
		f.num = snInt
	default:
		return false
	}
	return f.n.bounds == nil || boundStart(f, b)
}

// numStepSchema advances the number sub-state if b continues it, and a bounded number only while a value inside its
// range is still ahead. Refused, the frame is as it was.
func numStepSchema(f *frame, b byte) bool {
	was := f.num
	if !numStepPlain(f, b) {
		return false
	}
	if f.n.bounds != nil && !boundDigit(f, b) {
		f.num = was
		return false
	}
	return true
}

// numStepPlain advances the number sub-state if b continues it. intOnly nodes
// reject the fraction/exponent transitions, so only integers are accepted.
func numStepPlain(f *frame, b byte) bool {
	d := b >= '0' && b <= '9'
	frac := !f.n.intOnly
	switch f.num {
	case snNeg:
		if b == '0' {
			f.num = snZero
			return true
		}
		if b >= '1' && b <= '9' {
			f.num = snInt
			return true
		}
	case snZero:
		if frac && b == '.' {
			f.num = snDot
			return true
		}
		if frac && (b == 'e' || b == 'E') {
			f.num = snExpSign
			return true
		}
	case snInt:
		if d {
			return true
		}
		if frac && b == '.' {
			f.num = snDot
			return true
		}
		if frac && (b == 'e' || b == 'E') {
			f.num = snExpSign
			return true
		}
	case snDot:
		if d {
			f.num = snFrac
			return true
		}
	case snFrac:
		if d {
			return true
		}
		if b == 'e' || b == 'E' {
			f.num = snExpSign
			return true
		}
	case snExpSign:
		if b == '+' || b == '-' {
			f.num = snExpDigit
			return true
		}
		if d {
			f.num = snExp
			return true
		}
	case snExpDigit:
		if d {
			f.num = snExp
			return true
		}
	case snExp:
		if d {
			return true
		}
	}
	return false
}
