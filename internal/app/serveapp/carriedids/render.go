package carriedids

import (
	"crypto/sha256"
	"encoding/hex"
	"maps"
	"slices"
	"strings"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/codec"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Check is what verifying one request's carriers needs: the server's key, the identity a blob must name, the request's
// namespace, and the carrier of each assistant turn that has one (by turn index).
type Check struct {
	Key      *Key
	Model    string
	NS       string
	Carriers map[int]*Carrier
}

// Identity names the model and tokenizer a blob is minted for: a hash of the tokenizer's vocabulary (every id's surface
// and whether it is an added token) and of the weights' identity (the fingerprint less its mtime, so a copy of the same file
// on another server matches, and the adapter).
func Identity(tk *tokenizer.Tokenizer, fp string) string {
	h := sha256.New()
	if tk != nil {
		for id := range tk.Size() {
			if tk.IsAdded(id) {
				h.Write([]byte{1})
			} else {
				h.Write([]byte{0})
			}
			h.Write(tk.TokenText(id))
			h.Write([]byte{0xff})
		}
	}
	baseFP, adapter, _ := strings.Cut(fp, "+adapter:")
	if f := strings.Split(baseFP, "|"); len(f) == 4 { // name|size|mtime|quant
		baseFP = f[0] + "|" + f[1] + "|" + f[3]
	}
	h.Write([]byte("\x00" + baseFP + "\x00" + adapter))
	return hex.EncodeToString(h.Sum(nil)[:16])
}

// PromptEncoding is the result of EncodePromptCached: the encoded prompt token IDs, the client-carrier Outcome, and
// Prefix for encoding a leading segment prefix using the same substituted regions (for recurrent message boundaries).
type PromptEncoding struct {
	IDs     []int
	Outcome Outcome
	tk      *tokenizer.Tokenizer
	pl      *segPlan
	regs    []region
}

// Prefix encodes the first segCount segments of the prompt using the same substituted regions that produced IDs.
// It returns (nil, nil) when no regions were substituted so the caller can use its plain segment encoder.
func (e *PromptEncoding) Prefix(segCount int) ([]int, error) {
	if e == nil || e.pl == nil || len(e.regs) == 0 || segCount <= 0 || segCount > len(e.pl.segs) {
		return nil, nil
	}
	limit := e.pl.starts[segCount]
	var kept []region
	for _, r := range e.regs {
		if r.b <= limit {
			kept = append(kept, r)
		}
	}
	if len(kept) == 0 {
		return nil, nil
	}
	return encodeRegionsUpTo(e.tk, e.pl, kept, limit)
}

// EncodePrompt renders and tokenizes a prompt as the generation routes do: RenderToolsSegments when tools are given, else
// RenderSegments, then EncodeSegments (calling rawFallback when tm is nil). With a check, each assistant turn that carries a
// verified blob whose ids decode exactly to the turn's text as rendered is tokenized as those ids; every other turn, and
// every byte outside the carried regions, is tokenized exactly as without the check.
func EncodePrompt(tk *tokenizer.Tokenizer, tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, ck *Check, rawFallback func() ([]int, error)) ([]int, Outcome, error) {
	enc, err := EncodePromptCached(tk, tm, system, turns, tools, ck, "", nil, rawFallback)
	if err != nil {
		return nil, enc.Outcome, err
	}
	return enc.IDs, enc.Outcome, nil
}

// EncodePromptCached is EncodePrompt with an optional server-side ReplyCache for namespace ns: any assistant turn without
// a client carrier whose rendered text and preceding token prefix match a cached reply that spelled a special token out
// as plain text reuses the model's generated IDs.
func EncodePromptCached(tk *tokenizer.Tokenizer, tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, ck *Check, ns string, cache *ReplyCache, rawFallback func() ([]int, error)) (*PromptEncoding, error) {
	res := &PromptEncoding{}
	if tm == nil {
		if ck != nil {
			for _, k := range sortedKeys(ck.Carriers) {
				res.Outcome.Note(ck.ReasonBeforeRender(ck.Carriers[k], ReasonSpecial))
			}
		}
		ids, err := rawFallback()
		res.IDs = ids
		return res, err
	}
	if err := tm.CheckTurns(turns); err != nil {
		return res, err
	}
	render := func(turns []chat.Turn) []chat.Segment { return codec.Segments(tm, system, turns, tools) }
	segs := render(turns)
	if ck == nil && cache.Empty() {
		ids, err := codec.Encode(tk, segs)
		res.IDs = ids
		return res, err
	}
	pl := newSegPlan(segs)
	fm := NewFormat(tm)
	carried := map[int]region{}
	carriedTurn := map[int]bool{}
	if ck != nil {
		lastEnd := 0
		for _, k := range sortedKeys(ck.Carriers) {
			carriedTurn[k] = true
			reason, reg := turnRegion(tk, ck, ck.Carriers[k], k, turns, render, pl, fm)
			if reason == "" && reg.a < lastEnd {
				reason = ReasonDecode // two carriers claim the same bytes; cannot happen for turns rendered in order
			}
			res.Outcome.Note(reason)
			if reason == "" {
				carried[k] = reg
				lastEnd = reg.b
				if reg.formatted {
					res.Outcome.Formatted++
				}
			}
		}
	}
	entries := cache.snapshot(ns)
	if len(entries) == 0 {
		var regs []region
		if ck != nil {
			for _, k := range sortedKeys(ck.Carriers) {
				if reg, ok := carried[k]; ok {
					regs = append(regs, reg)
				}
			}
		}
		ids, err := encodeRegionsUpTo(tk, pl, regs, len(pl.text))
		res.IDs, res.tk, res.pl, res.regs = ids, tk, pl, regs
		return res, err
	}

	var outIDs []int
	var regs []region
	pos := 0
	var lead *chat.Segment
	for k := range turns {
		if reg, ok := carried[k]; ok {
			segIDs, err := encodeStretch(tk, pl, pos, reg.a, lead)
			if err != nil {
				return res, err
			}
			outIDs = append(outIDs, segIDs...)
			outIDs = append(outIDs, reg.ids...)
			regs = append(regs, reg)
			pos, lead = reg.b, nextLead(tk, pl, reg)
			continue
		}
		if carriedTurn[k] || turns[k].Role != "assistant" {
			continue
		}
		p, sfx, segMin, segMax, changed := turnDiffBounds(k, turns, render, pl)
		if !changed {
			continue
		}
		matched, segIDs, reg, err := matchCachedReply(tk, pl, fm, p, sfx, segMin, segMax, pos, lead, outIDs, entries)
		if err != nil {
			return res, err
		}
		if matched {
			outIDs = append(outIDs, segIDs...)
			outIDs = append(outIDs, reg.ids...)
			regs = append(regs, reg)
			pos, lead = reg.b, nextLead(tk, pl, reg)
		}
	}
	tail, err := encodeStretch(tk, pl, pos, len(pl.text), lead)
	if err != nil {
		return res, err
	}
	outIDs = append(outIDs, tail...)
	res.IDs, res.tk, res.pl, res.regs = outIDs, tk, pl, regs
	return res, nil
}

func sortedKeys(m map[int]*Carrier) []int {
	return slices.Sorted(maps.Keys(m))
}

// ReasonBeforeRender is the reason a carrier fails before its ids are compared with the rendered turn ("" when it passes
// these checks); otherwise is returned when it passes them, for a caller that cannot compare.
func (ck *Check) ReasonBeforeRender(c *Carrier, otherwise string) string {
	if c.Reason != "" {
		return c.Reason
	}
	b := c.Blob
	switch {
	case b.KeyID != ck.Key.ID:
		return ReasonKey
	case !ck.Key.VerifyMAC(b):
		return ReasonMAC
	case b.Model != ck.Model:
		return ReasonModel
	case b.NS != ck.NS:
		return ReasonNS
	}
	return otherwise
}

// segPlan is a rendered prompt's text and where each segment starts in it (starts[len(segs)] is the text's length).
type segPlan struct {
	segs   []chat.Segment
	text   string
	starts []int
}

func newSegPlan(segs []chat.Segment) *segPlan {
	var b strings.Builder
	starts := make([]int, 0, len(segs)+1)
	for _, s := range segs {
		starts = append(starts, b.Len())
		b.WriteString(s.Text)
	}
	starts = append(starts, b.Len())
	return &segPlan{segs: segs, text: b.String(), starts: starts}
}

// segAt is the segment holding byte x (x < len(text)).
func (p *segPlan) segAt(x int) int {
	i, _ := slices.BinarySearch(p.starts[1:], x+1)
	return i
}

// piece is one special id or one run of ordinary ids, as text.
type piece struct {
	special bool
	text    string
}

// region is a byte range of the rendered text whose tokens are carried ids. formatted marks a range whose rendered bytes
// differ from the ids' text in template-owned formatting only (Format), carrying text and at so TokenOffsets maps each
// token's decoded bytes monotonically into the rendered prompt.
type region struct {
	a, b      int
	ids       []int
	formatted bool
	text      string
	at        []int
}

// pieces splits ids at their marker ids (tokenizer.IsMarker: the added ids a content segment never produces) and decodes
// each run between them; ok is false when an id is out of the vocabulary or a run does not decode.
func pieces(tk *tokenizer.Tokenizer, ids []int) (ps []piece, ok bool) {
	n := tk.Size()
	for i := 0; i < len(ids); {
		if ids[i] < 0 || ids[i] >= n {
			return nil, false
		}
		if tk.IsMarker(ids[i]) {
			ps = append(ps, piece{special: true, text: string(tk.TokenText(ids[i]))})
			i++
			continue
		}
		j := i
		for j < len(ids) && ids[j] >= 0 && ids[j] < n && !tk.IsMarker(ids[j]) {
			j++
		}
		s, err := tk.DecodeContinuation(ids[i:j])
		if err != nil {
			return nil, false
		}
		ps = append(ps, piece{text: s})
		i = j
	}
	return ps, true
}

// aligned reports whether pieces laid down from byte a of the rendered text put each special id exactly on a special segment
// and every run inside text that is not special.
func (p *segPlan) aligned(a int, ps []piece) bool {
	return p.alignedSpan(a, 0, 0, ps)
}

// alignedReply is aligned for a verified ReplyCache entry: ordinary runs may cover template special segments strictly
// inside [minSp, maxSp) (the assistant turn's own diff span), never outside it (such as turn markers).
func (p *segPlan) alignedReply(a, minSp, maxSp int, ps []piece) bool {
	return p.alignedSpan(a, minSp, maxSp, ps)
}

func (p *segPlan) alignedSpan(a, minSp, maxSp int, ps []piece) bool {
	x := a
	for _, pc := range ps {
		end := x + len(pc.text)
		if pc.special {
			i := p.segAt(x)
			if p.starts[i] != x || p.starts[i+1] != end || !p.segs[i].Special {
				return false
			}
		} else if end > x {
			for i := p.segAt(x); i < len(p.segs) && p.starts[i] < end; i++ {
				if p.segs[i].Special && !(minSp < maxSp && p.starts[i] >= minSp && p.starts[i+1] <= maxSp) {
					return false
				}
			}
		}
		x = end
	}
	return true
}

// turnDiffBounds renders turns with turn k's content, reasoning, and tool calls emptied and returns the byte-level
// common prefix p and suffix sfx, plus the segment-level interior span [segMin, segMax) of segments that belong to
// turn k (excluding unchanged framing segments such as <|im_start|> and <|im_end|>).
func turnDiffBounds(k int, turns []chat.Turn, render func([]chat.Turn) []chat.Segment, pl *segPlan) (p, sfx, segMin, segMax int, changed bool) {
	empty := slices.Clone(turns)
	empty[k].Content, empty[k].Reasoning, empty[k].ToolCalls = "", "", nil
	eSegs := render(empty)
	T := pl.text
	E := newSegPlan(eSegs).text
	if T == E {
		return 0, 0, 0, 0, false
	}
	for p < len(T) && p < len(E) && T[p] == E[p] {
		p++
	}
	for sfx < len(T) && sfx < len(E) && T[len(T)-1-sfx] == E[len(E)-1-sfx] {
		sfx++
	}
	si := 0
	for si < len(pl.segs) && si < len(eSegs) && pl.segs[si] == eSegs[si] {
		si++
	}
	sj := 0
	for sj < len(pl.segs)-si && sj < len(eSegs)-si && pl.segs[len(pl.segs)-1-sj] == eSegs[len(eSegs)-1-sj] {
		sj++
	}
	return p, sfx, pl.starts[si], pl.starts[len(pl.segs)-sj], true
}

// matchCachedReply searches entries (most recent first) for a cached reply whose decoded text covers through the end
// of turn k's diff range at or after pos, aligns with the template's special segments (permitting spelled-out special
// tokens only within turn k's interior segment span [segMin, segMax)), and whose preceding token prefix hash matches
// outIDs + stretch(pos, a). The reply may start after p when the previous prompt opened a generation block (such as
// "<think>\n") that emptying the turn removed.
func matchCachedReply(tk *tokenizer.Tokenizer, pl *segPlan, fm Format, p, sfx, segMin, segMax, pos int, lead *chat.Segment, outIDs []int, entries []cachedReply) (bool, []int, region, error) {
	T := pl.text
	turnEnd := len(T) - sfx
	tryCandidate := func(a, end int, e cachedReply) (bool, []int, region, error) {
		if a < pos || a >= turnEnd || end < turnEnd || end > len(T) {
			return false, nil, region{}, nil
		}
		segIDs, err := encodeStretch(tk, pl, pos, a, lead)
		if err != nil {
			return false, nil, region{}, err
		}
		if sumIDs(outIDs, segIDs) != e.prefixHash {
			return false, nil, region{}, nil
		}
		return true, segIDs, region{a: a, b: end, ids: e.ids}, nil
	}
	for _, e := range entries {
		D := e.text
		if len(D) == 0 || len(D) > len(T)-pos {
			continue
		}
		// Exact text matches ending at or past turnEnd apply only to entries with spelled-out special tokens;
		// un-spelled entries whose bytes match the template verbatim keep ordinary BPE splits under -carry-ids.
		if e.spelled {
			startFrom := max(pos, p-len(D)+1)
			maxStart := min(turnEnd-1, len(T)-len(D))
			for from := startFrom; from <= maxStart; {
				i := strings.Index(T[from:], D)
				if i < 0 {
					break
				}
				a := from + i
				if a > maxStart {
					break
				}
				end := a + len(D)
				if end >= turnEnd && pl.alignedReply(a, segMin, segMax, e.ps) {
					ok, segIDs, reg, err := tryCandidate(a, end, e)
					if err != nil || ok {
						return ok, segIDs, reg, err
					}
				}
				from = a + 1
			}
		}
		// Template-owned formatting alignment (JSON whitespace/HTML escapes in tool calls, newlines next to delimiters).
		for a := min(turnEnd-1, len(T)); a >= max(pos, p-len(D)); a-- {
			end, at, differs, ok := fm.Align(D, T[a:])
			if !ok || !differs {
				continue
			}
			end += a
			if end < turnEnd {
				continue
			}
			for i := range at {
				at[i] += a
			}
			aligned := false
			if e.spelled {
				aligned = pl.alignedReplyAt(at, segMin, segMax, e.ps)
			} else {
				aligned = pl.alignedAt(at, e.ps)
			}
			if aligned {
				hit, segIDs, reg, err := tryCandidate(a, end, e)
				if err != nil {
					return false, nil, region{}, err
				}
				if hit {
					reg.formatted, reg.text, reg.at = true, D, at
					return true, segIDs, reg, nil
				}
			}
		}
	}
	return false, nil, region{}, nil
}

// turnRegion decides whether turn k uses its carried ids, and where they go. The turn's rendered bytes are located by rendering
// the conversation once more with the turn's content, reasoning and calls emptied: the range where the two texts differ lies
// inside the turn's generated part. The ids must decode to a run of the rendered text that covers that range (all of it for a
// whole-turn blob, its start for a reasoning-only one) and line up with the template's special tokens, or differ from such a
// run only by fm's template-owned formatting, in which case the ids replace the run.
func turnRegion(tk *tokenizer.Tokenizer, ck *Check, c *Carrier, k int, turns []chat.Turn, render func([]chat.Turn) []chat.Segment, pl *segPlan, fm Format) (string, region) {
	if r := ck.ReasonBeforeRender(c, ""); r != "" {
		return r, region{}
	}
	b := c.Blob
	ps, ok := pieces(tk, b.IDs)
	if !ok || len(ps) == 0 {
		return ReasonDecode, region{}
	}
	var d strings.Builder
	for _, pc := range ps {
		d.WriteString(pc.text)
	}
	D := d.String()
	T := pl.text
	empty := slices.Clone(turns)
	empty[k].Content, empty[k].Reasoning, empty[k].ToolCalls = "", "", nil
	E := newSegPlan(render(empty)).text
	// p: the bytes before it are the same in both renders; sfx: the bytes after len(T)-sfx are. The two can claim the same
	// byte (an insertion next to an equal byte), so each is measured on its own and a range of T holds every difference when
	// it starts at or before p and ends at or after len(T)-sfx, with what it leaves outside fitting in E.
	p := 0
	for p < len(T) && p < len(E) && T[p] == E[p] {
		p++
	}
	sfx := 0
	for sfx < len(T) && sfx < len(E) && T[len(T)-1-sfx] == E[len(E)-1-sfx] {
		sfx++
	}
	textHit, found, n := false, region{}, 0
	for from := 0; from <= len(T)-len(D); {
		i := strings.Index(T[from:], D)
		if i < 0 {
			break
		}
		a := from + i
		end := a + len(D)
		covers := T != E && a <= p && end > p
		if b.Whole {
			covers = covers && len(T)-end <= sfx && a+len(T)-end <= len(E)
		}
		if covers {
			textHit = true
			if pl.aligned(a, ps) {
				found, n = region{a: a, b: end, ids: b.IDs}, n+1
			}
		}
		from = a + 1
	}
	switch {
	case n == 1:
		return "", found
	case n > 1:
		return ReasonDecode, region{} // the turn's text occurs twice over its own range: no single place to put the ids
	case textHit:
		return ReasonSpecial, region{}
	}
	if turns[k].Reasoning != "" {
		noR := slices.Clone(turns)
		noR[k].Reasoning = ""
		if newSegPlan(render(noR)).text == T {
			return ReasonHistory, region{}
		}
	}
	formatOnly, fmtHit := false, false
	n = 0
	for a := min(p, len(T)); a >= max(0, p-len(D)); a-- {
		end, at, differs, ok := fm.Align(D, T[a:])
		if !ok || !differs {
			continue
		}
		formatOnly = true
		end += a
		for i := range at {
			at[i] += a
		}
		covers := T != E && a <= p && end > p
		if b.Whole {
			covers = covers && len(T)-end <= sfx && a+len(T)-end <= len(E)
		}
		if covers {
			fmtHit = true
			if pl.alignedAt(at, ps) {
				found, n = region{a: a, b: end, ids: b.IDs, formatted: true, text: D, at: at}, n+1
			}
		}
	}
	switch {
	case n == 1:
		return "", found
	case n == 0 && fmtHit:
		return ReasonSpecial, region{} // as for an exact match: the turn's run is found, its special ids are not the template's
	case formatOnly:
		return ReasonTemplate, region{} // the difference is template-owned, but no single run of the render takes the ids
	}
	return ReasonDecode, region{}
}

func nextLead(tk *tokenizer.Tokenizer, pl *segPlan, r region) *chat.Segment {
	if r.b <= 0 || len(r.ids) == 0 || !tk.IsMarker(r.ids[len(r.ids)-1]) {
		return nil
	}
	if i := pl.segAt(r.b - 1); pl.starts[i+1] == r.b && pl.segs[i].Special {
		return &pl.segs[i]
	}
	return nil
}

func encodeStretch(tk *tokenizer.Tokenizer, pl *segPlan, x, y int, lead *chat.Segment) ([]int, error) {
	var part []chat.Segment
	if lead != nil {
		part = append(part, *lead)
	}
	if x < y {
		for i := pl.segAt(x); i < len(pl.segs) && pl.starts[i] < y; i++ {
			s := pl.segs[i]
			lo, hi := max(x, pl.starts[i]), min(y, pl.starts[i+1])
			if lo < hi {
				part = append(part, chat.Segment{Text: pl.text[lo:hi], Special: s.Special})
			}
		}
	}
	ids, err := tk.EncodeSegments(part, false)
	if err != nil {
		return nil, err
	}
	if lead != nil {
		one, err := tk.EncodeSegments([]chat.Segment{*lead}, false)
		if err != nil {
			return nil, err
		}
		ids = ids[len(one):]
	}
	return ids, nil
}

// encodeRegionsUpTo tokenizes pl.text[:limit] with each region's ids in place of its bytes. Text between regions is
// tokenized as EncodeSegments tokenizes it, a segment cut by a region's edge as text of its own; after a region that ends on
// a marker token, that token leads the next stretch, so a token that swallows the whitespace after it still does.
func encodeRegionsUpTo(tk *tokenizer.Tokenizer, pl *segPlan, regs []region, limit int) ([]int, error) {
	var out []int
	pos := 0
	var lead *chat.Segment
	for _, r := range regs {
		segIDs, err := encodeStretch(tk, pl, pos, r.a, lead)
		if err != nil {
			return nil, err
		}
		out = append(out, segIDs...)
		out = append(out, r.ids...)
		pos, lead = r.b, nextLead(tk, pl, r)
	}
	tail, err := encodeStretch(tk, pl, pos, limit, lead)
	if err != nil {
		return nil, err
	}
	out = append(out, tail...)
	return out, nil
}
