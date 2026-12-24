package tokenizer

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// EncodeSegmentsWithOffsets tokenizes segs identically to EncodeSegments while returning,
// for every emitted token id, its half-open byte range [lo, hi) inside the concatenated
// text of segs. A synthetic leading BOS token when addBOS is true carries span [0, 0).
func (t *Tokenizer) EncodeSegmentsWithOffsets(segs []Segment, addBOS bool) ([]int, [][2]int, error) {
	var out []int
	var spans [][2]int
	if addBOS && t.special.BOS >= 0 {
		out = append(out, int(t.special.BOS))
		spans = append(spans, [2]int{0, 0})
	}
	stripNext := false
	pos := 0
	for _, s := range segs {
		segStart := pos
		text := s.Text
		atStart := pos == 0
		pos += len(text)
		trimmed := 0
		if stripNext {
			text = strings.TrimLeftFunc(text, unicode.IsSpace)
			trimmed = len(s.Text) - len(text)
		}
		ids, err := t.encodeAt(text, false, s.Special, atStart)
		if err != nil {
			return nil, nil, err
		}
		out = append(out, ids...)
		segSpans := t.alignSegmentIDs(ids, text, segStart+trimmed, s.Special, atStart)
		spans = append(spans, segSpans...)
		stripNext = t.endsInRstrip(text, t.trieFor(s.Special)) || stripNext && text == ""
	}
	return out, spans, nil
}

// AlignIDsToText maps pre-tokenized ids onto half-open byte intervals [baseOffset+lo, baseOffset+hi)
// of text, tolerating synthetic SentencePiece leading-space insertion, NFC normalization, and
// optional whitespace differences in carried formatted regions.
func (t *Tokenizer) AlignIDsToText(ids []int, text string, baseOffset int, atStart bool) [][2]int {
	return t.alignSegmentIDs(ids, text, baseOffset, true, atStart)
}

func (t *Tokenizer) alignSegmentIDs(ids []int, text string, baseOffset int, parseSpecial, atStart bool) [][2]int {
	spans := make([][2]int, len(ids))
	cur := 0
	n := len(text)
	for i, id := range ids {
		if cur >= n {
			spans[i] = [2]int{baseOffset + n, baseOffset + n}
			continue
		}
		tb := t.TokenText(id)
		if len(tb) == 0 {
			spans[i] = [2]int{baseOffset + cur, baseOffset + cur}
			continue
		}
		// SentencePiece / Metaspace dummy-prefix space does not consume a byte of text when text did not open with a space.
		if t.mode != modeByteLevel && (t.prependSpace || t.metaspace != metaspace{}) && tb[0] == ' ' && text[cur] != ' ' && (atStart && cur == 0 || t.prependSpace) {
			tb = tb[1:]
			if len(tb) == 0 {
				spans[i] = [2]int{baseOffset + cur, baseOffset + cur}
				continue
			}
		}

		// Exact byte match at cur (all byte-level BPE pieces, ASCII, special markers, and unnormalized UTF-8).
		if cur+len(tb) <= n && text[cur:cur+len(tb)] == string(tb) {
			hi := cur + len(tb)
			spans[i] = [2]int{baseOffset + cur, baseOffset + hi}
			if parseSpecial && t.rstrip[int32(id)] {
				cur = t.afterAdded(text, int32(id), hi)
			} else {
				cur = hi
			}
			continue
		}

		// Unicode normalization (e.g. Qwen NFC): advance whole UTF-8 runes in text until the normalized slice covers tb.
		if t.normOn {
			end := cur
			var acc int
			for end < n && acc < len(tb) {
				_, sz := utf8.DecodeRuneInString(text[end:])
				if sz <= 0 {
					sz = 1
				}
				end += sz
				acc = len(t.normForm.String(text[cur:end]))
			}
			spans[i] = [2]int{baseOffset + cur, baseOffset + end}
			cur = end
			continue
		}

		// Formatted carried-ID fallback: skip non-matching JSON whitespace between template and generated tokens.
		wsCur := cur
		for wsCur < n && isASCIIWS(text[wsCur]) && !isASCIIWS(tb[0]) {
			wsCur++
		}
		tbTrim := tb
		for len(tbTrim) > 0 && isASCIIWS(tbTrim[0]) && (wsCur >= n || !isASCIIWS(text[wsCur])) {
			tbTrim = tbTrim[1:]
		}
		if len(tbTrim) == 0 {
			spans[i] = [2]int{baseOffset + cur, baseOffset + wsCur}
			cur = wsCur
			continue
		}
		if wsCur+len(tbTrim) <= n && text[wsCur:wsCur+len(tbTrim)] == string(tbTrim) {
			hi := wsCur + len(tbTrim)
			spans[i] = [2]int{baseOffset + wsCur, baseOffset + hi}
			cur = hi
			continue
		}

		// Defensive bound: advance by at most len(tb) clamped to n so offsets remain monotonic and in range.
		hi := min(cur+len(tb), n)
		spans[i] = [2]int{baseOffset + cur, baseOffset + hi}
		cur = hi
	}
	return spans
}

func isASCIIWS(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}
