package carriedids

import (
	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/codec"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TokenOffsets returns one half-open byte interval [lo, hi) in the rendered prompt text
// per token in e.IDs, accounting for any carried-ID or cached-reply regions substituted
// during EncodePromptCached. When tm is nil, it returns nil, "", nil.
func (e *PromptEncoding) TokenOffsets(tk *tokenizer.Tokenizer, tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool) ([][2]int, string, error) {
	if e == nil || tk == nil || tm == nil || len(e.IDs) == 0 {
		return nil, "", nil
	}
	pl := e.pl
	if pl == nil {
		pl = newSegPlan(codec.Segments(tm, system, turns, tools))
	}
	if len(e.regs) == 0 {
		_, spans, err := tk.EncodeSegmentsWithOffsets(pl.segs, false)
		if err != nil {
			return nil, "", err
		}
		return spans, pl.text, nil
	}
	spans := make([][2]int, 0, len(e.IDs))
	pos := 0
	var lead *chat.Segment
	for _, r := range e.regs {
		stSpans, err := encodeStretchOffsets(tk, pl, pos, r.a, lead)
		if err != nil {
			return nil, "", err
		}
		spans = append(spans, stSpans...)
		var regSpans [][2]int
		if len(r.at) == len(r.text)+1 && r.text != "" {
			rawSpans := tk.AlignIDsToText(r.ids, r.text, 0, r.a == 0)
			regSpans = make([][2]int, len(rawSpans))
			for i, sp := range rawSpans {
				lo := r.at[min(max(sp[0], 0), len(r.text))]
				hi := r.at[min(max(sp[1], 0), len(r.text))]
				regSpans[i] = [2]int{lo, max(lo, hi)}
			}
		} else {
			regSpans = tk.AlignIDsToText(r.ids, pl.text[r.a:r.b], r.a, r.a == 0)
		}
		spans = append(spans, regSpans...)
		pos, lead = r.b, nextLead(tk, pl, r)
	}
	tailSpans, err := encodeStretchOffsets(tk, pl, pos, len(pl.text), lead)
	if err != nil {
		return nil, "", err
	}
	spans = append(spans, tailSpans...)
	return spans, pl.text, nil
}

func encodeStretchOffsets(tk *tokenizer.Tokenizer, pl *segPlan, x, y int, lead *chat.Segment) ([][2]int, error) {
	var part []chat.Segment
	leadBytes := 0
	if lead != nil {
		part = append(part, *lead)
		leadBytes = len(lead.Text)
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
	_, spans, err := tk.EncodeSegmentsWithOffsets(part, false)
	if err != nil {
		return nil, err
	}
	if lead != nil {
		one, err := tk.EncodeSegments([]chat.Segment{*lead}, false)
		if err != nil {
			return nil, err
		}
		spans = spans[len(one):]
	}
	shift := x - leadBytes
	for i := range spans {
		spans[i][0] = max(x, spans[i][0]+shift)
		spans[i][1] = min(y, max(spans[i][0], spans[i][1]+shift))
	}
	return spans, nil
}
