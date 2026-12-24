package chat

import (
	"slices"
	"strings"
)

// TurnSpan reports the half-open byte intervals [Lo, Hi) inside a rendered prompt string
// for one Turn's Content, Reasoning, and ToolCalls. An absent or template-dropped field
// (such as Reasoning omitted by a family's history rule) carries Present == false.
type TurnSpan struct {
	Content         [2]int
	ContentPresent  bool
	ContentVerbatim bool
	Reasoning       [2]int
	ReasonPresent   bool
	ReasonVerbatim  bool
	ToolCalls       [][2]int
}

// LocateTurnSpans renders system, turns, and tools through t and locates the exact byte
// intervals of system and every Turn's Content, Reasoning, and ToolCalls in the rendered
// prompt string by differential two-probe rendering, without substring heuristics.
func (t *Template) LocateTurnSpans(system string, turns []Turn, tools []Tool) (rendered string, sysSpan [2]int, sysPresent, sysVerbatim bool, spans []TurnSpan) {
	render := func(sys string, ts []Turn) string {
		var segs []Segment
		if len(tools) > 0 {
			segs = t.RenderToolsSegments(sys, ts, tools)
		} else {
			segs = t.RenderSegments(sys, ts)
		}
		var b strings.Builder
		for _, s := range segs {
			b.WriteString(s.Text)
		}
		return b.String()
	}

	T := render(system, turns)
	if system != "" {
		p1 := render("a", turns)
		p2 := render("b", turns)
		if p := firstByteDiff(p1, p2); p < len(p1) && p < len(p2) && p <= len(T) {
			sysPresent = true
			if p+len(system) <= len(T) && T[p:p+len(system)] == system {
				sysSpan = [2]int{p, p + len(system)}
				sysVerbatim = true
			} else {
				sfx := len(p1) - 1 - p
				sysSpan = [2]int{p, max(p, len(T)-sfx)}
			}
		}
	}

	spans = make([]TurnSpan, len(turns))
	if len(turns) == 0 {
		return T, sysSpan, sysPresent, sysVerbatim, spans
	}

	work := slices.Clone(turns)
	for k := range turns {
		orig := turns[k]
		var ts TurnSpan

		if orig.Content != "" {
			work[k].Content = "a"
			p1 := render(system, work)
			work[k].Content = "b"
			p2 := render(system, work)
			work[k].Content = orig.Content
			if p := firstByteDiff(p1, p2); p < len(p1) && p < len(p2) && p <= len(T) {
				ts.ContentPresent = true
				if p+len(orig.Content) <= len(T) && T[p:p+len(orig.Content)] == orig.Content {
					ts.Content = [2]int{p, p + len(orig.Content)}
					ts.ContentVerbatim = true
				} else {
					sfx := len(p1) - 1 - p
					ts.Content = [2]int{p, max(p, len(T)-sfx)}
				}
			}
		}

		if orig.Reasoning != "" {
			work[k].Reasoning = "a"
			p1 := render(system, work)
			work[k].Reasoning = "b"
			p2 := render(system, work)
			work[k].Reasoning = orig.Reasoning
			if p := firstByteDiff(p1, p2); p < len(p1) && p < len(p2) && p <= len(T) {
				ts.ReasonPresent = true
				if p+len(orig.Reasoning) <= len(T) && T[p:p+len(orig.Reasoning)] == orig.Reasoning {
					ts.Reasoning = [2]int{p, p + len(orig.Reasoning)}
					ts.ReasonVerbatim = true
				} else {
					sfx := len(p1) - 1 - p
					ts.Reasoning = [2]int{p, max(p, len(T)-sfx)}
				}
			}
		}

		if nCalls := len(orig.ToolCalls); nCalls > 0 {
			ts.ToolCalls = make([][2]int, nCalls)
			work[k].ToolCalls = nil
			prevRender := render(system, work)
			prevHi := 0
			for ci := range nCalls {
				var curRender string
				if ci == nCalls-1 {
					work[k].ToolCalls = orig.ToolCalls
					curRender = T
				} else {
					work[k].ToolCalls = orig.ToolCalls[:ci+1]
					curRender = render(system, work)
				}
				delta := len(curRender) - len(prevRender)
				if delta > 0 {
					lo := max(prevHi, firstByteDiff(prevRender, curRender))
					// Guard against shared leading delimiter overshoot when ci == 0 and surrounding text matched.
					sfx := commonByteSuffix(prevRender[min(prevHi, len(prevRender)):], curRender[min(prevHi, len(curRender)):])
					hi := len(curRender) - sfx
					if hi-lo != delta && hi >= delta {
						lo = max(prevHi, hi-delta)
					}
					lo = min(lo, len(T))
					hi = min(max(lo, hi), len(T))
					ts.ToolCalls[ci] = [2]int{lo, hi}
					prevHi = hi
				}
				prevRender = curRender
			}
			work[k].ToolCalls = orig.ToolCalls
		}

		spans[k] = ts
	}
	return T, sysSpan, sysPresent, sysVerbatim, spans
}

func firstByteDiff(a, b string) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func commonByteSuffix(a, b string) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[len(a)-1-i] != b[len(b)-1-i] {
			return i
		}
	}
	return n
}
