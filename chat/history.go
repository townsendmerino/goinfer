package chat

import "github.com/townsendmerino/goinfer/internal/chat/chatcore"

type histKind = chatcore.HistKind

const (
	histNone     = chatcore.HistNone
	histQwen3    = chatcore.HistQwen3
	histQwen35   = chatcore.HistQwen35
	histGemma4   = chatcore.HistGemma4
	histMellum21 = chatcore.HistMellum21
)

var (
	splitTagged              = chatcore.SplitTagged
	stripChannels            = chatcore.StripChannels
	detectGroupedToolResults = chatcore.DetectGroupedToolResults
)

// historyKind is the family's history rule for t's thinking mode: Qwen3 with thinking on leaves the think block to the
// model, so its history renders one only for a turn with reasoning (chatcore.HistQwen3Think).
func (t *Template) historyKind() histKind {
	if t == nil || t.reason == nil || t.think == ThinkAsIs {
		return histNone
	}
	if h := t.reason.Hist; h == histQwen3 {
		if on, ok := t.reason.EffectiveOn(t.think); ok && on {
			return chatcore.HistQwen3Think
		}
	}
	return t.reason.Hist
}

func lastQueryIndex(turns []Turn) int {
	return chatcore.LastQueryIndex(toCoreTurns(turns))
}

func lastUserIndex(turns []Turn) int {
	return chatcore.LastUserIndex(toCoreTurns(turns))
}

func qwenAssistant(kind histKind, t Turn, idx, lq, n int) (block bool, reasoning, content string) {
	return chatcore.QwenAssistant(kind, toCoreTurn(t), idx, lq, n)
}
