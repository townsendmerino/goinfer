package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/muse"
	"github.com/townsendmerino/goinfer/internal/chat/reasoning"
)

// MuseGlimmer returns Muse Glimmer 1.5's chat template, rendered natively, at its default reasoning effort (xhigh).
func MuseGlimmer() *Template { return templateFromEncoding(museEncoding{}) }

type museEncoding struct{}

func (museEncoding) Name() string    { return "muse_glimmer" }
func (museEncoding) Stops() []string { return []string{muse.EOT, muse.EndOfText} }

func (museEncoding) Render(opts encodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	return muse.Segments(opts.has, timeNow(), opts.effort, system, toCoreTurns(turns), toCoreTools(tools))
}

func (museEncoding) ParseTools(out string, tools []Tool) ([]ToolCall, string) {
	calls, lead := muse.ParseTools(out, toCoreTools(tools))
	return fromCoreCalls(calls), lead
}

func (museEncoding) ToolCallOpener() (string, bool) { return "", false }

// Reasoning returns nil because Muse Glimmer routes reasoning on its self
// channel (split by NewReplySplitter and capped by ReasoningBudget) rather than
// through a single tag-delimited think block.
func (museEncoding) Reasoning(encodingOpts) *Reasoning { return nil }

func (museEncoding) ThinkingPossible(encodingOpts) bool { return true }

func (museEncoding) PromptOpensThink(encodingOpts) bool { return false }

func (museEncoding) ReasoningBudget(tk TokenLookup, _ []Turn, limit int) *ReasoningBudget {
	return museBudgetFor(tk, limit)
}

// museBudgetFor builds a channel-transition reasoning budget that watches for
// Muse's self-channel opener (" to=self<|message|>") and forces a transition
// to the user channel ("<|eom|><|start|>assistant to=user<|message|>") when
// limit is reached without an intervening <|eom|>.
func museBudgetFor(tk TokenLookup, limit int) *ReasoningBudget {
	eomID, ok1 := tk.TokenID(muse.EOM)
	startID, ok2 := tk.TokenID(muse.Start)
	msgID, ok3 := tk.TokenID(muse.Message)
	if !ok1 || !ok2 || !ok3 {
		return nil
	}
	var head, force []int
	if se, ok := tk.(SegmentEncoder); ok {
		var err error
		head, err = se.EncodeSegments([]Segment{
			{Text: muse.SelfHeader},
			{Text: muse.Message, Special: true},
		}, false)
		if err != nil || len(head) < 2 || head[len(head)-1] != msgID {
			return nil
		}
		force, err = se.EncodeSegments([]Segment{
			{Text: muse.EOM, Special: true},
			{Text: muse.Start, Special: true},
			{Text: muse.UserHeader},
			{Text: muse.Message, Special: true},
		}, false)
		if err != nil || len(force) < 4 || force[0] != eomID || force[1] != startID || force[len(force)-1] != msgID {
			return nil
		}
	} else {
		selfID, ok4 := tk.TokenID(muse.SelfHeader)
		userID, ok5 := tk.TokenID(muse.UserHeader)
		if !ok4 || !ok5 {
			return nil
		}
		head = []int{selfID, msgID}
		force = []int{eomID, startID, userID, msgID}
	}
	return NewHarmonyBudget(head, eomID, force, limit)
}

func (museEncoding) NewReplySplitter(encodingOpts, []Turn) *ReplySplitter {
	return &ReplySplitter{ReplySplitter: reasoning.NewReplySplitter(muse.NewSplitter())}
}

func (museEncoding) TypeCalls(calls []ToolCall, tools []Tool) []ToolCall {
	return fromCoreCalls(muse.TypeCalls(toCoreCalls(calls), toCoreTools(tools)))
}

func (museEncoding) NormalizeEffort(effort string) (string, bool) {
	return muse.NormalizeEffort(effort)
}
func (museEncoding) EffortNames() string { return "low, medium, high or xhigh" }

func (museEncoding) CheckTurns(turns []Turn) error { return muse.CheckTurns(toCoreTurns(turns)) }

func (museEncoding) SystemTurnsInPlace() bool { return true }

// isMuseGlimmer15Meta recognizes the 1.5 template by its ATEM call form and its system preamble. 1.0's template shares
// the call form and not the preamble.
func isMuseGlimmer15Meta(meta Meta) bool {
	t := meta.ChatTemplate
	return strings.Contains(t, "<atem:function_calls>") && strings.Contains(t, "trained by Meta Superintelligence Labs")
}
