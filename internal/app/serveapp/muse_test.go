package serveapp

import (
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

// TestThinkingNote_museGlimmer: the load log says the reply's reasoning is split and cannot be turned off.
func TestThinkingNote_museGlimmer(t *testing.T) {
	if got := thinkingNote(chat.MuseGlimmer()); !strings.Contains(got, "reasoning: self channel split") {
		t.Errorf("thinkingNote(muse_glimmer) = %q", got)
	}
}
