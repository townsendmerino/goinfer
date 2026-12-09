package carriedids

import (
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

func TestCanonicalAndHasSpelledMarker(t *testing.T) {
	tk, _ := chatMLWithAdded(t)
	id := func(s string) int {
		v, ok := tk.TokenID(s)
		if !ok {
			t.Fatalf("missing token %q", s)
		}
		return v
	}

	// Normal encoding using the added <tool_call> token: canonical, no spelled marker.
	normal, err := tk.EncodeSegments([]chat.Segment{
		{Text: "<tool_call>", Special: true},
		{Text: "ab", Special: false},
		{Text: "</tool_call>", Special: true},
	}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !Canonical(tk, normal) {
		t.Errorf("Canonical(normal) = false, want true")
	}
	if HasSpelledMarker(tk, normal) {
		t.Errorf("HasSpelledMarker(normal) = true, want false")
	}

	// Spelled-out <tool_call> as plain-text tokens: non-canonical AND has spelled marker.
	spelled, err := tk.EncodeSegments([]chat.Segment{
		{Text: "<tool_call>ab", Special: false},
		{Text: "</tool_call>", Special: true},
	}, false)
	if err != nil {
		t.Fatal(err)
	}
	if Canonical(tk, spelled) {
		t.Errorf("Canonical(spelled) = true, want false")
	}
	if !HasSpelledMarker(tk, spelled) {
		t.Errorf("HasSpelledMarker(spelled) = false, want true")
	}

	// Plain non-canonical BPE split ("a" + "b" instead of merged "ab"): non-canonical, no spelled marker.
	bpeSplit := []int{id("a"), id("b")}
	if Canonical(tk, bpeSplit) {
		t.Errorf("Canonical(bpeSplit) = true, want false")
	}
	if HasSpelledMarker(tk, bpeSplit) {
		t.Errorf("HasSpelledMarker(bpeSplit) = true, want false")
	}
}

func TestReplyCache_evictionAndNamespaceIsolation(t *testing.T) {
	tk, _ := chatMLWithAdded(t)
	spelled, err := tk.EncodeSegments([]chat.Segment{{Text: "<tool_call>", Special: false}}, false)
	if err != nil {
		t.Fatal(err)
	}
	// Ordinary BPE split without a spelled marker must not enter the cache.
	aID, _ := tk.TokenID("a")
	bID, _ := tk.TokenID("b")
	cache := NewReplyCache(2)
	cache.Record(tk, "ns1", []int{1, 2}, []int{aID, bID})
	if !cache.Empty() {
		t.Fatalf("cache recorded a plain BPE split with no spelled marker")
	}

	// Bounded eviction: recording 3 distinct prefixes in a cap-2 cache evicts the oldest.
	cache.Record(tk, "ns1", []int{1}, spelled)
	cache.Record(tk, "ns1", []int{2}, spelled)
	cache.Record(tk, "ns2", []int{3}, spelled)

	ns1 := cache.snapshot("ns1")
	ns2 := cache.snapshot("ns2")
	if len(ns1) != 1 || ns1[0].prefixHash != sumIDs([]int{2}, nil) {
		t.Errorf("ns1 snapshot = %d entries, want only prefix [2]", len(ns1))
	}
	if len(ns2) != 1 || ns2[0].prefixHash != sumIDs([]int{3}, nil) {
		t.Errorf("ns2 snapshot = %d entries, want only prefix [3]", len(ns2))
	}
	if !slices.Equal(ns2[0].ids, spelled) {
		t.Errorf("cached ids = %v, want %v", ns2[0].ids, spelled)
	}
}

func TestAlignedStrictVsReplySpan(t *testing.T) {
	pl := newSegPlan([]chat.Segment{
		{Text: "<|im_start|>", Special: true},
		{Text: "assistant\n", Special: false},
		{Text: "<tool_call>", Special: true},
		{Text: "ab", Special: false},
		{Text: "</tool_call>", Special: true},
		{Text: "<|im_end|>", Special: true},
		{Text: "\n", Special: false},
	})
	turnStart := pl.starts[2] // "<tool_call>"
	turnEnd := pl.starts[5]   // right before "<|im_end|>"

	// Ordinary run covering "<tool_call>" inside [turnStart, turnEnd).
	spelledCall := []piece{{special: false, text: "<tool_call>ab"}, {special: true, text: "</tool_call>"}}
	if pl.aligned(turnStart, spelledCall) {
		t.Errorf("strict aligned accepted ordinary tokens covering special <tool_call>")
	}
	if !pl.alignedReply(turnStart, turnStart, turnEnd, spelledCall) {
		t.Errorf("alignedReply rejected ordinary tokens covering special <tool_call> inside [turnStart, turnEnd)")
	}

	// Ordinary run attempting to cover turn-boundary marker "<|im_end|>" outside [turnStart, turnEnd) must fail even in alignedReply.
	crossTurnEnd := []piece{{special: false, text: "<tool_call>ab</tool_call><|im_end|>"}}
	if pl.alignedReply(turnStart, turnStart, turnEnd, crossTurnEnd) {
		t.Errorf("alignedReply accepted ordinary tokens covering turn-boundary <|im_end|> outside [turnStart, turnEnd)")
	}

	// Ordinary run attempting to cover "<|im_start|>" before turnStart must fail even in alignedReply.
	crossTurnStart := []piece{{special: false, text: "<|im_start|>assistant\n<tool_call>ab"}}
	if pl.alignedReply(0, turnStart, turnEnd, crossTurnStart) {
		t.Errorf("alignedReply accepted ordinary tokens covering turn-boundary <|im_start|> before turnStart")
	}
}
