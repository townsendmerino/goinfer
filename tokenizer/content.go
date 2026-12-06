package tokenizer

import (
	"slices"
	"strings"
	"unicode"
)

// addedToken is one added_tokens entry: its surface form and id.
type addedToken struct {
	text string
	id   int32
}

// contentVocab is the added vocabulary a content segment is matched against. Its zero value matches nothing, which is
// how content was always encoded; SetContentMarkers fills trie.
type contentVocab struct {
	plain []addedToken    // the non-special added tokens (tokenizer.json "special": false, GGUF USER_DEFINED)
	trie  *addedTrie      // plain less the template's markers; nil matches nothing
	ids   map[int32]bool  // the ids in trie
	kept  map[string]bool // the markers left literal, for MarkersKept
}

func (c *contentVocab) matches(id int32) bool { return c.ids[id] }

// trieFor is the added vocabulary encode matches text against: every added token for a special segment, the content
// vocabulary otherwise (nil when it matches nothing).
func (t *Tokenizer) trieFor(special bool) *addedTrie {
	if special {
		return t.added
	}
	return t.content.trie
}

// SetContentMarkers lets content segments (EncodeSegments' Special: false) match the tokenizer's non-special added tokens as HF's tokenizer and llama.cpp do, except the template's structural
// markers, which stay literal text so a user cannot write one. sources is text the chat template emits as markup (its
// special segments, its Jinja source, its image and audio sentinels): every non-special added token found in it, by the
// same longest-match scan encode uses, is a marker, unless it is only whitespace (newline and space runs are layout, not
// structure). Call it once, before the tokenizer is shared between goroutines; until then content matches no added token.
func (t *Tokenizer) SetContentMarkers(sources ...string) {
	marker := map[int32]bool{}
	for _, src := range sources {
		for i := 0; i < len(src); {
			if id, n := t.added.match(src, i); n > 0 {
				marker[id] = true
				i += n
				continue
			}
			i++
		}
	}
	c := &t.content
	c.trie, c.ids, c.kept = newAddedTrie(), map[int32]bool{}, map[string]bool{}
	for _, a := range c.plain {
		if marker[a.id] && strings.TrimFunc(a.text, unicode.IsSpace) != "" {
			c.kept[a.text] = true
			continue
		}
		c.trie.add(a.text, a.id)
		c.ids[a.id] = true
	}
}

// MarkersKept is the non-special added tokens SetContentMarkers left literal in content, sorted.
func (t *Tokenizer) MarkersKept() []string {
	out := make([]string, 0, len(t.content.kept))
	for m := range t.content.kept {
		out = append(out, m)
	}
	slices.Sort(out)
	return out
}
