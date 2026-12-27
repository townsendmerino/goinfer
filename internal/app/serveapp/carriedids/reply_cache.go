package carriedids

import (
	"crypto/sha256"
	"encoding/binary"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/tokenizer"
)

const defaultReplyCacheCap = 512

// ReplyCache is a bounded in-memory LRU of recent generated replies that either spelled an added/special token out as
// plain text or carry reasoning/tool-call delimiters whose template re-rendering can alter formatting bytes. Each entry
// is keyed by namespace and the SHA-256 of the prompt token IDs that produced it, so a later turn in the same
// conversation substitutes the model's own generated IDs without affecting any other conversation.
type ReplyCache struct {
	mu      sync.Mutex
	cap     int
	entries []cachedReply // oldest at index 0, most recent at the end
	n       atomic.Int32
}

type cachedReply struct {
	ns         string
	prefixHash [32]byte
	text       string
	ps         []piece
	ids        []int
	spelled    bool
}

// NewReplyCache returns a ReplyCache holding up to capacity entries (default 512 when capacity <= 0).
func NewReplyCache(capacity int) *ReplyCache {
	if capacity <= 0 {
		capacity = defaultReplyCacheCap
	}
	return &ReplyCache{cap: capacity}
}

// Empty reports whether the cache holds no entries (lock-free fast path).
func (c *ReplyCache) Empty() bool {
	return c == nil || c.n.Load() == 0
}

// Record stores genIDs under (ns, sha256(promptIDs)) when genIDs contain a spelled-out added/special token.
// Canonical replies and ordinary BPE splits without spelled-out added tokens are ignored.
func (c *ReplyCache) Record(tk *tokenizer.Tokenizer, ns string, promptIDs, genIDs []int) {
	c.RecordFormatted(tk, Format{}, ns, promptIDs, genIDs)
}

// RecordFormatted stores genIDs under (ns, sha256(promptIDs)) when genIDs either spell an added/special token out as
// plain text or contain a delimiter of fm whose template re-rendering can alter formatting bytes. Plain text replies
// and ordinary BPE splits without spelled-out added tokens or formatting delimiters are ignored.
func (c *ReplyCache) RecordFormatted(tk *tokenizer.Tokenizer, fm Format, ns string, promptIDs, genIDs []int) {
	if c == nil || tk == nil || len(promptIDs) == 0 || len(genIDs) == 0 {
		return
	}
	ps, ok := pieces(tk, genIDs)
	if !ok || len(ps) == 0 {
		return
	}
	var b strings.Builder
	for _, pc := range ps {
		b.WriteString(pc.text)
	}
	text := b.String()
	if text == "" {
		return
	}
	spelled := HasSpelledMarker(tk, genIDs)
	if !spelled && !fm.HasDelimiter(text) {
		return
	}
	h := sumIDs(promptIDs, nil)
	entry := cachedReply{
		ns:         ns,
		prefixHash: h,
		text:       text,
		ps:         ps,
		ids:        slices.Clone(genIDs),
		spelled:    spelled,
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cap <= 0 {
		c.cap = defaultReplyCacheCap
	}
	for i, e := range c.entries {
		if e.ns == ns && e.prefixHash == h && e.text == text {
			c.entries = append(slices.Delete(c.entries, i, i+1), entry)
			c.n.Store(int32(len(c.entries)))
			return
		}
	}
	if len(c.entries) >= c.cap {
		c.entries = slices.Delete(c.entries, 0, len(c.entries)-c.cap+1)
	}
	c.entries = append(c.entries, entry)
	c.n.Store(int32(len(c.entries)))
}

// snapshot returns all cached replies for ns, most recent first.
func (c *ReplyCache) snapshot(ns string) []cachedReply {
	if c.Empty() {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []cachedReply
	for _, e := range slices.Backward(c.entries) {
		if e.ns == ns {
			out = append(out, e)
		}
	}
	return out
}

// sumIDs returns the SHA-256 of a followed by b, encoded as little-endian uint32s (matching Bytes / SHA256).
func sumIDs(a, b []int) [32]byte {
	h := sha256.New()
	var buf [4]byte
	for _, s := range [][]int{a, b} {
		for _, id := range s {
			binary.LittleEndian.PutUint32(buf[:], uint32(id))
			h.Write(buf[:])
		}
	}
	var sum [32]byte
	h.Sum(sum[:0])
	return sum
}
