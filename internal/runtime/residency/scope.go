package residency

import (
	"context"
	"errors"
)

// ErrKVNoEvictDeclined reports that a NoEvict request could not be admitted without evicting or overwriting a
// non-ephemeral KV slot or its paged blocks.
var ErrKVNoEvictDeclined = errors.New("residency: no non-evicting KV slot available")

// KVScope is the sharing scope of one request's KV. A request
// takes rows another sequence computed only from a sequence in the same Namespace, and under Off only by continuing a
// slot's whole sequence. The zero value is the single local namespace, sharing on.
type KVScope struct {
	Namespace string // "" is the single local namespace; serve sets one per API key
	Off       bool   // no rows from another sequence: a continuation of a slot's sequence only
	// Boundary is how many leading ids of the request's prompt are the stable system-and-tools section, the part before the first conversation turn
	// (chat.Template.PrefixBoundary), 0 when the route does not know. A prefix snapshot is taken there during the cold prefill when the part of the
	// prompt after it is longer than a windowed layer's rollback.
	Boundary int
	// Keep is how many leading ids of the prompt the next turn's prompt repeats: the end of the prompt less its generation tail, the part a
	// chat template's history render rewrites (chat.NextTurns). A recurrent model's state is kept there, so the next turn continues from it.
	// A CPU session past its sliding window keeps the rows to resume there (decoder's Session.keepRewind).
	// 0 when the route does not know.
	Keep int
	// Share is how many generations this one shares the memory margin with, itself included; 0 is one. A CPU session asks it before
	// it keeps rows beside its cache.
	Share int
	// MsgBoundary is how many leading ids of the prompt come before its last turn's content, so a next prompt that keeps every earlier turn and
	// rewrites the last one leaves this one there or after it. A recurrent model's state is kept there too, beside Keep's, on the pass grid
	// (docs/measurements/kv8-msgboundary-2026-11/README.md). 0 when the route does not know.
	MsgBoundary int
	// ReadOnly marks a side request (a next-message suggestion: the conversation plus an ask the next turn never carries), set by
	// the caller through the context's scope. It reads the cache as any request does but saves no recurrent checkpoint and no
	// snapshot, and its commit keeps the checkpoint the slot held when the side request continues the same state through it (the
	// same root, tokens and images), so the next turn restores the last real turn's state rather than meeting the side request's.
	// It still commits its own tokens and rows: a side request that parts from the conversation before the checkpoint, or fails
	// before its commit, loses the checkpoint as any request would.
	ReadOnly bool
	// NoEvict forbids evicting or overwriting any non-ephemeral KV slot or its paged blocks; implies ReadOnly. When no
	// empty or idle ephemeral slot with sufficient non-evicting block headroom is available, acquisition fails with
	// ErrKVNoEvictDeclined without mutating any existing slot.
	NoEvict bool
	// checkpoint: the caller restores a recurrent checkpoint when the acquire scores one (residentCheckpointRestore). Set only by
	// a path that also saves one after its prefill (generateInto); every other path keeps today's strict-extension rule.
	checkpoint bool
}

type kvScopeKey struct{}

// ContextWithKVScope returns ctx carrying the request's KV sharing scope, which Generate and its variants read.
func ContextWithKVScope(ctx context.Context, s KVScope) context.Context {
	if s.NoEvict {
		s.ReadOnly = true
	}
	return context.WithValue(ctx, kvScopeKey{}, s)
}

// ScopeFromContext is the scope ctx carries, or the zero scope.
func ScopeFromContext(ctx context.Context) KVScope {
	if ctx == nil {
		return KVScope{}
	}
	s, _ := ctx.Value(kvScopeKey{}).(KVScope)
	return s
}

// ScopeWithCheckpoint returns a copy of s with recurrent checkpoint restore enabled.
func ScopeWithCheckpoint(s KVScope, on bool) KVScope { s.checkpoint = on; return s }

// CheckpointEnabled reports whether s permits recurrent checkpoint restore.
func CheckpointEnabled(s KVScope) bool { return s.checkpoint }
