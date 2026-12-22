package decoder

import "github.com/townsendmerino/goinfer/internal/runtime/residency"

type KVScope = residency.KVScope

// WithKVScope returns ctx carrying the request's KV sharing scope, which Generate and its variants read.
var (
	WithKVScope = residency.ContextWithKVScope
	kvScopeOf   = residency.ScopeFromContext
)
