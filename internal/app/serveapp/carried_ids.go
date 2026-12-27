package serveapp

import (
	"net/http"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/carriedids"
)

// Carried-ids protocol types and helpers live in internal/app/serveapp/carriedids; the aliases below keep existing
// serveapp callers and tests concise while this file owns only the server and loadedModel wiring.
const (
	reasoningBlobV2Prefix = carriedids.V2Prefix
	idsV1                 = carriedids.ReasonV1
	idsParse              = carriedids.ReasonParse
	idsMAC                = carriedids.ReasonMAC
	idsKeyR               = carriedids.ReasonKey
	idsModel              = carriedids.ReasonModel
	idsNS                 = carriedids.ReasonNS
	idsSpecial            = carriedids.ReasonSpecial
	idsDecode             = carriedids.ReasonDecode
	idsHistory            = carriedids.ReasonHistory
	idsTemplate           = carriedids.ReasonTemplate
)

type (
	idsKey      = carriedids.Key
	idsBlob     = carriedids.Blob
	idsCarrier  = carriedids.Carrier
	idsOutcome  = carriedids.Outcome
	idsCounters = carriedids.Counters
	idsCheck    = carriedids.Check
)

var (
	newIDsKey         = carriedids.NewKey
	loadIDsKey        = carriedids.LoadKey
	idsKeyFileWarning = carriedids.KeyFileWarning
	parseIDsBlob      = carriedids.ParseBlob
	idsBytes          = carriedids.Bytes
	idsSHA256         = carriedids.SHA256
)

// idsCheckFor is the check for a request to lm, nil when the server has no key (the feature is off) or no turn carries a blob.
func (s *server) idsCheckFor(lm *loadedModel, r *http.Request, carriers map[int]*idsCarrier) *idsCheck {
	if s.idsKey == nil || len(carriers) == 0 {
		return nil
	}
	return &idsCheck{Key: s.idsKey, Model: lm.idsIdentity(), NS: requestNamespace(r), Carriers: carriers}
}

// requestNamespace is the request's KV sharing namespace (decoder.KVScope). serve has one API key, so every request is in
// the single local namespace. It is inside the MAC so that a blob minted in one namespace never decides another's
// tokenization once there are several.
func requestNamespace(*http.Request) string { return "" }

// idsIdentity names the model and tokenizer a blob is minted for, cached once per loadedModel.
func (lm *loadedModel) idsIdentity() string {
	lm.caches.idsIdentOnce.Do(func() {
		lm.caches.idsIdent = carriedids.Identity(lm.tk, lm.fp)
	})
	return lm.caches.idsIdent
}

// replyCache returns this model's bounded cache of recent replies that spelled a special token out as plain text.
func (lm *loadedModel) replyCache() *carriedids.ReplyCache {
	lm.caches.repliesOnce.Do(func() {
		lm.caches.replies = carriedids.NewReplyCache(0)
	})
	return lm.caches.replies
}

// recordReply records a completed generation's reply when it spelled an added/special token out as plain text or
// contains reasoning/tool-call delimiters whose template re-rendering can alter formatting bytes.
func (lm *loadedModel) recordReply(ns string, promptIDs, genIDs []int) {
	if lm.tk == nil || len(promptIDs) == 0 || len(genIDs) == 0 {
		return
	}
	lm.replyCache().RecordFormatted(lm.tk, carriedids.NewFormat(lm.tmpl), ns, promptIDs, genIDs)
}

// encodePrompt renders and tokenizes a prompt as the generation routes do, substituting verified carried token ids
// and cached spelled-special replies where valid.
func (lm *loadedModel) encodePrompt(tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, ck *idsCheck) ([]int, idsOutcome, error) {
	ns := ""
	if ck != nil {
		ns = ck.NS
	}
	enc, err := lm.encodePromptIn(tm, system, turns, tools, ck, ns)
	if err != nil {
		return nil, enc.Outcome, err
	}
	return enc.IDs, enc.Outcome, nil
}

// encodePromptIn is encodePrompt returning the full PromptEncoding for namespace ns (for recurrent boundary helpers).
func (lm *loadedModel) encodePromptIn(tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool, ck *idsCheck, ns string) (*carriedids.PromptEncoding, error) {
	return carriedids.EncodePromptCached(lm.tk, tm, system, turns, tools, ck, ns, lm.replyCache(), func() ([]int, error) {
		return lm.promptForT(nil, system, turns)
	})
}
