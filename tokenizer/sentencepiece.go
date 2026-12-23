package tokenizer

import (
	"cmp"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// spaceMarker is SentencePiece's "▁" (U+2581 LOWER ONE EIGHTH BLOCK), which
// Gemma's normalizer substitutes for every ASCII space before BPE.
const spaceMarker = "▁"

// maxTokenID bounds a token id read from a tokenizer.json: idToPiece is sized to
// maxID+1, so an unbounded id would overflow (int32) or OOM. ~2M is an order of
// magnitude above the largest real vocabulary (~300K).
const maxTokenID = 1 << 21

// SpecialTokens holds the Gemma chat/control token ids resolved from the
// vocab at load time. The generation loop needs BOS/EOS; the chat template
// needs the turn markers.
type SpecialTokens struct {
	BOS         int // <bos>
	EOS         int // <eos>
	Pad         int // <pad>
	StartOfTurn int // <start_of_turn>
	EndOfTurn   int // <end_of_turn>
}

// bigram is a merge pair by text: mergeTable's key for a pair with a piece outside the vocabulary.
type bigram struct{ left, right string }

// mergeTable is the BPE merge ranks (lower merges first). A pair of vocabulary pieces is keyed by their two ids packed
// in a uint64, which keeps no strings; a pair with a piece that is not its id's own piece (outside the vocabulary, or a
// piece sharing another's id) is keyed by its text, so a lookup by ids answers exactly what a lookup by text would.
type mergeTable struct {
	byID  map[uint64]int32
	byStr map[bigram]int32 // usually empty
	flat  *flatMerges      // set by LoadPack in place of byID
}

// newMergeTable sizes the id map for n merges.
func newMergeTable(n int) mergeTable { return mergeTable{byID: make(map[uint64]int32, n)} }

func (m *mergeTable) len() int {
	n := len(m.byID) + len(m.byStr)
	if m.flat != nil {
		n += m.flat.n
	}
	return n
}

// add records (left, right) at rank; a later add of the same pair replaces it, as list order does.
func (m *mergeTable) add(t *Tokenizer, left, right string, rank int32) {
	li, ri := t.pieceID(left), t.pieceID(right)
	if li < 0 || ri < 0 {
		if m.byStr == nil {
			m.byStr = map[bigram]int32{}
		}
		m.byStr[bigram{left, right}] = rank
		return
	}
	if m.byID == nil {
		m.byID = map[uint64]int32{}
	}
	m.byID[uint64(li)<<32|uint64(ri)] = rank
}

// rank is the pair's rank: by ids when both pieces have one (pieceID), else by text.
func (m *mergeTable) rank(li, ri int32, left, right string) (int32, bool) {
	if li >= 0 && ri >= 0 {
		k := uint64(li)<<32 | uint64(ri)
		if m.flat != nil {
			return m.flat.get(k)
		}
		r, ok := m.byID[k]
		return r, ok
	}
	r, ok := m.byStr[bigram{left, right}]
	return r, ok
}

// pieceID is s's id when s is that id's own piece (idToPiece[id] == s), else -1.
func (t *Tokenizer) pieceID(s string) int32 {
	if id, ok := t.vocab[s]; ok && int(id) < len(t.idToPiece) && t.idToPiece[id] == s {
		return id
	}
	return -1
}

// tokMode selects the pre/post-processing pipeline wrapped around the shared
// ordered-merge BPE core. The merge table is reused verbatim across families;
// only how text becomes initial symbols (and ids become text) differs.
type tokMode int

const (
	// modeGemma is Gemma 3's SentencePiece-style byte-fallback BPE: normalize ASCII space → ▁, no
	// pretokenizer, per-rune symbols with <0xNN> fallback for out-of-vocab runes.
	modeGemma tokMode = iota
	// modeByteLevel is the GPT-2 / Llama-3 / Qwen byte-level BPE: NFC normalize, a GPT-2 split-regex
	// pretokenizer, then map each UTF-8 *byte* to a printable rune (space → Ġ) so every symbol is
	// in-vocab, with no byte-fallback.
	modeByteLevel
)

// Tokenizer is a loaded BPE tokenizer. It serves two families behind one merge core (see
// tokMode): Gemma 3's byte-fallback SentencePiece-style model and the byte-level
// GPT-2/Llama-3/Qwen model. Load reads the HF tokenizer.json and resolves the mode and special
// tokens from it.
//
// The pipeline mirrors HF `tokenizers` exactly so ids match the per-family
// golden: split out added/special tokens (longest match on the raw text),
// normalize the gaps, pretokenize (byte-level only), then BPE each piece.
type Tokenizer struct {
	// preDecline is non-empty when the pre-tokenizer this tokenizer declares is one this build
	// does not walk. See PreTokenizerDecline.
	preDecline string
	// preShape is the alternation the model's own Split regex expresses; it selects the walker.
	preShape splitShape

	vocab     map[string]int32 // piece → id
	idToPiece []string         // id → piece (len == vocab size)
	merges    mergeTable       // BPE merge ranks
	special   SpecialTokens

	// scoreRank is the SentencePiece unigram fallback (non-nil ⇒ used instead of merges in the
	// merge loop): id → merge priority, densely ranked by descending token score. Some SPM exports
	// ship tokenizer.ggml.scores but NOT tokenizer.ggml.merges (gemma-3 GGUFs), so there is no BPE
	// merge list. llama.cpp then encodes by greedily merging the adjacent pair whose CONCATENATION
	// is the highest-scoring vocab token — this rank reproduces that order (score DESC, id ASC on a
	// tie) so the shared min-heap merge core pops the same pair. See mergeRank / buildScoreRank.
	scoreRank []int32

	mode tokMode

	// modeGemma: byte-fallback.
	byteFallback bool
	bytePiece    [256]string // b → "<0xNN>" piece (the byte-fallback tokens)
	byteToVal    map[int32]byte
	unkPiece     string
	unkID        int32
	// SentencePiece dummy-prefix knobs. Llama-2/Mistral SPM prepend a ▁ to each
	// normalized gap on encode and strip one leading space on decode; Gemma 3
	// does neither. Detected from the normalizer (tokenizer.json) or set by the
	// GGUF loader (tokenizer.ggml.model == "llama"); a Metaspace pre-tokenizer sets
	// metaspace instead, and stripLeadingSpace from its decoder's Strip.
	prependSpace      bool
	stripLeadingSpace bool
	metaspace         metaspace // a Metaspace pre-tokenizer's prefix and split rules (tokenizer.json only)

	// modeByteLevel: byte↔unicode map + the whole-piece-wins flag, plus the
	// two pipeline knobs that vary across byte-level families (read from
	// tokenizer.json): the normalizer and the pretokenizer's digit-run cap.
	ignoreMerges bool
	byteEncoder  [256]rune     // byte → printable rune (GPT-2 bytes_to_unicode)
	byteDecoder  map[rune]byte // rune → byte (inverse)
	maxDigits    int           // pretokenizer digit-run cap: Qwen \p{N}=1, Llama-3 \p{N}{1,3}=3
	normForm     norm.Form     // Unicode normalization form (when normOn)
	normOn       bool          // Qwen normalizes NFC; Llama-3 has no normalizer
	splitDigits  bool          // a Digits{individual_digits} pretokenizer runs before the byte-level regex (Mellum2): isolate each digit, so a leading space never attaches to one

	added *addedTrie // added/special token surface forms → id
	// rstrip marks added tokens that swallow the whitespace to their right (HF AddedToken.rstrip).
	// Phi-3's turn markers do, so "<|user|>\nHi" encodes as <|user|> ▁Hi, not <|user|> ▁ \n Hi.
	// nil for every family that has none.
	rstrip map[int32]bool

	// isAdded[id] marks an ADDED/special token, whose surface is stored VERBATIM rather than
	// byte-level-encoded. decodeByteLevel and TokenText must emit those runes as-is: pushing them
	// through the byte table turns a rune in U+0080–U+0143 (é ü ñ, ordinary in a chat template's
	// added tokens) into a single raw byte, producing invalid UTF-8 and a wrong surface for the
	// constrained-decoding mask.
	isAdded []bool

	content contentVocab // the added tokens a content segment matches (EncodeSegments)

	chatTemplate   string // raw GGUF/HF tokenizer.chat_template (Jinja); "" if absent. For chat.Detect.
	tokenizerClass string // HF tokenizer_config.json tokenizer_class; "" if absent. For chat.Detect.
}

// ChatTemplate returns the model's raw chat-template string (GGUF
// tokenizer.chat_template / HF tokenizer_config.json chat_template), or "" if
// the checkpoint carries none. The chat package fingerprints it to pick a
// native renderer.
func (t *Tokenizer) ChatTemplate() string { return t.chatTemplate }

// TokenizerClass returns the Hugging Face tokenizer_class declared in tokenizer_config.json
// (for example "Qwen4Tokenizer"), or "" when absent.
func (t *Tokenizer) TokenizerClass() string { return t.tokenizerClass }

// Has reports whether the surface form exists as a token in the vocab — the
// probe chat.Detect uses to recognize a bare checkpoint with no chat template.
func (t *Tokenizer) Has(piece string) bool { _, ok := t.vocab[piece]; return ok }

// TokenID returns the id of a vocab piece (e.g. a chat stop marker like
// "<end_of_turn>") and whether it exists.
func (t *Tokenizer) TokenID(piece string) (int, bool) { id, ok := t.vocab[piece]; return int(id), ok }

// Size is the number of ids the tokenizer can decode: every id in [0, Size()) has a piece.
func (t *Tokenizer) Size() int { return len(t.idToPiece) }

// IsAdded reports whether id is an added token (a special or control token, or any other added_tokens entry). A content
// segment can produce one after SetContentMarkers; use IsMarker to ask whether it cannot.
func (t *Tokenizer) IsAdded(id int) bool { return id >= 0 && id < len(t.isAdded) && t.isAdded[id] }

// IsMarker reports whether id is an added token that encoding a content segment through EncodeSegments never produces:
// a special token, or a non-special one that SetContentMarkers left literal. A run of ids a content segment produced
// ends at each.
func (t *Tokenizer) IsMarker(id int) bool { return t.IsAdded(id) && !t.content.matches(int32(id)) }

// PreTokenizerDecline reports why this tokenizer's pre-tokenizer is NOT the alternation the walker
// implements, or "" when it is (or when the family is not byte-level at all).
//
// A `Split` regex of a different shape, or a GGUF `tokenizer.ggml.pre` outside the known names, is
// walked with the cl100k alternation and so yields a DIFFERENT id stream from HF and llama.cpp with no
// other signal. A caller that cares (serve's startup line, a gate) can say so out loud. Nothing here
// changes what the walker does.
func (t *Tokenizer) PreTokenizerDecline() string { return t.preDecline }

// Special returns the resolved special-token ids.
func (t *Tokenizer) Special() SpecialTokens { return t.special }

// Chat-template selection lives in the chat package: chat.Detect fingerprints ChatTemplate() (or
// falls back to Has() vocab markers) and returns a native renderer.

// --- tokenizer.json schema (only the fields we need) ---

type tokenizerJSON struct {
	AddedTokens []struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
		RStrip  bool   `json:"rstrip"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
	Model struct {
		Type         string           `json:"type"`
		ByteFallback bool             `json:"byte_fallback"`
		IgnoreMerges bool             `json:"ignore_merges"`
		UnkToken     *string          `json:"unk_token"`
		Vocab        map[string]int32 `json:"vocab"`
		// Merges has two HF encodings: the newer pair-array form
		// [["a","b"],…] (Qwen3) and the older flat space-joined form
		// ["a b",…] (Llama-3, GPT-2). Kept raw and normalized by parseMerges.
		Merges json.RawMessage `json:"merges"`
	} `json:"model"`
	// Decoder.Type selects the pipeline family: "ByteLevel" → modeByteLevel
	// (GPT-2/Qwen/Llama-3), anything else → modeGemma (SentencePiece-style). A
	// "Sequence" whose every member is ByteLevel counts as ByteLevel (LFM2-VL's
	// tokenizer.json wraps its one ByteLevel decoder so).
	Decoder struct {
		Type     string `json:"type"`
		Decoders []struct {
			Type    string `json:"type"`
			Content string `json:"content"` // Strip
			Start   int    `json:"start"`   // Strip
		} `json:"decoders"`
	} `json:"decoder"`
	// Normalizer + PreTokenizer drive the two byte-level knobs that vary by
	// family (NFC-or-none, digit-run cap); kept raw and parsed in initByteLevel.
	Normalizer   json.RawMessage `json:"normalizer"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
}

// parseMerges normalizes the two HF merge encodings into [left,right] pairs.
// Newer files use a pair array ([["a","b"],…]); older ones (Llama-3, GPT-2)
// use one space-joined string per merge ("a b"). Byte-level pieces never
// contain a literal space (it is encoded as Ġ), so the single separating
// space is unambiguous.
func parseMerges(raw json.RawMessage) ([][2]string, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	// Pair-array form.
	var pairs [][]string
	if err := json.Unmarshal(raw, &pairs); err == nil {
		out := make([][2]string, len(pairs))
		for i, p := range pairs {
			if len(p) != 2 {
				return nil, fmt.Errorf("merge %d has %d parts, want 2", i, len(p))
			}
			out[i] = [2]string{p[0], p[1]}
		}
		return out, nil
	}
	// Flat space-joined form.
	var flat []string
	if err := json.Unmarshal(raw, &flat); err != nil {
		return nil, fmt.Errorf("merges: not a pair array or string array: %w", err)
	}
	out := make([][2]string, len(flat))
	for i, m := range flat {
		l, r, ok := strings.Cut(m, " ")
		if !ok {
			return nil, fmt.Errorf("merge %d %q has no space separator", i, m)
		}
		out[i] = [2]string{l, r}
	}
	return out, nil
}

// Load reads a tokenizer from a tokenizer.json file, a checkpoint directory (tokenizer.json, vocab.json + merges.txt,
// tekken.json, or tiktoken.model + tokenizer_config.json), a .gguf file (from its header metadata alone), or a .giw
// prequantized bundle (extracting only its trailing tokenizer section without reading the weights). The legacy
// tokenizer.model SentencePiece protobuf is not supported.
func Load(path string) (*Tokenizer, error) {
	jsonPath := path
	if fi, err := os.Stat(path); err == nil && fi.IsDir() {
		jsonPath = filepath.Join(path, "tokenizer.json")
	} else if err == nil {
		switch magic := sniffFileMagic(path); {
		case string(magic[:4]) == "GGUF":
			return LoadGGUF(path)
		case string(magic[:5]) == "GINFB":
			return loadGIWBundle(path)
		case string(magic[:5]) == "GINFW":
			return nil, fmt.Errorf("tokenizer.Load: %s is a weights-only .giw blob without a bundled tokenizer", path)
		}
	}
	raw, err := os.ReadFile(jsonPath)
	if err != nil {
		// A Qwen2-class repo without a tokenizer.json (Qwen3-ASR's) is assembled from its vocab.json + merges.txt, as transformers does.
		if isNotExist(err) && jsonPath != path {
			if t, verr := LoadVocabMerges(path); verr == nil {
				return t, nil
			} else if !errors.Is(verr, ErrNoVocabMerges) {
				return nil, verr
			}
			// A Mistral-format repo (Voxtral) ships tekken.json and no tokenizer.json.
			if raw, terr := os.ReadFile(filepath.Join(path, "tekken.json")); terr == nil {
				return LoadTekken(raw)
			}
			// A tiktoken-format repo (Qwen 4) ships tiktoken.model + tokenizer_config.json and no root tokenizer.json.
			if t, terr := LoadTiktoken(path); terr == nil {
				return t, nil
			} else if !errors.Is(terr, ErrNoTiktoken) {
				return nil, terr
			}
		}
		return nil, fmt.Errorf("tokenizer.Load: %w", err)
	}
	return parseTokenizerJSON(raw, jsonPath, filepath.Dir(jsonPath))
}

// sniffFileMagic reads up to the first five bytes of path so Load can dispatch binary GGUF and .giw containers before
// calling os.ReadFile.
func sniffFileMagic(path string) [5]byte {
	var magic [5]byte
	f, err := os.Open(path)
	if err != nil {
		return magic
	}
	defer f.Close()
	_, _ = io.ReadFull(f, magic[:])
	return magic
}

// loadGIWBundle extracts only the trailing tokenizer section of a v3 GINFB .giw bundle via ReadAt, skipping the weights
// blob so multi-GB bundles never read their weights into memory.
func loadGIWBundle(path string) (*Tokenizer, error) {
	const (
		giwBundleMagic   = "GINFB"
		giwBundleVersion = 3
		giwBlobOffset    = 64
	)
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.Load: %w", err)
	}
	defer f.Close()
	var hdr [17]byte
	if _, err := f.ReadAt(hdr[:], 0); err != nil {
		return nil, fmt.Errorf("tokenizer.Load: read .giw header %s: %w", path, err)
	}
	if string(hdr[:5]) != giwBundleMagic {
		return nil, fmt.Errorf("tokenizer.Load: %s: bad .giw magic %q", path, hdr[:5])
	}
	if ver := binary.LittleEndian.Uint32(hdr[5:9]); ver != giwBundleVersion {
		return nil, fmt.Errorf("tokenizer.Load: %s: .giw bundle frame v%d, want v%d", path, ver, giwBundleVersion)
	}
	fi, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("tokenizer.Load: %w", err)
	}
	if fi.Size() < giwBlobOffset+4 {
		return nil, fmt.Errorf("tokenizer.Load: %s: .giw file size %d too short for header", path, fi.Size())
	}
	wLen := binary.LittleEndian.Uint64(hdr[9:17])
	if wLen > uint64(fi.Size()-giwBlobOffset-4) {
		return nil, fmt.Errorf("tokenizer.Load: %s: .giw weights length %d exceeds file size %d", path, wLen, fi.Size())
	}
	tokOff := int64(giwBlobOffset) + int64(wLen)
	var tl [4]byte
	if _, err := f.ReadAt(tl[:], tokOff); err != nil {
		return nil, fmt.Errorf("tokenizer.Load: %s: read .giw tokenizer length: %w", path, err)
	}
	tokLen := int64(binary.LittleEndian.Uint32(tl[:]))
	if avail := fi.Size() - (tokOff + 4); tokLen > avail {
		return nil, fmt.Errorf("tokenizer.Load: %s: .giw tokenizer length %d exceeds %d remaining bytes", path, tokLen, avail)
	}
	if tokLen == 0 {
		return nil, fmt.Errorf("tokenizer.Load: %s carries no bundled tokenizer", path)
	}
	tok := make([]byte, tokLen)
	if _, err := f.ReadAt(tok, tokOff+4); err != nil {
		return nil, fmt.Errorf("tokenizer.Load: %s: read .giw tokenizer: %w", path, err)
	}
	if tk, gerr := LoadGGUFBytes(tok); gerr == nil {
		return tk, nil
	} else if tk, jerr := LoadJSONBytes(tok); jerr == nil {
		return tk, nil
	} else {
		return nil, fmt.Errorf("tokenizer.Load: %s: bundled tokenizer is neither GGUF (%w) nor tokenizer.json (%w)", path, gerr, jerr)
	}
}

// LoadJSONBytes parses a tokenizer from raw tokenizer.json bytes: the dir-less twin of Load. Used
// for the tokenizer carried in a prequant .giw built from a SAFETENSORS model, whose tok half is the
// tokenizer.json itself (LoadGGUFBytes expects GGUF metadata instead). Self-contained
// tokenizer.json only: it passes an EMPTY sibling dir, so a byte-level pipeline never reads a
// tokenizer_config.json from the process working directory (an unrelated one would give the wrong
// BOS and template fingerprint).
func LoadJSONBytes(raw []byte) (*Tokenizer, error) {
	return parseTokenizerJSON(raw, "tokenizer.json", "")
}

// parseTokenizerJSON builds a Tokenizer from raw tokenizer.json bytes. jsonPath is the display path
// (for error messages only). siblingDir is where a byte-level pipeline looks for sibling files
// (tokenizer_config.json): pass "" for no-sibling mode (a self-contained blob load), NOT
// filepath.Dir of a bare filename, which resolves to "." (the CWD) and would read an unrelated
// config. Split out from Load so the parse, the untrusted-input surface, is testable and fuzzable
// without a file on disk.
func parseTokenizerJSON(raw []byte, jsonPath, siblingDir string) (*Tokenizer, error) {
	var tj tokenizerJSON
	if err := json.Unmarshal(raw, &tj); err != nil {
		return nil, fmt.Errorf("tokenizer.Load: parse %s: %w", jsonPath, err)
	}
	// model.type is "BPE" for Gemma/Qwen3/Llama-3; GPT-2's tokenizer.json omits
	// it, but its merges + byte-level pipeline are the same BPE machinery, so an
	// empty type is accepted (anything else is a genuine mismatch).
	if tj.Model.Type != "BPE" && tj.Model.Type != "" {
		return nil, fmt.Errorf("tokenizer.Load: unsupported model type %q (want BPE)", tj.Model.Type)
	}
	if len(tj.Model.Vocab) == 0 {
		return nil, fmt.Errorf("tokenizer.Load: empty vocab in %s", jsonPath)
	}

	merges, err := parseMerges(tj.Model.Merges)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.Load: parse %s: %w", jsonPath, err)
	}

	t := &Tokenizer{
		vocab:        tj.Model.Vocab,
		merges:       newMergeTable(len(merges)),
		byteFallback: tj.Model.ByteFallback,
		ignoreMerges: tj.Model.IgnoreMerges,
		byteToVal:    make(map[int32]byte, 256),
	}
	if byteLevelDecoder(&tj) {
		t.mode = modeByteLevel
	}

	// id → piece, sized to the max id so every produced id is renderable.
	// Added/special tokens may live outside model.vocab with higher ids (Qwen
	// keeps its <|im_*|> tokens only in added_tokens), so fold them in too —
	// otherwise Decode can't render an emitted special id.
	// Every id must be a valid non-negative index below a sane ceiling. An
	// untrusted tokenizer.json could otherwise carry a negative id (index panic
	// in the fill loops below) or a huge one (maxID+1 overflows int32 to negative
	// → make panics, or a multi-GB idToPiece). The ceiling is far above any real
	// vocabulary (largest ~300K) but bounds the allocation.
	maxID := int32(-1)
	for piece, id := range tj.Model.Vocab {
		if id < 0 || id > maxTokenID {
			return nil, fmt.Errorf("tokenizer.Load: vocab id %d for %q out of range [0,%d]", id, piece, maxTokenID)
		}
		if id > maxID {
			maxID = id
		}
	}
	for _, a := range tj.AddedTokens {
		if a.ID < 0 || a.ID > maxTokenID {
			return nil, fmt.Errorf("tokenizer.Load: added-token id %d out of range [0,%d]", a.ID, maxTokenID)
		}
		if a.ID > maxID {
			maxID = a.ID
		}
	}
	t.idToPiece = make([]string, maxID+1)
	for piece, id := range tj.Model.Vocab {
		t.idToPiece[id] = piece
	}
	for _, a := range tj.AddedTokens {
		t.idToPiece[a.ID] = a.Content
		if _, ok := t.vocab[a.Content]; !ok {
			t.vocab[a.Content] = a.ID
		}
	}

	// Merge ranks: position in the list is the priority.
	for i, m := range merges {
		t.merges.add(t, m[0], m[1], int32(i))
	}

	// Per-family setup: byte tables + special-token resolution differ.
	switch t.mode {
	case modeGemma:
		if err := t.initGemma(&tj); err != nil {
			return nil, err
		}
		// The chat template lives in tokenizer_config.json (or chat_template.jinja) beside tokenizer.json,
		// as for the byte-level families; without it chat.Detect gets no template and Phi-3 and Mistral
		// fall to raw completion. siblingDir == "" is the blob load, which reads no siblings.
		if siblingDir != "" {
			t.chatTemplate = readTokenizerConfig(siblingDir).ChatTemplate
		}
	case modeByteLevel:
		if err := t.initByteLevel(&tj, siblingDir); err != nil {
			return nil, err
		}
	}

	// Added-vocabulary trie: every added-token surface form is matched
	// (longest-first) against the raw text before normalization/BPE.
	t.added = newAddedTrie()
	for _, a := range tj.AddedTokens {
		t.added.add(a.Content, a.ID)
		t.markAdded(int(a.ID))
		if !a.Special {
			t.content.plain = append(t.content.plain, addedToken{a.Content, a.ID})
		}
		if a.RStrip {
			t.setRstrip(a.ID, true)
		}
	}

	return t, nil
}

// initGemma sets up the SentencePiece byte-fallback path: the "<0xNN>" byte tokens and the
// (required) BOS/EOS tokens. These are mandatory for this family, so a missing one is a load error.
func (t *Tokenizer) initGemma(tj *tokenizerJSON) error {
	// SentencePiece dummy prefix: Llama-2/Mistral prepend a ▁ (and strip one
	// leading space on decode); Gemma 3 has no Prepend normalizer.
	if prependMarker(tj.Normalizer) {
		t.prependSpace = true
		t.stripLeadingSpace = true
	}
	ms, isMetaspace, err := parseMetaspace(tj.PreTokenizer)
	if err != nil {
		return err
	}
	if isMetaspace {
		if t.prependSpace {
			return errors.New("tokenizer.Load: a Metaspace pre-tokenizer beside a Prepend normalizer is not supported")
		}
		if tj.Decoder.Type != "Sequence" {
			// HF's Metaspace decoder neither fuses byte-fallback pieces nor strips as the Sequence does.
			return fmt.Errorf("tokenizer.Load: a Metaspace pre-tokenizer with a %q decoder is not supported", tj.Decoder.Type)
		}
		t.metaspace = ms
		for _, d := range tj.Decoder.Decoders { // a Strip of one leading space after Fuse: the whole text's first space
			if d.Type == "Strip" && d.Content == " " && d.Start >= 1 {
				t.stripLeadingSpace = true
			}
		}
	}

	// Byte-fallback tokens: "<0x00>".."<0xFF>".
	for b := range 256 {
		p := fmt.Sprintf("<0x%02X>", b)
		t.bytePiece[b] = p
		if id, ok := t.vocab[p]; ok {
			t.byteToVal[id] = byte(b)
		} else if t.byteFallback {
			return fmt.Errorf("tokenizer.Load: byte_fallback set but %q missing from vocab", p)
		}
	}

	t.unkPiece = "<unk>"
	if tj.Model.UnkToken != nil {
		t.unkPiece = *tj.Model.UnkToken
	}
	mustID := func(piece string) (int32, error) {
		id, ok := t.vocab[piece]
		if !ok {
			return 0, fmt.Errorf("tokenizer.Load: required token %q not in vocab", piece)
		}
		return id, nil
	}
	if t.unkID, err = mustID(t.unkPiece); err != nil {
		return err
	}
	// BOS/EOS are required under either SentencePiece spelling: Gemma's "<bos>"/"<eos>", or Llama-2's
	// "<s>"/"</s>", which Phi-3 and Mistral use. Pad is optional: Llama-style vocabs have none (-1).
	for _, r := range []struct {
		pieces   []string
		dst      *int
		required bool
	}{
		{[]string{"<bos>", "<s>"}, &t.special.BOS, true},
		{[]string{"<eos>", "</s>"}, &t.special.EOS, true},
		{[]string{"<pad>"}, &t.special.Pad, false},
	} {
		*r.dst = -1
		for _, p := range r.pieces {
			if id, ok := t.vocab[p]; ok {
				*r.dst = int(id)
				break
			}
		}
		if *r.dst < 0 && r.required {
			_, err := mustID(r.pieces[0])
			return fmt.Errorf("%w (nor %q)", err, r.pieces[1:])
		}
	}
	// Chat turn markers are OPTIONAL and family-specific — Gemma 3 uses
	// <start_of_turn>/<end_of_turn>, Gemma 4 renamed them to <|turn>/<turn|>, Qwen uses
	// <|im_start|>/<|im_end|>. A plain-text/base checkpoint may have none. -1 = absent
	// (only chat-template rendering needs them; tokenization/generation doesn't). Mirrors
	// the gguf/bytelevel tokenizers, which already default these to -1.
	t.special.StartOfTurn, t.special.EndOfTurn = -1, -1
	for _, r := range []struct {
		pieces []string
		dst    *int
	}{
		{[]string{"<start_of_turn>", "<|turn>", "<|im_start|>"}, &t.special.StartOfTurn},
		{[]string{"<end_of_turn>", "<turn|>", "<|im_end|>"}, &t.special.EndOfTurn},
	} {
		for _, p := range r.pieces {
			if id, ok := t.vocab[p]; ok {
				*r.dst = int(id)
				break
			}
		}
	}
	return nil
}

// Segment is a span of a rendered chat prompt tagged with whether the tokenizer may recognize
// special/added-token surface forms inside it. Chat templates emit their structural markers as
// Special segments and untrusted message/tool content as non-special ones, so EncodeSegments can
// refuse to promote a "<|im_end|>" typed by a user into a real turn-boundary control token (the
// parse_special distinction). See EncodeSegments.
type Segment struct {
	Text    string
	Special bool
}

// Encode turns text into token ids. If addBOS, prepend the BOS token (the generation prefill
// expects it for Gemma; byte-level families with no BOS ignore the flag). Added/special tokens
// written literally in the text are recognized and emitted as their own ids: do NOT use this on
// untrusted content (a user message, a tool result); use EncodeSegments so injected marker strings
// stay literal.
func (t *Tokenizer) Encode(text string, addBOS bool) ([]int, error) {
	return t.encode(text, addBOS, true)
}

// encode is Encode with an explicit parseSpecial: when false only the content
// vocabulary (SetContentMarkers) is consulted, so every special or marker surface
// form in the text stays ordinary text. The result is otherwise identical to Encode —
// trusted gap text never contains such a form, so on legitimate input the two
// modes agree (the byte-identity property EncodeSegments relies on).
func (t *Tokenizer) encode(text string, addBOS, parseSpecial bool) ([]int, error) {
	return t.encodeAt(text, addBOS, parseSpecial, true)
}

// encodeAt is encode for a text that begins the whole input only when atStart, which a Metaspace "first" prefix needs
// to know (EncodeSegments encodes one segment at a time).
func (t *Tokenizer) encodeAt(text string, addBOS, parseSpecial, atStart bool) ([]int, error) {
	// A vocab loaded without merges AND without scores can DECODE but not encode — refuse rather than
	// return a silently unmerged (wrong) tokenization. A SentencePiece vocab with scores but no merge
	// list (gemma-3 GGUFs) encodes via the score-rank path (mergeRank), so it is allowed. See gguf.go.
	if t.merges.len() == 0 && t.scoreRank == nil {
		return nil, fmt.Errorf("tokenizer: this vocab was loaded without merge ranks or scores (decode-only); cannot Encode")
	}
	if t.vocab == nil {
		return nil, fmt.Errorf("tokenizer.Encode: %w", errors.New("tokenizer not loaded"))
	}
	if t.mode == modeByteLevel {
		return t.encodeByteLevel(text, addBOS, parseSpecial)
	}
	var out []int32
	if addBOS && t.special.BOS >= 0 { // a GGUF llama-family model may carry no BOS key ⇒ BOS == -1; don't emit a garbage id
		out = append(out, int32(t.special.BOS))
	}

	var sc mergeScratch
	gapStart := 0
	i := 0
	flushGap := func(end int) {
		if end > gapStart {
			gap := t.normalizeGap(text[gapStart:end], atStart && gapStart == 0)
			if !t.metaspace.split {
				out = append(out, t.bpe(gap, &sc)...)
				return
			}
			for len(gap) > 0 { // each piece runs from one ▁ to the next (HF's MergedWithNext)
				n := strings.Index(gap[1:], spaceMarker) + 1
				if n == 0 {
					n = len(gap)
				}
				out = append(out, t.bpe(gap[:n], &sc)...)
				gap = gap[n:]
			}
		}
	}
	trie := t.trieFor(parseSpecial)
	for trie != nil && i < len(text) {
		if id, n := trie.match(text, i); n > 0 {
			flushGap(i)
			out = append(out, id)
			i = t.afterAdded(text, id, i+n)
			gapStart = i
			continue
		}
		_, sz := utf8.DecodeRuneInString(text[i:])
		if sz == 0 {
			sz = 1 // defensive: never stall on invalid UTF-8
		}
		i += sz
	}
	flushGap(len(text))

	res := make([]int, len(out))
	for k, v := range out {
		res[k] = int(v)
	}
	return res, nil
}

// EncodeSegments tokenizes a rendered chat prompt from its Render segments: a Special segment is
// parsed WITH the added-token trie (its structural markers become control ids), a content segment
// with only the non-special added tokens SetContentMarkers allows (none until it is called), so a
// user/tool "<|im_end|>" or template marker stays literal text: the parse_special split that stops
// prompt injection from forging turn boundaries. addBOS prepends BOS once up front; templates
// that emit their own BOS marker pass addBOS=false. On legitimate input the id stream is identical
// to Encode(Render(...)): every content segment is exactly one gap between the template's genuine
// special tokens, so no cross-boundary merge is lost.
func (t *Tokenizer) EncodeSegments(segs []Segment, addBOS bool) ([]int, error) {
	var out []int
	if addBOS && t.special.BOS >= 0 {
		out = append(out, int(t.special.BOS))
	}
	stripNext := false
	pos := 0 // bytes of the whole input before this segment
	for _, s := range segs {
		text := s.Text
		atStart := pos == 0
		pos += len(text)
		if stripNext {
			// The previous segment ended in an rstrip token, whose whitespace-swallowing crosses
			// the segment boundary exactly as it would inside one string.
			text = strings.TrimLeftFunc(text, unicode.IsSpace)
		}
		ids, err := t.encodeAt(text, false, s.Special, atStart)
		if err != nil {
			return nil, err
		}
		out = append(out, ids...)
		stripNext = t.endsInRstrip(text, t.trieFor(s.Special)) || stripNext && text == ""
	}
	return out, nil
}

// setRstrip records whether added token id swallows the whitespace to its right.
func (t *Tokenizer) setRstrip(id int32, on bool) {
	if t.rstrip == nil {
		t.rstrip = map[int32]bool{}
	}
	t.rstrip[id] = on
}

// afterAdded returns where encoding resumes after added token id matched text up to end: past
// any whitespace the token swallows (rstrip), else end itself.
func (t *Tokenizer) afterAdded(text string, id int32, end int) int {
	if !t.rstrip[id] {
		return end
	}
	return len(text) - len(strings.TrimLeftFunc(text[end:], unicode.IsSpace))
}

// endsInRstrip reports whether text's last match against trie (nil: none) is an rstrip added token that reaches the
// end of the text, scanning exactly as encode does.
func (t *Tokenizer) endsInRstrip(text string, trie *addedTrie) bool {
	if len(t.rstrip) == 0 || trie == nil {
		return false
	}
	last := false
	for i := 0; i < len(text); {
		if id, n := trie.match(text, i); n > 0 {
			i = t.afterAdded(text, id, i+n)
			last = t.rstrip[id] && i == len(text)
			continue
		}
		_, sz := utf8.DecodeRuneInString(text[i:])
		if sz == 0 {
			sz = 1
		}
		i += sz
		last = false
	}
	return last
}

// normalize applies the SentencePiece space normalizer: replace every ASCII
// space with the ▁ marker. (Tabs, newlines and other whitespace are left as-is
// — the added-vocabulary split handles the newline-run tokens.)
func normalize(s string) string {
	return strings.ReplaceAll(s, " ", spaceMarker)
}

// normalizeGap normalizes one raw text gap for the modeGemma BPE: replace
// spaces with ▁ and, for SentencePiece models that use a dummy prefix
// (prependSpace — Llama-2/Mistral), prepend a leading ▁. Gemma sets neither
// flag, so this is a plain space-replace there. The prepended ▁ is a literal
// marker, not a space, so the order relative to normalize is immaterial.
// A Metaspace pre-tokenizer prepends instead as HF's does: only to a gap that
// does not already start with ▁, and under "first" only to the gap at the start
// of the whole input (atStart).
func (t *Tokenizer) normalizeGap(s string, atStart bool) string {
	s = normalize(s)
	switch {
	case t.prependSpace:
		s = spaceMarker + s
	case strings.HasPrefix(s, spaceMarker):
	case t.metaspace.prepend == metaspaceAlways, t.metaspace.prepend == metaspaceFirst && atStart:
		s = spaceMarker + s
	}
	return s
}

// metaspace is a tokenizer.json Metaspace pre-tokenizer: whether it prepends ▁ to a gap, and whether it splits a
// gap into pieces at each ▁ before BPE.
type metaspace struct {
	prepend metaspacePrepend
	split   bool
}

type metaspacePrepend uint8

const (
	metaspaceNever metaspacePrepend = iota
	metaspaceFirst
	metaspaceAlways
)

// parseMetaspace reads a Metaspace pre-tokenizer. ok is false for any other pre-tokenizer. It refuses a shape it
// cannot reproduce exactly: a replacement other than ▁, an unknown prepend_scheme, a Metaspace inside a Sequence, or a
// Metaspace beside a Prepend normalizer.
func parseMetaspace(raw json.RawMessage) (m metaspace, ok bool, err error) {
	if len(raw) == 0 {
		return metaspace{}, false, nil
	}
	var node struct {
		Type           string            `json:"type"`
		Replacement    string            `json:"replacement"`
		PrependScheme  string            `json:"prepend_scheme"`
		AddPrefixSpace *bool             `json:"add_prefix_space"` // the field's name before prepend_scheme
		Split          *bool             `json:"split"`
		PreTokenizers  []json.RawMessage `json:"pretokenizers"`
	}
	if json.Unmarshal(raw, &node) != nil {
		return metaspace{}, false, nil
	}
	if node.Type == "Sequence" {
		for _, p := range node.PreTokenizers {
			if _, inner, _ := parseMetaspace(p); inner {
				return metaspace{}, false, errors.New("tokenizer.Load: a Metaspace pre-tokenizer inside a Sequence is not supported")
			}
		}
		return metaspace{}, false, nil
	}
	if node.Type != "Metaspace" {
		return metaspace{}, false, nil
	}
	if node.Replacement != spaceMarker {
		return metaspace{}, false, fmt.Errorf("tokenizer.Load: Metaspace replacement %q is not supported (want %q)", node.Replacement, spaceMarker)
	}
	switch node.PrependScheme {
	case "always":
		m.prepend = metaspaceAlways
	case "first":
		m.prepend = metaspaceFirst
	case "never":
	case "":
		if node.AddPrefixSpace == nil || *node.AddPrefixSpace {
			m.prepend = metaspaceAlways
		}
	default:
		return metaspace{}, false, fmt.Errorf("tokenizer.Load: Metaspace prepend_scheme %q is not supported", node.PrependScheme)
	}
	m.split = node.Split == nil || *node.Split // HF's default is to split
	return m, true, nil
}

// prependMarker reports whether a normalizer prepends the ▁ SentencePiece
// dummy prefix (Llama-2/Mistral SPM do; Gemma 3 does not). Recurses a Sequence.
func prependMarker(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return false
	}
	var node struct {
		Type        string            `json:"type"`
		Prepend     string            `json:"prepend"`
		Normalizers []json.RawMessage `json:"normalizers"`
	}
	if json.Unmarshal(raw, &node) != nil {
		return false
	}
	if node.Type == "Prepend" {
		return node.Prepend == spaceMarker
	}
	if node.Type == "Sequence" {
		if slices.ContainsFunc(node.Normalizers, prependMarker) {
			return true
		}
	}
	return false
}

// bpe segments a normalized gap into ids: per-rune initial symbols (byte
// fallback for out-of-vocab runes), then greedy merge of the lowest-rank
// adjacent pair (leftmost on ties) until none remain.
func (t *Tokenizer) bpe(gap string, sc *mergeScratch) []int32 {
	if gap == "" {
		return nil
	}
	syms := make([]string, 0, len(gap))
	for i, r := range gap {
		s := runeAt(gap, i, r)
		if _, ok := t.vocab[s]; ok {
			syms = append(syms, s)
			continue
		}
		if t.byteFallback {
			for _, b := range []byte(s) {
				syms = append(syms, t.bytePiece[b])
			}
			continue
		}
		syms = append(syms, t.unkPiece)
	}

	syms = t.mergeSymbols(syms, sc)

	ids := make([]int32, len(syms))
	for k, s := range syms {
		if id, ok := t.vocab[s]; ok {
			ids[k] = id
		} else {
			ids[k] = t.unkID // unreachable under byte fallback
		}
	}
	return ids
}

// runeAt is string(r) for the rune r found at byte i when ranging over s, without allocating. An invalid byte ranges as
// U+FFFD, which is not the byte itself.
func runeAt(s string, i int, r rune) string {
	if r == utf8.RuneError {
		return "\uFFFD"
	}
	return s[i : i+utf8.RuneLen(r)]
}

// mergeSymbols is the shared BPE core, called by both families (only the initial symbol
// construction and the id mapping around it differ): it applies BPE merges to syms in ascending
// rank order, leftmost first on a tie, until no adjacent pair has a known rank. Behaviorally
// identical to the naive "rescan for the globally best pair each step" (the golden-parity tests gate
// this), but O(n log n) via a min-heap over a doubly-linked list instead of O(n²): Gemma has no
// pretokenizer, so a whole inter-added-token gap arrives here as ONE unit, and a rescan turns a few
// hundred KB of client text into minutes of CPU. It returns syms resliced to hold the merged symbols. sc is working memory,
// reused between calls by the one goroutine that owns it.
func (t *Tokenizer) mergeSymbols(syms []string, sc *mergeScratch) []string {
	n := len(syms)
	if n < 2 {
		return syms
	}
	if cap(sc.nodes) < n {
		sc.nodes = make([]mergeNode, n)
	}
	nodes := sc.nodes[:n]

	// Every node's text is a range of one string, so a merge moves a boundary and concatenates nothing.
	size := 0
	for _, s := range syms {
		size += len(s)
	}
	var b strings.Builder
	b.Grow(size)
	for i, s := range syms {
		nodes[i] = mergeNode{start: b.Len(), end: b.Len() + len(s), id: t.pieceID(s), prev: int32(i - 1), next: int32(i + 1), alive: true}
		b.WriteString(s)
	}
	nodes[n-1].next = -1
	joined := b.String()

	rank := func(l, r int32) (int32, bool) {
		ln, rn := &nodes[l], &nodes[r]
		return t.mergeRank(ln.id, rn.id, joined[ln.start:ln.end], joined[rn.start:rn.end], joined[ln.start:rn.end])
	}

	// A candidate's key packs (rank, leftNodeIndex) so the heap pops the lowest rank
	// and, on a tie, the leftmost node — the same choice the rescan made. Node indices
	// never change, and surviving nodes keep left-to-right order, so leftmost-by-index
	// == leftmost-in-the-old-array.
	h := sc.heap[:0]
	pushPair := func(left int32) {
		if left < 0 {
			return
		}
		r := nodes[left].next
		if r < 0 {
			return
		}
		if rk, ok := rank(left, r); ok {
			h = pushCand(h, mergeCand{key: int64(rk)<<32 | int64(left), left: left, right: r})
		}
	}
	for i := int32(0); i+1 < int32(n); i++ {
		pushPair(i)
	}
	for len(h) > 0 {
		var c mergeCand
		h, c = popCand(h)
		left, right := &nodes[c.left], &nodes[c.right]
		if !left.alive || !right.alive || left.next != c.right {
			continue // one endpoint was already merged away
		}
		// The left node's text may have grown since this candidate was queued (a fresh
		// candidate with the correct rank was pushed then); re-derive the rank and drop
		// this one if it no longer matches.
		if rk, ok := rank(c.left, c.right); !ok || int64(rk)<<32|int64(c.left) != c.key {
			continue
		}
		left.end = right.end
		left.id = t.pieceID(joined[left.start:left.end])
		right.alive = false
		left.next = right.next
		if right.next >= 0 {
			nodes[right.next].prev = c.left
		}
		pushPair(left.prev) // the pair to the left now has a new right text
		pushPair(c.left)    // and this node has a new right neighbor
	}
	sc.heap = h
	out := syms[:0] // node 0 is never a right child, so it stays the live head
	for i := int32(0); i >= 0; i = nodes[i].next {
		out = append(out, joined[nodes[i].start:nodes[i].end])
	}
	return out
}

// mergeRank returns the merge priority of the adjacent pair (left, right): lower rank merges first,
// leftmost on a tie (the heap packs rank<<32|leftIndex). li and ri are the pieces' pieceIDs. In BPE mode it is the
// merges rank of the two source pieces; in SPM-scores mode (scoreRank != nil, no merge list) it is the score-rank of the
// CONCATENATED token both (left+right), so the highest-scoring merge fires first — the SentencePiece order.
func (t *Tokenizer) mergeRank(li, ri int32, left, right, both string) (int32, bool) {
	if t.scoreRank != nil {
		if id, ok := t.vocab[both]; ok && int(id) < len(t.scoreRank) && t.scoreRank[id] >= 0 {
			return t.scoreRank[id], true
		}
		return 0, false
	}
	return t.merges.rank(li, ri, left, right)
}

// buildScoreRank turns per-id SentencePiece scores into a merge-priority rank: rank 0 is the
// highest-scoring token, so a lower rank merges first (matching mergeSymbols' min-heap). Tokens with
// the SAME score share a rank, so on a score tie the heap key's leftIndex, not the token id, decides
// and two equal-score merges at different positions fire left-to-right, matching llama.cpp's
// leftmost-position SPM order. Giving every id a distinct rank would let a same-score merge on a
// lower id fire ahead of a leftward one, silently diverging from the reference tokenization.
func buildScoreRank(scores []float32) []int32 {
	order := make([]int32, len(scores))
	for i := range order {
		order[i] = int32(i)
	}
	slices.SortFunc(order, func(a, b int32) int {
		return cmp.Or(cmp.Compare(scores[b], scores[a]), cmp.Compare(a, b))
	})
	rank := make([]int32, len(scores))
	for r, id := range order {
		if r > 0 && scores[id] == scores[order[r-1]] {
			rank[id] = rank[order[r-1]] // same score → same rank (leftmost position breaks the tie)
		} else {
			rank[id] = int32(r)
		}
	}
	return rank
}

// mergeCand is one candidate BPE merge on the heap; key = rank<<32 | leftIndex.
type mergeCand struct {
	key         int64
	left, right int32
}

// mergeNode is one symbol in mergeSymbols' linked list. Its text is the merge's joined string from start to end.
type mergeNode struct {
	start, end int
	id         int32 // the text's pieceID, -1 when it has none
	prev, next int32
	alive      bool
}

// mergeScratch is the working memory of the merges of one Encode call, reused so a prompt's thousands of short pretokens do
// not each allocate it. It is not safe to share: a Tokenizer serves concurrent requests, so each call holds its own.
type mergeScratch struct {
	syms  []string // the initial symbols of the pretoken being merged, built by appendByteLevel
	nodes []mergeNode
	heap  []mergeCand
}

// pushCand and popCand are container/heap's Push and Pop on the candidate slice, in its sift order, without boxing a
// candidate in an interface on each call.
func pushCand(h []mergeCand, c mergeCand) []mergeCand {
	h = append(h, c)
	for j := len(h) - 1; ; {
		i := (j - 1) / 2 // parent
		if i == j || h[j].key >= h[i].key {
			break
		}
		h[i], h[j] = h[j], h[i]
		j = i
	}
	return h
}

func popCand(h []mergeCand) ([]mergeCand, mergeCand) {
	n := len(h) - 1
	h[0], h[n] = h[n], h[0]
	for i := 0; ; {
		j := 2*i + 1 // left child
		if j >= n {
			break
		}
		if r := j + 1; r < n && h[r].key < h[j].key {
			j = r
		}
		if h[j].key >= h[i].key {
			break
		}
		h[i], h[j] = h[j], h[i]
		i = j
	}
	return h[:n], h[n]
}

// Decode turns token ids back into text: render each piece (with ▁ → space),
// fusing runs of byte-fallback pieces back into their raw UTF-8 bytes. Special
// tokens render as their literal surface form (e.g. "<eos>") — the generation
// loop is responsible for stopping at EOS, not Decode.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	// Whole-sequence decode DOES strip the single leading dummy-prefix space
	// (Llama-2/Mistral; Gemma leaves it) — it is the prefix of the SEQUENCE.
	return t.decode(ids, t.stripLeadingSpace)
}

// decode renders ids to text; stripLeading applies the SentencePiece dummy-prefix
// leading-space strip to the assembled string. The strip is a sequence-level concern
// (the space belongs to the first token of the whole sequence), so per-piece callers
// pass false — see DecodePiece.
func (t *Tokenizer) decode(ids []int, stripLeading bool) (string, error) {
	if t.mode == modeByteLevel {
		return t.decodeByteLevel(ids)
	}
	var sb strings.Builder
	var pending []byte
	flush := func() {
		if len(pending) > 0 {
			sb.Write(pending)
			pending = pending[:0]
		}
	}
	for _, id := range ids {
		if id < 0 || id >= len(t.idToPiece) {
			return "", fmt.Errorf("tokenizer.Decode: id %d out of range [0,%d)", id, len(t.idToPiece))
		}
		if b, ok := t.byteToVal[int32(id)]; ok {
			pending = append(pending, b)
			continue
		}
		flush()
		sb.WriteString(strings.ReplaceAll(t.idToPiece[id], spaceMarker, " "))
	}
	flush()
	out := sb.String()
	if stripLeading {
		out = strings.TrimPrefix(out, " ")
	}
	return out, nil
}

// DecodeContinuation decodes ids that CONTINUE an existing sequence rather than forming one, so the
// SentencePiece dummy-prefix strip does NOT apply: that space belongs to the first token of the
// whole sequence, and these ids are not it. Decode on a generation whose first token is `▁Paris`
// would return "Paris" on a dummy-prefix family (Llama-2/Mistral) where OpenAI and llama.cpp return
// " Paris".
//
// Byte-level tokenizers never strip, so this is identical to Decode for them.
func (t *Tokenizer) DecodeContinuation(ids []int) (string, error) {
	return t.decode(ids, false)
}

// DecodePiece decodes a single id to its display string, used for token streaming. A lone
// byte-fallback piece may be an incomplete UTF-8 sequence; callers that stream should buffer across
// calls (a demo concern, not the tokenizer's).
//
// It does NOT apply the whole-sequence dummy-prefix strip: that space belongs to the first token of
// the SEQUENCE, so stripping it per piece would drop the leading space of EVERY "▁word" token (a
// caller printing piece-by-piece would emit "Theanswerisfour"). A streaming caller that wants the
// sequence's own leading space trimmed does it once on the assembled output.
func (t *Tokenizer) DecodePiece(id int) (string, error) {
	return t.decode([]int{id}, false)
}

// TokenText returns the raw surface bytes a single token id contributes when decoded: the per-token
// building block for byte-level constrained decoding (mapping the vocab onto a grammar). Unlike
// Decode it does NO whole-sequence post-processing: no SentencePiece leading-space strip, and no
// fusing of adjacent byte-fallback pieces. A byte-level piece is mapped through the byte decoder; a
// SentencePiece byte-fallback token yields its single raw byte; a normal SentencePiece piece has ▁
// mapped to a space. An out-of-range id returns nil.
//
// Special tokens render as their literal surface form. A grammar masks that surface out only where it
// is illegal in context (a literal '<' outside a JSON string): INSIDE a JSON string value it is
// ordinary printable text and is NOT masked. Known limitation, deferred: see constrain.Masker's
// maskID and docs/code-notes/constrain.md#Masker.maskID.
func (t *Tokenizer) TokenText(id int) []byte {
	if id < 0 || id >= len(t.idToPiece) {
		return nil
	}
	if t.mode == modeByteLevel {
		// An ADDED token's surface is stored verbatim, not byte-level-encoded (see Tokenizer.isAdded). This
		// function feeds the constrained-decoding mask table and logprobs, so a wrong surface here is a
		// wrong grammar mask, not just a display glitch.
		if id < len(t.isAdded) && t.isAdded[id] {
			return []byte(t.idToPiece[id])
		}
		var buf []byte
		for _, r := range t.idToPiece[id] {
			if b, ok := t.byteDecoder[r]; ok {
				buf = append(buf, b)
			} else {
				buf = utf8.AppendRune(buf, r) // defensive: non-byte-level rune
			}
		}
		return buf
	}
	// modeGemma: byte-fallback token → its raw byte; else ▁ → space.
	if b, ok := t.byteToVal[int32(id)]; ok {
		return []byte{b}
	}
	return []byte(strings.ReplaceAll(t.idToPiece[id], spaceMarker, " "))
}

// markAdded records id as an added/special token; see the isAdded field.
func (t *Tokenizer) markAdded(id int) {
	if id < 0 {
		return
	}
	if id >= len(t.isAdded) {
		grown := make([]bool, id+1)
		copy(grown, t.isAdded)
		t.isAdded = grown
	}
	t.isAdded[id] = true
}

// byteLevelDecoder reports whether tokenizer.json's decoder is GPT-2 byte-level: a ByteLevel decoder, or a Sequence of
// ByteLevel decoders only. A Sequence with anything else in it keeps the SentencePiece routing it had.
func byteLevelDecoder(tj *tokenizerJSON) bool {
	switch tj.Decoder.Type {
	case "ByteLevel":
		return true
	case "Sequence":
		if len(tj.Decoder.Decoders) == 0 {
			return false
		}
		for _, d := range tj.Decoder.Decoders {
			if d.Type != "ByteLevel" {
				return false
			}
		}
		return true
	}
	return false
}
