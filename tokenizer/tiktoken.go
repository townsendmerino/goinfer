package tokenizer

import (
	"bufio"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// Tiktoken-format directory loader (tiktoken.model + tokenizer_config.json), used by checkpoints
// such as Qwen 4 that ship raw tiktoken mergeable ranks instead of a root tokenizer.json.
//
// Each line of tiktoken.model is "<base64-bytes> <rank>". tiktoken encodes a pretoken by taking
// the whole piece if it is in mergeable_ranks (ignoreMerges), and otherwise repeatedly merging
// the adjacent pair whose concatenation has the lowest rank. Setting Tokenizer.scoreRank[id] = rank
// for base tokens (and -1 for added/special tokens) runs the exact same algorithm on the shared
// mergeSymbols heap without deriving a separate merge table.

// ErrNoTiktoken is returned when a directory does not hold a tiktoken.model + tokenizer_config.json
// pair this package can assemble.
var ErrNoTiktoken = errors.New("tokenizer: no tiktoken.model + tokenizer_config.json")

// qwen4ReservedSpecialTokens is the number of special/reserved slots Qwen4Tokenizer appends after
// the base vocabulary (248,044 base + 276 special/reserved = 248,320).
const qwen4ReservedSpecialTokens = 276

// LoadTiktoken loads a byte-level BPE tokenizer from a directory containing tiktoken.model and
// tokenizer_config.json (with pretokenize_regex and added_tokens_decoder).
func LoadTiktoken(dir string) (*Tokenizer, error) {
	modelPath := filepath.Join(dir, "tiktoken.model")
	mf, err := os.Open(modelPath)
	if err != nil {
		if isNotExist(err) {
			return nil, fmt.Errorf("%w: %w", ErrNoTiktoken, err)
		}
		return nil, fmt.Errorf("tokenizer.LoadTiktoken: %w", err)
	}
	defer mf.Close()

	cfgRaw, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json"))
	if err != nil {
		if isNotExist(err) {
			return nil, fmt.Errorf("%w: %w", ErrNoTiktoken, err)
		}
		return nil, fmt.Errorf("tokenizer.LoadTiktoken: %w", err)
	}
	var cfg struct {
		Class            string `json:"tokenizer_class"`
		PretokenizeRegex string `json:"pretokenize_regex"`
		Added            map[string]struct {
			Content string `json:"content"`
			RStrip  bool   `json:"rstrip"`
		} `json:"added_tokens_decoder"`
	}
	if err := json.Unmarshal(cfgRaw, &cfg); err != nil {
		return nil, fmt.Errorf("tokenizer.LoadTiktoken: parse %s/tokenizer_config.json: %w", dir, err)
	}
	if cfg.PretokenizeRegex == "" {
		return nil, fmt.Errorf("%w: tokenizer_config.json has no pretokenize_regex", ErrNoTiktoken)
	}

	enc, dec := buildByteLevelTables()
	type baseEntry struct {
		piece string
		rank  int32
	}
	var base []baseEntry
	maxID := int32(-1)
	var buf []byte
	sc := bufio.NewScanner(mf)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimRight(sc.Text(), "\r")
		if line == "" {
			continue
		}
		b64, rankStr, ok := strings.Cut(line, " ")
		if !ok || b64 == "" || rankStr == "" {
			return nil, fmt.Errorf("tokenizer.LoadTiktoken: %s:%d: malformed line", modelPath, lineNo)
		}
		rawBytes, err := base64.StdEncoding.DecodeString(b64)
		if err != nil {
			return nil, fmt.Errorf("tokenizer.LoadTiktoken: %s:%d: decode base64: %w", modelPath, lineNo, err)
		}
		rank64, err := strconv.ParseInt(rankStr, 10, 32)
		if err != nil || rank64 < 0 || rank64 > maxTokenID {
			return nil, fmt.Errorf("tokenizer.LoadTiktoken: %s:%d: rank %q out of range [0,%d]", modelPath, lineNo, rankStr, maxTokenID)
		}
		rank := int32(rank64)
		if rank > maxID {
			maxID = rank
		}
		buf = buf[:0]
		for _, b := range rawBytes {
			buf = utf8.AppendRune(buf, enc[b])
		}
		base = append(base, baseEntry{piece: string(buf), rank: rank})
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("tokenizer.LoadTiktoken: %w", err)
	}
	if len(base) == 0 {
		return nil, fmt.Errorf("tokenizer.LoadTiktoken: empty %s", modelPath)
	}

	type addedEntry struct {
		id      int32
		content string
		rstrip  bool
	}
	added := make([]addedEntry, 0, len(cfg.Added))
	knownAdded := make(map[int32]bool, len(cfg.Added))
	for idStr, a := range cfg.Added {
		id64, err := strconv.ParseInt(idStr, 10, 32)
		if err != nil || id64 < 0 || id64 > maxTokenID {
			return nil, fmt.Errorf("tokenizer.LoadTiktoken: added_tokens_decoder key %q out of range [0,%d]", idStr, maxTokenID)
		}
		id := int32(id64)
		if id > maxID {
			maxID = id
		}
		added = append(added, addedEntry{id: id, content: a.Content, rstrip: a.RStrip})
		knownAdded[id] = true
	}
	if cfg.Class == "Qwen4Tokenizer" {
		firstSpecial := int32(len(base))
		finalSize := firstSpecial + qwen4ReservedSpecialTokens
		for id := firstSpecial; id < finalSize; id++ {
			if !knownAdded[id] {
				if id > maxID {
					maxID = id
				}
				added = append(added, addedEntry{
					id:      id,
					content: fmt.Sprintf("<|reserved_token_%d|>", id),
				})
			}
		}
	}

	size := int(maxID) + 1
	scoreRank := make([]int32, size)
	for i := range scoreRank {
		scoreRank[i] = -1
	}
	t := &Tokenizer{
		mode:         modeByteLevel,
		vocab:        make(map[string]int32, len(base)+len(added)),
		idToPiece:    make([]string, size),
		scoreRank:    scoreRank,
		ignoreMerges: true,
		byteEncoder:  enc,
		byteDecoder:  dec,
		byteToVal:    make(map[int32]byte, 256),
		normForm:     norm.NFC,
		maxDigits:    digitRunCap(cfg.PretokenizeRegex),
		preShape:     classifySplit(cfg.PretokenizeRegex),
		added:        newAddedTrie(),
	}
	if !walkerImplements(t.preShape) {
		t.preDecline = "pre-tokenizer regex is the " + t.preShape.String() + " alternation, " +
			"which this build does not walk; this model's token ids differ from HF"
	}

	for _, e := range base {
		t.idToPiece[e.rank] = e.piece
		t.vocab[e.piece] = e.rank
		t.scoreRank[e.rank] = e.rank
	}
	for _, a := range added {
		t.idToPiece[a.id] = a.content
		if _, exists := t.vocab[a.content]; !exists {
			t.vocab[a.content] = a.id
		}
		t.added.add(a.content, a.id)
		t.markAdded(int(a.id))
		if a.rstrip {
			t.setRstrip(a.id, true)
		}
		// No added token joins content.plain: tiktoken matches one only where special tokens are
		// allowed, so "special": false in tokenizer_config.json does not make it matchable in content.
	}

	tcfg := readTokenizerConfig(dir)
	lookup := func(piece string) int {
		if id, ok := t.vocab[piece]; piece != "" && ok {
			return int(id)
		}
		return -1
	}
	t.special = SpecialTokens{
		BOS:         lookup(tcfg.BosToken),
		EOS:         lookup(tcfg.EosToken),
		Pad:         lookup(tcfg.PadToken),
		StartOfTurn: lookup("<|im_start|>"),
		EndOfTurn:   lookup("<|im_end|>"),
	}
	t.chatTemplate = tcfg.ChatTemplate
	t.tokenizerClass = cfg.Class
	return t, nil
}
