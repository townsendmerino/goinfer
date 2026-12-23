package connect

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
)

// member is one key of a JSON object with its value's raw text.
type member struct {
	key string
	val json.RawMessage
}

// object is a JSON object that remembers the order of its keys, so a file a person wrote is given back with their
// keys where they put them.
type object []member

// parseObject reads raw as one JSON object. It refuses anything else, and anything encoding/json refuses: a file with
// comments or trailing commas (JSONC) cannot be patched without losing them.
func parseObject(raw []byte) (object, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return nil, errors.New("not a JSON object")
	}
	var o object
	for dec.More() {
		kt, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, ok := kt.(string)
		if !ok {
			return nil, errors.New("object key is not a string")
		}
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, err
		}
		o = append(o, member{key, v})
	}
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, errors.New("text after the object")
	}
	return o, nil
}

// get returns the value of key as an object, empty when the key is absent, and an error when it holds something else.
func (o *object) get(key string) (object, error) {
	for _, m := range *o {
		if m.key == key {
			sub, err := parseObject(m.val)
			if err != nil {
				return nil, fmt.Errorf("%q is not an object: %w", key, err)
			}
			return sub, nil
		}
	}
	return nil, nil
}

// set replaces key's value, or appends the key when it is new.
func (o *object) set(key string, v any) {
	raw, ok := v.(json.RawMessage)
	if !ok {
		if sub, isObj := v.(object); isObj {
			raw = sub.compact()
		} else {
			raw, _ = json.Marshal(v)
		}
	}
	for i := range *o {
		if (*o)[i].key == key {
			(*o)[i].val = raw
			return
		}
	}
	*o = append(*o, member{key, raw})
}

func (o object) has(key string) bool {
	_, ok := o.lookup(key)
	return ok
}

func (o object) lookup(key string) (json.RawMessage, bool) {
	for _, m := range o {
		if m.key == key {
			return m.val, true
		}
	}
	return nil, false
}

func (o *object) del(key string) {
	*o = slices.DeleteFunc(*o, func(m member) bool { return m.key == key })
}

// keyChange records one configuration key or table section touched by connect -write,
// with its state before the first write and the value the latest write left.
type keyChange struct {
	Path          []string        `json:"path"`
	ExistedBefore bool            `json:"existed_before,omitempty"`
	ParentExisted bool            `json:"parent_existed,omitempty"`
	Before        json.RawMessage `json:"before,omitempty"`
	After         json.RawMessage `json:"after,omitempty"`
}

func jsonEqual(a, b json.RawMessage) bool {
	var va, vb any
	if json.Unmarshal(a, &va) != nil || json.Unmarshal(b, &vb) != nil {
		return bytes.Equal(bytes.TrimSpace(a), bytes.TrimSpace(b))
	}
	return reflect.DeepEqual(va, vb)
}

func diffJSON(oldBytes, newBytes []byte, sharedContainers map[string]bool) ([]keyChange, error) {
	var oldObj object
	if len(bytes.TrimSpace(oldBytes)) > 0 {
		var err error
		if oldObj, err = parseObject(oldBytes); err != nil {
			return nil, err
		}
	}
	newObj, err := parseObject(newBytes)
	if err != nil {
		return nil, err
	}
	var out []keyChange
	for _, m := range newObj {
		if sharedContainers[m.key] {
			parentExisted := oldObj.has(m.key)
			oldSub, _ := oldObj.get(m.key)
			newSub, err := newObj.get(m.key)
			if err != nil {
				return nil, err
			}
			for _, sm := range newSub {
				oldVal, oldOK := oldSub.lookup(sm.key)
				if !oldOK || !jsonEqual(oldVal, sm.val) {
					out = append(out, keyChange{
						Path:          []string{m.key, sm.key},
						ExistedBefore: oldOK,
						ParentExisted: parentExisted,
						Before:        oldVal,
						After:         sm.val,
					})
				}
			}
			continue
		}
		oldVal, oldOK := oldObj.lookup(m.key)
		if !oldOK || !jsonEqual(oldVal, m.val) {
			out = append(out, keyChange{
				Path:          []string{m.key},
				ExistedBefore: oldOK,
				Before:        oldVal,
				After:         m.val,
			})
		}
	}
	return out, nil
}

func mergeKeyChanges(prev, fresh []keyChange) []keyChange {
	if len(prev) == 0 {
		return fresh
	}
	out := slices.Clone(prev)
	index := make(map[string]int, len(out))
	for i, c := range out {
		index[strings.Join(c.Path, "\x00")] = i
	}
	for _, f := range fresh {
		k := strings.Join(f.Path, "\x00")
		if i, ok := index[k]; ok {
			out[i].After = f.After
		} else {
			index[k] = len(out)
			out = append(out, f)
		}
	}
	return out
}

// undoJSON restores or removes only the JSON keys connect touched. When fallback is true,
// curBytes is not a plain JSON object so a forced undo must fall back to the raw backup.
func undoJSON(curBytes []byte, path string, rec restoreRecord, force bool) (restored []byte, deleteFile, fallback bool, err error) {
	curObj, perr := parseObject(curBytes)
	if perr != nil {
		if !force {
			return nil, false, false, changedSinceErr(path)
		}
		return nil, false, true, nil
	}
	for _, c := range rec.Changes {
		switch len(c.Path) {
		case 1:
			curVal, curOK := curObj.lookup(c.Path[0])
			if !force && (!curOK || !jsonEqual(curVal, c.After)) {
				return nil, false, false, changedSinceErr(path)
			}
			if c.ExistedBefore {
				curObj.set(c.Path[0], c.Before)
			} else {
				curObj.del(c.Path[0])
			}
		case 2:
			if !curObj.has(c.Path[0]) {
				if !force {
					return nil, false, false, changedSinceErr(path)
				}
				if c.ExistedBefore {
					var sub object
					sub.set(c.Path[1], c.Before)
					curObj.set(c.Path[0], sub)
				}
				continue
			}
			sub, gerr := curObj.get(c.Path[0])
			if gerr != nil {
				if !force {
					return nil, false, false, changedSinceErr(path)
				}
				if c.ExistedBefore {
					var fresh object
					fresh.set(c.Path[1], c.Before)
					curObj.set(c.Path[0], fresh)
				} else if !c.ParentExisted {
					curObj.del(c.Path[0])
				}
				continue
			}
			curVal, curOK := sub.lookup(c.Path[1])
			if !force && (!curOK || !jsonEqual(curVal, c.After)) {
				return nil, false, false, changedSinceErr(path)
			}
			if c.ExistedBefore {
				sub.set(c.Path[1], c.Before)
			} else {
				sub.del(c.Path[1])
			}
			if !c.ParentExisted && len(sub) == 0 {
				curObj.del(c.Path[0])
			} else {
				curObj.set(c.Path[0], sub)
			}
		}
	}
	if !rec.Existed && len(curObj) == 0 {
		return nil, true, false, nil
	}
	return curObj.text(), false, false, nil
}

func changedSinceErr(path string) error {
	return fmt.Errorf("%s has changed since `connect -write`; -undo would discard that change (-force restores anyway)", path)
}

func (o *object) compact() json.RawMessage {
	var b bytes.Buffer
	b.WriteByte('{')
	for i, m := range *o {
		if i > 0 {
			b.WriteByte(',')
		}
		k, _ := json.Marshal(m.key)
		b.Write(k)
		b.WriteByte(':')
		b.Write(m.val)
	}
	b.WriteByte('}')
	return b.Bytes()
}

// text is the object as an indented file.
func (o *object) text() []byte {
	var b bytes.Buffer
	_ = json.Indent(&b, o.compact(), "", "  ")
	b.WriteByte('\n')
	return b.Bytes()
}

// tomlHeader reports whether a line opens a TOML table, and its name.
func tomlHeader(line string) (string, bool) {
	t := strings.TrimSpace(line)
	if before, _, ok := strings.Cut(t, "#"); ok && strings.HasSuffix(strings.TrimSpace(before), "]") {
		t = strings.TrimSpace(before)
	}
	if strings.HasPrefix(t, "[") && strings.HasSuffix(t, "]") {
		return strings.TrimSpace(strings.Trim(t, "[]")), true
	}
	return "", false
}

// tomlKey is the bare key a `key = value` line sets, or "".
func tomlKey(line string) string {
	t := strings.TrimSpace(line)
	key, _, ok := strings.Cut(t, "=")
	if !ok || key == "" || strings.HasPrefix(t, "#") {
		return ""
	}
	return strings.TrimSpace(key)
}

// tomlEdit patches a TOML file as text, since the standard library reads none: it sets top-level keys (the lines
// before the first table) and replaces or appends one table, leaving every other line as it was. It refuses a file
// that already holds that table in a form it cannot see as one block: an inline table, or dotted keys.
func tomlEdit(src string, top []tomlRow, table string, rows []tomlRow) (string, error) {
	parent := table[:strings.LastIndex(table, ".")]
	leaf := table[strings.LastIndex(table, ".")+1:]
	lines := strings.Split(strings.TrimRight(src, "\n"), "\n")
	if strings.TrimSpace(src) == "" {
		lines = nil
	}
	first := len(lines) // the first table header: top-level keys live above it
	for i, ln := range lines {
		if _, ok := tomlHeader(ln); ok {
			first = i
			break
		}
	}
	inTable := ""
	for i, ln := range lines {
		if h, ok := tomlHeader(ln); ok {
			inTable = h
			continue
		}
		k := tomlKey(ln)
		switch {
		case i < first && (k == parent || strings.HasPrefix(k, table+".") || strings.HasPrefix(k, parent+".")):
			return "", fmt.Errorf("line %d sets %s without a [%s] table; edit it by hand", i+1, k, table)
		case inTable == parent && (k == leaf || strings.HasPrefix(k, leaf+".")):
			return "", fmt.Errorf("line %d sets %s inside [%s] without a [%s] table; edit it by hand", i+1, k, parent, table)
		}
	}
	head := slices.Clone(lines[:first])
	rest := slices.Clone(lines[first:])
	for _, kv := range top {
		line, done := kv.key+" = "+kv.val, false
		for i, ln := range head {
			if tomlKey(ln) == kv.key {
				head[i], done = line, true
				break
			}
		}
		if !done {
			end := len(head)
			for end > 0 && strings.TrimSpace(head[end-1]) == "" {
				end--
			}
			head = append(head[:end], append([]string{line}, head[end:]...)...)
		}
	}
	block := []string{"[" + table + "]"}
	for _, kv := range rows {
		block = append(block, kv.key+" = "+kv.val)
	}
	start, end := -1, len(rest)
	for i, ln := range rest {
		h, ok := tomlHeader(ln)
		if !ok {
			continue
		}
		if start >= 0 {
			end = i
			break
		}
		if h == table {
			start = i
		}
	}
	if start >= 0 {
		for end > start+1 && strings.TrimSpace(rest[end-1]) == "" {
			end-- // keep the blank lines that separated the table from the next
		}
		rest = append(rest[:start], append(block, rest[end:]...)...)
	} else {
		if len(rest) > 0 && strings.TrimSpace(rest[len(rest)-1]) != "" {
			rest = append(rest, "")
		}
		rest = append(rest, block...)
	}
	if len(head) > 0 && strings.TrimSpace(head[len(head)-1]) != "" {
		head = append(head, "")
	}
	return strings.Join(append(head, rest...), "\n") + "\n", nil
}

// tomlRow is one TOML `key = value` line; val is the value's TOML text.
type tomlRow struct{ key, val string }

func tomlVal(line string) string {
	_, after, ok := strings.Cut(strings.TrimSpace(line), "=")
	if !ok {
		return ""
	}
	return strings.TrimSpace(after)
}

func marshalStr(s string) json.RawMessage {
	b, _ := json.Marshal(s)
	return b
}

func unmarshalStr(raw json.RawMessage) string {
	var s string
	_ = json.Unmarshal(raw, &s)
	return s
}

func splitTOMLHeadRest(src string) (head, rest []string, ok bool) {
	if strings.TrimSpace(src) == "" {
		return nil, nil, true
	}
	lines := strings.Split(strings.TrimRight(src, "\n"), "\n")
	bracketDepth := 0
	first := len(lines)
	for i, ln := range lines {
		t := strings.TrimSpace(ln)
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		if bracketDepth == 0 {
			if _, isHdr := tomlHeader(ln); isHdr {
				if first == len(lines) {
					first = i
				}
				continue
			}
			if tomlKey(ln) == "" {
				return nil, nil, false
			}
		}
		for _, ch := range t {
			switch ch {
			case '[':
				bracketDepth++
			case ']':
				if bracketDepth > 0 {
					bracketDepth--
				}
			}
		}
	}
	return slices.Clone(lines[:first]), slices.Clone(lines[first:]), true
}

func findTOMLTable(rest []string, table string) (start, end int, found bool) {
	start, end = -1, len(rest)
	for i, ln := range rest {
		h, ok := tomlHeader(ln)
		if !ok {
			continue
		}
		if start >= 0 {
			end = i
			break
		}
		if h == table {
			start = i
		}
	}
	if start < 0 {
		return -1, -1, false
	}
	for end > start+1 && strings.TrimSpace(rest[end-1]) == "" {
		end--
	}
	return start, end, true
}

func normalizeTOMLTable(block []string) string {
	var out []string
	for _, ln := range block {
		t := strings.TrimSpace(ln)
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		if h, ok := tomlHeader(ln); ok {
			out = append(out, "["+h+"]")
			continue
		}
		if k := tomlKey(ln); k != "" {
			out = append(out, k+" = "+tomlVal(ln))
		}
	}
	return strings.Join(out, "\n")
}

func diffTOML(oldSrc, newSrc string, topKeys []string, table string) []keyChange {
	oldHead, oldRest, _ := splitTOMLHeadRest(oldSrc)
	newHead, newRest, _ := splitTOMLHeadRest(newSrc)
	lookupTop := func(head []string, key string) (string, bool) {
		for _, ln := range head {
			if tomlKey(ln) == key {
				return ln, true
			}
		}
		return "", false
	}
	var out []keyChange
	for _, k := range topKeys {
		oldLn, oldOK := lookupTop(oldHead, k)
		newLn, newOK := lookupTop(newHead, k)
		if !newOK {
			continue
		}
		if !oldOK || tomlVal(oldLn) != tomlVal(newLn) {
			out = append(out, keyChange{
				Path:          []string{"top", k},
				ExistedBefore: oldOK,
				Before:        marshalStr(oldLn),
				After:         marshalStr(tomlVal(newLn)),
			})
		}
	}
	ns, ne, nOK := findTOMLTable(newRest, table)
	if nOK {
		os, oe, oOK := findTOMLTable(oldRest, table)
		var oldBlock []string
		if oOK {
			oldBlock = oldRest[os:oe]
		}
		newNorm := normalizeTOMLTable(newRest[ns:ne])
		if !oOK || normalizeTOMLTable(oldBlock) != newNorm {
			out = append(out, keyChange{
				Path:          []string{"table", table},
				ExistedBefore: oOK,
				Before:        marshalStr(strings.Join(oldBlock, "\n")),
				After:         marshalStr(newNorm),
			})
		}
	}
	return out
}

func undoTOML(curSrc, path string, rec restoreRecord, force bool) (restored []byte, deleteFile, fallback bool, err error) {
	head, rest, ok := splitTOMLHeadRest(curSrc)
	if !ok {
		if !force {
			return nil, false, false, changedSinceErr(path)
		}
		return nil, false, true, nil
	}
	if !force {
		for _, c := range rec.Changes {
			if len(c.Path) != 2 {
				continue
			}
			switch c.Path[0] {
			case "top":
				found := false
				for _, ln := range head {
					if tomlKey(ln) == c.Path[1] {
						found = tomlVal(ln) == unmarshalStr(c.After)
						break
					}
				}
				if !found {
					return nil, false, false, changedSinceErr(path)
				}
			case "table":
				s, e, found := findTOMLTable(rest, c.Path[1])
				if !found || normalizeTOMLTable(rest[s:e]) != unmarshalStr(c.After) {
					return nil, false, false, changedSinceErr(path)
				}
			}
		}
	}
	for _, c := range rec.Changes {
		if len(c.Path) != 2 {
			continue
		}
		switch c.Path[0] {
		case "top":
			idx := slices.IndexFunc(head, func(ln string) bool { return tomlKey(ln) == c.Path[1] })
			if c.ExistedBefore {
				origLn := unmarshalStr(c.Before)
				if idx >= 0 {
					head[idx] = origLn
				} else {
					head = append(head, origLn)
				}
			} else if idx >= 0 {
				head = slices.Delete(head, idx, idx+1)
			}
		case "table":
			s, e, found := findTOMLTable(rest, c.Path[1])
			if c.ExistedBefore {
				block := strings.Split(unmarshalStr(c.Before), "\n")
				if found {
					rest = append(rest[:s], append(block, rest[e:]...)...)
				} else {
					if len(rest) > 0 && strings.TrimSpace(rest[len(rest)-1]) != "" {
						rest = append(rest, "")
					}
					rest = append(rest, block...)
				}
			} else if found {
				cutEnd := e
				for cutEnd < len(rest) && strings.TrimSpace(rest[cutEnd]) == "" {
					cutEnd++
				}
				rest = append(rest[:s], rest[cutEnd:]...)
			}
		}
	}
	for len(head) > 0 && strings.TrimSpace(head[len(head)-1]) == "" {
		head = head[:len(head)-1]
	}
	for len(rest) > 0 && strings.TrimSpace(rest[0]) == "" {
		rest = rest[1:]
	}
	for len(rest) > 0 && strings.TrimSpace(rest[len(rest)-1]) == "" {
		rest = rest[:len(rest)-1]
	}
	var all []string
	all = append(all, head...)
	if len(head) > 0 && len(rest) > 0 {
		all = append(all, "")
	}
	all = append(all, rest...)
	if !rec.Existed && len(all) == 0 {
		return nil, true, false, nil
	}
	if len(all) == 0 {
		return []byte{}, false, false, nil
	}
	return []byte(strings.Join(all, "\n") + "\n"), false, false, nil
}
