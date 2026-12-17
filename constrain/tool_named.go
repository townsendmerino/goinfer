package constrain

import "fmt"

// NamedToolCallsGrammar is ToolCallsGrammar for a family whose call writes the tool's name in its own markup and the
// arguments as a bare JSON object (DeepSeek-V3's `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME` then a fenced
// object): a call is wrap's prefix for one tool's name, an object its parameter schema admits, then wrap's suffix.
// A tool listed twice is taken once.
func NamedToolCallsGrammar(tools []ToolSpec, wrap func(name string) (prefix, suffix string)) (Grammar, error) {
	if len(tools) == 0 {
		return nil, fmt.Errorf("constrain: no tools")
	}
	seen := make(map[string]bool, len(tools))
	var branches []Grammar
	for _, t := range tools {
		if seen[t.Name] {
			continue
		}
		seen[t.Name] = true
		prefix, suffix := wrap(t.Name)
		g := &toolGrammar{prefix: prefix, suffix: suffix, inner: &schemaGrammar{root: toolArgsNode(t.Parameters, 0)}}
		g.Reset()
		branches = append(branches, g)
	}
	u := &unionGrammar{all: branches}
	u.Reset()
	return u, nil
}
