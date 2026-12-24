package constrain

import "fmt"

// NamedToolCallsGrammar is ToolCallsGrammar for a family whose call writes the tool's name in its own markup and the
// arguments as a bare JSON object (DeepSeek-V3's `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME` then a fenced
// object): a call is wrap's prefix for one tool's name, an object its parameter schema admits, then wrap's suffix.
// A tool listed twice is taken once. A family that writes the same call in more than one markup passes each as a wrap;
// any of them is accepted.
func NamedToolCallsGrammar(tools []ToolSpec, wraps ...func(name string) (prefix, suffix string)) (Grammar, error) {
	return namedCalls(tools, func(root *node) stepGrammar { return &schemaGrammar{root: root} }, wraps...)
}

// namedCalls is the union of one branch per tool and wrap, each body's arguments read by the grammar args builds for the
// tool's compiled parameters.
func namedCalls(tools []ToolSpec, args func(root *node) stepGrammar, wraps ...func(name string) (prefix, suffix string)) (Grammar, error) {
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
		root := toolArgsNode(t.Parameters, 0)
		for _, wrap := range wraps {
			prefix, suffix := wrap(t.Name)
			g := &toolGrammar{toolName: t.Name, prefix: prefix, suffix: suffix, inner: args(root)}
			g.Reset()
			branches = append(branches, g)
		}
	}
	u := &unionGrammar{all: branches}
	u.Reset()
	return u, nil
}
