package jinja

import (
	"strings"
	"testing"
)

// FuzzJinjaEval parses and renders arbitrary template text against a small conversation under tight limits: it must
// return output or an error, never panic or run past its limits, and its runs must join to text no larger than the
// output limit.
func FuzzJinjaEval(f *testing.F) {
	for _, s := range []string{
		"{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content | trim + '<|im_end|>\\n' }}{% endfor %}",
		"{%- set ns = namespace(a=0) -%}{% for m in messages[::-1] %}{% set ns.a = ns.a + loop.index %}{% endfor %}{{ ns.a }}",
		"{% macro f(x, y=2) %}{{ x * y }}{% endmacro %}{{ f(3) }}{{ f(x=1, y=4) }}",
		"{{ messages | selectattr('role', 'equalto', 'user') | map(attribute='content') | join(', ') }}",
		"{{ messages[0].content.split(' ')[-1].strip().upper() if messages else raise_exception('x') }}",
		"{{ {'a': [1, 2.5, none, true]} | tojson(indent=2) }}{{ 'é' | length }}",
		"{% for i in range(3) %}{% if i is even %}{% continue %}{% endif %}{{ i }}{% else %}e{% endfor %}",
		"{{ strftime_now('%Y-%m-%d') }}{{ 7 // -2 }}{{ 'x' * 3 }}{{ (1, 2) }}",
		"{% set x %}{{ 1 }}{% endset %}{{ x ~ x }}{# c #}  {%- if x is defined -%} y {%- endif %}",
	} {
		f.Add(s)
	}
	msgs, _ := FromJSON([]byte(`[{"role":"system","content":"sys"},{"role":"user","content":"hello <|im_end|> world"},{"role":"assistant","content":"ok","tool_calls":[{"function":{"name":"f","arguments":{"a":1}}}]}]`))
	lim := Limits{Steps: 20000, Depth: 64, Output: 1 << 16}
	f.Fuzz(func(t *testing.T, src string) {
		tmpl, err := Parse(src)
		if err != nil {
			return
		}
		runs, err := tmpl.Render(map[string]any{"messages": msgs, "bos_token": Trusted("<s>"), "add_generation_prompt": true}, Options{Limits: lim})
		if err != nil {
			if !strings.HasPrefix(err.Error(), "jinja") {
				t.Fatalf("an error without the package's prefix: %v", err)
			}
			return
		}
		total := 0
		for i, r := range runs {
			total += len(r.Text)
			if r.Text == "" {
				t.Fatalf("run %d is empty", i)
			}
			if i > 0 && runs[i-1].Trusted == r.Trusted {
				t.Fatalf("runs %d and %d share a trust and were not merged", i-1, i)
			}
		}
		if total > lim.Output {
			t.Fatalf("rendered %d bytes past the %d-byte limit", total, lim.Output)
		}
	})
}
