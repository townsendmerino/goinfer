package chat

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/townsendmerino/goinfer/tokenizer"
)

// TemplateModes are the values ResolveTemplate takes besides a family name and "@<path>", in the order a flag's help
// lists them.
var TemplateModes = []string{"auto", "native", "jinja", "raw"}

// templateFamilies are the native renderers a mode may pin by name.
var templateFamilies = map[string]func() *Template{
	"chatml": ChatML, "qwen4": Qwen4, "llama3": Llama3, "llama4": Llama4, "mistral": Mistral, "ministral": Ministral,
	"gemma3": Gemma3, "gemma4": Gemma4, "harmony": Harmony, "mellum2": Mellum2, "phi3": Phi3,
	"muse_glimmer": MuseGlimmer,
}

// ErrRawMode is ResolveTemplate's answer to mode "raw": the caller serves raw completions. It wraps ErrUnknownTemplate,
// which callers already treat that way.
var ErrRawMode = fmt.Errorf("%w (chat template mode raw)", ErrUnknownTemplate)

// ResolveTemplate is the chat template tk's checkpoint is served with under mode, with tk prepared for it
// (PrepareTokenizer):
//   - "" or "auto": the native renderer DetectFor picks; when none matches and the checkpoint carries a chat template,
//     that template through CompileJinja.
//   - "native": DetectFor only.
//   - "jinja": the checkpoint's own template through CompileJinja, even when a native renderer matches it.
//   - a family name (TemplateFamilies): that native renderer, whatever the checkpoint's template says.
//   - "@<path>": the Jinja template in the file at path, through CompileJinja.
//   - "raw": ErrRawMode.
//
// An error wrapping ErrUnknownTemplate means the caller falls back to raw completions; any other error is a mode that
// cannot be honored (an unknown name, an unreadable file, a template the Jinja engine does not parse) and is the
// caller's to report. A Jinja template binds enable_thinking from WithThinking (on or off).
func ResolveTemplate(tk *tokenizer.Tokenizer, mode string) (*Template, error) {
	var t *Template
	var err error
	switch {
	case mode == "" || mode == "auto":
		t, err = DetectFor(tk)
		if errors.Is(err, ErrUnknownTemplate) && tk.ChatTemplate() != "" {
			jt, jerr := compileFor(tk, tk.ChatTemplate())
			if jerr != nil {
				return nil, fmt.Errorf("%w; the Jinja engine refused it too: %v", err, jerr)
			}
			return jt, nil
		}
		return t, err
	case mode == "native":
		return DetectFor(tk)
	case mode == "jinja":
		if tk.ChatTemplate() == "" {
			return nil, errors.New("chat: chat template mode jinja: the checkpoint carries no chat template")
		}
		return compileFor(tk, tk.ChatTemplate())
	case mode == "raw":
		return nil, ErrRawMode
	case strings.HasPrefix(mode, "@"):
		src, rerr := os.ReadFile(mode[1:])
		if rerr != nil {
			return nil, fmt.Errorf("chat: chat template mode %s: %w", mode, rerr)
		}
		return compileFor(tk, string(src))
	}
	build, ok := templateFamilies[mode]
	if !ok {
		return nil, fmt.Errorf("chat: %w", ValidTemplateMode(mode))
	}
	// The checkpoint's own detection, when it names the same family, carries what it read from the template (a BOS,
	// a default system prompt, the thinking control).
	if d, derr := DetectFor(tk); derr == nil && d.Name() == mode {
		return d, nil
	}
	t = build()
	t.has = tk.Has
	t.PrepareTokenizer(tk)
	return t, nil
}

// TemplateFamilies lists the family names ResolveTemplate pins, sorted.
func TemplateFamilies() []string {
	names := make([]string, 0, len(templateFamilies))
	for n := range templateFamilies {
		names = append(names, n)
	}
	slices.Sort(names)
	return names
}

// ValidTemplateMode reports a mode ResolveTemplate cannot take, without a tokenizer: for checking a flag at startup.
// It does not read an @<path> file.
func ValidTemplateMode(mode string) error {
	if mode == "" || slices.Contains(TemplateModes, mode) || strings.HasPrefix(mode, "@") && len(mode) > 1 {
		return nil
	}
	if _, ok := templateFamilies[mode]; ok {
		return nil
	}
	return fmt.Errorf("unknown chat template mode %q: want %s, a family (%s) or @<file.jinja>",
		mode, strings.Join(TemplateModes, ", "), strings.Join(TemplateFamilies(), ", "))
}

// compileFor is CompileJinja over src with tk's BOS and EOS text and vocabulary, and tk prepared for the result.
func compileFor(tk *tokenizer.Tokenizer, src string) (*Template, error) {
	text := func(id int) string {
		if id < 0 {
			return ""
		}
		return string(tk.TokenText(id))
	}
	sp := tk.Special()
	t, err := CompileJinja(src, JinjaConfig{BOSToken: text(sp.BOS), EOSToken: text(sp.EOS), HasToken: tk.Has})
	if err != nil {
		return nil, err
	}
	t.PrepareTokenizer(tk)
	return t, nil
}
