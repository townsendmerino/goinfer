package chat

import (
	"fmt"
	"strings"

	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/internal/chat/gemma4tools"
	"github.com/townsendmerino/goinfer/internal/chat/harmony"
	"github.com/townsendmerino/goinfer/internal/chat/llama4"
)

// ToolGrammar is the constrained decoding for a turn that offers tools and lets the model answer in prose (tool_choice
// "auto"): a lazy masker that masks nothing until this template's call opener arrives, then holds the call to the offered
// tools' schemas, and disarms after each complete call. A family whose call has no opener (Llama 3 and 4's bare JSON) arms instead
// when the output begins as a call object. tokens is the vocabulary's bytes (constrain.TokenBytes) and stopIDs the ids that
// end the turn (StopIDs). Set decoder.SamplingParams.LogitProcessor to its Process and LogitProcessorGate to its Gate. An
// error means this template has no call form to constrain to, or a tool's schema does not compile; decode unconstrained.
// A turn that must call a tool is constrain.ToolCallsGrammar with ToolCallWrapper's prefix, held from the first token.
func (t *Template) ToolGrammar(tools []Tool, tokens [][]byte, stopIDs []int) (*constrain.LazyMasker, error) {
	specs := toolSpecs(tools)
	if cg, ok := t.callGrammar(); ok {
		g, triggers, err := cg.CallsGrammar(specs, false)
		if err != nil {
			return nil, err
		}
		return constrain.NewLazyMasker(constrain.NewMasker(g, tokens, stopIDs), triggers...), nil
	}
	prefix, suffix, argsKey, array, ok := t.ToolCallWrapper()
	if !ok {
		return nil, fmt.Errorf("chat: template %q has no tool-call form to constrain", t.name)
	}
	trigger := strings.TrimRight(prefix, " \t\r\n")
	g, err := constrain.ToolCallsGrammar(trigger, suffix, argsKey, array, specs)
	if err != nil {
		return nil, err
	}
	m := constrain.NewMasker(g, tokens, stopIDs)
	if trigger == "" {
		return constrain.NewCallKeyLazyMasker(m, "<|python_tag|>", llama4.PythonStart, llama4.PythonEnd), nil
	}
	return constrain.NewLazyMasker(m, trigger), nil
}

// CallsGrammar is the grammar of a reply that is one call to any of tools, from its first byte, for a family whose
// call is its own markup (DeepSeek-V3, Gemma 4, gpt-oss) rather than ToolCallWrapper's form. ok is false
// for every other family; a must-call turn on one of those uses constrain.ToolCallsGrammar with ToolCallWrapper.
func (t *Template) CallsGrammar(tools []Tool) (g constrain.Grammar, ok bool, err error) {
	cg, ok := t.callGrammar()
	if !ok {
		return nil, false, nil
	}
	g, _, err = cg.CallsGrammar(toolSpecs(tools), true)
	return g, true, err
}

func (t *Template) callGrammar() (callGrammarEncoding, bool) {
	switch {
	case t == nil:
		return nil, false
	case t.enc != nil:
		cg, ok := t.enc.(callGrammarEncoding)
		return cg, ok
	case t.name == "gemma4":
		return gemma4Calls{}, true
	case t.name == "harmony":
		return harmonyCalls{}, true
	}
	return nil, false
}

// gemma4Calls is Gemma 4's call: `<|tool_call>call:NAME{key:value,…}<tool_call|>`, strings between quote markers.
type gemma4Calls struct{}

func (gemma4Calls) CallsGrammar(tools []constrain.ToolSpec, _ bool) (constrain.Grammar, []string, error) {
	g, err := constrain.BareKeyToolCallsGrammar(tools, gemma4tools.Quote, gemma4tools.CallWrap)
	return g, []string{gemma4tools.CallOpen}, err
}

// harmonyCalls is gpt-oss's call: a commentary message to functions.NAME whose body is the JSON arguments. Its closing
// <|call|> is a stop id, so the grammar ends with the body. A reply constrained from its start is the call alone, with
// no analysis message before it.
type harmonyCalls struct{}

func (harmonyCalls) CallsGrammar(tools []constrain.ToolSpec, fromStart bool) (constrain.Grammar, []string, error) {
	if fromStart {
		g, err := constrain.NamedToolCallsGrammar(tools, harmony.CallWrap)
		return g, nil, err
	}
	g, err := constrain.NamedToolCallsGrammar(tools, harmony.CallWrap, harmony.RoleCallWrap)
	return g, []string{harmony.CallOpen, harmony.RoleCallOpen}, err
}

func toolSpecs(tools []Tool) []constrain.ToolSpec {
	specs := make([]constrain.ToolSpec, len(tools))
	for i, tl := range tools {
		specs[i] = constrain.ToolSpec{Name: tl.Name, Parameters: tl.Parameters}
	}
	return specs
}
