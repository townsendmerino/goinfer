package servecheck

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
)

// agentRequestJSON is a first request built from an agent's published source, with its system prompt, its tool list and
// a task that names no tool. It is not a recording: testdata/agent-request/README.md cites the source and how far the
// request falls short of the measured one.
//
//go:embed testdata/agent-request/opencode-v2.5.1.json
var agentRequestJSON []byte

// agentRequest is the fixture: the request body, the agent and version it was built from, and the tools a first call on
// its task may sensibly go to.
type agentRequest struct {
	Agent         string         `json:"agent"` // the agent and version whose source the request is built from
	SensibleTools []string       `json:"sensible_tools"`
	Request       map[string]any `json:"request"`
}

func loadAgentRequest() (agentRequest, error) {
	var a agentRequest
	if err := json.Unmarshal(agentRequestJSON, &a); err != nil {
		return a, fmt.Errorf("embedded agent request: %w", err)
	}
	if a.Agent == "" || len(a.SensibleTools) == 0 || a.Request == nil {
		return a, fmt.Errorf("embedded agent request: agent, sensible_tools and request are required")
	}
	return a, nil
}

// offeredTools is the names of the tools the request offers, in its order.
func (a agentRequest) offeredTools() []string {
	tools, _ := a.Request["tools"].([]any)
	var names []string
	for _, t := range tools {
		fn, _ := t.(map[string]any)["function"].(map[string]any)
		if name, ok := fn["name"].(string); ok {
			names = append(names, name)
		}
	}
	return names
}

// agentMaxTokens bounds the reply: enough for one tool call's arguments on the fixture's task, and no long decode.
const agentMaxTokens = 384

// ToolsAgent sends a first request built from an agent's published source: its system prompt and tool list, and a task
// that does not name a tool. It is not a recording, and is shorter than the request the agent was measured sending. It passes when the model answers with a well-formed tool call to a tool that works on the task, and
// fails when no call comes back: that is the turn on which an agent stops. ToolsHarness cannot show this, because its
// request is short and names the tool.
//
// The prompt is thousands of tokens, which takes minutes to read on a slow CPU. With budget above zero the row first
// asks the server to count the request's tokens and times a short prefill, and SKIPs with the estimate when reading the
// prompt would take longer than budget. The estimate is a floor: the probe is shorter than the prompt, and attention
// costs more per token further in. A server whose context cannot hold the request is also a SKIP, naming the refusal,
// because that is how its operator started it.
func (c *Client) ToolsAgent(ctx context.Context, model string, budget time.Duration) Result {
	res := Result{Name: "tools, agent request"}
	a, err := loadAgentRequest()
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	offered := a.offeredTools()
	if budget > 0 {
		tokens, err := c.countRequestTokens(ctx, model, a.Request)
		if err != nil {
			return contextSkipOr(res, a.Agent, "counting its tokens", err)
		}
		rate, err := c.prefillRate(ctx, model)
		if err != nil {
			res.Detail = "timing a short prefill: " + err.Error()
			return res
		}
		if est := time.Duration(float64(tokens) / rate * float64(time.Second)); est > budget {
			res.Skip = true
			res.Detail = fmt.Sprintf("a request built from %s's source (%d tokens, %d tools) would take at least %s to read here (prefill %.0f tok/s), "+
				"over -agent-budget %s; -agent-budget 0 runs it", a.Agent, tokens, len(offered), est.Round(time.Second), rate, budget)
			return res
		}
	}

	body := maps.Clone(a.Request)
	body["model"], body["temperature"], body["max_tokens"], body["stream"] = model, 0, agentMaxTokens, false
	delete(body, "stream_options")
	start := time.Now()
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return contextSkipOr(res, a.Agent, "sending it", fmt.Errorf("%s", errBody(resp)))
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) == 0 {
		res.Detail = "unparseable response"
		return res
	}
	took := time.Since(start)
	what := fmt.Sprintf("a request built from %s's source (%d prompt tokens, %d tools, a task that names no tool)", a.Agent, out.Usage.PromptTokens, len(offered))
	msg := out.Choices[0].Message
	if len(msg.ToolCalls) == 0 {
		res.Detail = fmt.Sprintf("no tool call for %s: finish_reason=%q, replied %q", what, out.Choices[0].FinishReason, trunc(msg.Content, 80))
		if text := callAsText(msg.Content, offered); text != "" {
			res.Detail += "; the model " + text
		}
		return res
	}
	call := msg.ToolCalls[0]
	var args map[string]any
	switch {
	case call.ID == "":
		res.Detail = "tool_call has no id — a harness cannot pair the result with the call"
	case !slices.Contains(offered, call.Function.Name):
		res.Detail = fmt.Sprintf("called %q, which %s does not offer", call.Function.Name, a.Agent)
	case !slices.Contains(a.SensibleTools, call.Function.Name):
		res.Detail = fmt.Sprintf("called %q, not a tool that works on the task (want one of %s)", call.Function.Name, strings.Join(a.SensibleTools, ", "))
	case json.Unmarshal([]byte(call.Function.Arguments), &args) != nil || args == nil:
		res.Detail = fmt.Sprintf("arguments are not a JSON object in a string: %q", trunc(call.Function.Arguments, 60))
	default:
		res.OK = true
		res.Detail = fmt.Sprintf("call %s(%s) for %s in %.0fs", call.Function.Name, trunc(call.Function.Arguments, 32), what, took.Seconds())
	}
	return res
}

// contextSkipOr is the row's result for a refusal of the agent request: a SKIP when the server's context cannot hold
// it (the refusal names -ctx), a failure otherwise.
func contextSkipOr(res Result, agent, doing string, err error) Result {
	if strings.Contains(err.Error(), "-ctx") {
		res.Skip = true
		res.Detail = fmt.Sprintf("this server's context cannot hold the request built from %s's source: %s", agent, trunc(err.Error(), 160))
		return res
	}
	res.Detail = fmt.Sprintf("the request built from %s's source, %s: %s", agent, doing, err)
	return res
}

// countRequestTokens is /v1/messages/count_tokens for an OpenAI chat request: its system messages joined as the
// system prompt, its other text messages, and its tools in the Messages shape.
func (c *Client) countRequestTokens(ctx context.Context, model string, req map[string]any) (int, error) {
	var system []string
	var msgs []map[string]any
	raw, _ := req["messages"].([]any)
	for _, m := range raw {
		mm, _ := m.(map[string]any)
		role, _ := mm["role"].(string)
		text := messageText(mm["content"])
		if role == "system" {
			system = append(system, text)
			continue
		}
		msgs = append(msgs, map[string]any{"role": role, "content": text})
	}
	rawTools, _ := req["tools"].([]any)
	tools := make([]map[string]any, 0, len(rawTools))
	for _, t := range rawTools {
		tm, _ := t.(map[string]any)
		tools = append(tools, tm)
	}
	body := map[string]any{"model": model, "messages": msgs, "tools": messagesTools(tools)}
	if len(system) > 0 {
		body["system"] = strings.Join(system, "\n\n")
	}
	resp, err := c.do(ctx, http.MethodPost, "/v1/messages/count_tokens", body)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("%s", errBody(resp))
	}
	var out struct {
		InputTokens int `json:"input_tokens"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.InputTokens <= 0 {
		return 0, fmt.Errorf("unparseable count_tokens response")
	}
	return out.InputTokens, nil
}

// messageText is an OpenAI message's content as text: the string, or its text parts joined.
func messageText(content any) string {
	switch v := content.(type) {
	case string:
		return v
	case []any:
		var parts []string
		for _, p := range v {
			if pm, _ := p.(map[string]any); pm["type"] == "text" {
				if s, ok := pm["text"].(string); ok {
					parts = append(parts, s)
				}
			}
		}
		return strings.Join(parts, "\n")
	}
	return ""
}

// prefillRate times one short prompt that no slot holds (it opens with a nonce) and returns the server's prompt tokens
// per second, from the reply's timings when it carries them and from the wall clock otherwise.
func (c *Client) prefillRate(ctx context.Context, model string) (float64, error) {
	prompt := "Note " + strconv.FormatInt(time.Now().UnixNano(), 36) + ". " +
		strings.Repeat("The build reads each package once, caches what it compiled, and reports the tests it ran. ", 30) +
		"In one word, what is the note about?"
	start := time.Now()
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", map[string]any{
		"model": model, "temperature": 0, "max_tokens": 1,
		"messages": []map[string]string{{"role": "user", "content": prompt}},
	})
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("%s", errBody(resp))
	}
	var out struct {
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
		Timings struct {
			PrefillMs float64 `json:"prefill_ms"`
		} `json:"timings"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.Usage.PromptTokens <= 0 {
		return 0, fmt.Errorf("no prompt_tokens in the reply")
	}
	secs := time.Since(start).Seconds()
	if out.Timings.PrefillMs > 0 {
		secs = out.Timings.PrefillMs / 1000
	}
	return float64(out.Usage.PromptTokens) / secs, nil
}
