// Package servecheck drives a running goinfer server through the conversation a HARNESS
// would, over the real routes, and prints a per-feature verdict with a number.
//
// It exists because of a gap: ten of the
// serveapp test files skip without a model, so the routes Claude Code, opencode, Open WebUI and
// Continue actually drive are exercised by nothing. A route a harness uses that no test
// touches is the "gate that cannot fail" one level up — the same defect class this project
// keeps finding in its own instruments.
//
// It is a CLIENT, not an embedded server: it checks whatever is actually running, with the
// flags its operator chose, which is the thing a harness will meet. That also makes it usable
// against a staging box, and keeps it out of serve's startup path.
//
// Every row prints a NUMBER, not just ok — TTFT and tok/s at a realistic turn size are what a
// harness user needs before choosing a model, and they are exactly what a pass/fail alone
// hides.
package servecheck

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// Result is one row of the report.
type Result struct {
	Name   string
	OK     bool
	Detail string // the number or the reason — never empty
	Skip   bool   // not applicable to this server (e.g. no chat model loaded)
}

// Client drives one server.
type Client struct {
	BaseURL string
	APIKey  string
	Model   string // "" ⇒ discovered from /v1/models
	HTTP    *http.Client
}

func (c *Client) do(ctx context.Context, method, path string, body any) (*http.Response, error) {
	var r io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.BaseURL, "/")+path, r)
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	h := c.HTTP
	if h == nil {
		h = &http.Client{Timeout: 10 * time.Minute}
	}
	return h.Do(req)
}

// errBody reads a failed response into a short, printable reason.
func errBody(resp *http.Response) string {
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 400))
	s := strings.TrimSpace(string(b))
	if s == "" {
		return resp.Status
	}
	return resp.Status + ": " + s
}

// Models checks /v1/models and returns the candidate generative model ids (entries with context_window > 0
// or a non-empty decode_path) so encoder-only entries are never picked as default chat targets.
func (c *Client) Models(ctx context.Context) (Result, []string) {
	resp, err := c.do(ctx, http.MethodGet, "/v1/models", nil)
	if err != nil {
		return Result{Name: "models list", Detail: err.Error()}, nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return Result{Name: "models list", Detail: errBody(resp)}, nil
	}
	var out struct {
		Data []struct {
			ID            string `json:"id"`
			ContextWindow int    `json:"context_window"`
			DecodePath    string `json:"decode_path"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return Result{Name: "models list", Detail: "unparseable: " + err.Error()}, nil
	}
	total := len(out.Data)
	if total == 0 {
		return Result{Name: "models list", OK: true, Detail: "0 models (no generative model loaded)"}, nil
	}
	var genIDs []string
	var firstDecodePath string
	for _, m := range out.Data {
		if m.ContextWindow > 0 || m.DecodePath != "" {
			genIDs = append(genIDs, m.ID)
			if firstDecodePath == "" && m.DecodePath != "" {
				firstDecodePath = m.DecodePath
			}
		}
	}
	d := fmt.Sprintf("%d model", total)
	if total > 1 {
		d += "s"
	}
	if len(genIDs) == 0 {
		d += " (no generative model loaded)"
		return Result{Name: "models list", OK: true, Detail: d}, nil
	}
	if firstDecodePath != "" {
		d += " · " + firstDecodePath
	}
	return Result{Name: "models list", OK: true, Detail: d}, genIDs
}

// sse yields the data payload of each SSE frame.
func sse(resp *http.Response, fn func(data string) bool) error {
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		if !fn(strings.TrimSpace(strings.TrimPrefix(line, "data:"))) {
			return nil
		}
	}
	return sc.Err()
}

// Chat streams a short completion and reports TTFT and the inter-token rate — the two numbers
// a harness user needs before picking a model — plus whether a usage block arrived, which
// several harnesses require for accounting and which a stream can silently omit. A reasoning delta
// (reasoning_content or reasoning) counts as a token, and the row says how many were: a thinking
// model can spend a small max_tokens before any content.
func (c *Client) Chat(ctx context.Context, model, prompt string, maxTokens int, label string) Result {
	res := Result{Name: label}
	body := map[string]any{
		"model": model, "stream": true, "temperature": 0, "max_tokens": maxTokens,
		"messages":       []map[string]string{{"role": "user", "content": prompt}},
		"stream_options": map[string]any{"include_usage": true},
	}
	start := time.Now()
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		res.Detail = errBody(resp)
		return res
	}
	var ttft time.Duration
	var n, thinking int
	var last time.Time
	usage := false
	_ = sse(resp, func(data string) bool {
		if data == "[DONE]" {
			return false
		}
		var ev struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					Reasoning        string `json:"reasoning"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil {
			return true
		}
		if ev.Usage != nil {
			usage = true
		}
		if len(ev.Choices) > 0 {
			d := ev.Choices[0].Delta
			if d.Content == "" && d.ReasoningContent == "" && d.Reasoning == "" {
				return true
			}
			if d.Content == "" {
				thinking++
			}
			if n == 0 {
				ttft = time.Since(start)
			}
			n++
			last = time.Now()
		}
		return true
	})
	if n == 0 {
		res.Detail = "stream produced no tokens"
		return res
	}
	d := fmt.Sprintf("TTFT %.2fs", ttft.Seconds())
	if n > 1 {
		d += fmt.Sprintf(" · %.1f tok/s", float64(n-1)/last.Sub(start.Add(ttft)).Seconds())
	}
	if thinking > 0 {
		d += fmt.Sprintf(" · %d of %d tokens reasoning", thinking, n)
	}
	if usage {
		d += " · usage present"
	} else {
		d += " · NO usage block"
	}
	res.OK = usage
	res.Detail = d
	return res
}

// sharedPreamble is the long system preamble SharedPreamble sends from two conversations: long enough to span several KV blocks. It
// opens with this run's nonce, so no slot holds it before the run: a slot an earlier run left already holds an unchanging preamble, and a
// conversation landing there has nothing to take from another (docs/measurements/kv4-observability-2026-11/r2-review.log).
func sharedPreamble(nonce string) string {
	return "Session " + nonce + ". You are the build assistant for a large Go repository. " + strings.Repeat(
		"Follow the repository's conventions, keep each change small, name the test that covers it, and report what you ran. ", 40)
}

// sharedTail is a user message long enough that a request giving it up cannot be taken for a rollback of the conversation that sent it
// (kvmgr.PickSlotWithin's allowance): the next conversation has to take another slot, and copy the preamble across.
func sharedTail(topic string) string {
	return strings.Repeat("Here is a note about "+topic+" that the answer should take into account before it says anything. ", 40) +
		"In one word, what is the note about?"
}

// SharedPreamble checks that a second conversation opening with the first's
// preamble takes it from the first's KV. Each conversation sends the shared system message and a long message of its own, so the second
// must run on another slot, and it must report shared_tokens above zero, covering at least a third of its prompt. A server that cannot
// share at all (kv_share "none": off the resident path, one KV slot, recurrent state) is a skip; one turned off by its operator is
// red, because this row exists to say so. A failure reading /v1/models fails the row.
func (c *Client) SharedPreamble(ctx context.Context, model string) Result {
	res := Result{Name: "shared preamble reused"}
	info, err := c.modelInfo(ctx, model)
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	if strings.HasPrefix(info.KVShare, "none") {
		res.Skip, res.Detail = true, "this load cannot share rows across conversations: "+info.KVShare
		return res
	}
	nonce := strconv.FormatInt(time.Now().UnixNano(), 36)
	type reuseUsage struct {
		PromptTokens        int            `json:"prompt_tokens"`
		PrefillReusedTokens int            `json:"prefill_reused_tokens"`
		PrefillReuse        map[string]int `json:"prefill_reuse"`
	}
	ask := func(topic string) (reuseUsage, error) {
		body := map[string]any{"model": model, "temperature": 0, "max_tokens": 4, "messages": []map[string]string{
			{"role": "system", "content": sharedPreamble(nonce)}, {"role": "user", "content": sharedTail(topic)}}}
		resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
		if err != nil {
			return reuseUsage{}, err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return reuseUsage{}, fmt.Errorf("%s", errBody(resp))
		}
		var out struct {
			Usage *reuseUsage `json:"usage"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			return reuseUsage{}, err
		}
		if out.Usage == nil {
			return reuseUsage{}, fmt.Errorf("no usage block")
		}
		return *out.Usage, nil
	}
	if _, err := ask("rate limiters"); err != nil {
		res.Detail = "first conversation: " + err.Error()
		return res
	}
	u, err := ask("garbage collectors")
	if err != nil {
		res.Detail = "second conversation: " + err.Error()
		return res
	}
	shared := u.PrefillReuse["shared_tokens"]
	res.Detail = fmt.Sprintf("reused %d of %d prompt tokens (own %d, shared %d, host %d); kv_share %q", u.PrefillReusedTokens, u.PromptTokens,
		u.PrefillReuse["own_tokens"], shared, u.PrefillReuse["host_tokens"], info.KVShare)
	if shared <= 0 || 3*shared < u.PromptTokens {
		res.Detail += "; the second conversation did not take the preamble it shares with the first from the first's KV"
		return res
	}
	res.OK = true
	return res
}

// modelEntry is what SharedPreamble and ToolsForced read of a /v1/models row.
type modelEntry struct {
	ID             string `json:"id"`
	KVShare        string `json:"kv_share"`
	ForcedToolCall string `json:"forced_tool_call"`
}

// modelInfo is /v1/models' row for model; a failed request or a list that does not name it is an error.
func (c *Client) modelInfo(ctx context.Context, model string) (modelEntry, error) {
	resp, err := c.do(ctx, http.MethodGet, "/v1/models", nil)
	if err != nil {
		return modelEntry{}, fmt.Errorf("/v1/models: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return modelEntry{}, fmt.Errorf("/v1/models: %s", errBody(resp))
	}
	var out struct {
		Data []modelEntry `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return modelEntry{}, fmt.Errorf("/v1/models: unparseable: %w", err)
	}
	for _, m := range out.Data {
		if m.ID == model {
			return m, nil
		}
	}
	return modelEntry{}, fmt.Errorf("/v1/models does not list %q", model)
}

// Structured checks the promise the README makes: a schema the model cannot violate. Uses a
// top-level integer on purpose: a grammar that stops at the first complete document would return
// a single digit of it.
func (c *Client) Structured(ctx context.Context, model string) Result {
	res := Result{Name: "structured output"}
	body := map[string]any{
		"model": model, "temperature": 0, "max_tokens": 16,
		"messages": []map[string]string{{"role": "user", "content": "Reply with just the number 366."}},
		"response_format": map[string]any{
			"type":        "json_schema",
			"json_schema": map[string]any{"name": "n", "schema": map[string]any{"type": "integer"}},
		},
	}
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		res.Detail = errBody(resp)
		return res
	}
	var out struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) == 0 {
		res.Detail = "unparseable response"
		return res
	}
	txt := strings.TrimSpace(out.Choices[0].Message.Content)
	var n json.Number
	if err := json.Unmarshal([]byte(txt), &n); err != nil {
		res.Detail = fmt.Sprintf("%q does not parse as the schema's integer", txt)
		return res
	}
	// The prompt asks for "366" specifically BECAUSE a stop at the first complete document
	// returns a single truncated digit of it. A check that only confirms the output PARSES as SOME json.Number
	// cannot detect that: a truncated "3" parses exactly as cleanly as the real "366" and this
	// row would report OK against the very regression it exists to catch. Compare the VALUE.
	if n.String() != "366" {
		res.Detail = fmt.Sprintf(`{"type":"integer"} → %s, want 366 (truncated at the first `+
			`complete digit?)`, n)
		return res
	}
	res.OK, res.Detail = true, fmt.Sprintf(`{"type":"integer"} → %s`, n)
	return res
}

// Stop checks that a stop sequence ends the turn and is NOT echoed — the failure mode is a
// stop string split across token boundaries leaking into the output, which a harness sees as
// corrupted text rather than as a bug here. It also checks that the count actually REACHED the
// stop ("4" before "5"). A reply that never gets there, such as "Sure, I can count.", contains no
// "5" either, and must not pass.
//
// The prompt says what to write, not just "Count: 1, 2, ...": with the bare list, Qwen2.5-Coder-7B
// answered "The count is now 10." and the Gemma-4 26B "The total count is…" (2026-10-06). Neither
// is a stop bug, and both FAILED this row on a model that handles stop sequences correctly.
func (c *Client) Stop(ctx context.Context, model string) Result {
	res := Result{Name: "stop sequences"}
	body := map[string]any{
		"model": model, "temperature": 0, "max_tokens": 64,
		"messages": []map[string]string{{"role": "user", "content": "Count from 1 to 10, separated by commas, and write nothing else."}},
		"stop":     []string{"5"},
	}
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		res.Detail = errBody(resp)
		return res
	}
	var out struct {
		Choices []struct {
			Message      struct{ Content string } `json:"message"`
			FinishReason string                   `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) == 0 {
		res.Detail = "unparseable response"
		return res
	}
	txt := out.Choices[0].Message.Content
	if strings.Contains(txt, "5") {
		res.Detail = fmt.Sprintf("stop string leaked into the output: %q", trunc(txt, 60))
		return res
	}
	if !strings.Contains(txt, "4") {
		res.Detail = fmt.Sprintf("the reply never reached the stop sequence, so this proves nothing about it: %q", trunc(txt, 60))
		return res
	}
	res.OK = true
	res.Detail = fmt.Sprintf("not leaked · finish_reason=%q", out.Choices[0].FinishReason)
	return res
}

// CountTokens checks that /v1/messages/count_tokens agrees with what the server then bills as
// prompt usage. A harness budgets context with the first number and is charged the second; a
// silent disagreement is a wrong context-window calculation on every request.
func (c *Client) CountTokens(ctx context.Context, model string) Result {
	res := Result{Name: "count_tokens"}
	const prompt = "The quick brown fox jumps over the lazy dog, repeatedly and with enthusiasm."
	msgs := []map[string]string{{"role": "user", "content": prompt}}

	resp, err := c.do(ctx, http.MethodPost, "/v1/messages/count_tokens",
		map[string]any{"model": model, "messages": msgs})
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		res.Detail = errBody(resp)
		return res
	}
	var counted struct {
		InputTokens int `json:"input_tokens"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&counted); err != nil {
		res.Detail = "unparseable count_tokens response"
		return res
	}

	r2, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", map[string]any{
		"model": model, "temperature": 0, "max_tokens": 1,
		"messages": msgs,
	})
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	defer r2.Body.Close()
	if r2.StatusCode != http.StatusOK {
		res.Detail = errBody(r2)
		return res
	}
	var billed struct {
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(r2.Body).Decode(&billed); err != nil {
		res.Detail = "unparseable completion response"
		return res
	}
	if counted.InputTokens != billed.Usage.PromptTokens {
		res.Detail = fmt.Sprintf("count_tokens says %d, usage bills %d — a harness budgets with the first and pays the second",
			counted.InputTokens, billed.Usage.PromptTokens)
		return res
	}
	res.OK, res.Detail = true, fmt.Sprintf("%d tokens, matches usage", counted.InputTokens)
	return res
}

func trunc(s string, n int) string {
	s = strings.ReplaceAll(strings.TrimSpace(s), "\n", " ")
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

// visionTestPNG returns a tiny solid-red PNG for the Vision row's fixed test image — generated
// here rather than embedded as an opaque base64 blob, so the color the question asks about is
// defined right next to the question itself.
func visionTestPNG() []byte {
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	red := color.RGBA{R: 220, G: 20, B: 20, A: 255}
	for y := range 8 {
		for x := range 8 {
			img.Set(x, y, red)
		}
	}
	var buf bytes.Buffer
	_ = png.Encode(&buf, img) // encoding an in-memory RGBA image never fails
	return buf.Bytes()
}

// Vision drives the multimodal round-trip an image-capable harness needs: a fixed, solid-color
// test image plus a question with exactly one right answer. A server with no vision tower loaded
// 400s every image request the same way regardless of which model is targeted
// (vision_serve.go's serveVisionChatWith), so that case is reported as a SKIP, not a failure —
// same "property of how the operator started serve, not a broken route" rule Tools already
// applies to a checkpoint that cannot use tools.
func (c *Client) Vision(ctx context.Context, model string) Result {
	res := Result{Name: "vision"}
	dataURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(visionTestPNG())
	body := map[string]any{
		"model": model, "temperature": 0, "max_tokens": 16,
		"messages": []map[string]any{{
			"role": "user",
			"content": []map[string]any{
				{"type": "text", "text": "What color is this image? Reply with exactly one word."},
				{"type": "image_url", "image_url": map[string]any{"url": dataURI}},
			},
		}},
	}
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		detail := errBody(resp)
		if strings.Contains(detail, "no vision tower") {
			res.Skip = true
			res.Detail = "no vision tower loaded (start the server with --vision <dir> to check this row)"
			return res
		}
		res.Detail = detail
		return res
	}
	var out struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) == 0 {
		res.Detail = "unparseable response"
		return res
	}
	txt := strings.ToLower(strings.TrimSpace(out.Choices[0].Message.Content))
	if !strings.Contains(txt, "red") {
		res.Detail = fmt.Sprintf("answered %q, want a color naming red", trunc(out.Choices[0].Message.Content, 60))
		return res
	}
	res.OK = true
	res.Detail = fmt.Sprintf("correctly named the test image's color: %q", trunc(out.Choices[0].Message.Content, 40))
	return res
}

// Tools drives the round-trip a harness actually needs: the model asks for a tool, the caller
// answers, and the model uses the answer. Both halves are checked, because they fail separately —
// a server can emit a well-formed tool_call and then choke on the `role:"tool"` message coming
// back, which a harness experiences as a conversation that dies on turn two.
//
// Cold-user run 2026-09-06 scenario B could not test this at all: no OpenAI-speaking agent CLI was
// installed on the machine, so the sub-test did not run
// (docs/measurements/cold-user-2026-09-06.md). This row is the part of that coverage which does
// not depend on a third-party CLI being present, and it is the "checkable" half
// of what `serve check` covers.
//
// The tool is deliberately one a small model can get right: one required string argument, an
// obvious call site. A model too small to emit a tool call at all is reported as a SKIP, not a
// failure — that is a fact about the model, and reporting it red would train an operator to
// ignore the row.
func (c *Client) Tools(ctx context.Context, model string) Result {
	res := Result{Name: "tools, OpenAI"}
	tools := []map[string]any{{
		"type": "function",
		"function": map[string]any{
			"name":        "get_weather",
			"description": "Get the current weather in a given city.",
			"parameters": map[string]any{
				"type":       "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}},
				"required":   []string{"city"},
			},
		},
	}}
	msgs := []map[string]any{
		{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."},
	}
	body := map[string]any{
		"model": model, "temperature": 0, "max_tokens": 96,
		"messages": msgs, "tools": tools,
	}
	call, res := c.toolCall(ctx, body, res)
	if call.id == "" {
		return res
	}

	// Turn two: hand the result back and require the model to consume it. The assistant message
	// must be echoed verbatim-enough that the server can pair the tool result with its call.
	msgs = append(msgs,
		map[string]any{"role": "assistant", "content": nil, "tool_calls": []map[string]any{{
			"id": call.id, "type": "function",
			"function": map[string]any{"name": call.name, "arguments": call.args},
		}}},
		map[string]any{"role": "tool", "tool_call_id": call.id, "content": `{"temp_c":14,"sky":"rain"}`},
	)
	body["messages"] = msgs
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		res.Detail = "tool result rejected: " + err.Error()
		return res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		res.Detail = "tool result rejected: " + errBody(resp)
		return res
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content   string            `json:"content"`
				ToolCalls []json.RawMessage `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) == 0 {
		res.Detail = "unparseable response to the tool result"
		return res
	}
	// A 200 is not a use of the result: asking for the tool again is the agent-livelock shape,
	// and an empty answer is a conversation that dies on turn two.
	if msg := out.Choices[0].Message; len(msg.ToolCalls) > 0 {
		res.Detail = "turn two asked for the tool again instead of answering — the agent-livelock shape"
		return res
	} else if strings.TrimSpace(msg.Content) == "" {
		res.Detail = "empty answer to the tool result — the conversation dies on turn two"
		return res
	}
	res.OK = true
	res.Detail = fmt.Sprintf("call %s(%s) → result → answer in 2 turns", call.name, trunc(call.args, 32))
	return res
}

// ToolsHarness is Tools' harness-scale twin: a dozen tools shaped like a coding agent's, several with nested object
// parameters, and the same target (get_weather) and prompt as Tools, so the schema's size is the only variable between
// the two rows.
//
// It shows only that: a short request that names the tool. An agent's request is many times longer and does not name
// the tool, and a model can pass this row and give the agent no tool call (docs/measurements/cold-user-2026-12-12-mbp2.md,
// scenario B), so the ok line says what was sent. ToolsAgent sends a request built from an agent's source.
//
// A model that does not call the tool is a SKIP, as in Tools: a property of the checkpoint, not of the route.
func (c *Client) ToolsHarness(ctx context.Context, model string) Result {
	res := Result{Name: "tools, harness-scale"}
	tools := harnessScaleTools()
	msgs := []map[string]any{
		{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."},
	}
	body := map[string]any{
		"model": model, "temperature": 0, "max_tokens": 96,
		"messages": msgs, "tools": tools,
	}
	call, res := c.toolCall(ctx, body, res)
	if call.id == "" {
		if res.Skip {
			res.Detail = "model did not call the tool under a harness-scale (" +
				fmt.Sprint(len(tools)) + "-tool) schema — " + res.Detail
		}
		return res
	}
	res.OK = true
	res.Detail = fmt.Sprintf("call %s(%s) among %d tools, %s", call.name, trunc(call.args, 32), len(tools), harnessScope)
	return res
}

// harnessScope is what the two harness rows' ok lines say they sent, so an ok is not read as an agent's.
const harnessScope = "from a short request that names the tool"

// ToolsHarnessMessages is ToolsHarness in the Anthropic dialect: the same dozen tools and the same prompt through
// /v1/messages, which is what Claude Code speaks. The two rows differ only in the wire, so a model that calls under one
// and not the other shows a route's defect and not the model's size.
//
// A reply whose content has no tool_use block is a SKIP, as in ToolsHarness. A tool_use block a Messages client could not use fails:
// no id, a name that is not the tool asked for, an input that is not a JSON object (the Messages shape; a string there
// breaks a client that reads fields from it), or a stop_reason other than "tool_use", which is what a client keys on to
// run the tool.
func (c *Client) ToolsHarnessMessages(ctx context.Context, model string) Result {
	res := Result{Name: "tools, harness, Messages"}
	tools := messagesTools(harnessScaleTools())
	resp, err := c.do(ctx, http.MethodPost, "/v1/messages", map[string]any{
		"model": model, "temperature": 0, "max_tokens": 96, "tools": tools,
		"messages": []map[string]any{{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}},
	})
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		res.Detail = errBody(resp)
		return res
	}
	var out struct {
		Content []struct {
			Type  string          `json:"type"`
			ID    string          `json:"id"`
			Name  string          `json:"name"`
			Input json.RawMessage `json:"input"`
		} `json:"content"`
		StopReason string `json:"stop_reason"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.Content == nil {
		res.Detail = "unparseable response: no content blocks, so not a Messages reply"
		return res
	}
	use := -1
	for i, b := range out.Content {
		if b.Type == "tool_use" {
			use = i
			break
		}
	}
	if use < 0 {
		res.Skip = true
		res.Detail = fmt.Sprintf("model did not call the tool under a harness-scale (%d-tool) schema on /v1/messages "+
			"(stop_reason=%q) — too small for tool use, or its template has no tool section", len(tools), out.StopReason)
		return res
	}
	b := out.Content[use]
	var input map[string]any
	switch {
	case b.ID == "":
		res.Detail = "tool_use block has no id — a harness cannot pair the result with the call"
	case b.Name != "get_weather":
		res.Detail = fmt.Sprintf("called %q, not the tool the prompt asked for", b.Name)
	case json.Unmarshal(b.Input, &input) != nil || input == nil:
		res.Detail = fmt.Sprintf("tool_use input is not a JSON object: %s", trunc(string(b.Input), 60))
	case out.StopReason != "tool_use":
		res.Detail = fmt.Sprintf("a tool_use block with stop_reason %q — a Messages client runs a tool only on \"tool_use\"", out.StopReason)
	default:
		res.OK = true
		res.Detail = fmt.Sprintf("call %s(%s) among %d tools, %s", b.Name, trunc(string(b.Input), 32), len(tools), harnessScope)
	}
	return res
}

// messagesTools rewrites OpenAI-shaped function tools into the Messages shape: name, description and input_schema at the
// top level of each tool.
func messagesTools(openai []map[string]any) []map[string]any {
	out := make([]map[string]any, len(openai))
	for i, t := range openai {
		fn, _ := t["function"].(map[string]any)
		out[i] = map[string]any{"name": fn["name"], "description": fn["description"], "input_schema": fn["parameters"]}
	}
	return out
}

// harnessScaleTools is a dozen tools shaped like a real coding-agent's — file read/write/edit,
// shell, search, plus get_weather among them — several with nested object parameters, matching
// what opencode's own "build" agent actually sends.
func harnessScaleTools() []map[string]any {
	str := map[string]any{"type": "string"}
	fn := func(name, desc string, params map[string]any, required []string) map[string]any {
		return map[string]any{"type": "function", "function": map[string]any{
			"name": name, "description": desc,
			"parameters": map[string]any{"type": "object", "properties": params, "required": required},
		}}
	}
	return []map[string]any{
		fn("read_file", "Read a file's contents.", map[string]any{"path": str, "offset": map[string]any{"type": "integer"}, "limit": map[string]any{"type": "integer"}}, []string{"path"}),
		fn("write_file", "Write content to a file, creating it if absent.", map[string]any{"path": str, "content": str}, []string{"path", "content"}),
		fn("edit_file", "Replace one exact string match in a file.", map[string]any{"path": str, "old_string": str, "new_string": str}, []string{"path", "old_string", "new_string"}),
		fn("list_dir", "List files in a directory.", map[string]any{"path": str}, []string{"path"}),
		fn("grep", "Search file contents by regex.", map[string]any{"pattern": str, "path": str, "case_insensitive": map[string]any{"type": "boolean"}}, []string{"pattern"}),
		fn("glob", "Find files by glob pattern.", map[string]any{"pattern": str}, []string{"pattern"}),
		fn("run_shell", "Run a shell command and return its output.", map[string]any{"command": str, "timeout_seconds": map[string]any{"type": "integer"}}, []string{"command"}),
		fn("git_status", "Show working tree status.", map[string]any{"path": str}, nil),
		fn("web_search", "Search the web for a query.", map[string]any{"query": str, "max_results": map[string]any{"type": "integer"}}, []string{"query"}),
		fn("fetch_url", "Fetch a URL's content.", map[string]any{"url": str}, []string{"url"}),
		fn("get_weather", "Get the current weather in a given city.", map[string]any{"city": str}, []string{"city"}),
		fn("create_task", "Track a task with nested subtasks.", map[string]any{
			"title": str,
			"subtasks": map[string]any{"type": "array", "items": map[string]any{
				"type": "object", "properties": map[string]any{"title": str, "done": map[string]any{"type": "boolean"}},
			}},
		}, []string{"title"}),
	}
}

// toolCallInfo is the one tool call Tools cares about.
type toolCallInfo struct{ id, name, args string }

// toolCall runs turn one and extracts the call. It returns the updated Result so the caller can
// return it directly on any non-call outcome; a zero id means "stop here", with Skip already set
// when the reason is the model rather than the server.
func (c *Client) toolCall(ctx context.Context, body map[string]any, res Result) (toolCallInfo, Result) {
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		res.Detail = err.Error()
		return toolCallInfo{}, res
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		res.Detail = errBody(resp)
		return toolCallInfo{}, res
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
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) == 0 {
		res.Detail = "unparseable response"
		return toolCallInfo{}, res
	}
	calls := out.Choices[0].Message.ToolCalls
	if len(calls) == 0 {
		// The server answered cleanly; this model just did not choose the tool. That is a
		// property of the checkpoint, not a broken route.
		res.Skip = true
		res.Detail = fmt.Sprintf("model answered without calling the tool (finish_reason=%q) — "+
			"too small for tool use, or its template has no tool section",
			out.Choices[0].FinishReason)
		if text := callAsText(out.Choices[0].Message.Content, offeredNames(body)); text != "" {
			res.Detail = fmt.Sprintf("no tool call: the model %s (finish_reason=%q)", text, out.Choices[0].FinishReason)
		}
		return toolCallInfo{}, res
	}
	call := toolCallInfo{id: calls[0].ID, name: calls[0].Function.Name, args: calls[0].Function.Arguments}
	if call.id == "" {
		res.Detail = "tool_call has no id — a harness cannot pair the result with the call"
		return toolCallInfo{}, res
	}
	if call.name != "get_weather" {
		res.Detail = fmt.Sprintf("called %q, not the only tool offered", call.name)
		return toolCallInfo{}, res
	}
	// Arguments are a JSON STRING in the OpenAI shape, not an object; a server that emits an
	// object here breaks every client that json.Unmarshal's the field.
	var args map[string]any
	if err := json.Unmarshal([]byte(call.args), &args); err != nil {
		res.Detail = fmt.Sprintf("arguments are not a JSON string: %q", trunc(call.args, 60))
		return toolCallInfo{}, res
	}
	return call, res
}
