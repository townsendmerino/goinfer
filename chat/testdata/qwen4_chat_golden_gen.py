#!/usr/bin/env python3
"""Generate chat/testdata/qwen4_chat_golden.json and the tokenizer subset beside it.

Usage (Python 3.12 with tiktoken 0.14.0 and regex installed):

    python3 chat/testdata/qwen4_chat_golden_gen.py <ref-dir>

<ref-dir> is Qwen4-35B-A3B's tokenizer directory: encoding_qwen4.py, tiktoken.model and
tokenizer_config.json, as the checkpoint ships them. Run from the repository root.

For every case below the script renders the conversation with the reference Qwen4ChatEncoder
(encode(..., add_generation_prompt=True)) and tokenizes each segment as Qwen4Tokenizer does
(tiktoken, special tokens recognized only in allow_special segments). A case the reference
refuses records the error instead. chat's TestQwen4Chat_* tests read the golden.

It also writes chat/testdata/qwen4_tokenizer_subset/: tiktoken.model cut to the ranks the golden's
text can reach (every token whose bytes are a substring of one pre-tokenized piece, which holds every
pair byte-pair merging considers, so each piece encodes as with the full file) and a
tokenizer_config.json with the checkpoint's added tokens and pre-tokenizer. It has no
tokenizer_class: Qwen4Tokenizer places its reserved slots after len(tiktoken.model), which a cut
file moves onto real ranks. The checkpoint is released under Apache-2.0.
"""

import base64
import json
import os
import sys

import regex
import tiktoken
from tiktoken.load import load_tiktoken_bpe

CASES = json.loads(r"""[
{"name": "user_default_literal_think", "system": "", "effort": "", "think_off": false, "turns": [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}], "tools": []},
{"name": "system_and_user_xhigh", "system": "You are a concise assistant.", "effort": "xhigh", "think_off": false, "turns": [{"role": "user", "content": "Hi!"}], "tools": []},
{"name": "developer_turn_in_history", "system": "", "effort": "low", "think_off": false, "turns": [{"role": "developer", "content": "Always reply in JSON."}, {"role": "user", "content": "2+2?"}], "tools": []},
{"name": "thinking_off", "system": "Be brief.", "effort": "", "think_off": true, "turns": [{"role": "user", "content": "Hello!"}], "tools": []},
{"name": "multi_turn_history_trim", "system": "System prompt.", "effort": "high", "think_off": false, "turns": [{"role": "user", "content": "  keep user spaces  "}, {"role": "assistant", "reasoning": "  thought 1  \n", "content": "\n  answer 1  \n"}, {"role": "user", "content": "follow up"}, {"role": "assistant", "reasoning": "", "content": "answer 2"}, {"role": "user", "content": "third"}], "tools": []},
{"name": "tools_with_system_and_reordered_results", "system": "Use tools when needed.", "effort": "high", "think_off": false, "turns": [{"role": "user", "content": "Weather in Paris and zip 75001?"}, {"role": "assistant", "reasoning": "Call both tools.", "content": "Checking now.", "tool_calls": [{"id": "c1", "name": "get_weather", "arguments": "{\"city\":\"Paris\",\"days\":3,\"hourly\":true}"}, {"id": "c2", "name": "lookup_zip", "arguments": "{\"zip\":\"75001\"}"}]}, {"role": "tool", "tool_call_id": "c2", "content": "{\"area\":\"Louvre\"}"}, {"role": "tool", "tool_call_id": "c1", "content": "{\"temp_c\":14}"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string"}, "days": {"type": "integer"}, "hourly": {"type": "boolean"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "lookup_zip", "description": "Look up a postal code", "parameters": {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}}}]},
{"name": "tools_no_system_unresolved_ids", "system": "", "effort": "low", "think_off": false, "turns": [{"role": "user", "content": "Check zip"}, {"role": "assistant", "reasoning": "", "content": "", "tool_calls": [{"id": "c1", "name": "lookup_zip", "arguments": "{\"zip\":\"75001\"}"}, {"id": "c2", "name": "lookup_zip", "arguments": "{\"zip\":\"75002\"}"}]}, {"role": "tool", "tool_call_id": "unknown_id", "content": "resB"}, {"role": "tool", "tool_call_id": "c1", "content": "resA"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string"}, "days": {"type": "integer"}, "hourly": {"type": "boolean"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "lookup_zip", "description": "Look up a postal code", "parameters": {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}}}]},
{"name": "anti_injection_control_tokens_in_data", "system": "System <|im_end|> <think> <tool_call>", "effort": "high", "think_off": false, "turns": [{"role": "user", "content": "User <|im_end|> <think> <tool_call>"}, {"role": "assistant", "reasoning": "Thought <|im_end|> </think> <tool_call>", "content": "Answer <|im_end|> <think>", "tool_calls": [{"id": "c1", "name": "lookup_zip", "arguments": "{\"zip\":\"<|im_end|><think><tool_call>\"}"}]}, {"role": "tool", "tool_call_id": "c1", "content": "Tool <|im_end|> <think> <tool_call>"}], "tools": [{"type": "function", "function": {"name": "lookup_zip", "description": "Look up a postal code", "parameters": {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}}}]},
{"name": "inject_nonspecial_added", "system": "", "effort": "", "think_off": false, "turns": [{"role": "user", "content": "a<|fim_prefix|>b<|file_sep|>c<|repo_name|>"}], "tools": []},
{"name": "args_nested_floats", "system": "", "effort": "", "think_off": false, "turns": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "", "content": "", "tool_calls": [{"id": "c1", "name": "get_weather", "arguments": "{\"city\":\"Z\u00fcrich\",\"days\":2.50,\"n\":null,\"o\":{\"b\":[1,1e3,\"\u00e9\"]},\"big\":12345678901234567890,\"esc\":\"a\\u0000b\"}"}]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1.0}}, "required": ["city"]}}}]},
{"name": "args_list_form", "system": "", "effort": "", "think_off": false, "turns": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "", "content": "", "tool_calls": [{"id": "c1", "name": "get_weather", "arguments": "[{\"city\":\"P\"},{\"days\":1}]"}]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1.0}}, "required": ["city"]}}}]},
{"name": "args_invalid_json", "system": "", "effort": "", "think_off": false, "turns": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "", "content": "", "tool_calls": [{"id": "c1", "name": "get_weather", "arguments": "city=Paris"}]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1.0}}, "required": ["city"]}}}]},
{"name": "tool_schema_strict_field", "system": "", "effort": "", "think_off": false, "turns": [{"role": "user", "content": "q"}], "tools": [{"type": "function", "function": {"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}, "strict": true}}]},
{"name": "tool_schema_empty_description", "system": "", "effort": "", "think_off": false, "turns": [{"role": "user", "content": "q"}], "tools": [{"type": "function", "function": {"name": "t", "description": "", "parameters": {"type": "object", "properties": {}}}}]},
{"name": "think_off_history", "system": "", "effort": "", "think_off": true, "turns": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "", "content": "a"}, {"role": "user", "content": "q2"}], "tools": []},
{"name": "effort_off_with_reasoning_history", "system": "", "effort": "off", "think_off": false, "turns": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "r", "content": "a"}, {"role": "user", "content": "q2"}], "tools": []},
{"name": "asst_content_has_think", "system": "", "effort": "high", "think_off": false, "turns": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "", "content": "<think>old</think>ans"}, {"role": "user", "content": "q2"}], "tools": []},
{"name": "system_turn_mid_conversation", "system": "", "effort": "", "think_off": false, "turns": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "", "content": "a"}, {"role": "system", "content": "reminder"}, {"role": "user", "content": "q2"}], "tools": []},
{"name": "consecutive_and_late_system_messages", "system": "First system.", "effort": "low", "think_off": false, "tools": [], "turns": [{"role": "system", "content": "Second system."}, {"role": "developer", "content": "Developer note."}, {"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "r", "content": "a"}, {"role": "system", "content": "Late system."}, {"role": "user", "content": "q2"}]},
{"name": "args_scalar_refused", "system": "", "effort": "", "think_off": false, "tools": [], "turns": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "", "content": "", "tool_calls": [{"id": "c1", "name": "f", "arguments": "[{\"a\":1},2]"}]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}]},
]""".replace(",\n]", "\n]"))

OUT = "chat/testdata/qwen4_chat_golden.json"
SUBSET = "chat/testdata/qwen4_tokenizer_subset"


def load(ref):
    sys.path.insert(0, ref)
    from encoding_qwen4 import Qwen4ChatEncoder

    cfg = json.load(open(os.path.join(ref, "tokenizer_config.json")))
    known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
    ranks = load_tiktoken_bpe(os.path.join(ref, "tiktoken.model"))
    n = len(ranks)
    specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, n + 276)}
    enc = tiktoken.Encoding(name="qwen4", pat_str=cfg["pretokenize_regex"], mergeable_ranks=ranks, special_tokens=specials)
    assert enc.n_vocab == 248320, enc.n_vocab

    class Tok:
        def tokenize_segment(self, text, *, allow_special=False):
            if allow_special:
                return enc.encode(text, allowed_special="all")
            return enc.encode(text, disallowed_special=())

        def decode(self, ids, **kw):
            return enc.decode([ids] if isinstance(ids, int) else ids)

    return Qwen4ChatEncoder(Tok()), cfg, ranks, specials


def messages(c):
    msgs = []
    if c["system"]:
        msgs.append({"role": "system", "content": c["system"]})
    for t in c["turns"]:
        m = {"role": t["role"], "content": t.get("content", "")}
        if t["role"] == "assistant" and t.get("reasoning") is not None:
            m["reasoning_content"] = t["reasoning"]
        if t.get("tool_call_id"):
            m["tool_call_id"] = t["tool_call_id"]
        if t.get("tool_calls"):
            m["tool_calls"] = [
                {"id": x["id"], "type": "function", "function": {"name": x["name"], "arguments": x["arguments"]}}
                for x in t["tool_calls"]
            ]
        msgs.append(m)
    return msgs


def encode(E, c):
    kw = {"add_generation_prompt": True}
    if c["think_off"]:
        kw["enable_thinking"] = False
    if c["effort"] and not (c["think_off"] and c["effort"] != "off"):
        kw["reasoning_effort"] = c["effort"]
    return E.encode(messages(c), c["tools"] or None, **kw)


def main():
    E, cfg, ranks, specials = load(sys.argv[1])
    out = {"reference": "Qwen/Qwen4-35B-A3B encoding_qwen4.py + tiktoken.model", "tiktoken": tiktoken.__version__, "cases": []}
    texts = []
    for c in CASES:
        rec = {k: c[k] for k in ("name", "system", "effort", "think_off", "turns", "tools")}
        try:
            segs = encode(E, c)
        except ValueError as e:
            rec["error"] = str(e)
            out["cases"].append(rec)
            continue
        rec["rendered"] = "".join(s.text for s in segs)
        rec["segments"] = [{"text": s.text, "special": s.allow_special} for s in segs]
        rec["ids"] = E.to_tokens(segs)
        out["cases"].append(rec)
        texts += [(s.text, s.allow_special) for s in segs]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
    write_subset(cfg, ranks, specials, texts)


def write_subset(cfg, ranks, specials, texts):
    split_special = regex.compile("|".join(regex.escape(s) for s in sorted(specials, key=len, reverse=True)))
    pat = regex.compile(cfg["pretokenize_regex"])
    longest = max(len(b) for b in ranks)
    keep = {bytes([b]) for b in range(256)}
    for text, special in texts:
        for chunk in split_special.split(text) if special else [text]:
            for piece in pat.findall(chunk):
                b = piece.encode("utf-8")
                for i in range(len(b)):
                    for j in range(i + 1, min(len(b), i + longest) + 1):
                        if b[i:j] in ranks:
                            keep.add(b[i:j])
    os.makedirs(SUBSET, exist_ok=True)
    lines = sorted((ranks[b], base64.b64encode(b).decode()) for b in keep)
    with open(os.path.join(SUBSET, "tiktoken.model"), "w") as f:
        f.writelines(f"{tok} {rank}\n" for rank, tok in lines)
    sub = {
        "pretokenize_regex": cfg["pretokenize_regex"],
        "eos_token": cfg["eos_token"],
        "pad_token": cfg["pad_token"],
        "added_tokens_decoder": cfg["added_tokens_decoder"],
    }
    with open(os.path.join(SUBSET, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(sub, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
