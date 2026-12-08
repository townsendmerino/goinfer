#!/usr/bin/env python3
"""G10 answer check: three-turn tool conversations against a running goinfer serve, greedy.

Turn 1 asks about two or three cities and runs the tool loop to an answer; turns 2 and 3 are follow-ups graded
automatically. Turn 1 renders the same in both arms (every assistant message is after the last query), so turns 2 and 3
are matched pairs whose prompts differ only by the empty think block on history turns. Writes one JSON line per
conversation to OUT and a heartbeat line per conversation to stderr.

With THINK "on" the request enables thinking and each reply's reasoning_content is sent back with it, as tack sends its
thinking blocks back; "off" disables thinking.

usage: drive.py URL OUT [N] [THINK]
"""
import json, random, sys, time, urllib.request

URL, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
THINK = (sys.argv[4] if len(sys.argv) > 4 else "off") == "on"
CITIES = ["Paris", "Rome", "Oslo", "Madrid", "Berlin", "Vienna", "Lisbon", "Athens", "Dublin", "Prague", "Warsaw", "Helsinki"]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current temperature in Celsius for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
SYSTEM = "You are a concise assistant. Use the get_weather tool for any temperature you need; never guess one."


def temp(city, seed):
    return random.Random(f"{city}/{seed}").randint(-5, 35)


def post(body):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.load(r)
    return out, time.time() - t0


def model_name():
    with urllib.request.urlopen(URL + "/v1/models", timeout=60) as r:
        return json.load(r)["data"][0]["id"]


def turn(model, msgs, seed, log):
    """Runs one user turn's tool loop; returns the final assistant text (or None) and the calls made."""
    calls_made, bad = [], 0
    for _ in range(8):
        out, wall = post({"model": model, "messages": msgs, "tools": TOOLS, "temperature": 0, "max_tokens": 1500 if THINK else 400,
                          "chat_template_kwargs": {"enable_thinking": THINK}})
        u = out.get("usage", {})
        log.append({"prompt": u.get("prompt_tokens"), "reused": u.get("prefill_reused_tokens"),
                    "completion": u.get("completion_tokens"), "wall": round(wall, 2)})
        m = out["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "reasoning_content")})
        if not tcs:
            return (m.get("content") or "").strip(), calls_made, bad
        for tc in tcs:
            try:
                city = json.loads(tc["function"]["arguments"])["city"]
            except Exception:
                bad += 1
                city = None
            calls_made.append(city)
            res = f"{temp(city, seed)}C" if city in CITIES else "error: unknown city"
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": res})
    return None, calls_made, bad


def main():
    model = model_name()
    t_start = time.time()
    with open(OUT, "w") as f:
        for i in range(N):
            rng = random.Random(i)
            cs = rng.sample(CITIES, 3 if i % 2 else 2)
            new = rng.choice([c for c in CITIES if c not in cs])
            temps = {c: temp(c, i) for c in cs}
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "What is the temperature in " + ", ".join(cs[:-1]) + " and " + cs[-1] + " right now?"}]
            log = []
            a1, c1, b1 = turn(model, msgs, i, log)
            n1 = len(log)
            warm = max(cs, key=lambda c: (temps[c], c))
            if i % 3 == 0:
                q2, kind2 = "Which of those cities is the warmest? Reply with the city name only.", "warmest"
            elif i % 3 == 1:
                q2, kind2 = f"What is the difference in degrees between {cs[0]} and {cs[1]}? Reply with the absolute number only.", "diff"
            else:
                q2, kind2 = f"Is {cs[0]} warmer than {cs[1]}? Reply yes or no only.", "yesno"
            msgs.append({"role": "user", "content": q2})
            a2, c2, b2 = turn(model, msgs, i, log)
            n2 = len(log)
            msgs.append({"role": "user", "content": f"And {new}?"})
            a3, c3, b3 = turn(model, msgs, i, log)
            ok2 = {"warmest": lambda a: warm.lower() in a.lower() and sum(c.lower() in a.lower() for c in cs) == 1,
                   "diff": lambda a: str(abs(temps[cs[0]] - temps[cs[1]])) in a.replace("°", " ").split() or a.strip().rstrip(".") == str(abs(temps[cs[0]] - temps[cs[1]])),
                   "yesno": lambda a: a.strip().lower().startswith("yes" if temps[cs[0]] > temps[cs[1]] else "no")}[kind2](a2 or "")
            ok3 = new in c3 and a3 is not None and str(temp(new, i)) in (a3 or "")
            rec = {"i": i, "think": THINK, "cities": cs, "new": new, "temps": temps, "kind2": kind2, "a1": a1, "calls1": c1, "a2": a2, "calls2": c2,
                   "a3": a3, "calls3": c3, "ok2": bool(ok2), "ok3": bool(ok3), "bad_calls": b1 + b2 + b3,
                   "turn_starts": [0, n1, n2], "requests": log, "messages": msgs}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            el = time.time() - t_start
            print(f"{time.strftime('%H:%M:%S')} think={'on' if THINK else 'off'} conv {i + 1}/{N} ok2={ok2} ok3={ok3} turn2 first: prompt {log[n1]['prompt']} reused {log[n1]['reused']} "
                  f"elapsed {el:.0f}s eta {el / (i + 1) * (N - i - 1):.0f}s", file=sys.stderr, flush=True)


main()
