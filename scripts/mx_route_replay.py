#!/usr/bin/env python3
"""MX2: offline replay of an MoE routing trace (TestMXRouteTrace's route-trace.json.gz).

Three counts, all deterministic, all per routed layer and then summed:

  (a) reuse: how many of a decode token's top-k experts the previous token also picked at that layer, and, of the token's
      misses under an LRU cache of S slots per layer, how many were among the previous token's picks (the misses an early
      read of the previous picks could have started before the layer ran);
  (b) a popularity ranking from one split, read on the other: the share of the held-out lookups that fall in each layer's
      top-S, the steady hit rate of an LRU of S slots, and the excess misses of a cold start (an empty cache, and a cache
      filled from the ranking) over a warm one, by token;
  (c) a verify of w consecutive tokens: the distinct experts it touches per layer, and the misses it costs an LRU of S
      slots when the window's experts are admitted together, against one token.

The LRU is the C' cache's policy (one LRU of S slots per layer, an admitted expert evicting the least recent). The trace
starts each prompt after its prefill, so a "warm" cache is the one carried over from the previous prompts in trace order.

  python3 scripts/mx_route_replay.py <route-trace.json.gz> [--slots S] [--out report.json]
"""

import argparse
import base64
import gzip
import json
import sys
from collections import OrderedDict


def load(path):
    with gzip.open(path, "rt") as f:
        meta = json.load(f)
    L, K = meta["layers"], meta["top_k"]
    for p in meta["prompts"]:
        raw = base64.b64decode(p["routes_b64"])
        T = p["route_tokens"]
        assert len(raw) == T * L * K, (p["id"], len(raw), T, L, K)
        p["routes"] = [[list(raw[(t * L + l) * K:(t * L + l + 1) * K]) for l in range(L)] for t in range(T)]
    return meta


class LRU:
    """One layer's slot cache: admit returns True on a hit."""

    def __init__(self, slots, init=()):
        self.s = slots
        self.d = OrderedDict()
        for e in init:
            self.admit(e)

    def admit(self, e):
        if e in self.d:
            self.d.move_to_end(e)
            return True
        if len(self.d) >= self.s:
            self.d.popitem(last=False)
        self.d[e] = True
        return False

    def __contains__(self, e):
        return e in self.d


def reuse(meta, S):
    L, K = meta["layers"], meta["top_k"]
    picks = same = 0
    misses = miss_in_prev = 0
    per_layer = [[0, 0] for _ in range(L)]  # same, picks
    caches = [LRU(S) for _ in range(L)]
    for p in meta["prompts"]:
        R = p["routes"]
        for t in range(len(R)):
            for l in range(L):
                cur = R[t][l]
                prev = set(R[t - 1][l]) if t > 0 else None
                if prev is not None:
                    n = sum(1 for e in cur if e in prev)
                    same += n
                    picks += K
                    per_layer[l][0] += n
                    per_layer[l][1] += K
                for e in cur:
                    if not caches[l].admit(e):
                        misses += 1
                        if prev is not None and e in prev:
                            miss_in_prev += 1
    return {
        "slots": S,
        "reuse_rate": same / picks,
        "reuse_rate_by_layer": [a / b for a, b in per_layer],
        "lru_misses": misses,
        "lru_misses_in_previous_picks": miss_in_prev,
        "share_of_misses_an_early_read_of_the_previous_picks_could_start": miss_in_prev / max(1, misses),
    }


def popularity(meta, split):
    L = meta["layers"]
    cnt = [dict() for _ in range(L)]
    for p in meta["prompts"]:
        if p["split"] != split:
            continue
        for row in p["routes"]:
            for l in range(L):
                for e in row[l]:
                    cnt[l][e] = cnt[l].get(e, 0) + 1
    return [sorted(c, key=lambda e: (-c[e], e)) for c in cnt]


def coverage_and_coldstart(meta, rank_split, read_split, sizes):
    L, K = meta["layers"], meta["top_k"]
    rank = popularity(meta, rank_split)
    held = [p for p in meta["prompts"] if p["split"] == read_split]
    allp = meta["prompts"]
    out = []
    for S in sizes:
        top = [set(r[:S]) for r in rank]
        look = cov = 0
        for p in held:
            for row in p["routes"]:
                for l in range(L):
                    for e in row[l]:
                        look += 1
                        cov += e in top[l]
        # LRU hit rates on the held-out prompts, three starts per prompt: warm (carried over from every earlier prompt of the
        # trace, in trace order), cold (empty), popularity-filled (the ranking's top-S admitted least popular first).
        warm = [LRU(S) for _ in range(L)]
        Tmax = max(len(p["routes"]) for p in held)
        miss_by_t = {"warm": [0] * Tmax, "cold": [0] * Tmax, "pop": [0] * Tmax}
        rows_by_t = [0] * Tmax
        hits = {"warm": 0, "cold": 0, "pop": 0}
        n = 0
        for p in allp:
            is_held = p["split"] == read_split
            if is_held:
                cold = [LRU(S) for _ in range(L)]
                pop = [LRU(S, reversed(rank[l][:S])) for l in range(L)]
            for t, row in enumerate(p["routes"]):
                if is_held:
                    rows_by_t[t] += 1
                for l in range(L):
                    for e in row[l]:
                        hw = warm[l].admit(e)
                        if not is_held:
                            continue
                        hc = cold[l].admit(e)
                        hp = pop[l].admit(e)
                        n += 1
                        for k, h in (("warm", hw), ("cold", hc), ("pop", hp)):
                            hits[k] += h
                            if not h:
                                miss_by_t[k][t] += 1
        per_tok = {k: [miss_by_t[k][t] / max(1, rows_by_t[t]) for t in range(Tmax)] for k in miss_by_t}
        excess = {k: sum(per_tok[k][t] - per_tok["warm"][t] for t in range(Tmax)) for k in ("cold", "pop")}

        # Tokens until a cold start is within one miss per token (summed over layers) of the warm cache, held for 8 tokens.
        def settle(k):
            for t in range(Tmax):
                if all(per_tok[k][u] - per_tok["warm"][u] <= 1.0 for u in range(t, min(Tmax, t + 8))):
                    return t
            return None

        out.append({
            "slots": S,
            "rank_split": rank_split,
            "read_split": read_split,
            "popularity_coverage": cov / look,
            "lru_hit_warm": hits["warm"] / n,
            "lru_hit_cold_start": hits["cold"] / n,
            "lru_hit_popularity_start": hits["pop"] / n,
            "misses_per_token_warm": sum(miss_by_t["warm"]) / sum(rows_by_t),
            "excess_misses_per_prompt_cold_start": excess["cold"],
            "excess_misses_per_prompt_popularity_start": excess["pop"],
            "tokens_to_settle_cold": settle("cold"),
            "tokens_to_settle_popularity": settle("pop"),
            "cold_minus_warm_misses_by_token_first16": [round(per_tok["cold"][t] - per_tok["warm"][t], 2) for t in range(min(16, Tmax))],
            "pop_minus_warm_misses_by_token_first16": [round(per_tok["pop"][t] - per_tok["warm"][t], 2) for t in range(min(16, Tmax))],
        })
    return out


def verify_windows(meta, S, widths):
    """A verify of w rows from token t: the union of rows t..t+w-1 per layer, admitted together into the warm LRU (the cache
    the decode before it left), against admitting row t alone. Windows start every w tokens; the cache then advances
    through those w rows the way the decode would have."""
    L = meta["layers"]
    out = []
    for w in widths:
        caches = [LRU(S) for _ in range(L)]
        windows = distinct = win_miss = one_miss = 0
        for p in meta["prompts"]:
            R = p["routes"]
            for t0 in range(0, len(R) - w + 1, w):
                windows += 1
                for l in range(L):
                    union = []
                    for t in range(t0, t0 + w):
                        for e in R[t][l]:
                            if e not in union:
                                union.append(e)
                    distinct += len(union)
                    one_miss += sum(1 for e in R[t0][l] if e not in caches[l])
                    win_miss += sum(1 for e in union if e not in caches[l])
                    for e in union:
                        caches[l].admit(e)
        out.append({
            "rows": w,
            "slots": S,
            "windows": windows,
            "distinct_experts_per_layer": distinct / (windows * L),
            "misses_per_window": win_miss / windows,
            "misses_of_its_first_row_alone": one_miss / windows,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--slots", type=int, default=0, help="slots per layer (default: the trace's)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    meta = load(a.trace)
    S = a.slots or meta["slots_per_layer"]
    sizes = sorted({8, 16, 24, 32, 48, S, 64, 96, 128})
    rep = {
        "trace": a.trace,
        "layers": meta["layers"],
        "top_k": meta["top_k"],
        "experts": meta["experts"],
        "slots_per_layer": S,
        "decode_tokens": sum(p["route_tokens"] for p in meta["prompts"]),
        "measured_decode_hit_rate": sum(p["decode_hits"] for p in meta["prompts"]) / sum(p["decode_hits"] + p["decode_misses"] for p in meta["prompts"]),
        "a_reuse": reuse(meta, S),
        "b_popularity": coverage_and_coldstart(meta, "A", "B", sizes) + coverage_and_coldstart(meta, "B", "A", sizes),
        "c_verify": verify_windows(meta, S, [1, 2, 4, 8]),
    }
    js = json.dumps(rep, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(js + "\n")
    print(js)


if __name__ == "__main__":
    sys.exit(main())
