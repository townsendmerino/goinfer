package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math/big"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// The peer grader: `repotool bench-peer-grade <results dir or file>...` reads the result files the peer harness wrote
// and prints one JSON row per graded pair of arms. The speed rules are those of
// docs/measurements/peer-reanchor-2026-11-19/grade.py, which this ports, and the memory label is the one registered in
// docs/measurements/peer-refresh-v0.27.0-2026-12/README.md ("What is new here").

const (
	bpgLo, bpgHi  = 0.97, 1.03
	bpgSpreadCap  = 0.05
	bpgMemBand    = 0.05
	bpgBridgePeer = "ollama_old"
)

// bpgDecodePeers and bpgFirstTokenPeers are the arms goinfer is paired with, in the order their rows print.
var (
	bpgDecodePeers     = []string{"ollama", "llamacpp", "mlx", bpgBridgePeer}
	bpgFirstTokenPeers = []string{"ollama", "llamacpp", "mlx", bpgBridgePeer}
)

type bpgKV struct {
	K string
	V any
}

// bpgRow is one output row; its keys print in the order they were set.
type bpgRow struct {
	kv []bpgKV
}

func (r *bpgRow) set(k string, v any) { r.kv = append(r.kv, bpgKV{k, v}) }

func (r *bpgRow) MarshalJSON() ([]byte, error) {
	var b bytes.Buffer
	b.WriteByte('{')
	for i, kv := range r.kv {
		if i > 0 {
			b.WriteString(", ")
		}
		k, _ := json.Marshal(kv.K)
		v, err := json.Marshal(kv.V)
		if err != nil {
			return nil, err
		}
		b.Write(k)
		b.WriteString(": ")
		b.Write(v)
	}
	b.WriteByte('}')
	return b.Bytes(), nil
}

// bpgOutcome labels a row from every pair: AHEAD when all are above the band, LEVEL when all are inside it, BEHIND when
// all are below, AMBIGUOUS otherwise. A row whose spread is over the cap is AMBIGUOUS whatever its pairs say.
func bpgOutcome(rs []float64, capped bool) string {
	all := func(f func(float64) bool) bool {
		return !slices.ContainsFunc(rs, func(r float64) bool { return !f(r) })
	}
	low := slices.ContainsFunc(rs, func(r float64) bool { return r < bpgLo })
	switch {
	case capped && low:
		return "AMBIGUOUS-LOW"
	case capped:
		return "AMBIGUOUS-HIGH"
	case all(func(r float64) bool { return r > bpgHi }):
		return "AHEAD"
	case all(func(r float64) bool { return r >= bpgLo && r <= bpgHi }):
		return "LEVEL"
	case all(func(r float64) bool { return r < bpgLo }):
		return "BEHIND"
	case low:
		return "AMBIGUOUS-LOW"
	}
	return "AMBIGUOUS-HIGH"
}

// bpgMean is the exact mean of xs rounded once, so a spread at the cap grades the same as it did in the Python grader.
func bpgMean(xs []float64) float64 {
	sum := new(big.Rat)
	for _, x := range xs {
		sum.Add(sum, new(big.Rat).SetFloat64(x))
	}
	m, _ := sum.Quo(sum, big.NewRat(int64(len(xs)), 1)).Float64()
	return m
}

// bpgSpread is a list's run-to-run spread, (max - min) / mean.
func bpgSpread(xs []float64) float64 {
	return (slices.Max(xs) - slices.Min(xs)) / bpgMean(xs)
}

func bpgMedian(xs []float64) float64 {
	s := slices.Sorted(slices.Values(xs))
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// bpgRound rounds x to places decimals as a correctly rounded decimal string does.
func bpgRound(x float64, places int) float64 {
	v, _ := strconv.ParseFloat(strconv.FormatFloat(x, 'f', places, 64), 64)
	return v
}

func bpgRoundAll(xs []float64, places int) []float64 {
	out := make([]float64, len(xs))
	for i, x := range xs {
		out[i] = bpgRound(x, places)
	}
	return out
}

func bpgRatios(num, den []float64) []float64 {
	rs := make([]float64, min(len(num), len(den)))
	for i := range rs {
		rs[i] = num[i] / den[i]
	}
	return rs
}

func bpgObj(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

// bpgFloats reads a JSON array of numbers; ok is false when v is not one or holds a null.
func bpgFloats(v any) (xs []float64, ok bool) {
	arr, isArr := v.([]any)
	if !isArr {
		return nil, false
	}
	for _, e := range arr {
		f, isNum := e.(float64)
		if !isNum {
			return nil, false
		}
		xs = append(xs, f)
	}
	return xs, true
}

// bpgArm is one engine's readings for a cell. A cell run as A B B A blocks has one record a block, in block order, and
// a block that recorded no runs keeps its place.
type bpgArm struct {
	recs []map[string]any
}

func (a *bpgArm) counts(i int) map[string]any { return bpgObj(a.recs[i]["counts"]) }

func (a *bpgArm) blocked() bool {
	_, ok := a.recs[0]["block"]
	return ok
}

// bpgPairRuns pairs goinfer's runs with a peer's. Arms without blocks pair run i with run i. Arms with blocks pair inside
// each block, by its index, and why names the first block that one arm lacks, ran empty, or ran a different number of
// times: its runs pair with nothing, and the row is void.
func bpgPairRuns(g, p *bpgArm, peer string) (gr, pr []float64, why string) {
	runsOf := func(rec map[string]any) []float64 {
		xs, _ := bpgFloats(rec["runs"])
		return xs
	}
	if !g.blocked() && !p.blocked() {
		return runsOf(g.recs[len(g.recs)-1]), runsOf(p.recs[len(p.recs)-1]), ""
	}
	byBlock := func(a *bpgArm) map[float64]map[string]any {
		m := map[float64]map[string]any{}
		for _, r := range a.recs {
			n, _ := r["block"].(float64)
			m[n] = r
		}
		return m
	}
	gb, pb := byBlock(g), byBlock(p)
	blocks := slices.Collect(maps.Keys(gb))
	for n := range pb {
		if _, ok := gb[n]; !ok {
			blocks = append(blocks, n)
		}
	}
	slices.Sort(blocks)
	for _, n := range blocks {
		x, y := runsOf(gb[n]), runsOf(pb[n])
		switch {
		case len(x) == 0:
			why = cmp.Or(why, fmt.Sprintf("block %v: goinfer has no runs", n))
		case len(y) == 0:
			why = cmp.Or(why, fmt.Sprintf("block %v: %s has no runs", n, peer))
		case len(x) != len(y):
			why = cmp.Or(why, fmt.Sprintf("block %v: goinfer has %d runs, %s has %d", n, len(x), peer, len(y)))
		default:
			gr, pr = append(gr, x...), append(pr, y...)
		}
	}
	return gr, pr, why
}

// onCPU reports whether any of a goinfer arm's blocks decoded on the CPU.
func (a *bpgArm) onCPU() bool {
	for i := range a.recs {
		if dp, _ := a.counts(i)["decode_path"].(string); strings.HasPrefix(dp, "cpu") {
			return true
		}
	}
	return false
}

// bpgQuantWhy is the reason two arms are not one quant class, or "": the harness marked a record unmatched, or the
// classes it recorded differ.
func bpgQuantWhy(g, p map[string]any, peer string) string {
	gc, _ := g["quant_class"].(string)
	pc, _ := p["quant_class"].(string)
	if g["quant_matched"] == false || p["quant_matched"] == false || (gc != "" && pc != "" && gc != pc) {
		return fmt.Sprintf("quant classes differ: goinfer %s, %s %s", cmp.Or(gc, "unrecorded"), peer, cmp.Or(pc, "unrecorded"))
	}
	return ""
}

// bpgZeroWhy is the reason a list of readings cannot be a divisor or a spread, or "".
func bpgZeroWhy(who string, xs []float64) string {
	if len(xs) == 0 {
		return who + ": no runs recorded"
	}
	if slices.ContainsFunc(xs, func(x float64) bool { return !(x > 0) }) {
		return who + ": a reading of zero"
	}
	return ""
}

// tokens is the arm's reported token total: the record's own figure, or the sum over its blocks.
func (a *bpgArm) tokens() any {
	if len(a.recs) == 1 {
		return a.counts(0)["tokens"]
	}
	sum := 0.0
	for i := range a.recs {
		f, ok := a.counts(i)["tokens"].(float64)
		if !ok {
			return nil
		}
		sum += f
	}
	return sum
}

// gate is the arm's token-gate verdict, the worst over its blocks.
func (a *bpgArm) gate() any {
	rank := map[any]int{"ok": 0, "short": 1}
	var worst any = "ok"
	for i := range a.recs {
		v := bpgObj(a.counts(i)["token_gate"])["verdict"]
		if len(a.recs) == 1 {
			return v
		}
		if _, known := rank[v]; !known {
			return v
		}
		if rank[v] > rank[worst] {
			worst = v
		}
	}
	return worst
}

func (a *bpgArm) swapVoid() any {
	for i := range a.recs {
		if v := bpgObj(a.counts(i)["swap"])["swap_void"]; bpgTruthy(v) {
			return v
		}
	}
	return bpgObj(a.counts(0)["swap"])["swap_void"]
}

func (a *bpgArm) machine() map[string]any {
	m := bpgObj(a.recs[0]["machine"])
	la := m["loadavg"]
	if arr, ok := la.([]any); ok && len(arr) > 0 {
		la = arr[0]
	}
	return map[string]any{"loadavg": la, "available_mb": m["available_mb"]}
}

func (a *bpgArm) mems() []map[string]any {
	var out []map[string]any
	for i := range a.recs {
		if m := bpgObj(a.counts(i)["mem"]); m != nil {
			out = append(out, m)
		}
	}
	return out
}

func (a *bpgArm) coldStarts() []float64 {
	var out []float64
	for i := range a.recs {
		if cs, ok := vrNum(a.counts(i)["cold_start_ms"]); ok && cs > 0 {
			out = append(out, cs)
		}
	}
	return out
}

// bpgColdStartRows appends cold-start latency comparisons when both arms recorded positive cold_start_ms values.
// Ratios are peer / goinfer, so > 1 means goinfer starts faster.
func bpgColdStartRows(row *bpgRow, gs, ps []float64, ok bool, peer string) {
	if len(gs) == 0 || len(ps) == 0 {
		return
	}
	rs := bpgRatios(ps, gs)
	row.set("cold_start_ms_g", bpgRound(bpgMedian(gs), 1))
	row.set("cold_start_ms_p", bpgRound(bpgMedian(ps), 1))
	row.set("cold_start_ratio", bpgRound(bpgMedian(rs), 3))
	if len(rs) > 1 {
		row.set("cold_start_pairs", bpgRoundAll(rs, 3))
	}
	label := bpgOutcome(rs, false)
	switch {
	case !ok:
		label = "VOID"
	case peer == bpgBridgePeer:
		label = "REPORTED"
	}
	row.set("cold_start_label", label)
}

// bpgMultiTurnRow appends a graded multi-turn prefix-reuse comparison when both arms recorded multi_turn stats.
func bpgMultiTurnRow(row *bpgRow, g, p map[string]any, ok bool, peer string) {
	if g == nil || p == nil {
		return
	}
	gc, okGC := vrNum(g["cold_ms"])
	gw, okGW := vrNum(g["warm_ms"])
	pc, okPC := vrNum(p["cold_ms"])
	pw, okPW := vrNum(p["warm_ms"])
	if !okGC || !okGW || !okPC || !okPW || gc <= 0 || gw <= 0 || pc <= 0 || pw <= 0 {
		return
	}
	warmRatio := pw / gw
	label := bpgOutcome([]float64{warmRatio}, false)
	switch {
	case !ok:
		label = "VOID"
	case peer == bpgBridgePeer:
		label = "REPORTED"
	}
	mt := &bpgRow{}
	mt.set("goinfer_cold_ms", bpgRound(gc, 1))
	mt.set("goinfer_warm_ms", bpgRound(gw, 1))
	mt.set("goinfer_speedup", bpgRound(gc/gw, 2))
	mt.set("peer_cold_ms", bpgRound(pc, 1))
	mt.set("peer_warm_ms", bpgRound(pw, 1))
	mt.set("peer_speedup", bpgRound(pc/pw, 2))
	mt.set("warm_ratio", bpgRound(warmRatio, 3))
	mt.set("label", label)
	row.set("multi_turn", mt)
}

func bpgTruthy(v any) bool {
	switch t := v.(type) {
	case nil:
		return false
	case string:
		return t != ""
	case bool:
		return t
	}
	return true
}

// bpgMemReading is one arm's peak memory of one kind (host or device): the registered figure, and the peak so far at the
// end of each run. missing says why the arm has no usable reading; the figures are then left out.
type bpgMemReading struct {
	kind    any
	peak    any
	runs    []float64
	missing string
}

// bpgReadMem reads an arm's `mem` records for the host figure (prefix "host") or the device one ("device"). Blocks give
// the highest peak and their runs end to end. A reading with an error, without a figure, or of zero is missing.
func bpgReadMem(mems []map[string]any, prefix string) bpgMemReading {
	var rd bpgMemReading
	if len(mems) == 0 {
		rd.missing = "no memory reading"
		return rd
	}
	rd.kind = mems[0][prefix+"_kind"]
	best := 0.0
	for _, m := range mems {
		if e, _ := m[prefix+"_error"].(string); e != "" {
			rd.missing = cmp.Or(rd.missing, e)
		}
		peak, ok := m[prefix+"_peak_mib"].(float64)
		runs, runsOK := bpgFloats(m[prefix+"_peak_mib_runs"])
		switch {
		case !ok:
			rd.missing = cmp.Or(rd.missing, "no "+prefix+" reading")
		case !runsOK && m[prefix+"_peak_mib_runs"] != nil:
			rd.missing = cmp.Or(rd.missing, "a run has no "+prefix+" reading")
		case peak <= 0 || slices.ContainsFunc(runs, func(x float64) bool { return x <= 0 }):
			rd.missing = cmp.Or(rd.missing, "a "+prefix+" reading of zero")
		}
		best = max(best, peak)
		rd.runs = append(rd.runs, runs...)
	}
	if rd.missing != "" {
		rd.runs = nil
		return rd
	}
	rd.peak = best
	if len(rd.runs) == 0 {
		rd.runs = []float64{best}
	}
	return rd
}

// bpgMemLabel compares goinfer's peak memory with a peer's, run by run: LOWER or HIGHER only when every run differs from
// the peer's by more than 5% in the same direction, LEVEL otherwise.
func bpgMemLabel(goinfer, peer []float64) string {
	rs := bpgRatios(goinfer, peer)
	switch {
	case len(rs) == 0:
		return "MISSING"
	case !slices.ContainsFunc(rs, func(r float64) bool { return r >= 1-bpgMemBand }):
		return "LOWER"
	case !slices.ContainsFunc(rs, func(r float64) bool { return r <= 1+bpgMemBand }):
		return "HIGHER"
	}
	return "LEVEL"
}

// bpgGoneBeforeRuns counts the processes an arm's memory records list as having exited before the first run.
func bpgGoneBeforeRuns(mems []map[string]any) int {
	n := 0
	for _, m := range mems {
		gone, _ := m["host_gone"].([]any)
		for _, g := range gone {
			if bpgObj(g)["during_runs"] == false {
				n++
			}
		}
	}
	return n
}

// bpgMemRows appends a row's memory comparisons, mem_host and mem_device, for the kinds either arm read. A row that is
// void for speed is void for memory, and an arm without a whole reading makes the comparison MISSING with the reason and
// no figure for that arm.
func bpgMemRows(row *bpgRow, g, p []map[string]any, void bool) {
	if len(g) == 0 && len(p) == 0 {
		return
	}
	for _, prefix := range []string{"host", "device"} {
		rg, rp := bpgReadMem(g, prefix), bpgReadMem(p, prefix)
		if rg.kind == nil && rp.kind == nil {
			continue
		}
		m := &bpgRow{}
		m.set("kind", cmp.Or(rg.kind, rp.kind))
		m.set("goinfer_mib", rg.peak)
		m.set("peer_mib", rp.peak)
		m.set("goinfer_runs", rg.runs)
		m.set("peer_runs", rp.runs)
		m.set("pairs", bpgRoundAll(bpgRatios(rg.runs, rp.runs), 3))
		switch {
		case void:
			m.set("label", "VOID")
		case rg.missing != "" || rp.missing != "":
			m.set("label", "MISSING")
			m.set("why", fmt.Sprintf("goinfer: %s; peer: %s", cmp.Or(rg.missing, "ok"), cmp.Or(rp.missing, "ok")))
		default:
			m.set("label", bpgMemLabel(rg.runs, rp.runs))
		}
		if ng, np := bpgGoneBeforeRuns(g), bpgGoneBeforeRuns(p); prefix == "host" && ng+np > 0 {
			m.set("exited_before_runs", []int{ng, np})
		}
		row.set("mem_"+prefix, m)
	}
}

type bpgDecodeKey struct {
	engine, backend, model string
	depth                  float64
	config                 string
}

func bpgKeyOf(c map[string]any) bpgDecodeKey {
	s := func(k string) string { v, _ := c[k].(string); return v }
	d, _ := c["depth"].(float64)
	return bpgDecodeKey{s("engine"), s("backend"), s("model"), d, s("config")}
}

// bpgDecode grades one decode result file: a MISSING line for each record without runs, then for each goinfer cell a row
// against each peer. Pair i is goinfer's run i over the peer's run i.
func bpgDecode(name string, recs []map[string]any) []*bpgRow {
	prov, cells := recs[0], recs[1:]
	var rows []*bpgRow
	by := map[bpgDecodeKey]*bpgArm{}
	hasEngine := map[string]bool{}
	for _, c := range cells {
		hasEngine[bpgKeyOf(c).engine] = true
		if runs, _ := c["runs"].([]any); len(runs) == 0 {
			r := &bpgRow{}
			r.set("file", name)
			r.set("MISSING", true)
			for _, k := range []string{"engine", "backend", "model", "depth", "config", "error"} {
				r.set(k, c[k])
			}
			rows = append(rows, r)
			if _, blocked := c["block"]; !blocked {
				continue
			}
		}
		k := bpgKeyOf(c)
		if _, blocked := c["block"]; blocked && by[k] != nil {
			by[k].recs = append(by[k].recs, c)
		} else {
			by[k] = &bpgArm{recs: []map[string]any{c}}
		}
	}
	var keys []bpgDecodeKey
	for k, arm := range by {
		slices.SortStableFunc(arm.recs, func(a, b map[string]any) int {
			x, _ := a["block"].(float64)
			y, _ := b["block"].(float64)
			return cmp.Compare(x, y)
		})
		if k.engine == "goinfer" {
			keys = append(keys, k)
		}
	}
	slices.SortFunc(keys, func(a, b bpgDecodeKey) int {
		return cmp.Or(cmp.Compare(a.backend, b.backend), cmp.Compare(a.model, b.model), cmp.Compare(a.depth, b.depth), cmp.Compare(a.config, b.config))
	})
	for _, k := range keys {
		g := by[k]
		for _, peer := range bpgDecodePeers {
			pk := k
			pk.engine = peer
			p := by[pk]
			row := &bpgRow{}
			row.set("file", name)
			row.set("backend", k.backend)
			row.set("model", k.model)
			row.set("depth", k.depth)
			row.set("config", k.config)
			row.set("peer", peer)
			if p == nil {
				if hasEngine[peer] && peer != bpgBridgePeer {
					row.set("outcome", "VOID")
					row.set("why", peer+": no runs recorded")
					rows = append(rows, row)
				}
				continue
			}
			gr, pr, why := bpgPairRuns(g, p, peer)
			if zero := cmp.Or(bpgZeroWhy("goinfer", gr), bpgZeroWhy(peer, pr)); zero != "" {
				row.set("outcome", "VOID")
				row.set("why", cmp.Or(why, zero))
				rows = append(rows, row)
				continue
			}
			for _, r := range g.recs {
				why = cmp.Or(why, bpgQuantWhy(r, p.recs[0], peer))
			}
			rs := bpgRatios(gr, pr)
			sg, sp := bpgSpread(gr), bpgSpread(pr)
			capped := sg > bpgSpreadCap || sp > bpgSpreadCap
			gates := []any{g.gate(), p.gate()}
			dpath := g.counts(0)["decode_path"]
			sv := []any{g.swapVoid(), p.swapVoid()}
			ok := why == "" && !(k.backend != "cpu" && g.onCPU()) && !bpgTruthy(sv[0]) && !bpgTruthy(sv[1]) &&
				!slices.ContainsFunc(gates, func(v any) bool { return v != "ok" && v != "short" })
			outcome := bpgOutcome(rs, capped)
			switch {
			case !ok:
				outcome = "VOID"
			case peer == bpgBridgePeer:
				outcome = "REPORTED"
			}
			row.set("pairs", bpgRoundAll(rs, 3))
			row.set("median", bpgRound(bpgMedian(rs), 3))
			row.set("n", len(rs))
			row.set("goinfer", bpgRoundAll(gr, 1))
			row.set("peer_runs", bpgRoundAll(pr, 1))
			row.set("spread_g", bpgRound(100*sg, 1))
			row.set("spread_p", bpgRound(100*sp, 1))
			row.set("outcome", outcome)
			row.set("capped", capped)
			row.set("tokens", []any{g.tokens(), p.tokens()})
			row.set("token_gates", gates)
			row.set("decode_path", dpath)
			row.set("driver", bpgObj(prov["gpu"])["driver"])
			row.set("ctx_pin", prov["ctx_pin"])
			row.set("swap_void", sv)
			row.set("machine_g", g.machine())
			row.set("machine_p", p.machine())
			if why != "" {
				row.set("why", why)
			}
			bpgMemRows(row, g.mems(), p.mems(), !ok)
			if eg, okG := vrNum(g.counts(0)["e2e_ms_median"]); okG && eg > 0 {
				if ep, okP := vrNum(p.counts(0)["e2e_ms_median"]); okP && ep > 0 {
					row.set("e2e_ms_g", bpgRound(eg, 1))
					row.set("e2e_ms_p", bpgRound(ep, 1))
					row.set("e2e_ratio", bpgRound(ep/eg, 3))
				}
			}
			bpgColdStartRows(row, g.coldStarts(), p.coldStarts(), ok, peer)
			if conc, okC := vrNum(g.counts(0)["concurrency"]); okC && conc > 1 {
				row.set("concurrency", int(conc))
				if p95g, okG := vrNum(g.counts(0)["p95_ms"]); okG {
					row.set("p95_ms_g", bpgRound(p95g, 1))
				}
				if p95p, okP := vrNum(p.counts(0)["p95_ms"]); okP {
					row.set("p95_ms_p", bpgRound(p95p, 1))
				}
			}
			rows = append(rows, row)
		}
	}
	return rows
}

// bpgFirstToken grades one first-token result file: for each cell a row for each peer the file has. Pair i is the peer's
// request i over goinfer's, so a ratio above 1 is goinfer first. An arm that carries the gates (a token gate, a decode
// path, a swap reading) is held to them. A session the harness refused, an arm with an error or no timings, and arms of
// different quant classes make the row VOID with the reason.
func bpgFirstToken(name string, doc map[string]any) []*bpgRow {
	cells, _ := doc["cells"].([]any)
	backend, _ := bpgObj(doc["header"])["backend"].(string)
	refused, _ := doc["refused"].(string)
	if refused != "" {
		refused = "the harness refused the session: " + refused
	}
	var peers []string
	for _, peer := range bpgFirstTokenPeers {
		if slices.ContainsFunc(cells, func(c any) bool { return bpgObj(c)[peer] != nil }) {
			peers = append(peers, peer)
		}
	}
	armErr := func(arm map[string]any, who string) string {
		if arm == nil {
			return who + ": no arm recorded"
		}
		if e, _ := arm["error"].(string); e != "" {
			return who + ": " + e
		}
		if xs, ok := bpgFloats(arm["ttft_ms_all"]); !ok || len(xs) == 0 {
			return who + ": no timings"
		}
		return ""
	}
	var rows []*bpgRow
	for _, cAny := range cells {
		c := bpgObj(cAny)
		g := bpgObj(c["goinfer"])
		for _, peer := range peers {
			p := bpgObj(c[peer])
			row := &bpgRow{}
			row.set("file", name)
			row.set("model", c["model"])
			row.set("K", c["depth"])
			row.set("peer", peer)
			gms, _ := bpgFloats(g["ttft_ms_all"])
			pms, _ := bpgFloats(p["ttft_ms_all"])
			if why := cmp.Or(refused, armErr(g, "goinfer"), armErr(p, peer), bpgZeroWhy("goinfer", gms), bpgZeroWhy(peer, pms)); why != "" {
				row.set("outcome", "VOID")
				row.set("why", why)
				rows = append(rows, row)
				continue
			}
			quantWhy := bpgQuantWhy(g, p, peer)
			rs := bpgRatios(pms, gms)
			sg, sp := bpgSpread(gms), bpgSpread(pms)
			capped := sg > bpgSpreadCap || sp > bpgSpreadCap
			_, gated := g["token_gate"]
			gates := []any{bpgObj(g["token_gate"])["verdict"], bpgObj(p["token_gate"])["verdict"]}
			dp, _ := g["decode_path"].(string)
			sv := []any{bpgObj(g["swap"])["swap_void"], bpgObj(p["swap"])["swap_void"]}
			ok := quantWhy == "" && (!gated || (!(backend != "cpu" && strings.HasPrefix(dp, "cpu")) && !bpgTruthy(sv[0]) && !bpgTruthy(sv[1]) &&
				!slices.ContainsFunc(gates, func(v any) bool { return v != "ok" && v != "short" })))
			outcome := bpgOutcome(rs, capped)
			switch {
			case !ok:
				outcome = "VOID"
			case peer == bpgBridgePeer:
				outcome = "REPORTED"
			}
			row.set("pairs", bpgRoundAll(rs, 3))
			row.set("median", bpgRound(bpgMedian(rs), 3))
			row.set("n", len(rs))
			row.set("goinfer_ms", g["ttft_ms_all"])
			row.set("peer_ms", p["ttft_ms_all"])
			row.set("goinfer_exact_ms_median", bpgObj(c["goinfer_exact"])["ttft_ms_median"])
			row.set("spread_g", bpgRound(100*sg, 1))
			row.set("spread_p", bpgRound(100*sp, 1))
			row.set("outcome", outcome)
			row.set("capped", capped)
			if quantWhy != "" {
				row.set("why", quantWhy)
			}
			if gated {
				row.set("prompt_tokens", []any{g["prompt_tokens"], p["prompt_tokens"]})
				row.set("token_gates", gates)
				row.set("decode_path", g["decode_path"])
				row.set("swap_void", sv)
				mems := func(arm map[string]any) []map[string]any {
					if m := bpgObj(arm["mem"]); m != nil {
						return []map[string]any{m}
					}
					return nil
				}
				bpgMemRows(row, mems(g), mems(p), !ok)
			}
			if csg, okG := vrNum(g["cold_start_ms"]); okG && csg > 0 {
				if csp, okP := vrNum(p["cold_start_ms"]); okP && csp > 0 {
					bpgColdStartRows(row, []float64{csg}, []float64{csp}, ok, peer)
				}
			}
			if cug, okG := vrNum(g["cache_speedup"]); okG && cug > 0 {
				if cup, okP := vrNum(p["cache_speedup"]); okP && cup > 0 {
					row.set("cache_speedup_g", bpgRound(cug, 2))
					row.set("cache_speedup_p", bpgRound(cup, 2))
				}
			}
			bpgMultiTurnRow(row, bpgObj(g["multi_turn"]), bpgObj(p["multi_turn"]), ok, peer)
			rows = append(rows, row)
		}
	}
	return rows
}

// bpgGradeFile grades one result file by its shape: a decode file is an array that opens with the harness's provenance
// record, a first-token file an object with cells. firstToken says which it was; graded is false for any other JSON.
func bpgGradeFile(path string) (rows []*bpgRow, firstToken, graded bool, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, false, false, err
	}
	name := filepath.Base(path)
	var recs []map[string]any
	if json.Unmarshal(b, &recs) == nil {
		if len(recs) == 0 || recs[0]["kind"] != "provenance" {
			return nil, false, false, nil
		}
		return bpgDecode(name, recs), false, true, nil
	}
	var doc map[string]any
	if err := json.Unmarshal(b, &doc); err != nil {
		return nil, false, false, fmt.Errorf("%s: %w", path, err)
	}
	switch doc["kind"] {
	case "bench-peer-audio":
		return bpgAudio(name, doc), true, true, nil
	case "bench-peer-embed":
		return bpgEmbed(name, doc), true, true, nil
	case "bench-peer-vision":
		return bpgVision(name, doc), true, true, nil
	}
	if _, ok := doc["cells"].([]any); !ok {
		return nil, false, false, nil
	}
	return bpgFirstToken(name, doc), true, true, nil
}

// bpgEmbed grades one bench-peer-embed result file (embed or rerank mode).
// Rates are higher-is-faster (inputs/s or docs/s), so pair i is goinfer / peer.
func bpgEmbed(name string, doc map[string]any) []*bpgRow {
	cells, _ := doc["cells"].([]any)
	refused, _ := doc["refused"].(string)
	var rows []*bpgRow
	for _, cAny := range cells {
		c := bpgObj(cAny)
		armsRaw, _ := c["arms"].([]any)
		byEng := map[string][]map[string]any{}
		var peerOrder []string
		for _, aAny := range armsRaw {
			a := bpgObj(aAny)
			eng, _ := a["engine"].(string)
			if eng == "" {
				continue
			}
			if _, seen := byEng[eng]; !seen && eng != "goinfer" {
				peerOrder = append(peerOrder, eng)
			}
			byEng[eng] = append(byEng[eng], a)
		}
		gArms := byEng["goinfer"]
		if len(gArms) == 0 {
			continue
		}
		for _, peer := range peerOrder {
			pArms := byEng[peer]
			row := &bpgRow{}
			row.set("file", name)
			row.set("kind", "bench-peer-embed")
			row.set("mode", c["mode"])
			row.set("backend", c["backend"])
			row.set("model", c["model"])
			row.set("batch_size", c["batch_size"])
			row.set("peer", peer)

			collect := func(arms []map[string]any, who string) (rates, cs []float64, mems []map[string]any, swapVoid any, errStr string) {
				slices.SortStableFunc(arms, func(a, b map[string]any) int {
					x, _ := a["block"].(float64)
					y, _ := b["block"].(float64)
					return cmp.Compare(x, y)
				})
				for _, a := range arms {
					if e, _ := a["error"].(string); e != "" {
						errStr = cmp.Or(errStr, who+": "+e)
					}
					if xs, ok := bpgFloats(a["rates"]); ok {
						rates = append(rates, xs...)
					}
					if v, ok := vrNum(a["cold_start_ms"]); ok && v > 0 {
						cs = append(cs, v)
					}
					if m := bpgObj(a["mem"]); m != nil {
						mems = append(mems, m)
					}
					if sv := bpgObj(a["swap"])["swap_void"]; bpgTruthy(sv) {
						swapVoid = sv
					}
				}
				return rates, cs, mems, swapVoid, errStr
			}
			gr, gcs, gmems, gsv, gErr := collect(gArms, "goinfer")
			pr, pcs, pmems, psv, pErr := collect(pArms, peer)
			if why := cmp.Or(refused, gErr, pErr, bpgZeroWhy("goinfer", gr), bpgZeroWhy(peer, pr)); why != "" {
				row.set("outcome", "VOID")
				row.set("why", why)
				bpgMemRows(row, gmems, pmems, true)
				rows = append(rows, row)
				continue
			}
			rs := bpgRatios(gr, pr)
			sg, sp := bpgSpread(gr), bpgSpread(pr)
			capped := sg > bpgSpreadCap || sp > bpgSpreadCap
			ok := !bpgTruthy(gsv) && !bpgTruthy(psv)
			outcome := bpgOutcome(rs, capped)
			if !ok {
				outcome = "VOID"
			}
			row.set("pairs", bpgRoundAll(rs, 3))
			row.set("median", bpgRound(bpgMedian(rs), 3))
			row.set("n", len(rs))
			row.set("goinfer", bpgRoundAll(gr, 2))
			row.set("peer_runs", bpgRoundAll(pr, 2))
			row.set("spread_g", bpgRound(100*sg, 1))
			row.set("spread_p", bpgRound(100*sp, 1))
			row.set("outcome", outcome)
			row.set("capped", capped)
			if gVec, okG := bpgFloats(gArms[0]["sample_vec"]); okG {
				if pVec, okP := bpgFloats(pArms[0]["sample_vec"]); okP {
					if cos, okC := bpeCosine(gVec, pVec); okC {
						row.set("cosine_sim", bpgRound(cos, 5))
					}
				}
			}
			if gOrd := bpgInts(gArms[0]["rank_order"]); len(gOrd) > 0 {
				if pOrd := bpgInts(pArms[0]["rank_order"]); len(pOrd) > 0 {
					ov, top1 := bpeTopKOverlap(gOrd, pOrd, min(5, len(gOrd)))
					row.set("top1_match", top1)
					row.set("topk_overlap", bpgRound(ov, 3))
				}
			}
			bpgMemRows(row, gmems, pmems, !ok)
			bpgColdStartRows(row, gcs, pcs, ok, peer)
			rows = append(rows, row)
		}
	}
	return rows
}

func bpgInts(v any) []int {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]int, 0, len(arr))
	for _, e := range arr {
		f, ok := e.(float64)
		if !ok {
			return nil
		}
		out = append(out, int(f))
	}
	return out
}

// bpgVision grades one bench-peer-vision result file into a vision_ttft row (peer / goinfer) and, when decode_tps_all
// is present, a vision_decode row (goinfer / peer) for each peer.
func bpgVision(name string, doc map[string]any) []*bpgRow {
	cells, _ := doc["cells"].([]any)
	refused, _ := doc["refused"].(string)
	var rows []*bpgRow
	for _, cAny := range cells {
		c := bpgObj(cAny)
		armsRaw, _ := c["arms"].([]any)
		byEng := map[string][]map[string]any{}
		var peerOrder []string
		for _, aAny := range armsRaw {
			a := bpgObj(aAny)
			eng, _ := a["engine"].(string)
			if eng == "" {
				continue
			}
			if _, seen := byEng[eng]; !seen && eng != "goinfer" {
				peerOrder = append(peerOrder, eng)
			}
			byEng[eng] = append(byEng[eng], a)
		}
		gArms := byEng["goinfer"]
		if len(gArms) == 0 {
			continue
		}
		collect := func(arms []map[string]any, who string) (ttft, dec, cs []float64, mems []map[string]any, swapVoid any, errStr string) {
			slices.SortStableFunc(arms, func(a, b map[string]any) int {
				x, _ := a["block"].(float64)
				y, _ := b["block"].(float64)
				return cmp.Compare(x, y)
			})
			for _, a := range arms {
				if e, _ := a["error"].(string); e != "" {
					errStr = cmp.Or(errStr, who+": "+e)
				}
				if xs, ok := bpgFloats(a["ttft_ms_all"]); ok {
					ttft = append(ttft, xs...)
				}
				if xs, ok := bpgFloats(a["decode_tps_all"]); ok {
					dec = append(dec, xs...)
				}
				if v, ok := vrNum(a["cold_start_ms"]); ok && v > 0 {
					cs = append(cs, v)
				}
				if m := bpgObj(a["mem"]); m != nil {
					mems = append(mems, m)
				}
				if sv := bpgObj(a["swap"])["swap_void"]; bpgTruthy(sv) {
					swapVoid = sv
				}
			}
			return ttft, dec, cs, mems, swapVoid, errStr
		}
		gTTFT, gDec, gcs, gmems, gsv, gErr := collect(gArms, "goinfer")
		for _, peer := range peerOrder {
			pTTFT, pDec, pcs, pmems, psv, pErr := collect(byEng[peer], peer)
			ok := !bpgTruthy(gsv) && !bpgTruthy(psv)

			emit := func(phase string, gs, ps []float64, invert, withColdStart bool) {
				row := &bpgRow{}
				row.set("file", name)
				row.set("kind", "bench-peer-vision")
				row.set("phase", phase)
				row.set("backend", c["backend"])
				row.set("model", c["model"])
				row.set("peer", peer)
				if why := cmp.Or(refused, gErr, pErr, bpgZeroWhy("goinfer", gs), bpgZeroWhy(peer, ps)); why != "" {
					row.set("outcome", "VOID")
					row.set("why", why)
					bpgMemRows(row, gmems, pmems, true)
					rows = append(rows, row)
					return
				}
				var rs []float64
				if invert {
					rs = bpgRatios(ps, gs)
				} else {
					rs = bpgRatios(gs, ps)
				}
				sg, sp := bpgSpread(gs), bpgSpread(ps)
				capped := sg > bpgSpreadCap || sp > bpgSpreadCap
				outcome := bpgOutcome(rs, capped)
				if !ok {
					outcome = "VOID"
				}
				row.set("pairs", bpgRoundAll(rs, 3))
				row.set("median", bpgRound(bpgMedian(rs), 3))
				row.set("n", len(rs))
				row.set("goinfer", bpgRoundAll(gs, 2))
				row.set("peer_runs", bpgRoundAll(ps, 2))
				row.set("spread_g", bpgRound(100*sg, 1))
				row.set("spread_p", bpgRound(100*sp, 1))
				row.set("outcome", outcome)
				row.set("capped", capped)
				bpgMemRows(row, gmems, pmems, !ok)
				if withColdStart {
					bpgColdStartRows(row, gcs, pcs, ok, peer)
				}
				rows = append(rows, row)
			}

			emit("vision_ttft", gTTFT, pTTFT, true, true)
			if len(gDec) > 0 || len(pDec) > 0 {
				emit("vision_decode", gDec, pDec, false, false)
			}
		}
	}
	return rows
}

// bpgAudio grades one bench-peer-audio result file (whisper or chat-audio).
// RTF is higher-is-faster, so pair i is goinfer RTF / peer RTF.
func bpgAudio(name string, doc map[string]any) []*bpgRow {
	cells, _ := doc["cells"].([]any)
	refused, _ := doc["refused"].(string)
	var rows []*bpgRow
	for _, cAny := range cells {
		c := bpgObj(cAny)
		armsRaw, _ := c["arms"].([]any)
		byEng := map[string][]map[string]any{}
		var peerOrder []string
		for _, aAny := range armsRaw {
			a := bpgObj(aAny)
			eng, _ := a["engine"].(string)
			if eng == "" {
				continue
			}
			if _, seen := byEng[eng]; !seen && eng != "goinfer" {
				peerOrder = append(peerOrder, eng)
			}
			byEng[eng] = append(byEng[eng], a)
		}
		gArms := byEng["goinfer"]
		if len(gArms) == 0 {
			continue
		}
		collect := func(arms []map[string]any, who string) (rtfs, cs []float64, wer *float64, mems []map[string]any, swapVoid any, errStr string) {
			slices.SortStableFunc(arms, func(a, b map[string]any) int {
				x, _ := a["block"].(float64)
				y, _ := b["block"].(float64)
				return cmp.Compare(x, y)
			})
			for _, a := range arms {
				if e, _ := a["error"].(string); e != "" {
					errStr = cmp.Or(errStr, who+": "+e)
				}
				if v, ok := vrNum(a["rtf"]); ok && v > 0 {
					rtfs = append(rtfs, v)
				}
				if v, ok := vrNum(a["cold_start_ms"]); ok && v > 0 {
					cs = append(cs, v)
				}
				if w, ok := vrNum(a["wer"]); ok && wer == nil {
					wer = new(w)
				}
				if m := bpgObj(a["mem"]); m != nil {
					mems = append(mems, m)
				}
				if sv := bpgObj(a["swap"])["swap_void"]; bpgTruthy(sv) {
					swapVoid = sv
				}
			}
			return rtfs, cs, wer, mems, swapVoid, errStr
		}
		gRTF, gcs, gWER, gmems, gsv, gErr := collect(gArms, "goinfer")
		for _, peer := range peerOrder {
			pRTF, pcs, pWER, pmems, psv, pErr := collect(byEng[peer], peer)
			row := &bpgRow{}
			row.set("file", name)
			row.set("kind", "bench-peer-audio")
			row.set("mode", c["mode"])
			row.set("backend", c["backend"])
			row.set("model", c["model"])
			row.set("n_clips", c["n_clips"])
			row.set("peer", peer)
			if why := cmp.Or(refused, gErr, pErr, bpgZeroWhy("goinfer", gRTF), bpgZeroWhy(peer, pRTF)); why != "" {
				row.set("outcome", "VOID")
				row.set("why", why)
				bpgMemRows(row, gmems, pmems, true)
				rows = append(rows, row)
				continue
			}
			rs := bpgRatios(gRTF, pRTF)
			sg, sp := bpgSpread(gRTF), bpgSpread(pRTF)
			capped := sg > bpgSpreadCap || sp > bpgSpreadCap
			ok := !bpgTruthy(gsv) && !bpgTruthy(psv)
			outcome := bpgOutcome(rs, capped)
			if !ok {
				outcome = "VOID"
			}
			row.set("pairs", bpgRoundAll(rs, 3))
			row.set("median", bpgRound(bpgMedian(rs), 3))
			row.set("n", len(rs))
			row.set("goinfer_rtf", bpgRoundAll(gRTF, 3))
			row.set("peer_rtf", bpgRoundAll(pRTF, 3))
			row.set("spread_g", bpgRound(100*sg, 1))
			row.set("spread_p", bpgRound(100*sp, 1))
			row.set("outcome", outcome)
			row.set("capped", capped)
			if gWER != nil {
				row.set("wer_goinfer", bpgRound(*gWER, 4))
			}
			if pWER != nil {
				row.set("wer_peer", bpgRound(*pWER, 4))
			}
			bpgMemRows(row, gmems, pmems, !ok)
			bpgColdStartRows(row, gcs, pcs, ok, peer)
			rows = append(rows, row)
		}
	}
	return rows
}

// bpgGrade grades each path and writes a "## dir/file" line, then that file's rows. A directory is its result files: the
// decode files by name, then the first-token files by name. A row that cannot be written is replaced by an error line and
// reported once every file has been graded.
func bpgGrade(paths []string, w io.Writer) error {
	type graded struct {
		label string
		rows  []*bpgRow
	}
	var failed error
	for _, p := range paths {
		files := []string{p}
		st, err := os.Stat(p)
		if err != nil {
			return err
		}
		if st.IsDir() {
			files, _ = filepath.Glob(filepath.Join(p, "*.json"))
			slices.Sort(files)
		}
		var decode, first []graded
		for _, f := range files {
			rows, firstToken, ok, err := bpgGradeFile(f)
			if err != nil {
				return err
			}
			if !ok {
				continue
			}
			abs, _ := filepath.Abs(f)
			g := graded{filepath.Base(filepath.Dir(abs)) + "/" + filepath.Base(f), rows}
			if firstToken {
				first = append(first, g)
			} else {
				decode = append(decode, g)
			}
		}
		for _, g := range append(decode, first...) {
			fmt.Fprintf(w, "## %s\n", g.label)
			for _, r := range g.rows {
				line, err := json.Marshal(r)
				if err != nil {
					failed = cmp.Or(failed, fmt.Errorf("%s: a row could not be written: %w", g.label, err))
					line, _ = json.Marshal(map[string]any{"file": filepath.Base(g.label), "error": err.Error()})
				}
				fmt.Fprintln(w, string(line))
			}
		}
	}
	return failed
}

func runBenchPeerGrade(args []string) int {
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-peer-grade <results dir or file>...")
		return 2
	}
	if err := bpgGrade(args, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}
