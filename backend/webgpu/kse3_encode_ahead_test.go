//go:build gpu && goinfer_testhooks

package webgpu

import (
	"fmt"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// kse3Resident builds m's WebGPU resident on its own backend.
func kse3Resident(t *testing.T, m *decoder.Model) (*residentDecoder, func()) {
	t.Helper()
	b, err := newWebGPUBackend("kse3")
	if err != nil {
		t.Skipf("no webgpu: %v", err)
	}
	rf, ok, err := b.BuildResident(m)
	if err != nil || !ok {
		b.Close()
		t.Fatalf("BuildResident: ok %v, %v", ok, err)
	}
	rd, isRD := rf.(*residentDecoder)
	if !isRD {
		t.Fatalf("resident %T", rf)
	}
	return rd, func() { rf.Close(); b.Close() }
}

// kse3Plant replaces the runner's pending buffer with one recorded without the logits copy (the plant).
func kse3Plant(t *testing.T, r *DecodeRunner) {
	if (*kernels.DecodeRunnerPending(r)) == nil {
		return
	}
	kernels.DecodeRunnerDropPending(r)
	enc, _ := (*kernels.ContextDevice((*kernels.DecodeRunnerC(r)))).TryCreateCommandEncoder(nil)
	pass := enc.BeginComputePass(nil)
	kernels.DecodeRunnerRecord(r, pass)
	pass.TryEnd()
	pass.Release()
	cmd, err := enc.TryFinish(nil)
	enc.Release()
	if err != nil {
		t.Fatal(err)
	}
	(*kernels.DecodeRunnerPending(r)) = cmd
}

// kse3Sequence runs a fixed mix on a fresh resident: 8 Forward steps, a 4-row ForwardN, 2 ForwardNoLogits, 4 Forward; then,
// with a second KV slot, 4 Forward on slot 1 (its own inputs) and 4 more on slot 0. It returns every logit row in order.
func kse3Sequence(t *testing.T, m *decoder.Model, rd *residentDecoder, off, plant bool) [][]float32 {
	t.Helper()
	prev := kernels.EncodeAheadOffForTest
	kernels.EncodeAheadOffForTest = off
	defer func() { kernels.EncodeAheadOffForTest = prev }()
	_, _, _, _, _, _, V := m.Dims()
	emb := func(k int) []float32 { return m.EmbedResidentForTest((k*7919 + 13) % min(V, 1000)) }
	var out [][]float32
	fwd := func(pos int) {
		lg, err := rd.Forward(emb(pos), pos)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, slices.Clone(lg))
		if plant {
			kse3Plant(t, rd.runner)
		}
	}
	for pos := range 8 {
		fwd(pos)
	}
	rows, err := rd.ForwardN([][]float32{emb(8), emb(9), emb(10), emb(11)}, 8)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rows {
		out = append(out, slices.Clone(r))
	}
	for pos := 12; pos < 14; pos++ {
		if err := rd.ForwardNoLogits(emb(pos), pos); err != nil {
			t.Fatal(err)
		}
	}
	for pos := 14; pos < 18; pos++ {
		fwd(pos)
	}
	if rd.KVSlots() > 1 {
		if err := rd.UseKVSlot(1); err != nil {
			t.Fatal(err)
		}
		for pos := range 4 {
			lg, err := rd.Forward(emb(pos+100), pos) // slot 1's own inputs, not slot 0's
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
			if plant {
				kse3Plant(t, rd.runner)
			}
		}
		if err := rd.UseKVSlot(0); err != nil {
			t.Fatal(err)
		}
		for pos := 18; pos < 22; pos++ {
			fwd(pos)
		}
	}
	return out
}

// TestKSE3_encodeAheadIdentity: llama-tiny (and, with
// GOINFER_HEAVY_TESTS=1, the 1.5B's .gguf) at int8int8 on WebGPU with two KV slots, kse3Sequence with encode-ahead off on one
// fresh resident and on on another; every logit byte-equal. GOINFER_KSE3_PLANT=1 swaps in a pending buffer without the logits copy and
// expects red.
func TestKSE3_encodeAheadIdentity(t *testing.T) {
	newOrSkipHW(t).Close()
	paths := []string{"../../testdata/llama-tiny"}
	if os.Getenv("GOINFER_HEAVY_TESTS") != "" {
		paths = append(paths, os.ExpandEnv("$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"))
	}
	plant := os.Getenv("GOINFER_KSE3_PLANT") == "1"
	for _, p := range paths {
		m, err := decoder.Load(p, decoder.Options{Quant: "int8int8", ResidentKVSlots: 2})
		if err != nil {
			t.Fatalf("load %s: %v", p, err)
		}
		rdOff, closeOff := kse3Resident(t, m)
		off := kse3Sequence(t, m, rdOff, true, false)
		closeOff()
		rdOn, closeOn := kse3Resident(t, m)
		on := kse3Sequence(t, m, rdOn, false, plant)
		slots := rdOn.KVSlots()
		closeOn()
		m.Close()
		d := 0
		for s := range off {
			for i := range off[s] {
				if math.Float32bits(off[s][i]) != math.Float32bits(on[s][i]) {
					d++
				}
			}
		}
		fmt.Fprintf(os.Stderr, "[E3-G1] %s (%d KV slots, %d logit rows, plant %v): %d logits differ, encode-ahead on against off\n", p, slots, len(off), plant, d)
		if d != 0 {
			t.Errorf("%s: %d logits differ", p, d)
		}
	}
}

// TestKSE3_setAdapterDropsPending: llama-tiny at int4 on WebGPU, a fresh resident per arm, 4 Forward steps without an adapter
// (the last one pre-records the next token's buffer against the base steps), then SetAdapter binds a LoRA adapter and 4 more
// Forward steps run. The adapter steps' logits with encode-ahead on equal off. GOINFER_KSE3_PLANT=2 hands the stale buffer back
// to the runner after SetAdapter (as if SetAdapter kept it) and expects red.
func TestKSE3_setAdapterDropsPending(t *testing.T) {
	newOrSkipHW(t).Close()
	const ckpt = "../../testdata/llama-tiny"
	adapterDir := buildLlamaTinyLoRAFixtureGPU(t)
	plant := os.Getenv("GOINFER_KSE3_PLANT") == "2"
	arm := func(off bool) [][]float32 {
		prevOff := kernels.EncodeAheadOffForTest
		kernels.EncodeAheadOffForTest = off
		defer func() { kernels.EncodeAheadOffForTest = prevOff }()
		m, err := decoder.Load(ckpt, decoder.Options{Backend: "webgpu", Quant: "int4"})
		if err != nil {
			t.Fatalf("load: %v", err) // the hardware is gated above
		}
		defer m.Close()
		if err := m.LoadAdapter("a", adapterDir); err != nil {
			t.Fatal(err)
		}
		rd, ok := m.ResidentForwardForTest().(*residentDecoder)
		if !ok {
			t.Fatalf("not a WebGPU resident: %s", m.ResidentDecline())
		}
		_, _, _, _, _, _, V := m.Dims()
		var out [][]float32
		for pos := range 8 {
			if pos == 4 {
				stale := (*kernels.DecodeRunnerPending(rd.runner))
				if plant && !off {
					(*kernels.DecodeRunnerPending(rd.runner)) = nil // detach it so SetAdapter cannot drop it, then hand it back
				}
				if err := rd.SetAdapter(m.ResidentAdapterLayersForTest("a")); err != nil {
					t.Fatal(err)
				}
				if plant && !off {
					(*kernels.DecodeRunnerPending(rd.runner)) = stale
				}
			}
			lg, err := rd.Forward(m.EmbedResidentForTest((pos*47+5)%V), pos)
			if err != nil {
				t.Fatal(err)
			}
			if pos >= 4 {
				out = append(out, slices.Clone(lg))
			}
		}
		return out
	}
	off, on := arm(true), arm(false)
	d := 0
	for s := range off {
		for i := range off[s] {
			if math.Float32bits(off[s][i]) != math.Float32bits(on[s][i]) {
				d++
			}
		}
	}
	fmt.Fprintf(os.Stderr, "[E3-G1] adapter bound after a pre-recorded token (plant %v): %d of %d logits differ, on against off\n", plant, d, 4*len(off[0]))
	if d != 0 {
		t.Errorf("%d logits differ after SetAdapter", d)
	}
}

// TestKSE3_kvSlotWithAdapter: llama-tiny at int4 on WebGPU with two KV slots and a LoRA adapter bound, a fresh resident per
// arm: 4 Forward steps on slot 0, a switch to slot 1 and 4 steps with slot 1's own inputs, then back to slot 0 for 4 more.
// Every logit with encode-ahead on equals off.
func TestKSE3_kvSlotWithAdapter(t *testing.T) {
	adapterDir := buildLlamaTinyLoRAFixtureGPU(t)
	arm := func(off bool) [][]float32 {
		prevOff := kernels.EncodeAheadOffForTest
		kernels.EncodeAheadOffForTest = off
		defer func() { kernels.EncodeAheadOffForTest = prevOff }()
		m, rd := loadWebGPUResident(t, filepath.Join("../../testdata/llama-tiny"), decoder.Options{Quant: "int4"}, 2)
		defer m.Close()
		if rd.KVSlots() != 2 {
			t.Fatalf("%d KV slots, want 2", rd.KVSlots())
		}
		if err := m.LoadAdapter("a", adapterDir); err != nil {
			t.Fatal(err)
		}
		if err := rd.SetAdapter(m.ResidentAdapterLayersForTest("a")); err != nil {
			t.Fatal(err)
		}
		_, _, _, _, _, _, V := m.Dims()
		var out [][]float32
		step := func(tok, pos int) {
			lg, err := rd.Forward(m.EmbedResidentForTest(tok%V), pos)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
		}
		for pos := range 4 {
			step(pos*47+5, pos)
		}
		if err := rd.UseKVSlot(1); err != nil {
			t.Fatal(err)
		}
		for pos := range 4 {
			step(pos*31+200, pos)
		}
		if err := rd.UseKVSlot(0); err != nil {
			t.Fatal(err)
		}
		for pos := 4; pos < 8; pos++ {
			step(pos*47+5, pos)
		}
		return out
	}
	off, on := arm(true), arm(false)
	d := 0
	for s := range off {
		for i := range off[s] {
			if math.Float32bits(off[s][i]) != math.Float32bits(on[s][i]) {
				d++
			}
		}
	}
	fmt.Fprintf(os.Stderr, "[E3-G1] two KV slots with an adapter bound: %d of %d logits differ, on against off\n", d, len(off)*len(off[0]))
	if d != 0 {
		t.Errorf("%d logits differ across a slot switch with an adapter bound", d)
	}
}

// TestKSE3_pendingDroppedWhereRecorded: a Forward leaves a pending buffer; RunNoLogits, SetAdapter(nil) and the runner's
// release each clear it.
func TestKSE3_pendingDroppedWhereRecorded(t *testing.T) {
	newOrSkipHW(t).Close()
	m, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Quant: "int8int8"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	rd, closeRD := kse3Resident(t, m)
	r := rd.runner
	fwd := func(pos int) {
		if _, err := rd.Forward(m.EmbedResidentForTest(13), pos); err != nil {
			t.Fatal(err)
		}
		if (*kernels.DecodeRunnerPending(r)) == nil {
			t.Fatalf("no pending buffer after Forward at %d", pos)
		}
	}
	fwd(0)
	if err := rd.ForwardNoLogits(m.EmbedResidentForTest(13), 1); err != nil {
		t.Fatal(err)
	}
	if (*kernels.DecodeRunnerPending(r)) != nil {
		t.Error("RunNoLogits left the pending buffer")
	}
	fwd(2)
	if err := r.SetAdapter(nil); err != nil {
		t.Fatal(err)
	}
	if (*kernels.DecodeRunnerPending(r)) != nil {
		t.Error("SetAdapter left the pending buffer")
	}
	fwd(3)
	closeRD()
	if (*kernels.DecodeRunnerPending(r)) != nil {
		t.Error("release left the pending buffer")
	}
}

// TestKSE3_decodeSpeed: the 1.5B's .gguf
// at int8int8 on WebGPU, encode-ahead on against off on one resident, 128 greedy decode tokens after a 32-token prompt, A B B A
// over 10 valid pairs after 2 warm runs each. It refuses to run outside the timing lock or under 6 GB reclaimable before the
// load; voidWindow and otherGPUWindow bracket each arm's timed decode (not its prompt), and a pair with an arm over either line
// (busy cores over half the cores averaged over the arm, under 2 GiB reclaimable at either end, other processes' GPU time over 2%
// of the arm's wall time, or another process's GPU client closed inside the arm) is void and re-run, up to 15 times. The GPU
// term is required on macOS. It fails when fewer than 9 of 10 pairs are faster, the owner's rule for a bit-identical change; the
// median on/off is printed on every run as information, so a shrinking gain stays visible.
func TestKSE3_decodeSpeed(t *testing.T) {
	if os.Getenv("GOINFER_KSE3_TIMING") == "" {
		t.Skip("set GOINFER_KSE3_TIMING=1 (a timed run under the timing lock)")
	}
	if os.Getenv("GOINFER_TIMING_LOCK") == "" {
		t.Fatal("not under the timing lock: run through go run ./cmd/repotool timing-lock run")
	}
	if r, ok := probe.Read(); !ok || r.Reclaimable < 6<<30 {
		t.Fatalf("reclaimable %.2f GiB before the load, under 6 GiB: the cell would be void", float64(r.Reclaimable)/(1<<30))
	}
	newOrSkipHW(t).Close()
	m, err := decoder.Load(os.ExpandEnv("$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"), decoder.Options{Quant: "int8int8"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	rd, closeRD := kse3Resident(t, m)
	defer closeRD()
	const prompt, gen = 32, 128
	// run runs the 32-token prompt, then times the 128 decode tokens; with guard set, voidWindow brackets exactly the timed loop.
	run := func(off, guard bool) (sec float64, valid bool, note string) {
		kernels.EncodeAheadOffForTest = off
		defer func() { kernels.EncodeAheadOffForTest = false }()
		for pos := range prompt {
			if _, err := rd.Forward(m.EmbedResidentForTest((pos*7919+13)%1000), pos); err != nil {
				t.Fatal(err)
			}
		}
		var end func() (bool, string)
		var endGPU func() (gpuArm, bool)
		if guard {
			endGPU, end = otherGPUWindow(t), voidWindow(t) // the GPU read (an ioreg call) outside the CPU window
		}
		tok := 13
		t0 := time.Now()
		for pos := prompt; pos < prompt+gen; pos++ {
			lg, err := rd.Forward(m.EmbedResidentForTest(tok), pos)
			if err != nil {
				t.Fatal(err)
			}
			tok = 0
			for i, v := range lg {
				if v > lg[tok] {
					tok = i
				}
			}
		}
		sec = time.Since(t0).Seconds() / gen
		if guard {
			valid, note = end()
			switch arm, ok := endGPU(); {
			case ok:
				valid = valid && arm.frac <= 0.02 && len(arm.vanished) == 0
				note += fmt.Sprintf(", other processes' GPU %.2f%%", 100*arm.frac)
				if len(arm.vanished) > 0 {
					note += fmt.Sprintf(" (GPU clients of pids %v closed inside the arm: unknown)", arm.vanished)
				}
			case runtime.GOOS == "darwin":
				t.Fatal("no per-process GPU time on macOS")
			default:
				note += ", other processes' GPU unread"
			}
		}
		return sec, valid, note
	}
	for range 2 {
		run(true, false)
		run(false, false)
	}
	timed := func(off bool) (float64, bool, string) { return run(off, true) }
	var ratios []float64
	below, voids := 0, 0
	for len(ratios) < 10 {
		var off, on float64
		var vOff, vOn bool
		var nOff, nOn string
		if len(ratios)%2 == 0 {
			off, vOff, nOff = timed(true)
			on, vOn, nOn = timed(false)
		} else {
			on, vOn, nOn = timed(false)
			off, vOff, nOff = timed(true)
		}
		if !vOff || !vOn {
			voids++
			fmt.Fprintf(os.Stderr, "[E3-G2] VOID pair (off: %s; on: %s)\n", nOff, nOn)
			if voids > 15 {
				t.Fatalf("over 15 void pairs")
			}
			time.Sleep(30 * time.Second)
			continue
		}
		ratios = append(ratios, on/off)
		if on < off {
			below++
		}
		fmt.Fprintf(os.Stderr, "[E3-G2] pair %d (off: %s; on: %s): off %.3f ms/token, on %.3f ms/token, on/off %.4f\n",
			len(ratios)-1, nOff, nOn, off*1e3, on*1e3, on/off)
	}
	slices.Sort(ratios)
	med := (ratios[4] + ratios[5]) / 2
	fmt.Fprintf(os.Stderr, "[E3-G2] median on/off %.4f (information: the size of the gain), %d of 10 pairs below 1, %d void pairs\n", med, below, voids)
	if below < 9 {
		t.Errorf("E3-G2 below its bar: %d of 10 pairs faster, want at least 9 (median %.4f)", below, med)
	}
}

// Leaving out wgpu's loop counters changes no bit of a logit on the adapters that do it: the same prompt pass and decode
// steps on residents built both ways, over fixtures that between them reach the attention, dense, routed, latent, delta-net
// and state-space shaders.
func TestBareLoops_sameBits(t *testing.T) {
	for _, c := range []struct {
		fx, quant string
		batched   bool
	}{
		{"llama-tiny", "int4", true}, {"llama-tiny", "int8int8", true}, {"gemma4-moe-kv-tiny", "int8int8", false},
		{"qwen3vlmoe-tiny", "int8int8", false}, {"qwen35-tiny", "int8int8", false}, {"deepseek-tiny", "int8int8", false},
		{"nemotron-tiny", "int8int8", false},
	} {
		t.Run(c.fx+"/"+c.quant, func(t *testing.T) {
			m, err := decoder.Load("../../testdata/"+c.fx, decoder.Options{Quant: c.quant})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			_, _, _, _, _, _, V := m.Dims()
			run := func(bare bool) [][]float32 {
				b, err := newWebGPUBackend("bare-loops")
				if err != nil {
					t.Skipf("no webgpu: %v", err)
				}
				defer b.Close()
				on := kernels.ContextBareLoops(b.ctx)
				if !*on {
					t.Skipf("%s keeps the loop counters", b.ctx.AdapterAnchor())
				}
				*on = bare
				rf, ok, err := b.BuildResident(m)
				if err != nil || !ok {
					t.Fatalf("BuildResident: ok %v, %v", ok, err)
				}
				defer rf.Close()
				rd := rf.(*residentDecoder)
				rows := make([][]float32, 24)
				for i := range rows {
					rows[i] = slices.Clone(m.EmbedResidentForTest((i*7919 + 13) % (V - 1)))
				}
				var out [][]float32
				from := 0 // a family the batched pass declines walks its prompt
				if last, err := rd.PrefillLast(t.Context(), rows[:20], 0); err == nil {
					out, from = append(out, slices.Clone(last)), 20
				} else if c.batched {
					t.Fatal(err)
				}
				for i := from; i < len(rows); i++ {
					l, err := rd.Forward(rows[i], i)
					if err != nil {
						t.Fatal(err)
					}
					out = append(out, slices.Clone(l))
				}
				return out
			}
			guarded, bare := run(false), run(true)
			for i := range guarded {
				for v := range guarded[i] {
					if math.Float32bits(guarded[i][v]) != math.Float32bits(bare[i][v]) {
						t.Fatalf("output %d, logit %d: %v with loop counters, %v without", i, v, guarded[i][v], bare[i][v])
					}
				}
			}
		})
	}
}

// The split-KV decode lane starts at its depth floor and nowhere else. One resident decodes the same tokens with the lane
// off and with the floor inside the run: every token below the floor is bit-identical, every token from the floor on goes
// through the other kernel, and stays close. A token's command buffer is recorded ahead, before its position is known, so the
// run then rewinds to below the floor, and is repeated with recording ahead off and in one ForwardN batch across the
// floor: all must give the same bits.
func TestAttnSplitLane_startsAtItsFloor(t *testing.T) {
	if _, err := New(); err != nil {
		t.Skipf("no WebGPU adapter: %v", err)
	}
	const n = 40
	m, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	build := func(ctxCap, floor int) (*residentDecoder, int64) {
		testgate.SetForTest(t, &minCtxCapForTest, ctxCap)
		b, err := newWebGPUBackend("attn-split")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Close() })
		*kernels.ContextAttnSplitMinKeys(b.ctx) = floor // whatever this adapter's default
		rf, ok, err := b.BuildResident(m)
		if err != nil || !ok {
			t.Fatalf("BuildResident: ok %v, %v", ok, err)
		}
		t.Cleanup(func() { rf.Close() })
		rd := rf.(*residentDecoder)
		var lane int64
		for _, l := range rd.runner.ScratchList() {
			if l.Role == "attnSplit" {
				lane += l.Bytes
			}
		}
		return rd, lane
	}
	if _, bytes := build(2047, kernels.AttnSplitMinKeys); bytes != 0 {
		t.Errorf("a 2,047-row cache holds %d B for a lane it cannot reach", bytes)
	}
	if _, bytes := build(2048, kernels.AttnSplitOff); bytes != 0 {
		t.Errorf("the lane is off and holds %d B", bytes)
	}
	rd, bytes := build(2048, kernels.AttnSplitMinKeys)
	_, _, nH, _, hd, _, vocab := m.Dims()
	if want := int64(nH * wgsl.AttnSplits * (hd + 2) * 4); bytes != want {
		t.Errorf("the lane holds %d B, want %d: one set of partials for the runner", bytes, want)
	}
	minKeys := kernels.ContextAttnSplitMinKeys(rd.c)
	rng := rand.New(rand.NewSource(3))
	rows := make([][]float32, n)
	for i := range rows {
		rows[i] = slices.Clone(m.EmbedResidentForTest(rng.Intn(vocab - 1)))
	}
	walk := func(at int) [][]float32 {
		*minKeys = at
		rd.Reset()
		out := make([][]float32, n)
		for i, r := range rows {
			l, err := rd.Forward(r, i)
			if err != nil {
				t.Fatalf("position %d: %v", i, err)
			}
			out[i] = slices.Clone(l)
		}
		return out
	}
	diff := func(a, b []float32) (bits int, worst float64) {
		for v := range a {
			if math.Float32bits(a[v]) != math.Float32bits(b[v]) {
				bits++
			}
			if d := math.Abs(float64(a[v]) - float64(b[v])); !(d <= worst) {
				worst = d
			}
		}
		return bits, worst
	}

	// The floor is in cached keys: the token at position floor-1 is the first in the lane. The two kernels often agree to the
	// bit on so few keys, so take the first floor at whose own position they do not.
	exact := walk(kernels.AttnSplitOff)
	floor, split := 0, [][]float32(nil)
	for f := 20; f <= n-4 && floor == 0; f++ { // from 20, so that some position below the floor tells the kernels apart too
		out := walk(f)
		if bits, _ := diff(exact[f-1], out[f-1]); bits != 0 {
			floor, split = f, out
		}
	}
	if floor == 0 {
		t.Fatal("no floor changed the token at its own position: the lane never ran, or it starts late")
	}
	for i := range rows {
		bits, worst := diff(exact[i], split[i])
		switch {
		case i+1 < floor && bits != 0:
			t.Errorf("position %d, below the floor: %d logits differ", i, bits)
		case i+1 >= floor && !(worst <= 1e-3):
			t.Errorf("position %d, in the lane: max |diff| %.3g from the exact kernel, want at most 1e-3", i, worst)
		}
	}

	// A rewind out of the lane without a Reset, as a kept prefix does: the buffer recorded ahead is the deep one. Rewind
	// to each position where the two kernels disagree.
	deep, rewinds := walk(1), 0
	for back := range floor - 1 {
		if bits, _ := diff(exact[back], deep[back]); bits == 0 {
			continue
		}
		rewinds++
		walk(floor)
		l, err := rd.Forward(rows[back], back)
		if err != nil {
			t.Fatal(err)
		}
		if bits, _ := diff(split[back], l); bits != 0 {
			t.Errorf("position %d after a rewind from %d: %d logits differ from the first time", back, n, bits)
		}
	}
	if rewinds == 0 {
		t.Fatal("the kernels agree at every position below the floor: a rewind proves nothing")
	}

	testgate.SetForTest(t, &kernels.EncodeAheadOffForTest, true)
	for i, l := range walk(floor) {
		if bits, _ := diff(split[i], l); bits != 0 {
			t.Errorf("position %d: %d logits differ between recording ahead and recording in line", i, bits)
		}
	}

	*minKeys = floor
	rd.Reset()
	from := floor - 4
	for i := range from {
		if _, err := rd.Forward(rows[i], i); err != nil {
			t.Fatal(err)
		}
	}
	batch, err := rd.ForwardN(rows[from:from+8], from)
	if err != nil {
		t.Fatal(err)
	}
	for i, l := range batch {
		if bits, _ := diff(split[from+i], l); bits != 0 {
			t.Errorf("position %d: %d logits differ between ForwardN and Forward", from+i, bits)
		}
	}
}
