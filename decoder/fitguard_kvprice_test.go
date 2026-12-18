package decoder

import (
	"fmt"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// hostKVFixture is a census fixture the guard prices and the CPU loads: its config as the guard reads it, and the loaded model.
type hostKVFixture struct {
	name, path string
	cfg        *Config
	m          *Model
}

// hostKVFixtures is every census fixture that loads on the CPU. A fixture the decoder cannot load is one the guard never prices
// either (its config does not resolve), so it is listed and passed over; none loading is VOID.
func hostKVFixtures(t *testing.T) []hostKVFixture {
	t.Helper()
	var out []hostKVFixture
	for _, fam := range censusFamilies(t) {
		cfg, err := censusConfig(fam.path, fam.dir)
		if err != nil {
			t.Logf("%s: no config (%v), passed over", fam.name, err)
			continue
		}
		m, err := hostKVLoad(fam.path, "")
		if err != nil {
			t.Logf("%s: does not load (%v), passed over", fam.name, err)
			continue
		}
		out = append(out, hostKVFixture{fam.name, fam.path, cfg, m})
	}
	if len(out) == 0 {
		t.Fatal("VOID: no census fixture loads")
	}
	return out
}

// hostKVContexts is the contexts a host KV price is checked at for a, each side of a sliding window included.
func hostKVContexts(a *darch.Architecture) []int {
	ctxs := []int{1, 4096, 32768}
	if w := a.SlidingWindow; w > 1 {
		ctxs = append(ctxs, w-1, w, w+1)
	}
	return ctxs
}

// TestHostFitKV_isTheCPUCachesPrice: for every census fixture, the load-time host guard (fitCheckFor) prices a CPU load's KV at what
// the CPU cache holds (ResidentKVBytes("cpu"), which the CPU memory gate holds to NewCache), at every precision a caller can ask
// and each side of a sliding window, and the re-pricing a smaller fitting context uses is the same function.
func TestHostFitKV_isTheCPUCachesPrice(t *testing.T) {
	var checked, moved int
	for _, fx := range hostKVFixtures(t) {
		for _, ctx := range hostKVContexts(fx.m.w.Arch) {
			for _, kv := range []string{"", "f16", "i8"} {
				o := Options{Backend: "cpu", ResidentContext: ctx, KVQuant: kv}
				qm, _ := parseQuant("f32")
				f := fitCheckFor(fx.path, "f32", qm, o)
				want := ctx
				if fx.cfg.MaxPositions > 0 {
					want = min(ctx, fx.cfg.MaxPositions)
				}
				if f.effCtx != want {
					t.Fatalf("%s ctx=%d kv=%q: the guard prices %d positions, want %d", fx.name, ctx, kv, f.effCtx, want)
				}
				price := fx.m.ResidentKVBytes("cpu", f.effCtx, kv == "f16", kv == "i8")
				where := fmt.Sprintf("%s ctx=%d kv=%q", fx.name, f.effCtx, kv)
				if f.kvBytes != price {
					t.Errorf("%s: the host guard prices %d bytes of KV, the CPU cache holds %d", where, f.kvBytes, price)
					moved++
				}
				if half := f.effCtx / 2; half > 0 {
					if got, held := f.kvAt(half), fx.m.ResidentKVBytes("cpu", half, kv == "f16", kv == "i8"); got != held {
						t.Errorf("%s: re-priced at %d positions, the guard says %d, the CPU cache holds %d", where, half, got, held)
					}
				}
				checked++
			}
		}
	}
	t.Logf("%d prices checked, %d differ", checked, moved)
}

// TestHostFitKV_isMetalsPrice: for every census fixture, a load that will be Metal-resident is priced by the host guards (fitCheckFor
// and the .giw guard's decideGIWFitAt) at what Metal's pools allocate for one slot (ResidentKVBytes("metal"), which Metal's
// allocation tests hold to its buffers): the precision ResolveKV delivers there and the full padded context on every attention
// layer, sliding ones included. A load Metal's gate declines falls back to the CPU and is priced as the CPU cache.
func TestHostFitKV_isMetalsPrice(t *testing.T) {
	withFakeMetalCompiled(t)
	qm, _ := parseQuant("f32")
	var metal, cpu, moved int
	for _, fx := range hostKVFixtures(t) {
		for _, pin := range []int{0, 1000, 32768} {
			for _, kv := range []string{"", "f16", "f32", "i8"} {
				o := Options{Backend: "metal", ResidentContext: pin, KVPrecision: kv}
				f := fitCheckFor(fx.path, "f32", qm, o)
				p, ok := kvPricingFor(fx.cfg, o)
				where := fmt.Sprintf("%s pin=%d kv=%q", fx.name, pin, kv)
				if !ok {
					continue
				}
				var price int64
				if p.metalSizing {
					m, err := hostKVLoad(fx.path, kv)
					if err != nil {
						t.Fatalf("%s: %v", where, err)
					}
					price = m.ResidentKVBytes("metal", p.ctx, false, false)
					metal++
				} else {
					price = fx.m.ResidentKVBytes("cpu", p.ctx, false, false)
					cpu++
				}
				if f.kvBytes != price {
					t.Errorf("%s ctx=%d: the host guard prices %d bytes of KV, the backend allocates %d", where, p.ctx, f.kvBytes, price)
					moved++
				}
				if half := p.ctx / 2; half > 0 && p.metalSizing {
					m, _ := hostKVLoad(fx.path, kv)
					if got, held := f.kvAt(half), m.ResidentKVBytes("metal", half, false, false); got != held {
						t.Errorf("%s: re-priced at %d positions, the guard says %d, Metal allocates %d", where, half, got, held)
					}
				}
			}
		}
	}
	if metal == 0 {
		t.Fatal("VOID: no fixture priced as Metal-resident")
	}
	t.Logf("%d Metal-resident and %d CPU-fallback prices checked, %d differ", metal, cpu, moved)
}

// hostKVLoad is a census fixture's f32 model loaded under the host's own probe with KVPrecision kv, which ResidentKVBytes("metal")
// reads for the precision Metal delivers.
func hostKVLoad(path, kv string) (*Model, error) { return cachedLoad(probe.Host, path, "f32", kv) }

// TestHostFitKV_cudaFallbackIsTheCPUCachesPrice: a -backend cuda load whose KV is not on the device (CUDA not compiled in, weights
// streamed, or an architecture outside CUDA's gate) runs on the CPU cache, so both host guards price it as the CPU cache holds it, at
// the precision KVQuant asks of it, whatever KVPrecision or CUDA's own KV policy would pick.
func TestHostFitKV_cudaFallbackIsTheCPUCachesPrice(t *testing.T) {
	qm, _ := parseQuant("f32")
	var host, device, moved int
	for _, linked := range []bool{false, true} {
		restore := setCompiled("cuda", linked)
		for _, fx := range hostKVFixtures(t) {
			for _, stream := range []bool{false, true} {
				for _, pin := range []int{0, 32768} {
					for _, kv := range []struct{ gpu, cpu string }{{"", ""}, {"f16", ""}, {"", "f16"}, {"", "i8"}, {"i8", ""}} {
						o := Options{Backend: "cuda", ResidentContext: pin, StreamWeights: stream, KVPrecision: kv.gpu, KVQuant: kv.cpu}
						f := fitCheckFor(fx.path, "f32", qm, o)
						p, ok := kvPricingFor(fx.cfg, o)
						if !ok {
							continue
						}
						if p.deviceKV {
							device++
							continue
						}
						host++
						where := fmt.Sprintf("%s linked=%v stream=%v pin=%d kv=%+v ctx=%d", fx.name, linked, stream, pin, kv, p.ctx)
						if price := fx.m.ResidentKVBytes("cpu", p.ctx, kv.cpu == "f16", kv.cpu == "i8"); f.kvBytes != price {
							t.Errorf("%s: the host guard prices %d bytes of KV, the CPU cache holds %d", where, f.kvBytes, price)
							moved++
						}
					}
				}
			}
		}
		restore()
	}
	if host == 0 || device == 0 {
		t.Fatalf("VOID: %d host-priced and %d device-KV loads; both kinds must occur", host, device)
	}
	t.Logf("%d host-priced loads checked (%d device-KV passed over), %d differ", host, device, moved)
}

// TestHostFitKV_webgpuFallbackIsTheCPUCachesPrice: a -backend webgpu load in a binary without WebGPU runs on the CPU, so the host
// guard prices its KV as the CPU load of the same cache, not at the GPU flag's precision. A linked WebGPU keeps its own pricing.
func TestHostFitKV_webgpuFallbackIsTheCPUCachesPrice(t *testing.T) {
	q := sevenB()
	opts := Options{KVPrecision: "f16"}
	cpu, _ := kvPricingFor(q, Options{Backend: "cpu", KVPrecision: "f16"})
	opts.Backend = "webgpu"
	wg, _ := kvPricingFor(q, opts)
	if got, want := wg.bytes(q, wg.ctx), cpu.bytes(q, cpu.ctx); wg.ctx != cpu.ctx || got != want {
		t.Errorf("webgpu on a CPU-only binary prices %d bytes at %d, the CPU load %d at %d", got, wg.ctx, want, cpu.ctx)
	}

	backendMu.Lock()
	prev, had := backendRegistry["webgpu"]
	backendRegistry["webgpu"] = func() (Backend, error) { return nil, fmt.Errorf("fake webgpu: not for building") }
	backendMu.Unlock()
	t.Cleanup(func() {
		backendMu.Lock()
		defer backendMu.Unlock()
		if had {
			backendRegistry["webgpu"] = prev
		} else {
			delete(backendRegistry, "webgpu")
		}
	})
	linked, _ := kvPricingFor(q, opts)
	if got, want := linked.bytes(q, linked.ctx), estimateKVBytes(q, q.MaxPositions, true, false); !linked.kvF16 || got != want {
		t.Errorf("a linked WebGPU prices %d bytes (f16 %v), want its own pricing at the f16 flag, %d", got, linked.kvF16, want)
	}
}

// TestFitCheckFor_metalInt8HeadHeldTwice: an int4 load that will be a Metal resident is priced for its int8 head twice, the loader's
// table and the resident's buffer, and its embedding once. A load Metal does not take, and any other quant, is not.
func TestFitCheckFor_metalInt8HeadHeldTwice(t *testing.T) {
	const path = "../testdata/gemma2-hd-tiny.gguf"
	g, err := OpenGGUFMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	d, ok := g.Dims("token_embd.weight")
	if !ok || g.Has("output.weight") {
		t.Fatal("the fixture must have a tied head")
	}
	elems := float64(d[0] * d[1])
	price := func(q string, linked bool) int64 {
		defer setCompiled("metal", linked)()
		mode, err := parseQuant(q)
		if err != nil {
			t.Fatal(err)
		}
		return fitCheckFor(path, q, mode, Options{Backend: "metal", Quant: q}).weightBytes
	}
	i8, i4 := quantBytesPerElem(quantInt8I8), quantBytesPerElem(quantInt4)
	want := int64((2*i8 - max(i4, i8)) * elems)
	if got := price("int4", true) - price("int4", false); got < want-1 || got > want+1 {
		t.Errorf("a Metal resident's second head adds %d bytes, want %d", got, want)
	}
	if a, b := price("int8int8", true), price("int8int8", false); a != b {
		t.Errorf("int8int8 is priced at %d where Metal is linked and %d where it is not", a, b)
	}
}
