//go:build darwin

package towers

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/kernels"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/vision"
)

// audioBar is G-S14t4's bar: every position's cosine against the CPU encoder.
const audioBar = 0.99999

func audioRandFeats(mels int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	f := make([]float32, mels*audio.WhisperFrames)
	for i := range f {
		f[i] = float32(rng.NormFloat64()*0.6 - 0.3)
	}
	return f
}

// writeF32Safetensors writes tensors, each a shape and its values, as one float32 safetensors file.
func writeF32Safetensors(t *testing.T, path string, shapes map[string][]int, vals map[string][]float32) {
	t.Helper()
	type entry struct {
		Dtype   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	hdr := map[string]entry{}
	var data []byte
	for name, shape := range shapes {
		lo := len(data)
		for _, v := range vals[name] {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
		}
		hdr[name] = entry{"F32", shape, [2]int{lo, len(data)}}
	}
	h, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(h)%8 != 0 {
		h = append(h, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	if err := os.WriteFile(path, slices.Concat(out, h, data), 0o644); err != nil {
		t.Fatal(err)
	}
}

// audioHD64Dir writes a random Whisper encoder checkpoint whose head dim is 64, the released checkpoints' and the one
// tower_attn_hd64 runs: the committed tiny fixture's is 16, which takes eg2Ops.attention.
func audioHD64Dir(t *testing.T) string {
	const mels, D, F, heads, layers, pos = 80, 128, 192, 2, 2, 1500
	dir := t.TempDir()
	cfg := fmt.Sprintf(`{"model_type":"whisper","activation_function":"gelu","num_mel_bins":%d,"d_model":%d,"encoder_layers":%d,`+
		`"encoder_attention_heads":%d,"encoder_ffn_dim":%d,"max_source_positions":%d,"scale_embedding":false}`, mels, D, layers, heads, F, pos)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(64))
	shapes, vals := map[string][]int{}, map[string][]float32{}
	add := func(name string, mean, std float64, shape ...int) {
		n := 1
		for _, s := range shape {
			n *= s
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(mean + std*rng.NormFloat64())
		}
		shapes["model.encoder."+name], vals["model.encoder."+name] = shape, v
	}
	proj := func(name string, out, in int, bias bool) {
		add(name+".weight", 0, 1/math.Sqrt(float64(in)), out, in)
		if bias {
			add(name+".bias", 0, 0.1, out)
		}
	}
	norm := func(name string) {
		add(name+".weight", 1, 0.3, D)
		add(name+".bias", 0, 0.1, D)
	}
	add("conv1.weight", 0, 1/math.Sqrt(3*mels), D, mels, 3)
	add("conv1.bias", 0, 0.1, D)
	add("conv2.weight", 0, 1/math.Sqrt(3*D), D, D, 3)
	add("conv2.bias", 0, 0.1, D)
	add("embed_positions.weight", 0, 0.5, pos, D)
	for i := range layers {
		p := fmt.Sprintf("layers.%d.", i)
		norm(p + "self_attn_layer_norm")
		proj(p+"self_attn.q_proj", D, D, true)
		proj(p+"self_attn.k_proj", D, D, false)
		proj(p+"self_attn.v_proj", D, D, true)
		proj(p+"self_attn.out_proj", D, D, true)
		norm(p + "final_layer_norm")
		proj(p+"fc1", F, D, true)
		proj(p+"fc2", D, F, true)
	}
	norm("layer_norm")
	writeF32Safetensors(t, filepath.Join(dir, "model.safetensors"), shapes, vals)
	return dir
}

// TestAudioIm2col_bothStems holds the kernel's two uses to a host loop: the first stem (channel-major, stride 1) and the
// second (time-major, stride 2), the padding and an even length included.
func TestAudioIm2col_bothStems(t *testing.T) {
	d, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()
	lib, err := d.CompileLibraryPrecise(kernels.AudioEncoderMSL, gpu.MSL3_1)
	if err != nil {
		t.Fatal(err)
	}
	pm, err := d.NewComputePipeline(lib, "audio_im2col_k3")
	if err != nil {
		t.Fatal(err)
	}
	q := d.NewCommandQueue()
	u := func(v int) Buffer { return gpu.NewBufferOfOn(d, mem.LineTest, []uint32{uint32(v)}) }
	rng := rand.New(rand.NewSource(8))
	for _, tc := range []struct {
		name                                     string
		Tin, stride, C, chStride, tStride, TinTo int
	}{
		{"stem 1, channel-major", 37, 1, 5, 37, 1, 37},
		{"stem 2, time-major", 37, 2, 5, 1, 5, 19},
		{"stem 2, even length", 40, 2, 4, 1, 4, 20},
	} {
		src := make([]float32, tc.Tin*tc.C)
		for i := range src {
			src[i] = float32(rng.NormFloat64())
		}
		n := tc.TinTo * tc.C * 3
		want := make([]float32, n)
		for r := range tc.TinTo {
			for ch := range tc.C {
				for k := range 3 {
					if ti := r*tc.stride - 1 + k; ti >= 0 && ti < tc.Tin {
						want[r*tc.C*3+ch*3+k] = src[ch*tc.chStride+ti*tc.tStride]
					}
				}
			}
		}
		out := d.NewBufferLenOn(mem.LineTest, n)
		e := q.Begin()
		e.Dispatch(pm, n, 256, gpu.NewBufferOfOn(d, mem.LineTest, src), out, u(tc.Tin), u(tc.stride), u(tc.C), u(tc.chStride), u(tc.tStride), u(n))
		e.End()
		if err := e.Err(); err != nil {
			t.Fatal(err)
		}
		if got := out.Floats()[:n]; !slices.Equal(got, want) {
			t.Errorf("%s: the kernel and the host loop differ", tc.name)
		}
	}
}

// TestAudioEncoder_matchesCPUAndDefectsAreRed is G-S14t4's fixture half on Metal: on the committed tiny checkpoint (head dim
// 16, the block-wise attention) and a random one with head dim 64 (the fused attention), every position at cosine >= 0.99999
// against the CPU encoder; each planted defect under that bar; and the device under each defect at the bar against the CPU
// encoder under the same defect. The tanh GELU is red on the tiny checkpoint only: the random one's activations move too little
// under it, and the GELU does not depend on the attention path that checkpoint is there for.
func TestAudioEncoder_matchesCPUAndDefectsAreRed(t *testing.T) {
	for _, tc := range []struct {
		name  string
		dir   func(t *testing.T) string
		fused bool
	}{
		{"tiny fixture", func(*testing.T) string { return "../../../../testdata/whisper-tiny-rand" }, false},
		{"head dim 64", audioHD64Dir, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			enc, err := audio.LoadWhisperEncoder(tc.dir(t))
			if err != nil {
				t.Fatal(err)
			}
			defer enc.Close()
			tw, err := NewAudioTower(enc)
			if err != nil {
				t.Fatal(err)
			}
			defer tw.Close()
			if fused := tw.g.fusedAttn != (Pipeline{}); fused != tc.fused {
				t.Fatalf("fused attention %v, want %v: this fixture no longer covers its path", fused, tc.fused)
			}
			// AudioTowerBytes leaves out only the RoPE tables and the unfused attention's scratch, which a released checkpoint
			// does not allocate or allocates a few hundred KB of.
			held := tw.weightBytes + 4*int64(tw.feats.Len()+tw.col1.Len()+tw.x1.Len()+tw.col2.Len()) + tw.g.scratchBytes()
			for _, b := range []Buffer{tw.g.ropeCos, tw.g.ropeSin, tw.g.qh, tw.g.kh, tw.g.vh, tw.g.sc, tw.g.vt, tw.g.ob} {
				held -= 4 * int64(b.Len())
			}
			if n := AudioTowerBytes(enc); n != held {
				t.Errorf("AudioTowerBytes %d, the tower holds %d", n, held)
			}
			feats, D := audioRandFeats(enc.Cfg.MelBins, 3), enc.Cfg.DModel
			want, err := enc.Forward(feats)
			if err != nil {
				t.Fatal(err)
			}
			got, err := tw.Forward(feats)
			if err != nil {
				t.Fatal(err)
			}
			if c := gvWorst(t, got, want, D); c < audioBar {
				t.Fatalf("worst position cosine %.9f against the CPU encoder, want >= %v", c, audioBar)
			} else {
				t.Logf("clean: worst position cosine %.9f", c)
			}
			for d := audioDefectNoPos; d <= audioDefectPostNorm; d++ {
				tw.planted = d
				bad, err := tw.Forward(feats)
				if err != nil {
					t.Fatalf("defect %d: %v", d, err)
				}
				enc.SetDefectForTest(int(d))
				cpuBad, err := enc.Forward(feats)
				enc.SetDefectForTest(0)
				if err != nil {
					t.Fatalf("defect %d on the CPU: %v", d, err)
				}
				c, cc := gvWorst(t, bad, want, D), gvWorst(t, bad, cpuBad, D)
				t.Logf("defect %d: worst cosine %.6f against the clean CPU encoder, %.9f against the CPU's same defect", d, c, cc)
				if c >= audioBar && !(tc.fused && d == audioDefectTanhGELU) {
					t.Errorf("defect %d stayed green: %.9f", d, c)
				}
				if cc < audioBar {
					t.Errorf("defect %d: the device and the CPU disagree: %.9f", d, cc)
				}
			}
			tw.planted = audioDefectNone
			again, err := tw.Forward(feats)
			if err != nil || !slices.Equal(again, got) {
				t.Errorf("a forward after the defects: err %v, the first one's bits %v", err, slices.Equal(again, got))
			}
		})
	}
}

// TestAllocGuard_declinesOnARefusedAllocation: a refused device allocation becomes an error the out-of-memory classifier
// knows, so the encoder declines to the CPU; any other panic is not swallowed.
func TestAllocGuard_declinesOnARefusedAllocation(t *testing.T) {
	err := allocGuard(func() error { panic(gpu.AllocFailure{What: "weights", Bytes: 1 << 30}) })
	if !mem.DeviceOutOfMemory(err) {
		t.Errorf("a refused allocation came back as %v, which is not a device out-of-memory error", err)
	}
	defer func() {
		if recover() == nil {
			t.Error("a panic that is not an allocation failure was swallowed")
		}
	}()
	_ = allocGuard(func() error { panic("a bug") })
}

// TestCheckBudget: an encoder over the budget is refused, one at it is not, and an unreadable budget refuses nothing.
func TestCheckBudget(t *testing.T) {
	for _, c := range []struct {
		need, budget int64
		ok, refused  bool
	}{{5, 10, true, false}, {10, 10, true, false}, {11, 10, true, true}, {11, 0, false, false}} {
		if err := CheckBudget(c.need, c.budget, c.ok); (err != nil) != c.refused {
			t.Errorf("need %d, budget %d (readable %v): %v, want refused %v", c.need, c.budget, c.ok, err, c.refused)
		}
	}
}

// TestWindowSegs covers a whole clip, an exact multiple and a short last window.
func TestWindowSegs(t *testing.T) {
	for _, c := range []struct {
		n, w int
		want []int
	}{{5, 10, []int{0, 5}}, {10, 5, []int{0, 5, 10}}, {11, 5, []int{0, 5, 10, 11}}} {
		if got := windowSegs(c.n, c.w); !slices.Equal(got, c.want) {
			t.Errorf("windowSegs(%d, %d) = %v, want %v", c.n, c.w, got, c.want)
		}
	}
}

// TestWalkBlock_refusesAMisroutedErfGELU: the exact GELU takes its one register, or is refused before anything is queued.
func TestWalkBlock_refusesAMisroutedErfGELU(t *testing.T) {
	a := &gridVAccel{hidden: 8, inter: 16, heads: 2, hd: 4}
	mark := func(string) { panic("queued") }
	for _, op := range []vision.TowerOp{
		{Kind: vision.TowerGELUErf, In: vision.TowerXN, Out: vision.TowerMid},
		{Kind: vision.TowerGELUErf, Out: vision.TowerMid, W: vision.TowerWFC1},
	} {
		if err := a.walkBlock(vision.TowerBlock{op}, &gvBlock{}, 4, []int{0, 4}, nil, mark, nil); err == nil {
			t.Errorf("%+v: accepted", op)
		}
	}
}
