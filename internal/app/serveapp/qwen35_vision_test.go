package serveapp

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
)

func writeQwen35Dir(t *testing.T, config, pre string) string {
	t.Helper()
	d := t.TempDir()
	if config != "" {
		if err := os.WriteFile(filepath.Join(d, "config.json"), []byte(config), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if pre != "" {
		if err := os.WriteFile(filepath.Join(d, "preprocessor_config.json"), []byte(pre), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return d
}

const (
	q35Pre  = `{"size":{"longest_edge":16777216,"shortest_edge":65536},"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}`
	q35Conf = `{"model_type":"qwen3_5","vision_config":{"depth":12,"deepstack_visual_indexes":[]}}`
)

// TestIsQwen35VisionDir: auto-discovery must recognise a Qwen3.5 checkpoint that carries a usable
// tower and stay SILENT (false, not an error) on everything else, so a text-only copy never fails serve's startup.
// Since S10 a Qwen3-VL checkpoint (model_type qwen3_vl, DeepStack required) is a Qwen tower too; a DeepStack list
// under qwen3_5, or none under qwen3_vl, is a mismatched config and is not.
func TestIsQwen35VisionDir(t *testing.T) {
	for _, tc := range []struct {
		name        string
		config, pre string
		want        bool
	}{
		{"qwen3_5 with tower and preprocessor", q35Conf, q35Pre, true},
		{"qwen3_5_moe", `{"model_type":"qwen3_5_moe","vision_config":{"depth":27,"deepstack_visual_indexes":[]}}`, q35Pre, true},
		{"qwen4_moe", `{"model_type":"qwen4_moe","vision_config":{"depth":27,"deepstack_visual_indexes":[]}}`, q35Pre, true},
		{"a qwen4_moe config declaring DeepStack is refused", `{"model_type":"qwen4_moe","vision_config":{"depth":27,"deepstack_visual_indexes":[8,16,24]}}`, q35Pre, false},
		{"text-only copy: no vision_config", `{"model_type":"qwen3_5"}`, q35Pre, false},
		{"text-only copy: no preprocessor_config.json", q35Conf, "", false},
		{"Qwen2.5-VL-style preprocessor (min_pixels keys) is not a Qwen3.5 tower", q35Conf, `{"min_pixels":3136,"max_pixels":100,"patch_size":14,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}`, false},
		{"a qwen3_5 config declaring DeepStack is refused", `{"model_type":"qwen3_5","vision_config":{"depth":27,"deepstack_visual_indexes":[8,16,24]}}`, q35Pre, false},
		{"Qwen3-VL proper, with DeepStack (S10)", `{"model_type":"qwen3_vl","vision_config":{"depth":24,"deepstack_visual_indexes":[5,11,17]}}`, q35Pre, true},
		{"a qwen3_vl config without DeepStack is refused", `{"model_type":"qwen3_vl","vision_config":{"depth":24,"deepstack_visual_indexes":[]}}`, q35Pre, false},
		{"another family", `{"model_type":"qwen2_5_vl","vision_config":{"depth":32}}`, q35Pre, false},
		{"no config.json", "", q35Pre, false},
	} {
		if got := isQwen35VisionDir(writeQwen35Dir(t, tc.config, tc.pre)); got != tc.want {
			t.Errorf("%s: isQwen35VisionDir = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// TestSetupQwen35Vision: the cap lowers max_pixels to exactly 1024 merged tokens, leaves the
// checkpoint's own min alone, and does NOT read the tower's weights at startup — the directory has
// none, so any load would fail — and the tower's eventual load error is reported, not swallowed.
func TestSetupQwen35Vision(t *testing.T) {
	dir := writeQwen35Dir(t, q35Conf, q35Pre)
	tower, pp, err := setupQwen35Vision(dir, false)
	if err != nil {
		t.Fatal(err)
	}
	if want := 1024 * 32 * 32; pp.MaxPixels != want {
		t.Errorf("MaxPixels %d, want the 1024-token cap %d (checkpoint says 16777216)", pp.MaxPixels, want)
	}
	if pp.MinPixels != 65536 || pp.PatchSize != 16 || pp.MergeSize != 2 || !pp.FusedNormalize {
		t.Errorf("checkpoint values not carried through: %+v", pp)
	}
	if tower.Enc != nil || tower.Err != nil {
		t.Fatal("setup touched the tower's weights: it must load lazily")
	}
	if _, err := tower.Encoder(); err == nil {
		t.Error("encoder() on a directory with no weights returned no error")
	}
	if _, err2 := tower.Encoder(); err2 == nil || err2.Error() != tower.Err.Error() {
		t.Error("a failed load must be remembered, not retried into a different answer")
	}
	// A cap must never RAISE a smaller checkpoint budget.
	small := writeQwen35Dir(t, q35Conf, `{"size":{"longest_edge":262144,"shortest_edge":65536},"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}`)
	if _, pp2, err := setupQwen35Vision(small, false); err != nil || pp2.MaxPixels != 262144 {
		t.Errorf("a checkpoint budget below the cap must be kept: %+v %v", pp2, err)
	}
	if _, _, err := setupQwen35Vision(writeQwen35Dir(t, `{"model_type":"qwen3_5"}`, q35Pre), false); err == nil {
		t.Error("a text-only directory was accepted as a vision tower")
	}
}

// TestSetupQwen3VL_deepstack: a Qwen3-VL directory's tower records its DeepStack set count (the features then carry that
// many sets after the merged rows, and serve splits them), and a Qwen3.5 one records none.
func TestSetupQwen3VL_deepstack(t *testing.T) {
	vl := writeQwen35Dir(t, `{"model_type":"qwen3_vl","vision_config":{"depth":24,"deepstack_visual_indexes":[5,11,17]}}`, q35Pre)
	tower, _, err := setupQwen35Vision(vl, false)
	if err != nil {
		t.Fatal(err)
	}
	if tower.Deep != 3 {
		t.Errorf("Qwen3-VL tower: %d DeepStack sets, want 3", tower.Deep)
	}
	q35, _, err := setupQwen35Vision(writeQwen35Dir(t, q35Conf, q35Pre), false)
	if err != nil {
		t.Fatal(err)
	}
	if q35.Deep != 0 {
		t.Errorf("Qwen3.5 tower: %d DeepStack sets, want 0", q35.Deep)
	}
}

// fakeGridTower is a device tower that cannot tap blocks (no HiddenTaps).
type fakeGridTower struct{ closed bool }

func (f *fakeGridTower) Name() string                                  { return "fake" }
func (f *fakeGridTower) Hidden([]float32, [][3]int) ([]float32, error) { return nil, nil }
func (f *fakeGridTower) Close() error                                  { f.closed = true; return nil }

// TestQwen3VLTower_needsTaps (G-S10e): a Qwen3-VL tower whose planned device tower cannot tap the DeepStack blocks runs
// on the CPU, says why, and closes the device tower; under -require-backend it is an error instead. A device tower that
// could not tap would otherwise return the merged rows and silently lose the DeepStack sets.
func TestQwen3VLTower_needsTaps(t *testing.T) {
	const dir = "../../../testdata/qwen3vl-vision-tiny"
	if _, err := os.Stat(dir); err != nil {
		t.Skipf("no fixture: %v", err)
	}
	fake := &fakeGridTower{}
	multimodal.RegisterQwen3Tower("fake-notap", func(*vision.Qwen3VisionEncoder) (multimodal.GridTowerAccelerator, error) { return fake, nil })
	t.Cleanup(func() { multimodal.UnregisterQwen3Tower("fake-notap") })
	for _, require := range []bool{false, true} {
		fake.closed = false
		q := &qwen3Tower{Dir: dir, Deep: 2, Plan: gridTowerPlan{Device: "fake-notap", Where: "fake", Require: require}}
		_, err := q.Encoder()
		switch {
		case require && err == nil:
			t.Error("-require-backend: a non-tapping device tower was accepted for a DeepStack tower")
		case !require && (err != nil || q.Acc != nil || !strings.Contains(q.Plan.Where, "CPU")):
			t.Errorf("without -require-backend: err %v, device tower kept %v, where %q; want the CPU", err, q.Acc != nil, q.Plan.Where)
		}
		if !fake.closed {
			t.Errorf("require %v: the refused device tower was not closed", require)
		}
	}
}
