package towers

import (
	"errors"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/vision"
)

// oomResident is a device-resident Qwen2.5-VL ViT whose every forward runs out of device memory.
type oomResident struct{}

func (oomResident) ForwardViT([]float32, [][3]int) ([]float32, error) {
	return nil, errors.New("cuda: cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY")
}
func (oomResident) Close() {}

// TestQwen25Vision_deviceOOMFallsBackToCPU drives the real tiny Qwen2.5-VL tower through Qwen25Vision.Features with a
// device resident that always runs out of memory: without -require-backend the image is encoded on the CPU, and so is
// the next one, because the fallback detaches the device half and keeps the tower's CPU weights.
func TestQwen25Vision_deviceOOMFallsBackToCPU(t *testing.T) {
	enc, err := vision.LoadQwenVisionEncoder(filepath.Join("..", "..", "..", "vision", "testdata", "qwen25vl-vision-tiny"), false)
	if err != nil {
		t.Fatalf("committed tiny Qwen2.5-VL tower: %v", err)
	}
	defer enc.Close()
	vision.RegisterQwenResident(func(*vision.QwenVisionEncoder) (vision.QwenResidentEncoder, error) { return oomResident{}, nil })
	defer vision.RegisterQwenResident(nil)
	if err := enc.EnableResident(); err != nil {
		t.Fatal(err)
	}
	c := enc.Cfg
	grid := [3]int{1, 8, 8}
	pv := make([]float32, 64*c.InChans*c.TemporalPatchSize*c.PatchSize*c.PatchSize)
	for i := range pv {
		pv[i] = float32(i%7) * 0.1
	}
	q := &Qwen25Vision{Enc: enc}
	for i := range 2 {
		if out, err := q.Features(pv, grid); err != nil || len(out) == 0 {
			t.Fatalf("image %d after a device out-of-memory: %d features, err %v; want the CPU encode", i, len(out), err)
		}
	}
	if enc.ResidentEnabled() {
		t.Fatal("the tower is still on the device after its out-of-memory fallback")
	}
}
