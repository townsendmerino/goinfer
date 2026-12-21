package vision

import (
	"math"
	"testing"
)

func TestGraniteDocling_pixelShuffle(t *testing.T) {
	// 4x4 grid, dim=2, scale_factor=2 -> 2x2 grid, dim=8.
	const g, d, sf = 4, 2, 2
	x := make([]float32, g*g*d)
	for h := range g {
		for w := range g {
			x[(h*g+w)*d] = float32(h*10 + w)
			x[(h*g+w)*d+1] = float32(-(h*10 + w))
		}
	}
	got := graniteDoclingPixelShuffle(x, g, d, sf)
	if len(got) != 4*8 {
		t.Fatalf("len=%d want 32", len(got))
	}
	// Block (oh=0, ow=1) covers (h=0,w=2),(h=0,w=3),(h=1,w=2),(h=1,w=3) in sh-outer, sw-inner order.
	wantBlock01 := []float32{2, -2, 3, -3, 12, -12, 13, -13}
	for i, w := range wantBlock01 {
		if got[1*8+i] != w {
			t.Fatalf("block(0,1)[%d]=%v want %v (full=%v)", i, got[1*8+i], w, got[8:16])
		}
	}
}

func TestGraniteDocling_posEmbedLayout(t *testing.T) {
	pe := buildGraniteDoclingPosEmbed(8, 2)
	if len(pe) != 4*8 {
		t.Fatalf("len=%d want 32", len(pe))
	}
	// Token (gh=0, gw=0): sin(0)=0, cos(0)=1 for both w and h -> [0,0, 1,1, 0,0, 1,1].
	want00 := []float32{0, 0, 1, 1, 0, 0, 1, 1}
	for i, w := range want00 {
		if math.Abs(float64(pe[i]-w)) > 1e-6 {
			t.Fatalf("pe(0,0)[%d]=%v want %v", i, pe[i], w)
		}
	}
	// Token (gh=0, gw=1): w=1 changes first half (cols), h=0 keeps second half [0,0,1,1].
	if math.Abs(float64(pe[1*8+0])-math.Sin(1.0)) > 1e-6 || math.Abs(float64(pe[1*8+2])-math.Cos(1.0)) > 1e-6 {
		t.Fatalf("pe(0,1) col half wrong: %v", pe[8:12])
	}
	if pe[1*8+4] != 0 || pe[1*8+6] != 1 {
		t.Fatalf("pe(0,1) row half should be h=0, got %v", pe[12:16])
	}
}
