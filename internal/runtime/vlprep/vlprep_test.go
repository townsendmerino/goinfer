package vlprep

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

func TestSpansSpliceAndClaims(t *testing.T) {
	spans := []ImageSpan{{Pos: 1, Len: 2, Hash: 11}, {Pos: 4, Len: 1, Hash: 22}}
	feats := []float32{10, 11, 20, 21, 30, 31}
	if err := CheckSpans(spans, 6, feats, 2); err != nil {
		t.Fatalf("CheckSpans: %v", err)
	}
	if TotalTokens(spans) != 3 {
		t.Fatalf("TotalTokens = %d, want 3", TotalTokens(spans))
	}
	if r, ok := SpanRow(spans, 4); !ok || r != 2 {
		t.Fatalf("SpanRow(4) = %d, %v, want 2, true", r, ok)
	}
	rows, err := SplicedRows(func(ids []int) []float32 {
		out := make([]float32, len(ids)*2)
		for i, id := range ids {
			out[i*2], out[i*2+1] = float32(id), float32(id)
		}
		return out
	}, []int{0, 9, 9, 3, 9, 5}, spans, feats, 2)
	if err != nil || !slices.Equal(rows[1], []float32{10, 11}) || !slices.Equal(rows[3], []float32{3, 3}) || !slices.Equal(rows[4], []float32{30, 31}) {
		t.Fatalf("SplicedRows = %v, %v", rows, err)
	}
	sub := []float32{-1, -1, -1, -1}
	SpliceRange(sub, spans, feats, 2, 2, 4)
	if !slices.Equal(sub, []float32{20, 21, -1, -1}) {
		t.Fatalf("SpliceRange = %v", sub)
	}
	if blks := ResidentBlocks(spans); len(blks) != 2 || blks[0].End != 3 || blks[1].Hash != 22 {
		t.Fatalf("ResidentBlocks = %+v", blks)
	}
	if cl := ResidentClaims(spans); len(cl) != 2 || cl[0].Len != 2 || cl[1].Start != 4 {
		t.Fatalf("ResidentClaims = %+v", cl)
	}
}

func TestGuardsAndGemma4Rows(t *testing.T) {
	if err := CheckImageBlockFitsWindow(4, 5); err == nil {
		t.Fatal("expected sliding-window refusal")
	}
	if err := CheckDeepstack(2, 4, [][]float32{make([]float32, 8)}, 2); err != nil {
		t.Fatalf("CheckDeepstack: %v", err)
	}
	arch := &darch.Architecture{
		Name:       "gemma4",
		HiddenDim:  2,
		EmbedScale: 4,
		Gemma4:     &archparts.Gemma4Params{PadTokenID: 7},
	}
	ple := func(row []float32, tokenID int, dst []float32) {
		dst[0] = row[0] + float32(tokenID)
	}
	rows, err := Gemma4EModelImageRows(arch, 3, ple, func(id int) []float32 {
		return []float32{float32(id), 0, -1}
	}, []int{5, 99}, []float32{2, 3}, []ImageSpan{{Pos: 1, Len: 1}}, 0)
	if err != nil || !slices.Equal(rows[0], []float32{5, 0, -1}) || !slices.Equal(rows[1], []float32{2, 3, 9}) {
		t.Fatalf("Gemma4EModelImageRows = %v, %v", rows, err)
	}
}

func TestUploadPrefillKVSetsFloor(t *testing.T) {
	arch := &darch.Architecture{
		NumLayers:     1,
		NumKVHeads:    1,
		HeadDim:       2,
		SlidingWindow: 2,
	}
	cache := &cpuengine.Cache{}
	cache.Rings = []*cpuengine.Ring{{
		W: 2, Count: 3, Stride: 2, HeadDim: 2,
		K: []float32{9, 10, 5, 6},
		V: []float32{11, 12, 7, 8},
	}}
	slots := kvmgr.NewSlots(1)
	var uploaded int
	err := UploadPrefillKV(arch, cache, nil, slots, func() {}, func(layer, base int, k, v []float32) error {
		uploaded++
		if layer != 0 || base != 1 || len(k) != 4 {
			t.Fatalf("unexpected upload layer=%d base=%d len=%d", layer, base, len(k))
		}
		return nil
	})
	if err != nil || uploaded != 1 || slots.State(0).Floor() != 2 {
		t.Fatalf("UploadPrefillKV err=%v uploaded=%d floor=%d, want nil, 1, 2", err, uploaded, slots.State(0).Floor())
	}
}

// ResumeRows embeds only the rows past from and splices only the images past it, skipping the held ones' feature rows; TowerAhead
// runs the tower only when an image lies past from, and refuses DeepStack sets and rows that do not fit.
func TestResumeRows(t *testing.T) {
	const hidden = 2
	embedN := func(ids []int) []float32 {
		h := make([]float32, len(ids)*hidden)
		for i, id := range ids {
			h[i*hidden], h[i*hidden+1] = float32(id), float32(id)
		}
		return h
	}
	ids := []int{1, 9, 9, 2, 3, 9, 4}
	spans := []ImageSpan{{Pos: 1, Len: 2, Hash: 7}, {Pos: 5, Len: 1, Hash: 8}}
	calls := 0
	rowsOK := []float32{-1, -1, -2, -2, -3, -3}
	tower := func() ([]float32, [][]float32, error) { calls++; return rowsOK, nil, nil }

	feats, ok, err := TowerAhead(spans, 3, len(ids), hidden, tower)
	if err != nil || !ok || calls != 1 {
		t.Fatalf("an image past row 3: ok %v, err %v, %d tower calls; want true, nil, 1", ok, err, calls)
	}
	rows, err := ResumeRows(embedN, ids, spans, 3, hidden, feats)
	if err != nil {
		t.Fatal(err)
	}
	want := [][]float32{{2, 2}, {3, 3}, {-3, -3}, {4, 4}}
	if len(rows) != len(want) {
		t.Fatalf("%d rows, want %d", len(rows), len(want))
	}
	for i := range want {
		if rows[i][0] != want[i][0] || rows[i][1] != want[i][1] {
			t.Errorf("row %d = %v, want %v", i, rows[i], want[i])
		}
	}

	calls = 0
	if feats, ok, err := TowerAhead(spans, 6, len(ids), hidden, tower); feats != nil || !ok || err != nil || calls != 0 {
		t.Errorf("past every image: feats %v, ok %v, err %v, %d tower calls; want nil, true, nil, 0", feats, ok, err, calls)
	}
	if rows, err := ResumeRows(embedN, ids, spans, 6, hidden, nil); err != nil || len(rows) != 1 || rows[0][0] != 4 {
		t.Errorf("past every image: rows %v, err %v; want [[4 4]]", rows, err)
	}
	if _, err := ResumeRows(embedN, ids, spans, 3, hidden, nil); err == nil {
		t.Error("a resume with an image past it and no rows was accepted")
	}
	if _, err := ResumeRows(embedN, ids, spans, 2, hidden, rowsOK); err == nil {
		t.Error("a resume inside an image block was accepted")
	}
	deep := func() ([]float32, [][]float32, error) { return rowsOK, [][]float32{{0}}, nil }
	if _, ok, err := TowerAhead(spans, 3, len(ids), hidden, deep); ok || err != nil {
		t.Errorf("DeepStack sets: ok %v, err %v; want false, nil", ok, err)
	}
	short := func() ([]float32, [][]float32, error) { return rowsOK[:4], nil, nil }
	if _, _, err := TowerAhead(spans, 3, len(ids), hidden, short); err == nil {
		t.Error("rows that do not fit the spans were accepted")
	}

	n := 0
	once := OnceFeatures(func() ([]float32, [][]float32, error) { n++; return nil, nil, nil })
	once()
	once()
	if n != 1 {
		t.Errorf("OnceFeatures ran the tower %d times", n)
	}
}

// PrefillCut prefills in two segments around q, saving between them, and in one segment saving after it when q is not inside the
// rows; a failing segment saves nothing after it.
func TestPrefillCut(t *testing.T) {
	rows := make([][]float32, 10)
	var log []string
	step := func(r [][]float32, pos int) ([]float32, error) {
		log = append(log, fmt.Sprintf("step %d+%d", pos, len(r)))
		return []float32{float32(pos)}, nil
	}
	save := func(q int) { log = append(log, fmt.Sprintf("save %d", q)) }
	if lg, err := PrefillCut(rows, 100, 104, step, save); err != nil || lg[0] != 104 {
		t.Fatalf("logits %v, err %v", lg, err)
	}
	if got := strings.Join(log, ", "); got != "step 100+4, save 104, step 104+6" {
		t.Errorf("a cut inside: %s", got)
	}
	for _, q := range []int{100, 110, 0} {
		log = nil
		if _, err := PrefillCut(rows, 100, q, step, save); err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(log, ", "); got != "step 100+10, save 110" {
			t.Errorf("q %d: %s", q, got)
		}
	}
	log = nil
	fail := func(r [][]float32, pos int) ([]float32, error) { return nil, fmt.Errorf("no") }
	if _, err := PrefillCut(rows, 100, 110, fail, save); err == nil || len(log) != 0 {
		t.Errorf("a failed prefill: err %v, %v", err, log)
	}
}

// TestCheckpointRow: the cut is Keep, moved to an image's start when it falls inside one, and the prompt's end when it is not
// after the resume row and before the end.
func TestCheckpointRow(t *testing.T) {
	spans := []ImageSpan{{Pos: 4, Len: 6}}
	for _, c := range []struct{ keep, from, n, want int }{
		{12, 0, 15, 12}, // Keep itself
		{7, 0, 15, 4},   // inside the image: its start
		{0, 0, 15, 15},  // no Keep: the end
		{15, 0, 15, 15}, // Keep at the end
		{12, 12, 15, 15},
		{7, 5, 15, 15}, // moved to 4, not after the resume row
	} {
		if got := CheckpointRow(c.keep, c.from, c.n, spans); got != c.want {
			t.Errorf("CheckpointRow(keep %d, from %d, n %d) = %d, want %d", c.keep, c.from, c.n, got, c.want)
		}
	}
}

// TestResumeSpans: the spans at or after the resume row keep their absolute positions and take their own rows of feats; a span
// across the row, or a tail with no feats, is an error.
func TestResumeSpans(t *testing.T) {
	spans := []ImageSpan{{Pos: 1, Len: 2}, {Pos: 5, Len: 1}}
	feats := []float32{1, 1, 2, 2, 3, 3} // hidden 2: rows of span 0 (two), then span 1 (one)
	tail, tf, err := ResumeSpans(spans, 4, 2, feats)
	if err != nil || len(tail) != 1 || tail[0].Pos != 5 || !slices.Equal(tf, []float32{3, 3}) {
		t.Fatalf("from 4: tail %v feats %v err %v; want span at 5 with rows [3 3]", tail, tf, err)
	}
	if tail, tf, err := ResumeSpans(spans, 6, 2, nil); err != nil || tail != nil || tf != nil {
		t.Fatalf("from 6: tail %v feats %v err %v; want nothing past it", tail, tf, err)
	}
	if _, _, err := ResumeSpans(spans, 2, 2, feats); err == nil {
		t.Error("from 2, inside the first span: no error")
	}
	if _, _, err := ResumeSpans(spans, 4, 2, nil); err == nil {
		t.Error("a tail span with no feats: no error")
	}
}
