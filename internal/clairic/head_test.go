package clairic

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

type headGolden struct {
	Hidden [][]float32 `json:"hidden"`
	Start  int         `json:"start"`
	Stop   int         `json:"stop"`
	Views  struct {
		QueryPositions  []int   `json:"query_positions"`
		TextRows        []int   `json:"text_rows"`
		TagsRows        []int   `json:"tags_rows"`
		NumberRows      []int   `json:"number_rows"`
		DateRows        []int   `json:"date_rows"`
		TimeRows        []int   `json:"time_rows"`
		EstimateRows    []int   `json:"estimate_rows"`
		NumberListRows  []int   `json:"number_list_rows"`
		DateListRows    []int   `json:"date_list_rows"`
		NumberListItems [][]int `json:"number_list_items"`
		DateListItems   [][]int `json:"date_list_items"`
	} `json:"views"`
	Output struct {
		Null              []float32       `json:"null"`
		Trim              [][][]float32   `json:"trim"`
		Text              [][][]*float32  `json:"text"`
		Tags              [][][]float32   `json:"tags"`
		Number            [][]float32     `json:"number"`
		NumberGroups      [][][]float32   `json:"number_groups"`
		NumberCopy        [][][]*float32  `json:"number_copy"`
		NumberCopyGate    []float32       `json:"number_copy_gate"`
		Date              [][]float32     `json:"date"`
		Time              [][]float32     `json:"time"`
		Estimate          [][]float32     `json:"estimate"`
		EstimateOffset    [][]float32     `json:"estimate_offset"`
		EstimateOverflow  [][]float32     `json:"estimate_overflow"`
		EstimateNumberRaw [][]float32     `json:"estimate_number_raw"`
		EstimateNumber    [][]float32     `json:"estimate_number"`
		EstimateGate      []float32       `json:"estimate_gate"`
		NumberListEnd     [][]float32     `json:"number_list_end"`
		NumberList        [][][]float32   `json:"number_list"`
		NumberListGroups  [][][][]float32 `json:"number_list_groups"`
		DateListEnd       [][]float32     `json:"date_list_end"`
		DateList          [][][]float32   `json:"date_list"`
	} `json:"output"`
	SlotFieldQueries []int         `json:"slot_field_queries"`
	SlotKinds        []int         `json:"slot_kinds"`
	SlotPositions    [][]int       `json:"slot_positions"`
	SlotStates       [][][]float32 `json:"slot_states"`
	Decoded          struct {
		NumberNoGroups struct {
			Value      float64 `json:"value"`
			Confidence float64 `json:"confidence"`
		} `json:"number_no_groups"`
		NumberWithGroups *struct {
			Value      float64 `json:"value"`
			Confidence float64 `json:"confidence"`
		} `json:"number_with_groups"`
		Date struct {
			Value      string  `json:"value"`
			Confidence float64 `json:"confidence"`
		} `json:"date"`
		Time struct {
			Value      string  `json:"value"`
			Confidence float64 `json:"confidence"`
		} `json:"time"`
	} `json:"decoded"`
}

func assertClose1D(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d", name, len(got), len(want))
	}
	maxDiff := 0.0
	for i := range want {
		if math.IsInf(float64(want[i]), -1) && math.IsInf(float64(got[i]), -1) {
			continue
		}
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > tol {
		t.Errorf("%s: max abs diff %.3e > %.3e", name, maxDiff, tol)
	} else {
		t.Logf("%s: max abs diff %.3e", name, maxDiff)
	}
}

func assertClose2D(t *testing.T, name string, got, want [][]float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: outer len %d, want %d", name, len(got), len(want))
	}
	maxDiff := 0.0
	for i := range want {
		if len(got[i]) != len(want[i]) {
			t.Fatalf("%s[%d]: len %d, want %d", name, i, len(got[i]), len(want[i]))
		}
		for j := range want[i] {
			if math.IsInf(float64(want[i][j]), -1) && math.IsInf(float64(got[i][j]), -1) {
				continue
			}
			d := math.Abs(float64(got[i][j]) - float64(want[i][j]))
			if d > maxDiff {
				maxDiff = d
			}
		}
	}
	if maxDiff > tol {
		t.Errorf("%s: max abs diff %.3e > %.3e", name, maxDiff, tol)
	} else {
		t.Logf("%s: max abs diff %.3e", name, maxDiff)
	}
}

func assertClose3D(t *testing.T, name string, got, want [][][]float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: dim0 %d, want %d", name, len(got), len(want))
	}
	maxDiff := 0.0
	for i := range want {
		if len(got[i]) != len(want[i]) {
			t.Fatalf("%s[%d]: dim1 %d, want %d", name, i, len(got[i]), len(want[i]))
		}
		for j := range want[i] {
			if len(got[i][j]) != len(want[i][j]) {
				t.Fatalf("%s[%d][%d]: dim2 %d, want %d", name, i, j, len(got[i][j]), len(want[i][j]))
			}
			for k := range want[i][j] {
				if math.IsInf(float64(want[i][j][k]), -1) && math.IsInf(float64(got[i][j][k]), -1) {
					continue
				}
				d := math.Abs(float64(got[i][j][k]) - float64(want[i][j][k]))
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
	}
	if maxDiff > tol {
		t.Errorf("%s: max abs diff %.3e > %.3e", name, maxDiff, tol)
	} else {
		t.Logf("%s: max abs diff %.3e", name, maxDiff)
	}
}

func assertClose3DNullable(t *testing.T, name string, got [][][]float32, want [][][]*float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: dim0 %d, want %d", name, len(got), len(want))
	}
	maxDiff := 0.0
	for i := range want {
		for j := range want[i] {
			for k, wp := range want[i][j] {
				if wp == nil {
					if !math.IsInf(float64(got[i][j][k]), -1) {
						t.Fatalf("%s[%d][%d][%d] = %v, want -Inf", name, i, j, k, got[i][j][k])
					}
					continue
				}
				d := math.Abs(float64(got[i][j][k]) - float64(*wp))
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
	}
	if maxDiff > tol {
		t.Errorf("%s: max abs diff %.3e > %.3e", name, maxDiff, tol)
	} else {
		t.Logf("%s: max abs diff %.3e", name, maxDiff)
	}
}

func TestHead_matchesPyTorchGolden(t *testing.T) {
	dir := filepath.Join("testdata", "tiny-head")
	if !IsClairicDir(dir) {
		t.Fatalf("IsClairicDir(%q) = false", dir)
	}
	h, err := LoadHead(dir)
	if err != nil {
		t.Fatalf("LoadHead: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join("testdata", "tiny_head_golden.json"))
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g headGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("unmarshal golden: %v", err)
	}
	v := Views{
		QueryPositions:  g.Views.QueryPositions,
		TextRows:        g.Views.TextRows,
		TagsRows:        g.Views.TagsRows,
		NumberRows:      g.Views.NumberRows,
		DateRows:        g.Views.DateRows,
		TimeRows:        g.Views.TimeRows,
		EstimateRows:    g.Views.EstimateRows,
		NumberListRows:  g.Views.NumberListRows,
		DateListRows:    g.Views.DateListRows,
		NumberListItems: g.Views.NumberListItems,
		DateListItems:   g.Views.DateListItems,
	}
	out, err := h.ForwardStates(g.Hidden, g.Start, g.Stop, v)
	if err != nil {
		t.Fatalf("ForwardStates: %v", err)
	}

	const tol = 1e-5
	assertClose1D(t, "null", out.Null, g.Output.Null, tol)
	assertClose3DNullable(t, "text", out.Text, g.Output.Text, tol)
	assertClose2D(t, "number", out.Number, g.Output.Number, tol)
	assertClose3DNullable(t, "number_copy", out.NumberCopy, g.Output.NumberCopy, tol)
	assertClose1D(t, "number_copy_gate", out.NumberCopyGate, g.Output.NumberCopyGate, tol)
	assertClose2D(t, "date", out.Date, g.Output.Date, tol)
	assertClose2D(t, "time", out.Time, g.Output.Time, tol)
	assertClose2D(t, "estimate", out.Estimate, g.Output.Estimate, tol)
	assertClose2D(t, "estimate_offset", out.EstimateOffset, g.Output.EstimateOffset, tol)
	assertClose2D(t, "estimate_number_raw", out.EstimateNumberRaw, g.Output.EstimateNumberRaw, tol)
	assertClose2D(t, "estimate_number", out.EstimateNumber, g.Output.EstimateNumber, tol)
	assertClose1D(t, "estimate_gate", out.EstimateGate, g.Output.EstimateGate, tol)
	assertClose2D(t, "number_list_end", out.NumberListEnd, g.Output.NumberListEnd, tol)
	assertClose3D(t, "number_list", out.NumberList, g.Output.NumberList, tol)
	assertClose2D(t, "date_list_end", out.DateListEnd, g.Output.DateListEnd, tol)
	assertClose3D(t, "date_list", out.DateList, g.Output.DateList, tol)

	// Trim [T][2][8]
	trimGot := make([][][]float32, len(out.Trim))
	for i := range out.Trim {
		trimGot[i] = [][]float32{out.Trim[i][0][:], out.Trim[i][1][:]}
	}
	assertClose3D(t, "trim", trimGot, g.Output.Trim, tol)

	// Tags [N][T][3]
	tagsGot := make([][][]float32, len(out.Tags))
	for i := range out.Tags {
		tagsGot[i] = make([][]float32, len(out.Tags[i]))
		for j := range out.Tags[i] {
			tagsGot[i][j] = out.Tags[i][j][:]
		}
	}
	assertClose3D(t, "tags", tagsGot, g.Output.Tags, tol)

	// EstimateOverflow [N][2]
	ovGot := make([][]float32, len(out.EstimateOverflow))
	for i := range out.EstimateOverflow {
		ovGot[i] = out.EstimateOverflow[i][:]
	}
	assertClose2D(t, "estimate_overflow", ovGot, g.Output.EstimateOverflow, tol)

	if len(out.NumberGroups) > 0 {
		ngGot := make([][][]float32, len(out.NumberGroups))
		for i := range out.NumberGroups {
			ngGot[i] = make([][]float32, NumberGroups)
			for gr := range NumberGroups {
				ngGot[i][gr] = out.NumberGroups[i][gr][:]
			}
		}
		assertClose3D(t, "number_groups", ngGot, g.Output.NumberGroups, tol)
	}

	// AnswerSlotStates
	slots, err := h.AnswerSlotStates(g.Hidden, g.SlotFieldQueries, g.SlotKinds, g.SlotPositions, g.Stop)
	if err != nil {
		t.Fatalf("AnswerSlotStates: %v", err)
	}
	assertClose3D(t, "answer_slot_states", slots, g.SlotStates, tol)

	// Decoders
	numNoGrp := DecodeNumber(out.Number[0], nil, nil)
	if math.Abs(numNoGrp.Value-g.Decoded.NumberNoGroups.Value) > 1e-18 || math.Abs(numNoGrp.Confidence-g.Decoded.NumberNoGroups.Confidence) > 1e-8 {
		t.Errorf("DecodeNumber(no groups) = (%v, %v), want (%v, %v)", numNoGrp.Value, numNoGrp.Confidence, g.Decoded.NumberNoGroups.Value, g.Decoded.NumberNoGroups.Confidence)
	}
	if len(out.NumberGroups) > 0 && g.Decoded.NumberWithGroups != nil {
		numGrp := DecodeNumber(out.Number[0], nil, &out.NumberGroups[0])
		if math.Abs(numGrp.Value-g.Decoded.NumberWithGroups.Value) > 1e-18 || math.Abs(numGrp.Confidence-g.Decoded.NumberWithGroups.Confidence) > 1e-6 {
			t.Errorf("DecodeNumber(groups) = (%v, %v), want (%v, %v)", numGrp.Value, numGrp.Confidence, g.Decoded.NumberWithGroups.Value, g.Decoded.NumberWithGroups.Confidence)
		}
	}
	gotDate, gotDateConf := DecodeDate(out.Date[0])
	if gotDate != g.Decoded.Date.Value || math.Abs(gotDateConf-g.Decoded.Date.Confidence) > 1e-7 {
		t.Errorf("DecodeDate = (%q, %v), want (%q, %v)", gotDate, gotDateConf, g.Decoded.Date.Value, g.Decoded.Date.Confidence)
	}
	gotTime, gotTimeConf := DecodeTime(out.Time[0])
	if gotTime != g.Decoded.Time.Value || math.Abs(gotTimeConf-g.Decoded.Time.Confidence) > 1e-7 {
		t.Errorf("DecodeTime = (%q, %v), want (%q, %v)", gotTime, gotTimeConf, g.Decoded.Time.Value, g.Decoded.Time.Confidence)
	}
}
