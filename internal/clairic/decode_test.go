package clairic

import (
	"math"
	"slices"
	"strings"
	"testing"
)

type runeTok struct{}

func (runeTok) Encode(text string, _ bool) ([]int, error) {
	if text == "" {
		return nil, nil
	}
	out := make([]int, 0, len(text))
	for _, r := range text {
		out = append(out, int(r))
	}
	return out, nil
}

func (runeTok) Decode(ids []int) (string, error) {
	var b strings.Builder
	for _, id := range ids {
		b.WriteRune(rune(id))
	}
	return b.String(), nil
}

func TestDecodeTextSpanAndTagSpans(t *testing.T) {
	text := "Invoice #42 Total: $12.50"
	tok := runeTok{}
	_, offsets := encodeWithOffsets(tok, text)
	nt := len(offsets)

	// Point to "Invoice" (0..6, length index 6).
	scores := make([][]float32, nt)
	for i := range nt {
		scores[i] = make([]float32, MaxSpan)
		for l := range MaxSpan {
			scores[i][l] = -50
		}
	}
	scores[0][6] = 10
	got, sp, conf := DecodeTextSpan(scores, nil, text, offsets)
	if got != "Invoice" || sp != [2]int{0, 7} || conf < 0.99 {
		t.Fatalf("DecodeTextSpan = (%q, %v, %.4f), want (\"Invoice\", [0 7], >0.99)", got, sp, conf)
	}

	// BIO tags selecting "#42" (8..10) and "$12.50" (19..24).
	tags := make([][3]float32, nt)
	for i := range nt {
		tags[i] = [3]float32{5, -5, -5}
	}
	tags[8] = [3]float32{-5, 5, -5}
	tags[9] = [3]float32{-5, -5, 5}
	tags[10] = [3]float32{-5, -5, 5}
	tags[19] = [3]float32{-5, 5, -5}
	for i := 20; i <= 24; i++ {
		tags[i] = [3]float32{-5, -5, 5}
	}
	vals, spans, tconf := DecodeTagSpans(tags, nil, text, offsets)
	wantVals := []string{"#42", "$12.50"}
	if !slices.Equal(vals, wantVals) || len(spans) != 2 || tconf < 0.9 {
		t.Fatalf("DecodeTagSpans = (%v, %v, %.4f), want %v", vals, spans, tconf, wantVals)
	}
}

func TestDecodeEstimate_linearAndLog(t *testing.T) {
	logits := make([]float32, 16)
	offsets := make([]float32, 16)
	for i := range logits {
		logits[i] = -20
	}
	logits[8] = 10 // bin 8 of 16, center = (8 + 0.5)/16 = 0.53125
	est := DecodeEstimate(logits, offsets, [2]float32{-5, -5}, 0, 100, "linear", 0)
	if math.Abs(est.Mean-53.125) > 0.05 || math.Abs(est.Median-53.125) > 0.5 {
		t.Fatalf("DecodeEstimate linear = %+v, want ~53.125", est)
	}
	if est.PBelow > 0.02 || est.PAbove > 0.02 {
		t.Fatalf("unexpected overflow probs: below=%v above=%v", est.PBelow, est.PAbove)
	}
}

func TestEncodePrompt_viewsAndOffsets(t *testing.T) {
	dec := 2
	fields := map[string]FieldSpec{
		"vendor": {Type: "text", Instructions: "Vendor name"},
		"total":  {Type: "number", Decimals: &dec, Unit: "USD"},
		"date":   {Type: "date"},
		"items":  {Type: "number", Instructions: "Count"},
	}
	names := []string{"vendor", "total", "date"}
	ep, err := EncodePrompt(runeTok{}, "Acme Corp total 42.00 on 2026-12-21", names, fields, "2026-12-21", nil, 4096, false)
	if err != nil {
		t.Fatalf("EncodePrompt: %v", err)
	}
	if ep.Truncated {
		t.Fatal("unexpected truncation")
	}
	if len(ep.Views.QueryPositions) != 3 || len(ep.Views.TextRows) != 1 || len(ep.Views.NumberRows) != 1 || len(ep.Views.DateRows) != 1 {
		t.Fatalf("unexpected views: %+v", ep.Views)
	}
	if ep.InputStop <= ep.InputStart || ep.InputStop > len(ep.InputIDs) {
		t.Fatalf("bad input bounds [%d, %d) for len %d", ep.InputStart, ep.InputStop, len(ep.InputIDs))
	}
}

func TestDecodeNumber_withGroups(t *testing.T) {
	logits := make([]float32, NumberWidth)
	// Sign = positive (0), exponent = 10^2 (class = 2 - (-12) + 1 = 15), digits = 123000000000 -> 123.
	logits[0] = 5
	logits[2+15] = 10
	for s := range NumberDigits {
		for d := range 10 {
			logits[2+ExponentClasses+s*10+d] = -5
		}
	}
	logits[2+ExponentClasses+0*10+1] = 5
	logits[2+ExponentClasses+1*10+2] = 5
	logits[2+ExponentClasses+2*10+3] = 5
	for s := 3; s < NumberDigits; s++ {
		logits[2+ExponentClasses+s*10+0] = 5
	}

	var groups [NumberGroups][GroupClasses]float32
	// Group index 0 (g = 0 - (-4) = 4) covers 10^2, 10^1, 10^0 -> push 456 strongly above the 3x10 digit prior.
	groups[4][456] = 40

	res := DecodeNumber(logits, nil, &groups)
	if !res.IsInt || res.IntValue != 456 {
		t.Fatalf("DecodeNumber with group override = %+v, want 456", res)
	}
}

func TestCopiedNumber_copiesPrintedNumeral(t *testing.T) {
	text := "Q3 revenue was $482.5 million in fiscal year 2026."
	_, offsets := encodeWithOffsets(runeTok{}, text)
	scores := make([][]float32, len(offsets))
	for i := range scores {
		scores[i] = make([]float32, MaxSpan)
		for l := range MaxSpan {
			scores[i][l] = -50
		}
	}
	// Point to "482.5" starting at rune 16, len 5 (index 4).
	scores[16][4] = 10
	numLogits := make([]float32, NumberWidth)
	numLogits[0] = 5     // positive
	numLogits[2+15] = 10 // exponent 10^2 (class = 2 - (-12) + 1 = 15)

	dec := 1
	copied, sp, ok := CopiedNumber(scores, 4.0, numLogits, text, offsets, &dec, 482.0)
	if !ok {
		t.Fatal("CopiedNumber returned ok=false, want true")
	}
	if copied.IsInt || math.Abs(copied.Value-482.5) > 1e-9 || sp != [2]int{16, 21} {
		t.Fatalf("CopiedNumber = (%+v, %v), want (482.5, [16 21])", copied, sp)
	}
}

func TestDecodeSpelledAnswer(t *testing.T) {
	tok := runeTok{}
	ids, _ := tok.Encode("Acme Corp\nignored", false)
	lps := make([]float64, len(ids))
	for i := range lps {
		lps[i] = -0.05
	}
	endIDs, _ := tok.Encode("\n", false)
	got, conf := DecodeSpelledAnswer(tok, ids, lps, endIDs[0])
	if got != "Acme Corp" || conf < 0.9 {
		t.Fatalf("DecodeSpelledAnswer = (%q, %.4f), want (\"Acme Corp\", >0.9)", got, conf)
	}
}

func TestEncodePrompt_evidenceAnswerSlots(t *testing.T) {
	fields := map[string]FieldSpec{
		"vendor": {Type: "text", Instructions: "Vendor"},
		"total":  {Type: "number"},
	}
	ep, err := EncodePrompt(runeTok{}, "Acme $10", []string{"vendor", "total"}, fields, "", nil, 4096, true)
	if err != nil {
		t.Fatalf("EncodePrompt(answerSlots=true): %v", err)
	}
	if len(ep.Fields[0].AnswerSlots) != 80 || len(ep.Fields[1].AnswerSlots) != 32 {
		t.Fatalf("unexpected answer slot counts: text=%d number=%d", len(ep.Fields[0].AnswerSlots), len(ep.Fields[1].AnswerSlots))
	}
}
