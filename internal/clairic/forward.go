package clairic

import (
	"fmt"
	"math"
)

// Views indexes the field queries and list item positions within a prompt's hidden states.
type Views struct {
	QueryPositions  []int
	TextRows        []int
	TagsRows        []int
	NumberRows      []int
	DateRows        []int
	TimeRows        []int
	EstimateRows    []int
	NumberListRows  []int
	DateListRows    []int
	NumberListItems [][]int // [len(NumberListRows)][ListSlots]
	DateListItems   [][]int // [len(DateListRows)][ListSlots]
}

// HeadOutput holds raw logits produced by Head.ForwardStates.
type HeadOutput struct {
	Null              []float32
	Trim              [][2][TrimClasses]float32
	Text              [][][]float32
	Tags              [][][3]float32
	Number            [][]float32
	NumberGroups      [][NumberGroups][GroupClasses]float32
	NumberCopy        [][][]float32
	NumberCopyGate    []float32
	Date              [][]float32
	Time              [][]float32
	Estimate          [][]float32
	EstimateOffset    [][]float32
	EstimateOverflow  [][2]float32
	EstimateNumberRaw [][]float32
	EstimateNumber    [][]float32
	EstimateGate      []float32
	NumberListEnd     [][]float32
	NumberList        [][][]float32
	NumberListGroups  [][][NumberGroups][GroupClasses]float32
	DateListEnd       [][]float32
	DateList          [][][]float32
}

// ForwardStates runs the Clairic head over backbone post-final-norm hidden states [seqLen][HiddenSize].
// start..stop bounds the input evidence token slice (exclusive of stop).
func (h *Head) ForwardStates(hidden [][]float32, start, stop int, v Views) (*HeadOutput, error) {
	if start < 0 || stop < start || stop > len(hidden) {
		return nil, fmt.Errorf("clairic: invalid evidence bounds [%d, %d) for seqLen %d", start, stop, len(hidden))
	}
	if len(v.QueryPositions) == 0 {
		return nil, fmt.Errorf("clairic: empty QueryPositions")
	}
	if h.Cfg.Readout != "lexical" {
		return nil, fmt.Errorf("clairic: linear readout not yet implemented")
	}
	return h.forwardLexical(hidden, start, stop, v)
}

func (h *Head) buildRouteInputs(v Views) ([]int, []int) {
	positions := make([]int, 0, len(v.QueryPositions)+len(v.NumberListItems)*ListSlots+len(v.DateListItems)*ListSlots)
	positions = append(positions, v.QueryPositions...)
	for _, row := range v.NumberListItems {
		positions = append(positions, row...)
	}
	for _, row := range v.DateListItems {
		positions = append(positions, row...)
	}
	kinds := make([]int, len(positions))
	kindRows := [8][]int{
		v.TextRows, v.TagsRows, v.NumberRows, v.DateRows,
		v.TimeRows, v.EstimateRows, v.NumberListRows, v.DateListRows,
	}
	for k, rows := range kindRows {
		for _, r := range rows {
			kinds[r] = k
		}
	}
	off := len(v.QueryPositions)
	for _, row := range v.NumberListItems {
		for range row {
			kinds[off] = len(RouteKinds)
			off++
		}
	}
	for _, row := range v.DateListItems {
		for range row {
			kinds[off] = len(RouteKinds) + 1
			off++
		}
	}
	return positions, kinds
}

func (h *Head) route(hidden [][]float32, positions, kinds []int, stop int) (gated, routed [][]float32) {
	hs, rw := h.Cfg.HiddenSize, h.Cfg.RouteWidth
	n := len(positions)
	qNorm := make([][]float32, n)
	qNormBuf := make([]float32, n*hs)
	for i, pos := range positions {
		qNorm[i] = qNormBuf[i*hs : (i+1)*hs]
		applyLayerNorm(qNorm[i], hidden[pos], h.norm)
	}
	queries := applyLinearBatch(qNorm, h.routeIn)
	for i, k := range kinds {
		emb := h.kindEmbedding[k*rw : (k+1)*rw]
		for j := range rw {
			queries[i][j] += emb[j]
		}
	}
	mem := h.encodeMemory(hidden[:stop])
	for _, layer := range h.routeLayers {
		queries = routeLayerForward(queries, mem, layer, h.Cfg.RouteHeads, nil)
	}
	routed = make([][]float32, n)
	routedBuf := make([]float32, n*rw)
	for i := range n {
		routed[i] = routedBuf[i*rw : (i+1)*rw]
		applyLayerNorm(routed[i], queries[i], h.routeNorm)
	}
	gated = applyLinearBatch(routed, h.routeOut)
	gate := sigmoidf(h.routeGate)
	for i := range n {
		for j := range hs {
			gated[i][j] *= gate
		}
	}
	return gated, routed
}

func (h *Head) encodeMemory(prefix [][]float32) [][]float32 {
	hs := h.Cfg.HiddenSize
	normed := make([][]float32, len(prefix))
	buf := make([]float32, len(prefix)*hs)
	for i, row := range prefix {
		normed[i] = buf[i*hs : (i+1)*hs]
		applyLayerNorm(normed[i], row, h.tokenNorm)
	}
	return applyLinearBatch(normed, h.memoryIn)
}

func (h *Head) forwardLexical(hidden [][]float32, start, stop int, v Views) (*HeadOutput, error) {
	hs := h.Cfg.HiddenSize
	positions, kinds := h.buildRouteInputs(v)
	for _, pos := range positions {
		if pos < 0 || pos >= len(hidden) {
			return nil, fmt.Errorf("clairic: position %d out of range [0, %d)", pos, len(hidden))
		}
	}
	gated, routed := h.route(hidden, positions, kinds, stop)
	n := len(positions)
	raw := make([][]float32, n)
	states := make([][]float32, n)
	stateBuf := make([]float32, n*hs)
	for i, pos := range positions {
		raw[i] = hidden[pos]
		st := stateBuf[i*hs : (i+1)*hs]
		applyLayerNorm(st, raw[i], h.norm)
		for j := range hs {
			st[j] += gated[i][j]
		}
		states[i] = st
	}
	count := len(v.QueryPositions)
	fieldStates, fieldRaw, fieldRouted := states[:count], raw[:count], routed[:count]

	out := &HeadOutput{Null: make([]float32, count)}
	var scalar [1]float32
	for i := range count {
		applyLinear(scalar[:], fieldStates[i], h.null)
		out.Null[i] = scalar[0]
	}

	h.evalSpanHeads(hidden[start:stop], fieldStates, v, out)
	h.evalTypedHeads(fieldRaw, fieldStates, fieldRouted, v, out)
	h.evalEstimateHeads(fieldRaw, fieldStates, fieldRouted, v, out)
	h.evalListHeads(raw[count:], states[count:], routed[count:], v, out)
	return out, nil
}

func (h *Head) evalSpanHeads(evidence, fieldStates [][]float32, v Views, out *HeadOutput) {
	pointed := h.Cfg.NumberPointer && len(v.NumberRows) > 0
	if len(v.TextRows) == 0 && len(v.TagsRows) == 0 && !pointed {
		return
	}
	hs, pw := h.Cfg.HiddenSize, h.Cfg.PointerWidth
	tokens := make([][]float32, len(evidence))
	tokBuf := make([]float32, len(evidence)*hs)
	for i, row := range evidence {
		tokens[i] = tokBuf[i*hs : (i+1)*hs]
		applyLayerNorm(tokens[i], row, h.tokenNorm)
	}
	if h.Cfg.SpanTrim && (len(v.TextRows) > 0 || len(v.TagsRows) > 0) {
		out.Trim = make([][2][TrimClasses]float32, len(tokens))
		tmp := make([]float32, 2*TrimClasses)
		for i, tok := range tokens {
			applyLinear(tmp, tok, h.trim)
			copy(out.Trim[i][0][:], tmp[:TrimClasses])
			copy(out.Trim[i][1][:], tmp[TrimClasses:])
		}
	}
	var spanKeys [][]float32
	if pointed || len(v.TextRows) > 0 {
		spanKeys = applyLinearBatch(tokens, h.spanKey)
	}
	if pointed {
		numStates := gatherRows(fieldStates, v.NumberRows)
		out.NumberCopy = spanScores(applyLinearBatch(numStates, h.copyQuery), spanKeys, pw, h.lengthBias)
		out.NumberCopyGate = make([]float32, len(numStates))
		var g [1]float32
		for i, s := range numStates {
			applyLinear(g[:], s, h.copyGate)
			out.NumberCopyGate[i] = g[0]
		}
	}
	if len(v.TextRows) > 0 {
		txtStates := gatherRows(fieldStates, v.TextRows)
		out.Text = spanScores(applyLinearBatch(txtStates, h.spanQuery), spanKeys, pw, h.lengthBias)
	}
	if len(v.TagsRows) > 0 {
		tagStates := gatherRows(fieldStates, v.TagsRows)
		tq := applyLinearBatch(tagStates, h.tagQuery)
		tk := applyLinearBatch(tokens, h.tagKey)
		scale := float32(1.0 / math.Sqrt(float64(pw)))
		out.Tags = make([][][3]float32, len(tq))
		for qi, q := range tq {
			qb, qiVec := q[:pw], q[pw:2*pw]
			row := make([][3]float32, len(tk))
			for ti, k := range tk {
				row[ti][1] = dotF32(qb, k)*scale + h.tagBias[0]
				row[ti][2] = dotF32(qiVec, k)*scale + h.tagBias[1]
			}
			out.Tags[qi] = row
		}
	}
}

func (h *Head) evalTypedHeads(fieldRaw, fieldStates, fieldRouted [][]float32, v Views, out *HeadOutput) {
	if len(v.NumberRows) > 0 {
		out.Number = make([][]float32, len(v.NumberRows))
		for i, r := range v.NumberRows {
			out.Number[i], _, _ = h.typedRow(fieldRaw[r], fieldStates[r], fieldRouted[r])
		}
		if h.Cfg.NumberGroups {
			out.NumberGroups = make([][NumberGroups][GroupClasses]float32, len(v.NumberRows))
			for i, r := range v.NumberRows {
				out.NumberGroups[i] = h.groupScoresRow(fieldStates[r])
			}
		}
	}
	if len(v.DateRows) > 0 {
		out.Date = make([][]float32, len(v.DateRows))
		for i, r := range v.DateRows {
			_, out.Date[i], _ = h.typedRow(fieldRaw[r], fieldStates[r], fieldRouted[r])
		}
	}
	if len(v.TimeRows) > 0 {
		out.Time = make([][]float32, len(v.TimeRows))
		for i, r := range v.TimeRows {
			_, _, out.Time[i] = h.typedRow(fieldRaw[r], fieldStates[r], fieldRouted[r])
		}
	}
}

func (h *Head) evalEstimateHeads(fieldRaw, fieldStates, fieldRouted [][]float32, v Views, out *HeadOutput) {
	n := len(v.EstimateRows)
	if n == 0 {
		return
	}
	estStates := gatherRows(fieldStates, v.EstimateRows)
	out.Estimate = applyLinearBatch(estStates, h.bins)
	out.EstimateOffset = applyLinearBatch(estStates, h.offset)
	out.EstimateOverflow = make([][2]float32, n)
	var ov [2]float32
	for i, s := range estStates {
		applyLinear(ov[:], s, h.overflow)
		out.EstimateOverflow[i] = ov
	}
	if !h.Cfg.EstimateLexical {
		return
	}
	out.EstimateNumberRaw = make([][]float32, n)
	out.EstimateNumber = make([][]float32, n)
	out.EstimateGate = make([]float32, n)
	spread := make([]float32, 1+LexicalDigits)
	var g [1]float32
	for i, r := range v.EstimateRows {
		numLogits, _, _ := h.typedRow(fieldRaw[r], fieldStates[r], fieldRouted[r])
		out.EstimateNumberRaw[i] = numLogits
		applyLinear(spread, fieldStates[r], h.estimateSpread)
		out.EstimateNumber[i] = temperNumber(numLogits, spread)
		applyLinear(g[:], fieldStates[r], h.estimateGate)
		out.EstimateGate[i] = g[0]
	}
}

func (h *Head) evalListHeads(itemRaw, itemStates, itemRouted [][]float32, v Views, out *HeadOutput) {
	off := 0
	var endBuf [1]float32
	if len(v.NumberListRows) > 0 {
		n := len(v.NumberListItems)
		out.NumberListEnd = make([][]float32, n)
		out.NumberList = make([][][]float32, n)
		if h.Cfg.NumberGroups {
			out.NumberListGroups = make([][][NumberGroups][GroupClasses]float32, n)
		}
		for i, slots := range v.NumberListItems {
			m := len(slots)
			out.NumberListEnd[i] = make([]float32, m)
			out.NumberList[i] = make([][]float32, m)
			if h.Cfg.NumberGroups {
				out.NumberListGroups[i] = make([][NumberGroups][GroupClasses]float32, m)
			}
			for j := range m {
				applyLinear(endBuf[:], itemStates[off], h.itemEnd)
				out.NumberListEnd[i][j] = endBuf[0]
				out.NumberList[i][j], _, _ = h.typedRow(itemRaw[off], itemStates[off], itemRouted[off])
				if h.Cfg.NumberGroups {
					out.NumberListGroups[i][j] = h.groupScoresRow(itemStates[off])
				}
				off++
			}
		}
	}
	if len(v.DateListRows) > 0 {
		n := len(v.DateListItems)
		out.DateListEnd = make([][]float32, n)
		out.DateList = make([][][]float32, n)
		for i, slots := range v.DateListItems {
			m := len(slots)
			out.DateListEnd[i] = make([]float32, m)
			out.DateList[i] = make([][]float32, m)
			for j := range m {
				applyLinear(endBuf[:], itemStates[off], h.itemEnd)
				out.DateListEnd[i][j] = endBuf[0]
				_, out.DateList[i][j], _ = h.typedRow(itemRaw[off], itemStates[off], itemRouted[off])
				off++
			}
		}
	}
}

func (h *Head) typedRow(raw, state, routed []float32) (numOut, dateOut, timeOut []float32) {
	hs, sr := h.Cfg.HiddenSize, h.Cfg.SlotRank
	unit := make([]float32, hs)
	copy(unit, raw)
	normalizeUnitInPlace(unit)

	maxLog := float32(math.Log(100.0))
	s0 := float32(math.Exp(float64(min(h.lexicalScale[0], maxLog))))
	s1 := float32(math.Exp(float64(min(h.lexicalScale[1], maxLog))))
	s2 := float32(math.Exp(float64(min(h.lexicalScale[2], maxLog))))

	down := make([]float32, (DigitSlots+2)*sr)
	applyLinear(down, raw, h.slotDown)

	res := make([]float32, DigitSlots*10+12+2)
	applyLinear(res, routed, h.slotResidual)
	rg := sigmoidf(h.residualGate)
	for i := range res {
		res[i] *= rg
	}

	var digitPrior [10]float32
	for d := range 10 {
		digitPrior[d] = s0 * dotF32(unit, h.digitRows[d*hs:(d+1)*hs])
	}
	var digits [DigitSlots][10]float32
	for s := range DigitSlots {
		dVec := down[s*sr : (s+1)*sr]
		upBase := s * sr * 10
		resBase := s * 10
		for d := range 10 {
			var acc float64
			for r := range sr {
				acc += float64(dVec[r]) * float64(h.slotUp[upBase+r*10+d])
			}
			digits[s][d] = digitPrior[d] + float32(acc) + res[resBase+d]
		}
	}

	var months [12]float32
	mVec := down[DigitSlots*sr : (DigitSlots+1)*sr]
	mRes := res[DigitSlots*10 : DigitSlots*10+12]
	for m := range 12 {
		var acc float64
		for r := range sr {
			acc += float64(mVec[r]) * float64(h.monthUp[r*12+m])
		}
		months[m] = s1*dotF32(unit, h.monthRows[m*hs:(m+1)*hs]) + float32(acc) + mRes[m]
	}

	var signs [2]float32
	sgVec := down[(DigitSlots+1)*sr : (DigitSlots+2)*sr]
	sgRes := res[DigitSlots*10+12:]
	for sg := range 2 {
		var acc float64
		for r := range sr {
			acc += float64(sgVec[r]) * float64(h.signUp[r*2+sg])
		}
		signs[sg] = s2*dotF32(unit, h.signRows[sg*hs:(sg+1)*hs]) + float32(acc) + sgRes[sg]
	}

	numOut = make([]float32, NumberWidth)
	copy(numOut[:2], signs[:])
	applyLinear(numOut[2:2+ExponentClasses], state, h.exponent)
	for s := range NumberDigits {
		copy(numOut[2+ExponentClasses+s*10:], digits[s][:])
	}

	dateOut = make([]float32, DateWidth)
	var yrSlots [YearDigits][]float32
	for p := range YearDigits {
		yrSlots[p] = digits[YearSlot+p][:]
		copy(dateOut[p*10:(p+1)*10], yrSlots[p])
	}
	composeYears(dateOut[YearDigits*10:YearDigits*10+YearClasses], yrSlots)
	copy(dateOut[YearDigits*10+YearClasses:], months[:])
	composeTwoDigits(dateOut[YearDigits*10+YearClasses+12:], digits[DaySlot][:], digits[DaySlot+1][:], 1, 31)

	timeOut = make([]float32, TimeWidth)
	composeTwoDigits(timeOut[:24], digits[HourSlot][:], digits[HourSlot+1][:], 0, 23)
	composeTwoDigits(timeOut[24:84], digits[MinuteSlot][:], digits[MinuteSlot+1][:], 0, 59)
	composeTwoDigits(timeOut[84:144], digits[SecondSlot][:], digits[SecondSlot+1][:], 0, 59)
	return numOut, dateOut, timeOut
}

func (h *Head) groupScoresRow(state []float32) [NumberGroups][GroupClasses]float32 {
	mid := make([]float32, GroupRank)
	applyLinear(mid, state, h.numberGroupDown)
	for i, v := range mid {
		mid[i] = geluExact(v)
	}
	flat := make([]float32, NumberGroups*GroupClasses)
	applyLinear(flat, mid, h.numberGroupUp)
	var out [NumberGroups][GroupClasses]float32
	for g := range NumberGroups {
		copy(out[g][:], flat[g*GroupClasses:(g+1)*GroupClasses])
	}
	return out
}

// AnswerSlotStates routes answer-slot hidden states against the evidence prefix [0, stop).
// positions[f] holds the slot token positions for field f (variable length per field).
func (h *Head) AnswerSlotStates(hidden [][]float32, fieldQueries, kinds []int, positions [][]int, stop int) ([][][]float32, error) {
	if len(positions) != len(fieldQueries) || len(kinds) != len(fieldQueries) {
		return nil, fmt.Errorf("clairic: answer-slot fields, kinds and positions must align")
	}
	if stop <= 0 || stop > len(hidden) {
		return nil, fmt.Errorf("clairic: invalid evidence boundary %d for seqLen %d", stop, len(hidden))
	}
	out := make([][][]float32, len(positions))
	if !h.Cfg.AnswerSlotRouting {
		for f, posRow := range positions {
			rows := make([][]float32, len(posRow))
			for i, p := range posRow {
				rows[i] = hidden[p]
			}
			out[f] = rows
		}
		return out, nil
	}
	hs, rw := h.Cfg.HiddenSize, h.Cfg.RouteWidth
	mem := h.encodeMemory(hidden[:stop])
	gate := sigmoidf(h.routeGate)

	for f, posRow := range positions {
		if len(posRow) == 0 {
			return nil, fmt.Errorf("clairic: empty answer-slot row %d", f)
		}
		k := kinds[f]
		if k < 0 || k >= len(RouteKinds) {
			return nil, fmt.Errorf("clairic: answer-slot kind %d out of range", k)
		}
		qPos := make([]int, 1+len(posRow))
		qPos[0] = fieldQueries[f]
		copy(qPos[1:], posRow)
		qNorm := make([][]float32, len(qPos))
		qNormBuf := make([]float32, len(qPos)*hs)
		for i, p := range qPos {
			qNorm[i] = qNormBuf[i*hs : (i+1)*hs]
			applyLayerNorm(qNorm[i], hidden[p], h.norm)
		}
		queries := applyLinearBatch(qNorm, h.routeIn)
		emb := h.kindEmbedding[k*rw : (k+1)*rw]
		for i := range queries {
			for j := range rw {
				queries[i][j] += emb[j]
			}
		}
		for _, layer := range h.routeLayers {
			queries = routeLayerForward(queries, mem, layer, h.Cfg.RouteHeads, nil)
		}
		slotNorm := make([][]float32, len(posRow))
		slotNormBuf := make([]float32, len(posRow)*rw)
		for i := range posRow {
			slotNorm[i] = slotNormBuf[i*rw : (i+1)*rw]
			applyLayerNorm(slotNorm[i], queries[1+i], h.routeNorm)
		}
		evidence := applyLinearBatch(slotNorm, h.routeOut)
		scale := float32(math.Tanh(float64(h.slotRouteScale[k]))) * gate
		rows := make([][]float32, len(posRow))
		rowBuf := make([]float32, len(posRow)*hs)
		for i, p := range posRow {
			dst := rowBuf[i*hs : (i+1)*hs]
			raw := hidden[p]
			ev := evidence[i]
			for j := range hs {
				dst[j] = raw[j] + scale*ev[j]
			}
			rows[i] = dst
		}
		out[f] = rows
	}
	return out, nil
}

func gatherRows(rows [][]float32, indices []int) [][]float32 {
	out := make([][]float32, len(indices))
	for i, idx := range indices {
		out[i] = rows[idx]
	}
	return out
}
