package serveapp

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"

	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/internal/clairic"
)

const routeClairic = "clairic"

func (s *server) isClairicModel(name string) bool {
	lm, release, err := s.resolveModel(name, nil)
	if err != nil || lm == nil {
		return false
	}
	defer release()
	return lm.decisions.clairic != nil
}

func (s *server) serveClairic(w http.ResponseWriter, r *http.Request, lm *loadedModel, body []byte) {
	if lm.decisions.clairic == nil {
		writeErr(w, http.StatusConflict, "this model is not a Clairic model; the entry changed while the request was admitted")
		return
	}
	if lm.adapter != "" {
		writeErr(w, http.StatusBadRequest, "extraction is not supported on a compute-time adapter entry; ask the base model")
		return
	}
	req, err := clairic.ParseRequestJSON(body)
	if err != nil {
		writeErr(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	if !lm.enter(w, r, admissionRecord{}, s.haltState) {
		return
	}
	defer lm.exit()
	res, err := lm.decisions.clairic.Extract(r.Context(), req)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		if _, ok := errors.AsType[*clairic.RequestError](err); ok {
			writeErr(w, http.StatusUnprocessableEntity, err.Error())
			return
		}
		writeServerErr(w, err.Error())
		return
	}
	payload := map[string]any{
		"model":     lm.name,
		"answers":   res.Answers,
		"truncated": res.Truncated,
		"usage":     res.Usage,
	}
	if req.Options.ReturnStateText {
		payload["state_text"] = res.StateText
	}
	writeJSON(w, http.StatusOK, payload)
}

func clairicVLHooks(lm *loadedModel) *clairic.VLHooks {
	return &clairic.VLHooks{
		EncodeImages: func(_ context.Context, images []clairic.ImageInput) ([]int, []clairic.VLSpan, []float32, [][3]int, int, int, error) {
			qt, ok := lm.vision.(towers.QwenGridTower)
			if !ok || qt == nil {
				return nil, nil, nil, nil, 0, 0, &clairic.RequestError{Msg: "this Clairic model has no Qwen3.5 vision tower loaded"}
			}
			grid := qt.Grid()
			vStart, _ := lm.tk.Encode("<|vision_start|>", false)
			vEnd, _ := lm.tk.Encode("<|vision_end|>", false)
			hidden := lm.model.HiddenSize()

			var mediaIDs []int
			var spans []clairic.VLSpan
			var allFeats []float32
			var grids [][3]int
			for i, img := range images {
				prep, err := qt.Prep(hidden, media.ImageRef{Data: img.Data})
				if err != nil {
					return nil, nil, nil, nil, 0, 0, fmt.Errorf("images[%d]: %w", i, err)
				}
				feats, err := prep.Features()
				if err != nil {
					return nil, nil, nil, nil, 0, 0, fmt.Errorf("images[%d]: %w", i, err)
				}
				mediaIDs = append(mediaIDs, vStart...)
				spanPos := len(mediaIDs)
				for range prep.N {
					mediaIDs = append(mediaIDs, grid.ImgTok)
				}
				mediaIDs = append(mediaIDs, vEnd...)
				spans = append(spans, clairic.VLSpan{Pos: spanPos, Len: prep.N})
				allFeats = append(allFeats, feats...)
				grids = append(grids, prep.Grid)
			}
			return mediaIDs, spans, allFeats, grids, grid.Merge, grid.ImgTok, nil
		},
		PromptHiddenAll: func(ctx context.Context, ids []int, spans []clairic.VLSpan, feats []float32, grids [][3]int, merge, imageTok int) ([][]float32, error) {
			dSpans := make([]decoder.ImageSpan, len(spans))
			for i, sp := range spans {
				dSpans[i] = decoder.ImageSpan{Pos: sp.Pos, Len: sp.Len}
			}
			return decoder.PromptHiddenAllQwenVL(ctx, lm.model, ids, dSpans, feats, grids, merge, imageTok)
		},
		SlotTopToken: func(state []float32) (int, float64) {
			logits := lm.model.DrafterHeadLogits(state)
			bestID := 0
			bestVal := math.Inf(-1)
			for i, v := range logits {
				if float64(v) > bestVal {
					bestVal = float64(v)
					bestID = i
				}
			}
			var sumExp float64
			for _, v := range logits {
				sumExp += math.Exp(float64(v) - bestVal)
			}
			return bestID, -math.Log(sumExp)
		},
		GenerateJSON: func(ctx context.Context, ids []int, spans []clairic.VLSpan, feats []float32, grids [][3]int, merge, imageTok int, schemaJSON []byte, maxTokens int) (string, int, error) {
			g, err := constrain.JSONSchema(schemaJSON)
			if err != nil {
				return "", 0, err
			}
			masker := constrain.NewMasker(g, lm.cachedTokenBytes(), lm.eosIDs).StopWhenComplete()
			sp := decoder.SamplingParams{
				Temperature:    0,
				StopIDs:        lm.stopIDs,
				LogitProcessor: masker.Process,
			}
			var ch <-chan int
			var gen *decoder.Generation
			if len(spans) > 0 {
				dSpans := make([]decoder.ImageSpan, len(spans))
				for i, s := range spans {
					dSpans[i] = decoder.ImageSpan{Pos: s.Pos, Len: s.Len}
				}
				ch, gen = lm.model.GenerateQwenVLDeepstackSpans(ctx, ids, dSpans, func() ([]float32, [][]float32, error) {
					return feats, nil, nil
				}, grids, merge, imageTok, maxTokens, sp)
			} else {
				ch, gen = lm.model.Generate(ctx, ids, maxTokens, sp)
			}
			var outIDs []int
			for id := range ch {
				outIDs = append(outIDs, id)
			}
			if err := gen.Err(); err != nil {
				return "", len(outIDs), err
			}
			txt, err := lm.tk.Decode(outIDs)
			return txt, len(outIDs), err
		},
	}
}
