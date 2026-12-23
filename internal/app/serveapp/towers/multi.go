package towers

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/internal/codec"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// PlaceImageBlocks inserts blocks[k] where image k sat in msgText when ordered holds, or prepends all blocks in order.
func PlaceImageBlocks(content, msgText string, ordered bool, imgs []media.ImageRef, blocks []string) string {
	if !ordered || msgText == "" || !strings.HasSuffix(content, msgText) {
		return strings.Join(blocks, "") + content
	}
	base, prev := len(content)-len(msgText), 0
	for _, im := range imgs {
		if im.At < prev || im.At > len(msgText) {
			return strings.Join(blocks, "") + content
		}
		prev = im.At
	}
	var b strings.Builder
	cut := 0
	for k, im := range imgs {
		b.WriteString(content[cut : base+im.At])
		b.WriteString(blocks[k])
		cut = base + im.At
	}
	b.WriteString(content[cut:])
	return b.String()
}

// ImageSpans pairs placeholder runs in encoded prompt IDs with prepared images.
func ImageSpans(runs [][2]int, preps []ImagePrep, kind string) ([]ImageSpan, [][3]int, error) {
	want := 0
	for _, p := range preps {
		want += max(len(p.RunLens), 1)
	}
	if len(runs) != want {
		return nil, nil, fmt.Errorf("found %d image placeholder runs, want %d (tokenizer/template mismatch)", len(runs), want)
	}
	var spans []ImageSpan
	var grids [][3]int
	r := 0
	for _, p := range preps {
		if len(p.RunLens) > 0 {
			for _, ln := range p.RunLens {
				if runs[r][1] != ln {
					return nil, nil, fmt.Errorf("image placeholder run = %d tokens, want %d (tokenizer/template mismatch)", runs[r][1], ln)
				}
				spans = append(spans, ImageSpan{Pos: runs[r][0], Len: ln, Hash: p.Hash, Video: p.Video, TimeStep: p.TimeStep})
				if p.Video { // a Qwen3-VL frame group: a t = 1 grid of the clip's size
					grids = append(grids, [3]int{1, p.Grid[1], p.Grid[2]})
				}
				r++
			}
			continue
		}
		if runs[r][1] != p.N {
			unit := map[string]string{"qwen": "pads", "gemma4": "soft tokens", "gemma3": "soft tokens", "pixtral": "tokens", "lfm2vl": "tokens", "muse_glimmer": "patches", "llama4": "patches"}[kind]
			return nil, nil, fmt.Errorf("image placeholder run = %d %s, want %d (tokenizer/template mismatch)", runs[r][1], unit, p.N)
		}
		spans = append(spans, ImageSpan{Pos: runs[r][0], Len: p.N, Hash: p.Hash, Video: p.Video, TimeStep: p.TimeStep})
		grids = append(grids, p.Grid)
		r++
	}
	return spans, grids, nil
}

// ConcatImageFeatures concatenates merged image rows followed by each DeepStack set across all images in order.
func ConcatImageFeatures(preps []ImagePrep, hidden int) func() ([]float32, error) {
	if len(preps) == 1 {
		return preps[0].Features
	}
	return func() ([]float32, error) {
		flats := make([][]float32, len(preps))
		total := 0
		for k, p := range preps {
			f, err := p.Features()
			if err != nil {
				return nil, fmt.Errorf("image %d of %d: %w", k+1, len(preps), err)
			}
			flats[k] = f
			total += p.N
		}
		sets := preps[0].DeepSets
		out := make([]float32, 0, total*hidden*(1+sets))
		for s := range 1 + sets {
			for k, p := range preps {
				rows := p.N * hidden
				out = append(out, flats[k][s*rows:(s+1)*rows]...)
			}
		}
		return out, nil
	}
}

// ImagesPromptArgs bundles the inputs to AssembleImagesPrompt.
type ImagesPromptArgs struct {
	Vision    VisionTower
	TK        *tokenizer.Tokenizer
	HiddenDim int
	TM        *chat.Template
	System    string
	Turns     []chat.Turn
	Idx       int
	Imgs      []media.ImageRef
	Ordered   bool
	MsgText   string
	WrapCache func(tower func() ([]float32, error), raw []byte) func() ([]float32, error)
}

// AssembleImagesPrompt prepares imgs (images, or videos on a VideoTower) on a.Vision, splices their blocks into a.Turns[a.Idx], encodes segments, and locates spans.
func AssembleImagesPrompt(a ImagesPromptArgs) (VisionInput, error) {
	kind := a.Vision.Kind()
	preps := make([]ImagePrep, len(a.Imgs))
	blocks := make([]string, len(a.Imgs))
	for k, img := range a.Imgs {
		var p ImagePrep
		var err error
		if img.Video != nil {
			vt, ok := a.Vision.(VideoTower)
			if !ok || vt.VideoTok() <= 0 {
				return VisionInput{}, fmt.Errorf("%s does not take video; send the frames you need as images", a.Vision.Family())
			}
			p, err = vt.PrepVideo(a.HiddenDim, *img.Video)
		} else {
			p, err = a.Vision.Prep(a.HiddenDim, img)
		}
		if err != nil {
			if len(a.Imgs) > 1 {
				return VisionInput{}, fmt.Errorf("image %d of %d: %w", k+1, len(a.Imgs), err)
			}
			return VisionInput{}, err
		}
		if a.WrapCache != nil {
			p.Features = a.WrapCache(p.Features, img.Data)
		}
		preps[k], blocks[k] = p, p.Block
	}
	ordered := a.Ordered
	if kind == "pixtral" && len(a.Imgs) == 1 {
		ordered = false
	}
	origContent := a.Turns[a.Idx].Content
	nonces := mediaBlockNonces(a.System, a.Turns, len(blocks))
	a.Turns[a.Idx].Content = PlaceImageBlocks(origContent, a.MsgText, ordered, a.Imgs, nonces)
	segs, err := codec.ImagesSegments(a.TM, a.System, a.Turns, nonces)
	a.Turns[a.Idx].Content = PlaceImageBlocks(origContent, a.MsgText, ordered, a.Imgs, blocks)
	if err != nil {
		return VisionInput{}, fmt.Errorf("encode: %w", err)
	}
	replaceNonceSegments(segs, nonces, blocks)
	ids, err := codec.Encode(a.TK, segs)
	if err != nil {
		return VisionInput{}, fmt.Errorf("encode: %w", err)
	}
	runs := mediaRuns(ids, a.Vision)
	spans, grids, err := ImageSpans(runs, preps, kind)
	if err != nil {
		return VisionInput{}, err
	}
	causal := kind == "pixtral" || kind == "lfm2vl" || kind == "muse_glimmer" || kind == "llama4"
	vi := VisionInput{
		IDs:      ids,
		Qwen:     kind == "qwen",
		Gemma4:   kind == "gemma4",
		Causal:   causal,
		DeepSets: preps[0].DeepSets,
		Spans:    spans,
		Grids:    grids,
		Images:   len(preps),
	}
	vi.ImgPos, vi.ImgLen, vi.ImgHash, vi.Grid = vi.Spans[0].Pos, vi.Spans[0].Len, vi.Spans[0].Hash, preps[0].Grid
	if causal {
		vi.Grids = nil
	}
	vi.Features = ConcatImageFeatures(preps, a.HiddenDim)
	return vi, nil
}

// EncodeVisionSegmentsAt splices block at the beginning of turns[idx] as a Special segment and encodes the prompt,
// keeping turns[idx] distinct even when a later turn quotes sentinel text literally.
func EncodeVisionSegmentsAt(tk *tokenizer.Tokenizer, tm *chat.Template, system string, turns []chat.Turn, idx int, block string) ([]int, error) {
	orig := turns[idx].Content
	nonces := mediaBlockNonces(system, turns, 1)
	turns[idx].Content = nonces[0] + orig
	segs, err := codec.ImageSegments(tm, system, turns, nonces[0])
	turns[idx].Content = block + orig
	if err != nil {
		return nil, err
	}
	replaceNonceSegments(segs, nonces, []string{block})
	return codec.Encode(tk, segs)
}

func mediaBlockNonces(system string, turns []chat.Turn, n int) []string {
	for salt := 0; ; salt++ {
		prefix := "\x00goinfer_media_block_" + strconv.Itoa(salt) + "_"
		collision := strings.Contains(system, prefix)
		for i := 0; !collision && i < len(turns); i++ {
			collision = strings.Contains(turns[i].Content, prefix)
		}
		if collision {
			continue
		}
		out := make([]string, n)
		for k := range n {
			out[k] = prefix + strconv.Itoa(k) + "\x00"
		}
		return out
	}
}

func replaceNonceSegments(segs []chat.Segment, nonces, blocks []string) {
	for i := range segs {
		if !segs[i].Special {
			continue
		}
		for k, nonce := range nonces {
			if segs[i].Text == nonce {
				segs[i].Text = blocks[k]
				break
			}
		}
	}
}
