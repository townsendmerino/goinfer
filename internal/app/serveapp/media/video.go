package media

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
)

// The video content part takes the shape of Alibaba Model Studio's OpenAI-compatible API for Qwen-VL (DashScope's
// compatible mode), the documented chat shape that carries a clip as frames: {"type": "video", "video": [frame, ...],
// "fps": 2}. Each frame here is an image data URI, as an image_url is. vLLM's and SGLang's video_url parts carry an
// encoded file, which this server does not decode (no container or codec in pure Go), so they are refused with a
// pointer to this shape.

// DefaultVideoFPS is the rate a video part's frames were taken at when the part gives none (DashScope's default).
const DefaultVideoFPS = 2.0

// MaxVideoFPS is the highest frame rate a video part may declare.
const MaxVideoFPS = 60.0

// MaxVideoFrames is the most frames a video part may carry: multimodal.MaxVideoFrames, the preprocessors' own cap,
// repeated here so a request over it is refused before its frames are decoded from base64 (a towers test holds the
// two equal).
const MaxVideoFrames = 64

// Video is a clip from a request: its frames, each an encoded image, in order, taken at FPS frames per second.
type Video struct {
	Frames [][]byte
	FPS    float64
}

// OlderVideoNote replaces an omitted video in an earlier message's text.
const OlderVideoNote = "[an earlier video in this conversation was omitted: this server keeps only the newest image, clip or video]"

func decodeVideoPart(raw json.RawMessage, fps *float64) (ImageRef, error) {
	var uris []string
	if err := json.Unmarshal(raw, &uris); err != nil {
		var s string
		if json.Unmarshal(raw, &s) == nil {
			return ImageRef{}, fmt.Errorf("a video part's \"video\" is a video file, which this server does not decode; send the clip as a list of frames: {\"type\": \"video\", \"video\": [\"data:image/jpeg;base64,...\", ...], \"fps\": 2}")
		}
		return ImageRef{}, fmt.Errorf("a video part needs \"video\": a list of frame image data URIs")
	}
	if len(uris) == 0 {
		return ImageRef{}, fmt.Errorf("a video part needs at least one frame")
	}
	if len(uris) > MaxVideoFrames {
		return ImageRef{}, fmt.Errorf("a video part has %d frames; at most %d are taken (sample the clip first)", len(uris), MaxVideoFrames)
	}
	v := &Video{FPS: DefaultVideoFPS, Frames: make([][]byte, len(uris))}
	if fps != nil {
		if !(*fps > 0 && *fps <= MaxVideoFPS) {
			return ImageRef{}, fmt.Errorf("a video part's fps %v: want above 0 and at most %v", *fps, MaxVideoFPS)
		}
		v.FPS = *fps
	}
	for i, u := range uris {
		ref, err := DecodeDataURI(u)
		if err != nil {
			return ImageRef{}, fmt.Errorf("video frame %d: %w", i, err)
		}
		v.Frames[i] = ref.Data
	}
	return ImageRef{MediaType: "video/frames", Data: v.Key(), Video: v}, nil
}

// Key is a digest of the clip's frames and rate: the bytes a video's ImageRef carries as Data, so a feature cache or a
// reuse claim keyed on Data never matches the same frames at another rate.
func (v *Video) Key() []byte {
	h := sha256.New()
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], math.Float64bits(v.FPS))
	h.Write([]byte("goinfer-video\x00"))
	h.Write(b[:])
	for _, f := range v.Frames {
		binary.LittleEndian.PutUint64(b[:], uint64(len(f)))
		h.Write(b[:])
		h.Write(f)
	}
	return h.Sum(nil)
}
