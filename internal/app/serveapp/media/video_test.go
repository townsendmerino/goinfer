package media

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/multimodal"
)

func frameURIs(n int) []string {
	out := make([]string, n)
	for i := range out {
		out[i] = "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte(fmt.Sprintf("frame-%d", i)))
	}
	return out
}

func videoPart(frames []string, fps string) json.RawMessage {
	fj, _ := json.Marshal(frames)
	p := `{"type":"video","video":` + string(fj)
	if fps != "" {
		p += `,"fps":` + fps
	}
	return json.RawMessage(`[{"type":"text","text":"what happens?"},` + p + `}]`)
}

// TestContentPartsVideo: a video part (the DashScope OpenAI-compatible shape: a list of frame data URIs and an fps) is one
// media item with its frames and rate, placed where it sat in the text; its key changes with any frame and with the rate.
func TestContentPartsVideo(t *testing.T) {
	refs, err := ContentPartsImages(videoPart(frameURIs(3), "4"))
	if err != nil {
		t.Fatal(err)
	}
	if len(refs) != 1 || refs[0].Video == nil {
		t.Fatalf("want one video item, got %+v", refs)
	}
	v := refs[0].Video
	if len(v.Frames) != 3 || string(v.Frames[2]) != "frame-2" || v.FPS != 4 || refs[0].At != len("what happens?") {
		t.Fatalf("video item %d frames, fps %v, at %d", len(v.Frames), v.FPS, refs[0].At)
	}
	def, err := ContentPartsImages(videoPart(frameURIs(3), ""))
	if err != nil {
		t.Fatal(err)
	}
	if def[0].Video.FPS != DefaultVideoFPS {
		t.Errorf("no fps: got %v, want the default %v", def[0].Video.FPS, DefaultVideoFPS)
	}
	if string(def[0].Data) == string(refs[0].Data) {
		t.Error("the same frames at two rates share one key")
	}
	other := frameURIs(3)
	other[1] = "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("changed"))
	o, _ := ContentPartsImages(videoPart(other, "4"))
	if string(o[0].Data) == string(refs[0].Data) {
		t.Error("two clips that differ in a frame share one key")
	}
}

// TestContentPartsVideo_refused: what the part does not take is refused while parsing, before any frame is decoded.
func TestContentPartsVideo_refused(t *testing.T) {
	for name, raw := range map[string]json.RawMessage{
		"too many frames": videoPart(frameURIs(multimodal.MaxVideoFrames+1), ""),
		"no frames":       videoPart(nil, ""),
		"fps zero":        videoPart(frameURIs(2), "0"),
		"fps too high":    videoPart(frameURIs(2), "1000"),
		"a remote frame":  videoPart([]string{"https://example.com/a.png"}, ""),
		"a video file":    json.RawMessage(`[{"type":"video","video":"data:video/mp4;base64,AAAA"}]`),
		"video_url":       json.RawMessage(`[{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}]`),
	} {
		if _, err := ContentPartsImages(raw); err == nil {
			t.Errorf("%s: want an error", name)
		} else if strings.TrimSpace(err.Error()) == "" {
			t.Errorf("%s: empty error", name)
		}
	}
}
