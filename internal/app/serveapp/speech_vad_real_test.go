//go:build realckpt

package serveapp

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestTranscriptions_realLongPause: whisper-small through the route with chunking_strategy, on two utterances 60 s of noise
// apart. Joined into one window its text ends with the first; both must come back, the second timed after the pause.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./internal/app/serveapp/ -run TestTranscriptions_realLongPause -v
func TestTranscriptions_realLongPause(t *testing.T) {
	dir := whisperSmallDir(t)
	sm, err := loadSpeech(modelSpec{name: "w", path: dir}, config{visionDevice: "cpu", load: loadflags.Flags{Backend: "cpu"}})
	if err != nil {
		t.Fatal(err)
	}
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{}, speech: map[string]*speechModel{"w": sm}}}
	clip := func(name string) []float32 {
		raw, err := os.ReadFile("../../../testdata/speech/" + name)
		if err != nil {
			t.Fatal(err)
		}
		x, err := multimodal.DecodeWAV(raw)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	x := clip("librispeech-61-70968-0048.wav")
	firstEnd := float64(len(x)) / 16000
	lcg := uint32(50043)
	for range 60 * 16000 {
		lcg = lcg*1664525 + 1013904223
		x = append(x, (float32(lcg>>8)/float32(1<<24)*2-1)*0.03)
	}
	x = append(x, clip("librispeech-1320-122612-0004.wav")...)
	wav := wavBytes(len(x), 16000)
	for i, v := range x {
		binary.LittleEndian.PutUint16(wav[len(wav)-2*len(x)+2*i:], uint16(int16(v*32767)))
	}
	for _, strategy := range []string{"auto", `{"type":"server_vad","prefix_padding_ms":300}`} {
		var got struct {
			Text     string
			Segments []transcriptionSegment
		}
		rec := post(t, s, map[string]string{"response_format": "verbose_json", "chunking_strategy": strategy}, nil, wav)
		if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &got) != nil {
			t.Fatalf("%s: %d %q", strategy, rec.Code, rec.Body.String())
		}
		t.Logf("%s: %q in %d segments", strategy, got.Text, len(got.Segments))
		l := strings.ToLower(got.Text)
		if !strings.Contains(l, "return to england at any moment") || !strings.Contains(l, "were frequent and earnest") {
			t.Errorf("%s: %q lacks one of the two utterances", strategy, got.Text)
		}
		for i, sg := range got.Segments {
			second := strings.Contains(strings.ToLower(sg.Text), "earnest")
			if sg.ID != i || !second && sg.End > firstEnd+1 || second && (sg.Start < firstEnd+59 || sg.Seek < int(100*(firstEnd+59))) {
				t.Errorf("%s: segment %d is %+v", strategy, i, sg)
			}
		}
	}
}

// TestTranscriptions_realEarlyStop: 24 s of unbroken speech that whisper-small, given the VAD's span of it, ends after its first
// 2 s. The rest must come back too.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./internal/app/serveapp/ -run TestTranscriptions_realEarlyStop -v
func TestTranscriptions_realEarlyStop(t *testing.T) {
	dir := whisperSmallDir(t)
	sm, err := loadSpeech(modelSpec{name: "w", path: dir}, config{visionDevice: "cpu", load: loadflags.Flags{Backend: "cpu"}})
	if err != nil {
		t.Fatal(err)
	}
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{}, speech: map[string]*speechModel{"w": sm}}}
	raw, err := os.ReadFile("../../../testdata/speech/librispeech-422-122949-0009.flac")
	if err != nil {
		t.Fatal(err)
	}
	rec := post(t, s, map[string]string{"response_format": "text", "chunking_strategy": `{"type":"server_vad","prefix_padding_ms":300}`}, nil, raw)
	got := strings.ToLower(rec.Body.String())
	t.Logf("%d %q", rec.Code, got)
	for _, want := range []string{"he will even say", "endorses and strengthens", "is not vanity"} {
		if !strings.Contains(got, want) {
			t.Errorf("the text lacks %q", want)
		}
	}
}
