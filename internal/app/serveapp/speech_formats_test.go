package serveapp

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/testpath"
)

// POST /v1/audio/transcriptions takes an MP3, and refuses M4A, Ogg and WebM uploads with a 400 naming the format and how
// to convert it.
func TestTranscriptions_audioFormats(t *testing.T) {
	s, st := speechServer(t)
	mp3, err := os.ReadFile(filepath.Join(testpath.Root(t), "multimodal", "testdata", "tone440_16k_mono.mp3"))
	if err != nil {
		t.Fatal(err)
	}
	if rec := post(t, s, map[string]string{"response_format": "text"}, nil, mp3); rec.Code != 200 || st.n < 8000 {
		t.Fatalf("MP3: %d %q, %d samples reached the engine", rec.Code, rec.Body.String(), st.n)
	}
	for name, data := range map[string][]byte{
		"M4A/AAC":       append([]byte{0, 0, 0, 0x20}, "ftypM4A \x00\x00\x00\x00"...),
		"Ogg":           []byte("OggS\x00\x02\x00\x00\x00\x00"),
		"WebM/Matroska": {0x1A, 0x45, 0xDF, 0xA3, 0x9f, 0x42, 0x86, 0x81},
	} {
		rec := post(t, s, map[string]string{}, nil, data)
		if body := rec.Body.String(); rec.Code != 400 || !strings.Contains(body, name) || !strings.Contains(body, "convert to WAV, MP3 or FLAC") {
			t.Errorf("%s: %d %q, want 400 naming %s and how to convert", name, rec.Code, body, name)
		}
	}
}
