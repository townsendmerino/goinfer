package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

// makeTestWAV creates a minimal valid 16 kHz mono 16-bit PCM WAV of the given duration in seconds.
func makeTestWAV(secs float64) []byte {
	const sampleRate = 16000
	nSamples := int(secs * sampleRate)
	dataBytes := nSamples * 2
	var b bytes.Buffer
	b.WriteString("RIFF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(36+dataBytes))
	b.WriteString("WAVE")
	b.WriteString("fmt ")
	_ = binary.Write(&b, binary.LittleEndian, uint32(16))
	_ = binary.Write(&b, binary.LittleEndian, uint16(1))            // PCM
	_ = binary.Write(&b, binary.LittleEndian, uint16(1))            // mono
	_ = binary.Write(&b, binary.LittleEndian, uint32(sampleRate))   // sample rate
	_ = binary.Write(&b, binary.LittleEndian, uint32(sampleRate*2)) // byte rate
	_ = binary.Write(&b, binary.LittleEndian, uint16(2))            // block align
	_ = binary.Write(&b, binary.LittleEndian, uint16(16))           // bits/sample
	b.WriteString("data")
	_ = binary.Write(&b, binary.LittleEndian, uint32(dataBytes))
	b.Write(make([]byte, dataBytes))
	return b.Bytes()
}

func TestBenchPeerAudio_wavDurationAndWER(t *testing.T) {
	wav := makeTestWAV(2.5)
	dur, err := bpaWAVDuration(wav)
	if err != nil || math.Abs(dur-2.5) > 0.001 {
		t.Fatalf("bpaWAVDuration = %v, err=%v; want 2.5", dur, err)
	}
	d := bpaWordEditDistance(bpaNormWords("Hello, world!"), bpaNormWords("hello there world"))
	if d != 1 {
		t.Fatalf("edit distance = %d, want 1", d)
	}
}

func TestBenchPeerAudio_whisperAndChatAudioFakeServers(t *testing.T) {
	var clockMu sync.Mutex
	cur := time.Unix(1_700_000_000, 0)
	nowFn := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return cur
	}
	advance := func(d time.Duration) {
		clockMu.Lock()
		cur = cur.Add(d)
		clockMu.Unlock()
	}

	makeSrv := func(delay time.Duration, text string) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			advance(delay)
			w.Header().Set("Content-Type", "application/json")
			switch r.URL.Path {
			case "/v1/audio/transcriptions":
				_ = json.NewEncoder(w).Encode(map[string]any{"text": text})
			case "/v1/chat/completions":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"choices": []map[string]any{{"message": map[string]any{"content": text}}},
				})
			default:
				http.NotFound(w, r)
			}
		}))
	}

	gSrv := makeSrv(4*time.Millisecond, "the quick brown fox")
	defer gSrv.Close()
	pSrv := makeSrv(10*time.Millisecond, "the quick brown dog")
	defer pSrv.Close()

	wav := makeTestWAV(1.0)
	clips := []bpaClip{
		{ID: "c1", Path: "c1.wav", Ref: "the quick brown fox", AudioSec: 1.0, WAV: wav},
		{ID: "c2", Path: "c2.wav", Ref: "the quick brown fox", AudioSec: 1.0, WAV: wav},
	}

	wOpts := bpaOpts{Mode: "whisper", Backend: "metal", Language: "en", now: nowFn}
	gRes := bpaMeasureEndpoint(gSrv.Client(), wOpts, "goinfer", gSrv.URL+"/v1/audio/transcriptions", clips, 0, nowFn(), nil)
	pRes := bpaMeasureEndpoint(pSrv.Client(), wOpts, "whispercpp", pSrv.URL+"/v1/audio/transcriptions", clips, 0, nowFn(), nil)
	if gRes.Error != "" || pRes.Error != "" {
		t.Fatalf("whisper errors: g=%q p=%q", gRes.Error, pRes.Error)
	}
	if gRes.RTF != 250.0 || pRes.RTF != 100.0 || gRes.WER == nil || *gRes.WER != 0.0 || pRes.WER == nil || *pRes.WER != 0.25 {
		t.Fatalf("unexpected whisper results: g=%+v p=%+v", gRes, pRes)
	}

	cOpts := bpaOpts{Mode: "chat-audio", Backend: "metal", now: nowFn}
	gChat := bpaMeasureEndpoint(gSrv.Client(), cOpts, "goinfer", gSrv.URL+"/v1/chat/completions", clips, 0, nowFn(), nil)
	if gChat.Error != "" || gChat.RTF != 250.0 || gChat.WER == nil || *gChat.WER != 0.0 {
		t.Fatalf("unexpected chat-audio result: %+v", gChat)
	}
}

func TestBenchPeerGrade_audio(t *testing.T) {
	dir := t.TempDir()
	werG, werP := 0.0435, 0.0400
	csG, csP := 400.0, 800.0
	doc := bpaDoc{
		Kind:   "bench-peer-audio",
		Mode:   "whisper",
		Header: map[string]any{"backend": "metal"},
		Cells: []bpaCell{{
			Model: "whisper-large-v3-turbo", Backend: "metal", Mode: "whisper", NClips: 73, AudioSecs: 481.0,
			Arms: []bpaArmResult{
				{Engine: "goinfer", Block: 0, RTF: 30.0, WER: &werG, ColdStartMS: &csG},
				{Engine: "whispercpp", Block: 0, RTF: 20.0, WER: &werP, ColdStartMS: &csP},
				{Engine: "goinfer", Block: 1, RTF: 30.2, WER: &werG, ColdStartMS: &csG},
				{Engine: "whispercpp", Block: 1, RTF: 20.1, WER: &werP, ColdStartMS: &csP},
			},
		}},
	}
	p := filepath.Join(dir, "audio.json")
	raw, _ := json.Marshal(doc)
	if err := os.WriteFile(p, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	rows, _, graded, err := bpgGradeFile(p)
	if err != nil || !graded || len(rows) != 1 {
		t.Fatalf("bpgGradeFile: graded=%v len=%d err=%v", graded, len(rows), err)
	}
	b, _ := json.Marshal(rows[0])
	var got map[string]any
	_ = json.Unmarshal(b, &got)
	if got["outcome"] != "AHEAD" || got["median"] != 1.501 || got["wer_goinfer"] != 0.0435 || got["wer_peer"] != 0.04 || got["cold_start_label"] != "AHEAD" {
		t.Errorf("unexpected audio graded row: %s", b)
	}
}
