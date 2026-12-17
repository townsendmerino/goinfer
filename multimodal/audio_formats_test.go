package multimodal

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mewkiz/flac"
	"github.com/mewkiz/flac/frame"
	"github.com/mewkiz/flac/meta"
)

// tone is n frames of a 440 Hz sine at half scale and the given rate, quantised to bps bits, one slice per channel.
func tone(n, rate, ch, bps int) [][]int32 {
	out := make([][]int32, ch)
	full := math.Exp2(float64(bps-1)) - 1
	for c := range ch {
		out[c] = make([]int32, n)
		for i := range n {
			out[c][i] = int32(math.Round(0.5 * full * math.Sin(2*math.Pi*440*float64(i)/float64(rate))))
		}
	}
	return out
}

// flacBytes encodes per-channel samples as a FLAC with verbatim subframes in 4096-frame blocks. nSamples is what
// STREAMINFO declares (the real count when negative).
func flacBytes(t testing.TB, chans [][]int32, rate, bps int, nSamples int64) []byte {
	t.Helper()
	n := len(chans[0])
	if nSamples < 0 {
		nSamples = int64(n)
	}
	info := &meta.StreamInfo{BlockSizeMin: 16, BlockSizeMax: 4096, SampleRate: uint32(rate), NChannels: uint8(len(chans)), BitsPerSample: uint8(bps), NSamples: uint64(nSamples)}
	var b bytes.Buffer
	enc, err := flac.NewEncoder(&b, info)
	if err != nil {
		t.Fatal(err)
	}
	chanLayout := map[int]frame.Channels{1: frame.ChannelsMono, 2: frame.ChannelsLR}[len(chans)]
	for off := 0; off < n; off += 4096 {
		m := min(4096, n-off)
		f := &frame.Frame{Header: frame.Header{HasFixedBlockSize: true, BlockSize: uint16(m), SampleRate: uint32(rate), Channels: chanLayout, BitsPerSample: uint8(bps)}}
		for _, c := range chans {
			f.Subframes = append(f.Subframes, &frame.Subframe{SubHeader: frame.SubHeader{Pred: frame.PredVerbatim}, Samples: c[off : off+m], NSamples: m})
		}
		if err := enc.WriteFrame(f); err != nil {
			t.Fatal(err)
		}
	}
	if err := enc.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// wav16 is the 16-bit WAV of per-channel samples.
func wav16(chans [][]int32, rate int) []byte {
	ch, n := len(chans), len(chans[0])
	b := make([]byte, 44, 44+2*n*ch)
	copy(b, "RIFF")
	binary.LittleEndian.PutUint32(b[4:], uint32(36+2*n*ch))
	copy(b[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(b[16:], 16)
	binary.LittleEndian.PutUint16(b[20:], 1)
	binary.LittleEndian.PutUint16(b[22:], uint16(ch))
	binary.LittleEndian.PutUint32(b[24:], uint32(rate))
	binary.LittleEndian.PutUint32(b[28:], uint32(2*rate*ch))
	binary.LittleEndian.PutUint16(b[32:], uint16(2*ch))
	binary.LittleEndian.PutUint16(b[34:], 16)
	copy(b[36:], "data")
	binary.LittleEndian.PutUint32(b[40:], uint32(2*n*ch))
	for i := range n {
		for c := range ch {
			b = binary.LittleEndian.AppendUint16(b, uint16(int16(chans[c][i])))
		}
	}
	return b
}

func parseDecode(t *testing.T, data []byte) (Clip, []float32) {
	t.Helper()
	c, err := ParseAudio(data)
	if err != nil {
		t.Fatalf("ParseAudio: %v", err)
	}
	s := c.Decode()
	if len(s) > c.Samples() {
		t.Fatalf("Decode gave %d samples, past the %d Samples declared", len(s), c.Samples())
	}
	return c, s
}

// A 16-bit FLAC decodes to exactly the samples of the WAV of the same PCM, mono and stereo, at 16 kHz and resampled from
// 44.1 kHz; a 24-bit FLAC to within one 16-bit step of that WAV.
func TestParseAudio_flacMatchesWAV(t *testing.T) {
	for _, c := range []struct{ rate, ch int }{{16000, 1}, {16000, 2}, {44100, 2}} {
		pcm := tone(c.rate/2, c.rate, c.ch, 16)
		want, err := DecodeWAVAnyRate(wav16(pcm, c.rate))
		if err != nil {
			t.Fatal(err)
		}
		clip, got := parseDecode(t, flacBytes(t, pcm, c.rate, 16, -1))
		if clip.Format() != "flac" || len(got) != len(want) || clip.Samples() != len(want) {
			t.Fatalf("%d Hz x%d: format %q, %d samples (Samples %d), want flac and %d", c.rate, c.ch, clip.Format(), len(got), clip.Samples(), len(want))
		}
		var worst float64
		for i := range got {
			worst = max(worst, math.Abs(float64(got[i]-want[i])))
		}
		if worst > 1e-6 {
			t.Errorf("%d Hz x%d: 16-bit FLAC differs from the WAV by up to %g", c.rate, c.ch, worst)
		}
	}
	pcm16 := tone(8000, 16000, 2, 16)
	want, _ := DecodeWAVAnyRate(wav16(pcm16, 16000))
	_, got := parseDecode(t, flacBytes(t, tone(8000, 16000, 2, 24), 16000, 24, -1))
	if len(got) != len(want) {
		t.Fatalf("24-bit: %d samples, want %d", len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(float64(got[i] - want[i])); d > 1.0/32768 {
			t.Fatalf("24-bit sample %d differs from the 16-bit WAV by %g, more than one 16-bit step", i, d)
		}
	}
}

// The committed MP3s (testdata/README.md) decode to the 440 Hz tone they were encoded from. After aligning on LAME's
// encoder delay (the lag with the best correlation, under 2000 samples), the RMS difference from the source over the
// aligned span is under 0.04 of full scale (half a sample of misalignment alone is about 0.03 at 440 Hz), against the tone's own RMS of 0.354, and the length is the source's plus at
// most LAME's padding (three 1152-sample frames at 44.1 kHz, resampled).
func TestParseAudio_mp3MatchesTone(t *testing.T) {
	for _, c := range []struct {
		file     string
		rate, ch int
	}{{"tone440_16k_mono.mp3", 16000, 1}, {"tone440_44k_stereo.mp3", 44100, 2}} {
		data, err := os.ReadFile(filepath.Join("testdata", c.file))
		if err != nil {
			t.Fatal(err)
		}
		src, err := DecodeWAVAnyRate(wav16(tone(c.rate/2, c.rate, c.ch, 16), c.rate))
		if err != nil {
			t.Fatal(err)
		}
		clip, got := parseDecode(t, data)
		if clip.Format() != "mp3" || len(got) < len(src) || len(got) > len(src)+3*1152 {
			t.Fatalf("%s: format %q, %d samples, want mp3 and %d to %d", c.file, clip.Format(), len(got), len(src), len(src)+3*1152)
		}
		bestLag, best := 0, math.Inf(-1)
		for lag := range 2000 {
			var dot float64
			for i := 0; i < len(src) && i+lag < len(got); i++ {
				dot += float64(src[i]) * float64(got[i+lag])
			}
			if dot > best {
				bestLag, best = lag, dot
			}
		}
		var se float64
		n := min(len(src), len(got)-bestLag)
		for i := range n {
			d := float64(got[i+bestLag] - src[i])
			se += d * d
		}
		t.Logf("%s: lag %d, RMS difference %.4f, %d samples against %d", c.file, bestLag, math.Sqrt(se/float64(n)), len(got), len(src))
		if rms := math.Sqrt(se / float64(n)); rms > 0.04 {
			t.Errorf("%s: RMS difference %.4f from the source tone at lag %d, want under 0.04", c.file, rms, bestLag)
		}
	}
}

// M4A, Ogg, WebM and ADTS AAC are refused by name with how to convert; other bytes as unrecognised.
func TestParseAudio_refusesContainersByName(t *testing.T) {
	for name, c := range map[string]struct {
		data []byte
		want string
	}{
		"m4a":     {append([]byte{0, 0, 0, 0x20}, "ftypM4A \x00\x00\x00\x00"...), "M4A/AAC audio is not supported; convert to WAV, MP3 or FLAC"},
		"ogg":     {[]byte("OggS\x00\x02\x00\x00\x00\x00"), "Ogg (Opus or Vorbis) audio is not supported; convert to WAV, MP3 or FLAC"},
		"webm":    {[]byte{0x1A, 0x45, 0xDF, 0xA3, 0x9f, 0x42, 0x86, 0x81}, "WebM/Matroska audio is not supported; convert to WAV, MP3 or FLAC"},
		"adts":    {[]byte{0xFF, 0xF1, 0x50, 0x80, 0x02, 0x1F, 0xFC}, "AAC (ADTS) audio is not supported"},
		"unknown": {[]byte("hello, not audio"), "unrecognised audio format; send WAV, MP3 or FLAC"},
	} {
		_, err := ParseAudio(c.data)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err = %v, want it to contain %q", name, err, c.want)
		}
		if err != nil && name != "unknown" && name != "adts" && !strings.Contains(err.Error(), "ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav") {
			t.Errorf("%s: err = %v, want the ffmpeg example", name, err)
		}
	}
}

// A FLAC whose STREAMINFO declares hours of audio over a few real samples reports that length from Samples, so a caller
// refuses it before Decode allocates; and Decode itself never returns more than the real samples.
func TestParseAudio_flacBombIsSizedFromItsHeader(t *testing.T) {
	const declared = int64(1) << 34 // about 12 days at 16 kHz
	clip, err := ParseAudio(flacBytes(t, tone(4096, 16000, 1, 16), 16000, 16, declared))
	if err != nil {
		t.Fatal(err)
	}
	if clip.Samples() < 1<<30 {
		t.Fatalf("Samples %d for a STREAMINFO declaring %d: a caller's limit would not refuse it", clip.Samples(), declared)
	}
	if got := clip.Decode(); len(got) != 4096 {
		t.Fatalf("Decode gave %d samples, want the 4096 present", len(got))
	}
	// A FLAC stating no length is refused: nothing bounds it before decoding.
	if _, err := ParseAudio(flacBytes(t, tone(16, 16000, 1, 16), 16000, 16, 0)); err == nil || !strings.Contains(err.Error(), "does not state its length") {
		t.Fatalf("FLAC with NSamples 0: err = %v", err)
	}
}

// A WAV through ParseAudio is exactly DecodeWAVAnyRate's.
func TestParseAudio_wavUnchanged(t *testing.T) {
	data := wav16(tone(22050, 44100, 2, 16), 44100)
	want, err := DecodeWAVAnyRate(data)
	if err != nil {
		t.Fatal(err)
	}
	clip, got := parseDecode(t, data)
	if clip.Format() != "wav" || clip.Samples() != len(want) || len(got) != len(want) {
		t.Fatalf("format %q, %d samples (Samples %d), want wav and %d", clip.Format(), len(got), clip.Samples(), len(want))
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("sample %d: %v, want %v", i, got[i], want[i])
		}
	}
}

// Uploaded audio is attacker-supplied: ParseAudio and Decode return an error or samples, never panic, and Decode never
// returns more samples than Samples declared, which is what a caller's limit is checked against.
func FuzzParseAudio(f *testing.F) {
	for _, name := range []string{"tone440_16k_mono.mp3", "tone440_44k_stereo.mp3"} {
		if b, err := os.ReadFile(filepath.Join("testdata", name)); err == nil {
			f.Add(b)
			f.Add(b[:len(b)/3])
		}
	}
	fl := flacBytes(f, tone(512, 16000, 2, 16), 16000, 16, -1)
	f.Add(fl)
	f.Add(fl[:len(fl)/2])
	f.Add(flacBytes(f, tone(64, 8000, 1, 24), 8000, 24, -1))
	f.Add(wav16(tone(64, 16000, 1, 16), 16000))
	f.Add([]byte("ID3\x04\x00\x00\x00\x00\x00\x00"))
	f.Add([]byte("fLaC"))
	f.Add([]byte{0xFF, 0xFB, 0x90, 0x00})
	f.Fuzz(func(t *testing.T, data []byte) {
		c, err := ParseAudio(data)
		if err != nil {
			return
		}
		if c.Samples() > 1<<22 {
			return // a caller's limit refuses it; decoding it here would only slow the fuzzer
		}
		if s := c.Decode(); len(s) > c.Samples() {
			t.Fatalf("Decode gave %d samples, Samples declared %d", len(s), c.Samples())
		}
	})
}
