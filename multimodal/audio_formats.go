package multimodal

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/hajimehoshi/go-mp3"
	"github.com/mewkiz/flac"

	"github.com/townsendmerino/goinfer/internal/audio"
)

// Clip is a checked audio upload (WAV, MP3 or FLAC) whose samples are not yet decoded, so a caller can refuse a clip
// over its limit from Samples before paying for the decode and resample. It aliases the bytes it was parsed from.
type Clip struct {
	format string // "wav", "mp3" or "flac"
	wav    WAV
	data   []byte
	frames int // source frames (samples per channel) the headers declare
	rate   int
}

// unsupportedAudio names the containers ParseAudio recognises and refuses, by their magic bytes.
func unsupportedAudio(data []byte) string {
	switch {
	case len(data) >= 12 && string(data[4:8]) == "ftyp":
		return "M4A/AAC"
	case bytes.HasPrefix(data, []byte("OggS")):
		return "Ogg (Opus or Vorbis)"
	case bytes.HasPrefix(data, []byte{0x1A, 0x45, 0xDF, 0xA3}):
		return "WebM/Matroska"
	case len(data) >= 2 && data[0] == 0xFF && data[1]&0xF6 == 0xF0: // ADTS: MPEG sync, layer bits 00
		return "AAC (ADTS)"
	}
	return ""
}

// isMP3 reports an ID3v2 tag or an MPEG audio frame sync with a non-zero layer.
func isMP3(data []byte) bool {
	return bytes.HasPrefix(data, []byte("ID3")) || (len(data) >= 2 && data[0] == 0xFF && data[1]&0xE0 == 0xE0 && data[1]&0x06 != 0)
}

// ParseAudio sniffs data by its magic bytes and checks its header: a WAV as ParseWAV does, an MP3 (go-mp3; an ID3v2 tag
// is skipped) by scanning its frame headers, a FLAC (mewkiz/flac) by its STREAMINFO block, which must state the total
// sample count. M4A/AAC, Ogg and WebM/Matroska are refused by name with how to convert them; anything else is refused as
// unrecognised. No sample is decoded here.
func ParseAudio(data []byte) (Clip, error) {
	switch {
	case len(data) >= 12 && string(data[0:4]) == "RIFF" && string(data[8:12]) == "WAVE":
		w, err := ParseWAV(data)
		if err != nil {
			return Clip{}, err
		}
		return Clip{format: "wav", wav: w}, nil
	case bytes.HasPrefix(data, []byte("fLaC")):
		return parseFLAC(data)
	case isMP3(data):
		return parseMP3(data)
	}
	if name := unsupportedAudio(data); name != "" {
		return Clip{}, fmt.Errorf("audio: %s audio is not supported; convert to WAV, MP3 or FLAC (for example: ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav)", name)
	}
	return Clip{}, errors.New("audio: unrecognised audio format; send WAV, MP3 or FLAC")
}

// checkRate refuses a sample rate outside WAV's range or one Resample cannot reach 16 kHz from at a bounded cost.
func checkRate(kind string, r int) error {
	if r < wavMinRate || r > wavMaxRate {
		return fmt.Errorf("audio: %s at %d Hz; want %d-%d Hz", kind, r, wavMinRate, wavMaxRate)
	}
	if !ResampleSupported(r, audio.Gemma4SampleRate) {
		return fmt.Errorf("audio: a %s at %d Hz is not supported (resampling it to %d Hz would need an impractically long filter); resample it to %d Hz first", kind, r, audio.Gemma4SampleRate, audio.Gemma4SampleRate)
	}
	return nil
}

// decoderPanic turns a panic inside a third-party decoder, runtime errors included, into an error: go-mp3 indexes past
// its tables on malformed frames. The decoders read only the caller's byte slice and their own state, so after a panic
// nothing shared is left inconsistent. It must be deferred directly.
func decoderPanic(kind string, err *error) {
	if r := recover(); r != nil {
		*err = fmt.Errorf("audio: %s is malformed (%v)", kind, r)
	}
}

func parseMP3(data []byte) (c Clip, err error) {
	defer decoderPanic("MP3", &err)
	d, err := mp3.NewDecoder(bytes.NewReader(data))
	if err != nil {
		return Clip{}, fmt.Errorf("audio: MP3: %w", err)
	}
	if err := checkRate("MP3", d.SampleRate()); err != nil {
		return Clip{}, err
	}
	// go-mp3 always emits 16-bit stereo, so Length is 4 bytes a frame; with a seekable source it is summed from every
	// frame header before any frame is decoded.
	return Clip{format: "mp3", data: data, frames: int(min(d.Length()/4, math.MaxInt32)), rate: d.SampleRate()}, nil
}

func parseFLAC(data []byte) (c Clip, err error) {
	defer decoderPanic("FLAC", &err)
	s, err := flac.New(bytes.NewReader(data))
	if err != nil {
		return Clip{}, fmt.Errorf("audio: FLAC: %w", err)
	}
	info := s.Info
	switch {
	case info.NSamples == 0:
		return Clip{}, errors.New("audio: FLAC does not state its length in STREAMINFO; re-encode it, or convert it to WAV")
	case info.NChannels < 1 || int(info.NChannels) > wavMaxCh:
		return Clip{}, fmt.Errorf("audio: FLAC with %d channels; want 1-%d", info.NChannels, wavMaxCh)
	}
	if err := checkRate("FLAC", int(info.SampleRate)); err != nil {
		return Clip{}, err
	}
	return Clip{format: "flac", data: data, frames: int(min(info.NSamples, math.MaxInt32)), rate: int(info.SampleRate)}, nil
}

// Format is "wav", "mp3" or "flac".
func (c Clip) Format() string { return c.format }

// Samples is an upper bound on the length of Decode's result, from the headers alone: exact for a WAV and for an intact
// MP3 or FLAC.
func (c Clip) Samples() int {
	if c.format == "wav" {
		return c.wav.Samples()
	}
	g := gcd(c.rate, audio.Gemma4SampleRate)
	up, down := int64(audio.Gemma4SampleRate/g), int64(c.rate/g)
	return int(min((int64(c.frames)*up+down-1)/down, math.MaxInt32))
}

// Decode returns the clip as 16 kHz mono samples in [-1, 1]: the channels averaged (Downmix), then resampled (Resample).
// A WAV decodes exactly as DecodeWAVAnyRate does. An MP3 or FLAC decodes no more frames than its headers declared, and
// stops at the first frame it cannot decode (or that panics its decoder), as a WAV whose data chunk is cut short yields the samples present.
func (c Clip) Decode() []float32 {
	var mono []float32
	switch c.format {
	case "wav":
		return c.wav.Decode()
	case "mp3":
		mono, _ = c.decodeMP3()
	case "flac":
		mono, _ = c.decodeFLAC()
	}
	return Resample(mono, c.rate, audio.Gemma4SampleRate)
}

// decodeInitialCap bounds the capacity Decode reserves from a header's count (a minute at 16 kHz); past it the result grows
// with the samples actually decoded, so a header that overstates its length costs nothing up front.
const decodeInitialCap = 1 << 20

// decodeMP3 and decodeFLAC return the samples decoded before the first error or decoder panic, and that error.
func (c Clip) decodeMP3() (out []float32, err error) {
	defer decoderPanic("MP3", &err)
	d, err := mp3.NewDecoder(bytes.NewReader(c.data))
	if err != nil {
		return nil, err
	}
	out = make([]float32, 0, min(c.frames, decodeInitialCap))
	buf := make([]byte, 4*1152)
	for len(out) < c.frames {
		var n int
		n, err = io.ReadFull(d, buf[:4*min(1152, c.frames-len(out))])
		for i := 0; i+4 <= n; i += 4 {
			l, r := int16(uint16(buf[i])|uint16(buf[i+1])<<8), int16(uint16(buf[i+2])|uint16(buf[i+3])<<8)
			out = append(out, float32((float64(l)+float64(r))/2/32768))
		}
		if err != nil {
			return out, err
		}
	}
	return out, nil
}

func (c Clip) decodeFLAC() (out []float32, err error) {
	defer decoderPanic("FLAC", &err)
	s, err := flac.New(bytes.NewReader(c.data))
	if err != nil {
		return nil, err
	}
	ch := int(s.Info.NChannels)
	out = make([]float32, 0, min(c.frames, decodeInitialCap))
	for len(out) < c.frames {
		f, err := s.ParseNext()
		if err != nil {
			return out, err
		}
		if len(f.Subframes) != ch || f.BitsPerSample < 4 || f.BitsPerSample > 32 {
			return out, fmt.Errorf("audio: FLAC frame of %d channels at %d bits in a %d-channel stream", len(f.Subframes), f.BitsPerSample, ch)
		}
		scale := 1 / (float64(ch) * math.Exp2(float64(f.BitsPerSample-1)))
		n := min(int(f.BlockSize), c.frames-len(out))
		for _, sf := range f.Subframes {
			n = min(n, len(sf.Samples))
		}
		for i := range n {
			var sum float64
			for _, sf := range f.Subframes {
				sum += float64(sf.Samples[i])
			}
			out = append(out, float32(sum*scale))
		}
	}
	return out, nil
}
