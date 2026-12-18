# Speech test clips

`librispeech-1272-128104-0000.wav`: LibriSpeech, dev-clean, speaker 1272, chapter 128104, utterance 0000, converted to
16 kHz mono 16-bit PCM WAV with ffmpeg (from the FLAC in `hf-internal-testing/librispeech_asr_dummy`, clean/validation).
Transcript: "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL".

LibriSpeech is licensed CC BY 4.0: V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "LibriSpeech: an ASR corpus based
on public domain audio books", ICASSP 2015 (https://www.openslr.org/12).

## Two utterances for the voice-activity test

`librispeech-61-70968-0048.wav` and `librispeech-1320-122612-0004.wav`: LibriSpeech, test-clean, converted the same way
(ffmpeg, from the FLAC), under the same license. `TestTranscriptions_realLongPause` puts 60 s of noise between them. Transcripts: "AND HENRY
MIGHT RETURN TO ENGLAND AT ANY MOMENT" and "DISTRUSTING HIS OWN JUDGMENT HIS APPEALS TO THE OPINION OF CHINGACHGOOK WERE
FREQUENT AND EARNEST".

## One utterance Whisper stops early in

`librispeech-422-122949-0009.flac`: LibriSpeech, dev-clean, the corpus's own FLAC, under the same license, 24.5 s. `TestTranscriptions_realEarlyStop`
transcribes it. Transcript: "OR HE WILL EVEN SAY FOR MANY REASONS I CAN DELIGHT IN THE GOOD OPINION OF OTHERS [...] ALL THIS HOWEVER IS NOT VANITY".

## Derived clips for G-S5e (resampling)

Made from `librispeech-1272-128104-0000.wav` by `scripts/make_resample_clips.py`. The tools and versions are in
`librispeech-1272-128104-0000-resample.provenance.json`: ffmpeg 8.1.1, numpy 2.3.5, scipy 1.16.3.

- **`-44k1.wav`:** 44.1 kHz mono, 16-bit, made by ffmpeg's default resampler.
- **`-48k-stereo.wav`:** 48 kHz stereo, 16-bit. The channels are L = s + d and R = s - d, with d = 0.3 times the clip
  time-reversed.
- **`*.ref16k.f32`:** each of the two files back at 16 kHz, made by scipy's `resample_poly` (after the mean downmix,
  for the stereo file). Float32, little-endian.

They are LibriSpeech derivatives under the same CC BY 4.0 license.

## A French clip, for translation

`mls-french-1649-1902-000115.wav`: Multilingual LibriSpeech (MLS), French, the `1_hours` split, utterance `1649_1902_000115`
(speaker 1649, chapter 1902), 10.16 s. Taken from `facebook/multilingual_librispeech` on the Hugging Face hub
(`french/1_hours-00000-of-00001.parquet`), where it is Opus at 16 kHz, and written as 16 kHz mono 16-bit PCM WAV by soundfile.
Its source is George Sand, *Les maîtres sonneurs*, read for LibriVox (public domain). Transcript: "oui oui dit le moine gardez
bien la fiole et usez-en deux fois par jour lavez bien la plaie à l'eau courante aussi souvent que faire se pourra".

MLS is licensed CC BY 4.0: V. Pratap, Q. Xu, A. Sriram, G. Synnaeve and R. Collobert, "MLS: A Large-Scale Multilingual
Dataset for Speech Research", Interspeech 2020 (https://www.openslr.org/94).

`mls-french-1649-1902-000115.whisper-small.json`: transformers' greedy `generate(task="translate")` and
`generate(task="transcribe")` of that clip on `openai/whisper-small`, written by `scripts/pin_whisper_translate.py`, which
records the versions.
