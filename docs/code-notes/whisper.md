# internal/runtime/whisper: design notes

## A new window after a long cut pause

With a VAD's spans (`TranscribeOptions.Speech`) the cut pauses leave the audio, so two stretches of speech a minute apart in
the clip can share one 30 s window. Whisper sometimes writes the first, ends on a single timestamp and stops.
`internal/runtime/whisper/longform.go:retrieveSegments`, as transformers does, then takes the window as finished and passes over all of it,
the second stretch included. Of 96 such inputs on whisper-small, 25 lost the second utterance
(`docs/measurements/is-c1-vad-heldout-2026-12/RESULTS.md`). Ten of the 25 were run again with their tokens logged: each ended
`<timestamp><end of text>` with the first utterance's words and advanced 30 s, and each was whole when the two sides were
decoded apart.

`TranscribeOptions.SpeechSplit` ends a part at such a pause (`internal/runtime/whisper/speechspans.go:splitSpeech`).

**The threshold, `SpeechSplitPause`, is 2 s of cut pause.** It must be over any pause inside an utterance, so a sentence keeps its context and
costs no extra window, and there is no reason for it to be much over that, since a joined pause of any length can lose what follows it. On
the 2,620 utterances of LibriSpeech test-clean, with 300 ms of padding, the VAD cuts 412 pauses and the longest is 1.38 s. The
padding is not part of the cut, so the clip's own silence is longer by up to twice the padding.

**What crosses the pause.** The parts are windows of one request, not requests of their own:

- **Language:** detected once, on the first window decoded.
- **Prompt and earlier text:** carried over, as from any window to the next. A part far quieter than the clip goes without the
  earlier text, as any such window does.
- **Silence guard:** each part is judged against the loud frames of all of them.
- **Segment ids, streaming and word times:** segments come in clip order, so ids run on and each window's are streamed as it ends. Every
  time, and `seek`, is put back on the clip's time.

**Cost.** A part is at least one window. On the sets the earlier checks had already used (whisper-small on CUDA, one exploratory run, 2026-12-18), against
joining every span: 30 readings of about 3 minutes of continuous speech took the same 220 windows and 176 s, 300 single utterances the same 301 windows and 123 s,
and the 192 quiet clips 290 windows for 198 and 116 s for 89 (567 windows and 192 s with no VAD). Lost words on those quiet clips fell from
507 to 28 of 5,425, against 31 with no VAD. Leaving the earlier text out after a pause made no difference that counts (29). The worst case, a short sound after every 2 s of cut pause, is about 13 times the windows
of the same clip with no VAD (600 s: about 260 against 20), bounded by `speechMaxSeconds`.

**What it does not cover.** The early stop can also come in unbroken speech, where there is no pause to split at: one clip of 2,536 in
`docs/measurements/is-c1-vad-window-2026-12/RESULTS.md` lost 22 of its 24 s that way with the VAD on. That check failed its clean-speech bar, so
the VAD stays off unless a request asks for it.
