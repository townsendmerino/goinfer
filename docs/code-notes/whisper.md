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

## Going on after an early stop

The same early stop comes, rarely, in unbroken speech, where there is no pause to split at: in
`docs/measurements/is-c1-vad-window-2026-12/RESULTS.md` one clip of 2,536 lost 22 of its 24 s that way, with the VAD on. With a VAD's spans the loop can tell, since it knows
where the speech is. `TranscribeOptions.SpeechResume`: when a window's text ends on a single timestamp and more than that much speech is left in
the window after it, the next window starts at the timestamp (`internal/runtime/whisper/speechspans.go:speechMap.resume`). A window that ends on a pair of
timestamps already goes on from there. Without spans nothing changes.

**`SpeechResumeLeft` is 3 s of speech.** A complete text's last timestamp can be early: over the 5,762 single utterances, quiet clips and
readings the earlier checks used, complete texts left up to 1.9 s. More than 3 s was left in two. One is the clip
above, which comes back whole. In the other (`6345-93306-0022`) Whisper had skipped the clip's start and put its timestamps 4 s early, so going on writes
its last 20 words twice.

**The least advance is 1 s** (`resumeMin`), which bounds the windows a clip can take. A text that ends sooner is passed over as before.

## Keeping speech the no-speech rule would drop

Whisper's own guard against writing text for silence drops a decoded window when its average log-probability is under −1 and its no-speech probability over
0.6. After a long cut pause a short part that is hard to make out can fall under both, and its text was thrown away though the VAD had found speech there: 57 lost words in six clips of
`docs/measurements/is-c1-vad-resume-2026-12/RESULTS.md`. `TranscribeOptions.SpeechKeep` leaves such a window to the fallback ladder, like any other Whisper is unsure of. Without
spans nothing changes.

**`SpeechKeepOver` is 1 s of the VAD's speech.** The windows that lost speech held 1.16 s or more, the leftovers after a complete text 0.84 s or less. The log-probability does not tell them apart, so there is
no floor on it (`docs/measurements/is-c1-vad-keep-2026-12/USED-SETS.md`).

**The price is wrong text in place of none.** What comes back is speech Whisper was unsure of, and some of it is wrong.

## The language comes from the uncut clip

Cutting a clip to its VAD spans changes its first window, and on accented speech that was enough for Whisper to detect another language: four of the six clips that got the most worse in
`docs/measurements/is-c1-vad-final-2026-12/RESULTS.md`. So `Transcriber.languageWindow` detects it, once, from the window the loop would decode first with no spans, features and silence guard included. Both paths
then hear the same audio and name the same language, right or wrong.

The exception is a first window with under 1 s of the VAD's speech, such as a long stretch of noise. Detecting a language in that is a guess, so the first uncut window that starts at a span and holds 1 s is used instead.

It costs the whole clip's features and one encoder pass more than decoding the spans alone, and nothing when the request or the checkpoint names the language.

## Why the VAD is off unless asked for

It passes on read English with whisper-small (`docs/measurements/is-c1-vad-final-2026-12/RESULTS.md`), and on silence, noise, music and long pauses it stops most invented text. On distant meeting speech whisper-small makes more errors with it, and large-v3-turbo loses more words,
so a default for every request failed its check (`docs/measurements/is-c1-vad-new-material-2026-12/RESULTS.md`, which also says what a later attempt would need).
