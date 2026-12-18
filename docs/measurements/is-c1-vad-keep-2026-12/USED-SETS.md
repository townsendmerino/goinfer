# IS-C1: keeping decoded speech the VAD found, tried on used sets (2026-12-18)

Not a registered check. It decides only whether to spend LibriSpeech dev-other, the last unused dev or test set, on one. Everything down to "Result" was written before
any run with the change.

**The change.** With a VAD's spans, a window holding more than 1 s of the VAD's speech is not dropped by Whisper's no-speech rule (average log-probability under −1 and no-speech
probability over 0.6). It is then a window Whisper is unsure of, and is decoded again at the next temperatures like any other. Without spans nothing changes.

**The details come from the mechanism and the used sets.**
- **1 s.** Over the six sets below with the VAD on, the rule dropped nine windows. The six with lost speech had 1.16 to 11.5 s of VAD speech left; the three with
  nothing to lose had 0.18 to 0.84 s. A sound just long enough for the VAD (250 ms) with its 300 ms of padding on each side is 0.85 s.
- **No floor on the log-probability.** The lost speech was at −1.04 to −1.50 and the leftovers at −1.06 to −1.38: it does not tell them apart.

**"Looks good", fixed before the run:** all five bars of the earlier checks, on each of test-clean, dev-clean and test-other with its own quiet set.

**Known before the run:** read set by set, dev-clean misses two clean bars already, from saved transcripts: +0.108 points against 0.10, and an interval end of +0.228 against 0.20.
The change cannot mend that, since the rule dropped no window there. Pooled over the three sets the clean difference is +0.019 and the interval end +0.104.
Set by set is the rule unless the maintainer says otherwise; this page does not choose the reading that passes.

**What is run:** the VAD arm on the three quiet sets. The off arm, and the VAD arm on the clean sets, are taken from the saved transcripts: no window there meets the new rule.
