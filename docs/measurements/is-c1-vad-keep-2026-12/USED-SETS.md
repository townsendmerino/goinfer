# IS-C1: keeping decoded speech the VAD found, tried on used sets (2026-12-18)

Not a registered check. It decides only whether to spend LibriSpeech dev-other, the last unused dev or test set, on one. Everything down to "Result" was written before
any run with the change.

**The change.** With a VAD's spans, a window holding more than 1 s of the VAD's speech is not dropped by Whisper's no-speech rule (average log-probability under −1 and no-speech
probability over 0.6). It is then a window Whisper is unsure of, and is decoded again at the next temperatures like any other. Without spans nothing changes.

**The details come from the mechanism and the used sets.**
- **1 s.** Over the saved windows with the VAD on (all six sets, but only 300 of test-clean's single utterances), the rule dropped nine windows. The six with lost speech had 1.16 to 11.5 s of VAD speech left; the three with
  nothing to lose had 0.18 to 0.84 s. A sound just long enough for the VAD (250 ms) with its 300 ms of padding on each side is 0.85 s.
- **No floor on the log-probability.** The lost speech was at −1.04 to −1.50 and the leftovers at −1.06 to −1.38: it does not tell them apart.

**"Looks good", fixed before the run:** all five bars of the earlier checks, on each of test-clean, dev-clean and test-other with its own quiet set.

**Known before the run:** read set by set, dev-clean misses two clean bars already, from saved transcripts: +0.108 points against 0.10, and an interval end of +0.228 against 0.20.
The change cannot mend that, since the rule dropped no window there. Pooled over the three sets the clean difference is +0.019 and the interval end +0.104.
Set by set was this page's first rule.

**The maintainer's ruling, 2026-12-18: pooled over the three sets.** It was made after the set-by-set numbers were seen, so it is not a pre-registered reading. The reason: this step only
decides whether dev-other is worth using. On dev-other the bars apply to that set alone, and its verdict stands.

| clean, from saved transcripts | difference (bar +0.10) | interval end (bar +0.20) | edge words (bar +0.5%) |
|---|---|---|---|
| test-clean | +0.015 | +0.079 | +0.19% |
| dev-clean | **+0.108, missed** | **+0.228, missed** | +0.08% |
| test-other | −0.065 | +0.148 | +0.34% |
| pooled | +0.019, met | +0.104, met | +0.21%, met |

**How the quiet sets are read, fixed before their run:** pooled the same way, with each set shown. Lost words on ≤ off × 1.10, and clips with an invented run on ≤ half of off.
If either is missed, this stops and dev-other stays unused.

**A known cost, not tuned for:** the early-stop rule made `6345-93306-0022` (dev-clean) worse by 23 errors, by writing its end twice.

**What is run:** the VAD arm on the three quiet sets. The off arm, and the VAD arm on the clean sets, are taken from the saved transcripts: no window
there meets the new rule. For the test-clean utterances with no saved windows, no transcript stops more than 1.9 s of speech short, so at most a few words could differ.
