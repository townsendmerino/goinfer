# IS-C1: `auto` with the checked settings, and the language from the uncut clip, on used sets (2026-12-18)

Not a registered check: every set here has been used, dev-other now too. It asks whether detecting the language before the VAD cuts the clip makes any bar worse. Everything down to
"Result" was written before any run with the change.

**The change.** With a VAD's spans and no language given, the language is detected once from the uncut clip, on the window that is decoded first without a VAD. If that holds under 1 s of the VAD's
speech, the first uncut window that starts at a stretch of speech and holds 1 s is used.

**What is run,** whisper-small on CUDA, as in `docs/measurements/is-c1-vad-final-2026-12/REGISTRATION.md`: the VAD arm, with `auto`'s settings, on the clean and quiet sets of test-clean, dev-clean, test-other and dev-other.
Both arms run on dev-other. The other off arms are taken from the saved transcripts.

**Read as:**
- **Off is unchanged:** every dev-other off text is identical to the saved one. Anything else is a defect and stops this.
- **Language:** on dev-other there are no more clips in a language other than English with the VAD on than off. The other sets' saved off arms do not record the language, so there only the count with the VAD on is shown. The four clips that changed language on dev-other (3663-172528-0053, 3663-172528-0023, 1701-141760-0031,
  1701-141760-0051) are shown.
- **No bar gets worse:** of the five bars on each of the four sets, none that was met with the VAD arm as last saved is now missed. Every figure that went up is listed, met or not.
- **If it misses,** the pull request waits and the maintainer is told.

Known before the run: dev-clean missed two clean bars already (+0.108 against 0.10, +0.228 against 0.20). test-clean's saved VAD arm is from before the long-pause and early-stop rules, and dev-clean's from before the early-stop rule,
so those two differ for more than this change.

## Result: two bars newly missed on test-other, each by a hair

Run on 2026-12-18, 20:58–22:42 PT: an RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux. The binary was built at 0a8067822, sha256 `3800ca2d…1003`.

- **Off is unchanged:** all 2,819 dev-other off texts are identical to the saved ones.
- **Language: met.** On dev-other both arms name the same language for every one of the 2,819 inputs: 40 clean and 7 quiet clips are not English in either. The four clips are whole again (errors 14 to 0, 12 to 1, 24 to 2, 30 to 3).
- **No bar gets worse: NOT met.** On test-other the clean interval's upper end is +0.205 against 0.20 (it was +0.148), and the quiet set loses 139 words against 138.6 (it was 133).

Every figure that went up is on test-other: those two, and the clean difference, −0.065 to +0.052 (bar +0.10, met). test-clean is as before. dev-clean still misses the same two clean bars. dev-other is as before or better on all five.

**Why.** Cutting a clip drew Whisper's guess of the language again, and on accented speech that can fall either way. Now the VAD arm makes the same guess as the off arm, right or wrong. 20 of test-other's 2,939 clean texts changed: the VAD arm had 66 errors in
them, now 127, and the off arm has 124. On dev-other 9 changed: 94 errors, now 82, off 83. So test-other's earlier figures held some luck in the VAD's favor, and the four clips on dev-other were the same luck against it.

**The maintainer's decision, 2026-12-19: merge it as it is.** It was made after these figures were seen, against the rule above, which had the pull request wait. The reason: the change does what it is for, both misses come from removing luck, and the VAD stays off by
default, so a later registered check on new material decides the default. The cost: some accented clips the VAD happened to rescue go back to the wrong language, as they have with the VAD off.

`compare.txt` and `why.txt` are the output of `compare.py` and `why.py` on the committed transcripts in `out/`.
