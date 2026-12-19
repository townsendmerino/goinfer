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
