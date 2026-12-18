# IS-P49: Qwen3-ASR and Voxtral write their text on the GPU, registered 2026-12-18 before any real-checkpoint run

**Question.** An audio turn of Qwen3-ASR or Voxtral ran its prefill and decode on the CPU whatever `--backend` said. This change runs
both on the resident decoder, through the path causal image spans already take (`decoder/generate_vl.go:Model.GenerateVLCausalSpans`).
Is the text as good as the CPU path's, on an RTX 2070 SUPER (8 GB)? What it decides: whether the change merges. No number here goes to
`docs/benchmarks.md`; the peer comparison is re-measured separately.

**Tier 0, run before this page** (tiny in-test checkpoints, `internal/audioturntest`): the turn reaches the resident, every step's logits
meet the CPU's at cosine 0.999 (the bar of Gemma 4's image rows on CUDA), reuse, a later text turn and a cancel. Passed on CUDA and
WebGPU; a splice planted one row off reads 0.88 to 0.94 on CUDA and fails. Tier 0 cannot say what int4 rounding does to a real
transcript, so tier 1:

**G2, logits.** `TestAudioTurn_realLogits` (`backend/cuda`): 10 clips on Qwen3-ASR 0.6B, 3 on Voxtral Mini 3B, the server's defaults
on both sides, the same CPU-encoded rows. PASS when on every clip the prompt's last row has cosine ≥ 0.99 to the CPU's and the same
argmax. That is the bar of the two resident image-span gates on real checkpoints, `TestGemma3ImgPrefillResidentReal_gate` and
`TestQwen25VLMRoPEPrefillResidentReal_gate`. The steps after it are recorded, not graded.

**G3, Qwen3-ASR text.** The 73 LibriSpeech clips, served, greedy, `p49.py wer`. PASS when WER on CUDA is at most 0.25 points above the CPU
path's. The CPU arm is not re-measured: its 73 texts are in `../is-b6-audio-peers-2026-12/raw/` (both passes gave the same ones), at
the same int4 weights and int4 head, and this change leaves the CPU arithmetic alone. Check on that: this build's CPU server
repeats the first 10 clips, and if any text differs from the record the whole CPU arm is run again and used instead.
Normaliser and edit distance are `../is-b6-audio-peers-2026-12/grade.py`'s.

**G4, Voxtral text.** The same on CUDA with the same bar, over all 73 clips rather than 10, because the CPU texts are already recorded
and one word is 0.6 points at 10 clips. The CPU check is 2 clips. The server must load at its default flags: no threshold is changed.

**G5, the server** (`p49.py serve`, both models, CUDA). PASS when all hold: a stream dropped after three pieces leaves the next request
running on the resident; two clips, then a text message, on one server give the texts three fresh servers give; a text message's answer
is the one the build before the change (`f68c8e542`) gives; `/v1/responses` gives the chat route's text for a clip; every audio
request's log line says it prefilled and decoded on the resident.

**Stopping rule.** One run of each. A fail is fixed and only that gate is run again, and the record says so. Any text that differs from
the CPU's is listed, whatever the verdict. A WER difference over 0.25 and up to 0.5 points is AMBIGUOUS: the change is parked for a
decision, not merged. Over 0.5 is FAIL.

**Speed** before and after (the record's CUDA passes against this run's) is reported as exploratory: different sessions, one pass.

**Cost.** Tier 1, by day, under the exclusive timing lock taken per run: about 5 minutes for G2, 10 for G3 and G4, 5 for G5.

## Amendment 1, 2026-12-18, after G2 was read and before the run below

**G2 read: FAIL.** The argmax is the CPU's on all 13 clips, but the last-row cosine is under 0.99 on 8 of Qwen3-ASR's 10 clips (lowest
0.980024) and on 2 of Voxtral's 3 (lowest 0.983229). The verdict stands; nothing below can turn it into a pass.

**The question left.** Does the audio turn add a difference, or is this how far apart these checkpoints' int4 logits are on the two engines
for any prompt? `p49_diagnose_test.go.txt` measures it on the same clips:

- **Text control.** Each clip's prompt with the clip's rows replaced by as many tokens of LibriSpeech transcripts, through `Model.Generate`,
  a path this change does not touch.
- **f32 reference.** The CPU at f32 on the same prompts, so each int4 engine's distance from full precision is seen.
- **Two settings.** The server's defaults, as G2 ran, and the options the two cited image gates load with (int4 and nothing else).

**Reading,** with the margins of the text control that gates Qwen3-VL's resident image prefill (G-S10g,
`backend/cuda/s10_deepstack_prefill_test.go:TestS10DeepstackPrefillCUDA_real`), per checkpoint at the server's defaults: the lowest audio cosine, CPU against CUDA, at most 0.005 under the text control's lowest: the audio turn
adds nothing that text does not have. 0.005 to 0.015 under: unclear. More than 0.015 under: the audio path is at fault, and it is
found and fixed before anything merges. Whichever it is, whether to merge over the failed G2 is the maintainer's decision.

## Amendment 2, 2026-12-18, after G3, G4 and G5 were read and before G5's second run

**G3 and G4 read: PASS. G5 read: FAIL** on one check of ten: on Voxtral, the clip sent right after the dropped stream prefilled on the
CPU (19.37 s, the right text). The dropped request was still on its last step when the next one was admitted, and a media turn that
found the resident held went straight to the CPU. The fix: the resident media prefill waits up to two seconds for the claim
(`decoder/resident_prefill_seed.go:Model.claimResidentSoon`), and the log line names the reason when it gives up. Only G5 is run again, with the
same checks. G2 to G4 send one request at a time, so the wait cannot change what they measured.

## Amendment 3, 2026-12-18, after the change merged and before any run below

The change merged as it was, with G2 failed and the defaults unchanged (`RESULTS.md`, "Decision"). **The maintainer then approved a second step** (2026-12-18):
Qwen3-ASR, on CUDA only, takes the int8 head by default if this passes. No other model or backend moves.

**G3b, the condition** (`p49.py head`, no head flag given). The 73 clips at `--ctx 4096`, with the encoder on the GPU: at most 0.25 points more word errors than
the CPU path. The CPU path is the decoder on the CPU with the same encoder and an int8 head, 54 errors of 1,150 (`raw/head-int8.log`), which is stricter than the
58 with everything on the CPU; so at most 56. The log must say `head table: int8`, `layers on cuda`, and every request on the resident. If the encoder
ran on the CPU the cell does not count. The same settings with the flag given by hand read 51 earlier, and greedy decoding should
repeat it: this run shows that the default picks the head, and is not new evidence on its quality.

**Stop and report, with nothing merged,** if any of these holds: the condition is missed; the int8 head takes over 150 MiB more GPU memory than the int4 one (read at
`--ctx 4096` after one clip); or at the default flags the server does not load, or keeps fewer than its 4 KV slots.

**Reported, not conditions:** the word errors at the default flags, where the encoder runs on the CPU; the KV pool there under each head; and
`TestAudioTurn_realLogits/qwen3-asr-0.6b` with CUDA's default head on both sides, its bar unchanged at cosine 0.99. Voxtral already loads an int8 head, so its
part of that test is untouched and stays red at 0.99.

**Cost:** about 8 minutes under the exclusive timing lock.
