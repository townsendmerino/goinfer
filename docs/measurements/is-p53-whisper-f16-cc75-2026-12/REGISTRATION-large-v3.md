# IS-P53: whisper-large-v3 in float16 on a compute 7.5 card (registration, 2026-12-18)

Registered before its transcripts were compared with float32. The maintainer added large-v3 on 2026-12-18, after [turbo's gate](REGISTRATION.md) passed, on turbo's condition: word errors
at most 0.25 points above float32's.

**Why it is here.** On this card the f16 kernels take a checkpoint stored as F16 (`backend/cuda/internal/towers/tower_base.go:towerOps.loadHalf`). large-v3 is one, with turbo's encoder shape and 32
decoder layers to turbo's 4, so the same rule moves it. whisper-small, stored as F32, and Voxtral, stored as BF16, stay in float32, though f16 holds their weights exactly too.

**Arms, policy, inputs, rule and bars** are turbo's, unchanged: f32, enc and f16; the 73 known clips, the 330 fresh ones, the six long inputs and the six stress inputs; [`grade.py`](grade.py).
A FAIL or an AMBIGUOUS limits the change to turbo.

**What differs: two passes** ([`run-large-v3.sh`](run-large-v3.sh)). Both precisions do not fit in 8 GB at once, so one pass has the float32 decoder (arms f32 and enc) and one the f16 decoder (arm f16). Both encoders
stream their layers from the host in both passes, which gives a resident tower's bits (`TestAudioEncoder_realMatchesCPU`, `TestAudioEncoder_halfMatchesF32`). The encoder's cosines are therefore
printed for every window twice. The harness is turbo's with two flags more, `-p53.arms` and `-p53.stream`.

**Form.** Not timed, under the shared lock, about 40 minutes. One run; a crash or a load that does not fit is fixed and the whole run repeated, and the record says so.

**Seen before this:** the 73 known clips in f16, short-form with the language detected, against the committed transformers float32 texts: 73 of 73 equal, texts and ids. In that test the float32 decoder did not
fit beside the resident float32 encoder, which is why this card has run large-v3's decoder on the CPU until now. A five-input smoke run (three known clips, zeros, noise) comes first, to prove the two passes work.

**Expected:** PASS at 0.85.
